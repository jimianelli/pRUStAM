//! Conditional Laplace likelihood for a Poisson SPDE with estimated tau and kappa.
use super::kappa::{precision_shifts, LaplacianSpectrum};
use super::sparse::{SparseCholesky, SparsePrecision};
use super::Grid;
use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};

const REFERENCE_KAPPA_SQUARED: f64 = 9.0;
const SCORE_TOLERANCE: f64 = 1e-8;
const MAX_NEWTON_STEPS: usize = 40;
const MAX_HALF_STEPS: usize = 24;

struct Model {
    y: Vec<f64>,
    log_y: Vec<f64>,
    log_exposure: f64,
    observation_constant: f64,
    area: f64,
    reference_grid: Grid,
    precision: SparsePrecision,
    nearest_entries: Vec<usize>,
    spectrum: LaplacianSpectrum,
}

struct Point {
    mode: Vec<f64>,
    a_u: Vec<f64>,
    q_u: Vec<f64>,
    mean: Vec<f64>,
    prior_quadratic: f64,
    joint_loss: f64,
}

struct Evaluation {
    theta: [f64; 2],
    point: Point,
    factor: SparseCholesky,
    value: f64,
    a_diagonal: f64,
    kappa_derivative_scale: f64,
    half_prior_log_det_score: f64,
    score: Option<[f64; 2]>,
}

impl Model {
    fn new(y: &[f64], side: usize, h: f64, log_exposure: f64, observation_constant: f64) -> Option<Self> {
        let n = side.checked_mul(side)?;
        let area = h * h;
        let inverse_area = 1.0 / area;
        if n == 0 || n != y.len() || !h.is_finite() || h <= 0.0 || !inverse_area.is_finite()
            || !log_exposure.is_finite() || !observation_constant.is_finite()
            || y.iter().any(|&value| !value.is_finite() || value < 0.0 || value.fract() != 0.0)
        {
            return None;
        }
        let reference_grid = Grid {
            side,
            center: 4.0 * inverse_area + REFERENCE_KAPPA_SQUARED,
            neighbor: -inverse_area,
        };
        let (precision, _) = SparsePrecision::new(Grid { ..reference_grid }, area, n)?;
        let nearest_entries = precision.nearest_entries();
        let log_y = y.iter().map(|value| value.max(1.0).ln()).collect();
        Some(Self {
            y: y.to_vec(), log_y, log_exposure, observation_constant, area, reference_grid,
            precision, nearest_entries, spectrum: LaplacianSpectrum::new(side, h),
        })
    }

    fn point(&self, mode: Vec<f64>, grid: &Grid, scale: f64) -> Option<Point> {
        let a_u = multiply(grid, &mode);
        let mut q_u = multiply(grid, &a_u);
        for value in &mut q_u {
            *value *= scale;
        }
        let prior_quadratic = scale * dot(&a_u, &a_u);
        let mut deviance = 0.0;
        let mut mean = Vec::with_capacity(mode.len());
        for ((&u, &y), &log_y) in mode.iter().zip(&self.y).zip(&self.log_y) {
            let log_mean = self.log_exposure + u;
            let mu = log_mean.exp();
            mean.push(mu);
            // Compute the loss relative to the saturated likelihood to keep
            // line-search differences free of its parameter-independent term.
            deviance += if y > 0.0 {
                let difference = log_mean - log_y;
                y * (difference.exp_m1() - difference)
            } else {
                mu
            };
        }
        let joint_loss = deviance + 0.5 * prior_quadratic;
        (joint_loss.is_finite() && q_u.iter().all(|value| value.is_finite())
            && mean.iter().all(|value| value.is_finite()))
            .then_some(Point { mode, a_u, q_u, mean, prior_quadratic, joint_loss })
    }

    fn evaluate(&self, theta: [f64; 2], warm: Option<&Evaluation>) -> Option<Evaluation> {
        let [log_tau, log_kappa] = theta;
        let tau_squared = (2.0 * log_tau).exp();
        let kappa_squared = (2.0 * log_kappa).exp();
        let scale = tau_squared * self.area;
        if !scale.is_finite() || scale <= 0.0 || !kappa_squared.is_finite() || kappa_squared <= 0.0 {
            return None;
        }
        let delta = kappa_squared - REFERENCE_KAPPA_SQUARED;
        let grid = Grid { center: self.reference_grid.center + delta, ..self.reference_grid };
        let shifts = precision_shifts(&self.reference_grid, self.area, delta);
        let (point, factor) = self.find_mode(warm, &grid, tau_squared, shifts, true)
            .or_else(|| self.find_mode(warm, &grid, tau_squared, shifts, false))
            .or_else(|| warm.and_then(|_| self.find_mode(None, &grid, tau_squared, shifts, false)))?;
        let (prior_log_det, half_prior_log_det_score) = self.spectrum.prior_log_det(log_tau, kappa_squared);
        let value = point.joint_loss + self.observation_constant + 0.5 * (factor.log_det() - prior_log_det);
        value.is_finite().then_some(Evaluation {
            theta, point, factor, value, a_diagonal: grid.center,
            kappa_derivative_scale: 4.0 * scale * kappa_squared, half_prior_log_det_score, score: None,
        })
    }

    fn conditional_score(&self, point: &Point) -> Vec<f64> {
        point.q_u.iter().zip(&point.mean).zip(&self.y)
            .map(|((&prior, &mean), &y)| prior + (mean - y)).collect()
    }

    fn find_mode(
        &self, warm: Option<&Evaluation>, grid: &Grid, tau_squared: f64, shifts: (f64, f64),
        reuse_factors: bool,
    ) -> Option<(Point, SparseCholesky)> {
        let start = warm.map_or_else(|| vec![0.0; self.y.len()], |fit| fit.point.mode.clone());
        let scale = tau_squared * self.area;
        let mut point = self.point(start, grid, scale)?;
        let mut score = self.conditional_score(&point);
        let factor_at = |point: &Point| {
            self.precision.factor_shifted(tau_squared, shifts.0, shifts.1, |i| point.mean[i])
        };
        let mut recent_factor = None;
        for iteration in 0..=MAX_NEWTON_STEPS {
            let max_score = max_abs(&score);
            if max_score <= SCORE_TOLERANCE {
                // The Laplace determinant and score require the Hessian at the mode.
                let factor = factor_at(&point)?;
                return Some((point, factor));
            }
            if iteration == MAX_NEWTON_STEPS {
                break;
            }
            if reuse_factors {
                let previous = recent_factor.as_ref().or_else(|| warm.map(|fit| &fit.factor));
                if let Some(candidate) = previous.and_then(|factor| {
                    self.mode_step(&point, &score, factor, grid, scale, 0)
                }) {
                    let next_score = self.conditional_score(&candidate);
                    // A reused factor is a shortcut only when the exact current score contracts.
                    if max_abs(&next_score) <= (0.5 * max_score).max(SCORE_TOLERANCE) {
                        point = candidate;
                        score = next_score;
                        continue;
                    }
                }
            }
            let factor = factor_at(&point)?;
            point = self.mode_step(&point, &score, &factor, grid, scale, MAX_HALF_STEPS)?;
            score = self.conditional_score(&point);
            recent_factor = Some(factor);
        }
        None
    }

    fn mode_step(
        &self, point: &Point, score: &[f64], factor: &SparseCholesky, grid: &Grid, scale: f64,
        max_half_steps: usize,
    ) -> Option<Point> {
        let mut direction = score.to_vec();
        self.precision.solve_factored(factor, &mut direction);
        let reduction = dot(&direction, score);
        if !reduction.is_finite() || reduction <= 0.0 {
            return None;
        }
        let a_direction = multiply(grid, &direction);
        let prior_curvature = scale * dot(&a_direction, &a_direction);
        let mut step = 1.0;
        for _ in 0..=max_half_steps {
            // Expand the loss change around the current mode to avoid subtracting
            // two totals over all sites when the conditional score is small.
            let poisson_curvature: f64 = point.mean.iter().zip(&direction)
                .map(|(&mean, &d)| mean * exponential_remainder(-step * d)).sum();
            let loss_change = step * (0.5 * step * prior_curvature - reduction) + poisson_curvature;
            if loss_change <= -1e-4 * step * reduction {
                let proposed = point.mode.iter().zip(&direction)
                    .map(|(u, step_u)| u - step * step_u).collect();
                if let Some(candidate) = self.point(proposed, grid, scale) {
                    return Some(candidate);
                }
            }
            step *= 0.5;
        }
        None
    }

    fn score(&self, evaluation: &mut Evaluation) -> [f64; 2] {
        *evaluation.score.get_or_insert_with(|| {
            let selected = evaluation.factor.selected_inverse();
            let diagonal = self.precision.inverse_diagonal(&selected);
            let mut w: Vec<_> = diagonal.iter().zip(&evaluation.point.mean)
                .map(|(inverse_ii, mean)| 0.5 * inverse_ii * mean).collect();
            let trace_observation = 2.0 * w.iter().sum::<f64>();
            self.precision.solve_factored(&evaluation.factor, &mut w);

            // The mode changes with theta. By symmetry its contribution to
            // the logdet derivative is -w' Q_theta u, with H w = diag(H^-1)*mu/2.
            let trace_adjacent: f64 = self.nearest_entries.iter().map(|&i| selected[i]).sum();
            let trace_operator = evaluation.a_diagonal * diagonal.iter().sum::<f64>()
                + 2.0 * self.reference_grid.neighbor * trace_adjacent;
            let point = &evaluation.point;
            [
                point.prior_quadratic - trace_observation - 2.0 * dot(&w, &point.q_u),
                evaluation.kappa_derivative_scale * (0.5 * (dot(&point.mode, &point.a_u) + trace_operator)
                    - dot(&w, &point.a_u)) - evaluation.half_prior_log_det_score,
            ]
        })
    }
}

fn multiply(grid: &Grid, vector: &[f64]) -> Vec<f64> {
    (0..vector.len()).map(|i| {
        grid.stencil(i).into_iter().flatten().map(|(j, coefficient)| coefficient * vector[j]).sum()
    }).collect()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

fn exponential_remainder(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        x * x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x / 120.0)))
    } else {
        x.exp_m1() - x
    }
}

fn delta_report(theta: [f64; 2], hessian: [f64; 4]) -> Option<[f64; 7]> {
    let [a, lower, upper, d] = hessian;
    let b = 0.5 * (lower + upper);
    let det = a * d - b * b;
    let kappa = theta[1].exp();
    if !theta.iter().all(|value| value.is_finite()) || !a.is_finite() || a <= 0.0
        || !det.is_finite() || det <= 0.0 || !kappa.is_finite() || kappa <= 0.0
        || (lower - upper).abs() > 1e-8 * (1.0 + lower.abs().max(upper.abs()))
    {
        return None;
    }
    let log_kappa_se = (a / det).sqrt();
    let result = [d / det, -b / det, -b / det, a / det, kappa, log_kappa_se, kappa * log_kappa_se];
    result.iter().all(|value| value.is_finite()).then_some(result)
}

struct Loaded {
    model: Model,
    evaluation: Option<Evaluation>,
}

thread_local! {
    static LOADED: RefCell<Option<Loaded>> = const { RefCell::new(None) };
}

fn with_evaluation(theta: [f64; 2], f: impl FnOnce(&Model, &mut Evaluation)) -> Option<()> {
    catch_unwind(AssertUnwindSafe(|| LOADED.with_borrow_mut(|loaded| {
        let state = loaded.as_mut()?;
        if !state.evaluation.as_ref().is_some_and(|evaluation| evaluation.theta == theta) {
            state.evaluation = state.model.evaluate(theta, state.evaluation.as_ref());
        }
        f(&state.model, state.evaluation.as_mut()?);
        Some(())
    }))).ok().flatten()
}

/// # Safety
/// `y` points to `side` squared doubles. `side`, `h`, `log_exposure`, and
/// `observation_constant` point to readable scalars. `status` is disjoint and writable.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_poisson_load(
    y: *const f64, side: *const i32, h: *const f64, log_exposure: *const f64,
    observation_constant: *const f64, status: *mut i32,
) {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let side = usize::try_from(unsafe { *side }).ok()?;
        let count = side.checked_mul(side)?;
        let y = unsafe { std::slice::from_raw_parts(y, count) };
        let model = Model::new(y, side, unsafe { *h }, unsafe { *log_exposure }, unsafe { *observation_constant })?;
        LOADED.with_borrow_mut(|state| *state = Some(Loaded { model, evaluation: None }));
        Some(())
    }));
    unsafe { *status = i32::from(!matches!(result, Ok(Some(())))) };
}

/// # Safety
/// `status` points to a writable integer.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_poisson_reset(status: *mut i32) {
    let result = catch_unwind(AssertUnwindSafe(|| LOADED.with_borrow_mut(|loaded| {
        loaded.as_mut()?.evaluation = None;
        Some(())
    })));
    unsafe { *status = i32::from(!matches!(result, Ok(Some(())))) };
}

/// # Safety
/// `theta` points to two readable doubles and `out` to a disjoint writable double.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_poisson_value(theta: *const f64, out: *mut f64) {
    let mut value = f64::NAN;
    let _ = with_evaluation(unsafe { *theta.cast::<[f64; 2]>() }, |_, evaluation| value = evaluation.value);
    unsafe { *out = value };
}

/// # Safety
/// `theta` points to two readable doubles and `out` to two disjoint writable doubles.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_poisson_gradient(theta: *const f64, out: *mut f64) {
    let mut score = [f64::NAN; 2];
    let _ = with_evaluation(unsafe { *theta.cast::<[f64; 2]>() }, |model, evaluation| {
        score = model.score(evaluation);
    });
    unsafe { *out.cast::<[f64; 2]>() = score };
}

/// # Safety
/// `theta` points to two readable doubles, `count` to a readable integer, and
/// `out` to `count` disjoint writable doubles.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_poisson_mode(theta: *const f64, out: *mut f64, count: *const i32) {
    let Ok(count) = usize::try_from(unsafe { *count }) else { return; };
    let out = unsafe { std::slice::from_raw_parts_mut(out, count) };
    out.fill(f64::NAN);
    let _ = with_evaluation(unsafe { *theta.cast::<[f64; 2]>() }, |_, evaluation| {
        if evaluation.point.mode.len() == out.len() {
            out.copy_from_slice(&evaluation.point.mode);
        }
    });
}

/// # Safety
/// `theta` and `hessian` point to two and four readable doubles. `out` points
/// to seven disjoint writable doubles. Matrices use column-major order.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_poisson_delta(theta: *const f64, hessian: *const f64, out: *mut f64) {
    let result = delta_report(unsafe { *theta.cast::<[f64; 2]>() }, unsafe { *hessian.cast::<[f64; 4]>() });
    unsafe { *out.cast::<[f64; 7]>() = result.unwrap_or([f64::NAN; 7]) };
}

#[cfg(test)]
mod tests {
    use super::{delta_report, max_abs, Model, SCORE_TOLERANCE};

    #[test]
    fn poisson_score_matches_central_differences() {
        let y: Vec<_> = (0..36).map(|i| if i % 7 == 0 { 0.0 } else { 15.0 + (i % 13) as f64 }).collect();
        let model = Model::new(&y, 6, 1.0 / 7.0, 20.0_f64.ln(), 0.0).unwrap();
        let theta = [0.9_f64.ln(), 2.2_f64.ln()];
        let mut evaluation = model.evaluate(theta, None).unwrap();
        let score = model.score(&mut evaluation);
        let step = 1e-5;
        for j in 0..2 {
            let mut left = theta;
            let mut right = theta;
            left[j] -= step;
            right[j] += step;
            let lower = model.evaluate(left, Some(&evaluation)).unwrap().value;
            let upper = model.evaluate(right, Some(&evaluation)).unwrap().value;
            assert!((score[j] - (upper - lower) / (2.0 * step)).abs() < 1e-7);
        }
    }

    #[test]
    fn poisson_warm_factor_keeps_exact_mode_and_laplace_score() {
        let y: Vec<_> = (0..36).map(|i| ((i * 31) % 113) as f64).collect();
        let model = Model::new(&y, 6, 4.0 / 7.0, 40.0_f64.ln(), 0.0).unwrap();
        let warm = model.evaluate([1.4_f64.ln(), 3.0_f64.ln()], None).unwrap();
        for theta in [[1.401_f64.ln(), 3.002_f64.ln()], [0.35_f64.ln(), 4.3_f64.ln()]] {
            let mut reused = model.evaluate(theta, Some(&warm)).unwrap();
            let mut cold = model.evaluate(theta, None).unwrap();
            assert!(max_abs(&model.conditional_score(&reused.point)) <= SCORE_TOLERANCE);
            assert!((reused.value - cold.value).abs() < 1e-8);
            for (a, b) in model.score(&mut reused).into_iter().zip(model.score(&mut cold)) {
                assert!((a - b).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn poisson_delta_report_inverts_positive_curvature() {
        let report = delta_report([0.0, 2.0_f64.ln()], [4.0, 1.0, 1.0, 3.0]).unwrap();
        assert_eq!(&report[..4], &[3.0 / 11.0, -1.0 / 11.0, -1.0 / 11.0, 4.0 / 11.0]);
        assert_eq!(report[4], 2.0);
        assert_eq!(report[6], report[4] * report[5]);
        assert!(delta_report([0.0, 0.0], [1.0, 2.0, 2.0, 1.0]).is_none());
        assert!(delta_report([0.0, 0.0], [4.0, 1.0, 0.0, 3.0]).is_none());
    }
}
