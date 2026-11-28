//! Damped Newton refit for Model 26.0.
use crate::{selectivity::{bts_logistic_has_collapsed, bts_saturated_years}, Fixture, GradientEvaluator, YEAR};
use std::time::{Duration, Instant};

mod quasi_newton;

const GRADIENT_TOLERANCE: f64 = 1e-4;
const POLISH_TOLERANCE: f64 = 1e-6;
const MAX_STEPS: usize = 100;
const MAX_BACKTRACKS: usize = 10;
const MAX_DAMPING_TRIES: usize = 24;
const INITIAL_DAMPING: f64 = 0.01;
const DAMPING_GROWTH: f64 = 4.0;
const STALL_STEPS: u8 = 3;

pub struct Refit {
    pub parameters: Vec<f64>,
    pub objective: f64,
    pub maximum_gradient: f64,
    /// Smallest diagonal of the unshifted lower Cholesky factor.
    pub min_cholesky_pivot: f64,
    pub iterations: usize,
    pub initial_objective: f64,
    pub initial_maximum_gradient: f64,
}

pub(crate) struct TimedRefit {
    pub result: Refit,
    pub final_hessian: Vec<f64>,
    pub workers: usize,
    pub fit_seconds: f64,
    pub search_hessian_seconds: f64,
    pub final_hessian_seconds: f64,
    pub final_cholesky_seconds: f64,
    pub fallback: Option<FallbackInfo>,
}

#[derive(Clone, Copy)]
#[repr(i32)]
pub(crate) enum RefitStop {
    InvalidStart = 2,
    NonFiniteStart = 3,
    Hessian = 4,
    Regularization = 5,
    NonDescent = 6,
    LineSearch = 7,
    StepLimit = 8,
    SelectivityStall = 10,
}

pub(crate) struct FailedRefit {
    pub stop: RefitStop,
    pub message: String,
    pub last: Option<Refit>,
    pub elapsed_seconds: f64,
    search_hessian_seconds: f64,
    pub fallback: Option<FallbackInfo>,
}

#[derive(Clone, Copy)]
pub(crate) struct FallbackInfo {
    pub trigger: RefitStop,
    pub newton_steps: usize,
    pub quasi_newton_steps: usize,
    pub first_polish_steps: usize,
    pub capped_quasi_newton_steps: Option<usize>,
}

struct Bounds<'a> {
    lower: &'a [f64],
    upper: &'a [f64],
}

impl<'a> Bounds<'a> {
    fn read(fixture: &'a Fixture, n: usize) -> Result<Option<Self>, String> {
        match (fixture.fit.find("lower"), fixture.fit.find("upper")) {
            (None, None) => Ok(None),
            (Some(lower), Some(upper))
                if lower.values.len() == n && upper.values.len() == n
                    && lower.values.iter().zip(&upper.values).all(|(lo, hi)| lo < hi) =>
            {
                Ok(Some(Self { lower: &lower.values, upper: &upper.values }))
            }
            _ => Err("invalid or incomplete Model 26.0 refit bounds".into()),
        }
    }

    fn contains(&self, p: &[f64]) -> bool {
        p.iter().zip(self.lower).zip(self.upper).all(|((&x, &lo), &hi)| lo < x && x < hi)
    }

    fn step(&self, p: &[f64], direction: &[f64]) -> f64 {
        p.iter().zip(direction).zip(self.lower).zip(self.upper)
            .fold(1.0_f64, |maximum, (((&x, &d), &lo), &hi)| {
                let distance = if d > 0.0 {
                    (hi - x) / d
                } else if d < 0.0 {
                    (lo - x) / d
                } else {
                    f64::INFINITY
                };
                maximum.min(0.95 * distance)
            })
    }
}

fn finite_evaluation(evaluator: &mut GradientEvaluator<'_>, point: &[f64]) -> Result<(f64, Vec<f64>), String> {
    let (objective, gradient) = evaluator.evaluate(point);
    if objective.is_finite() && gradient.iter().all(|x| x.is_finite()) {
        Ok((objective, gradient))
    } else {
        Err("non-finite objective or gradient".into())
    }
}

fn max_abs(x: &[f64]) -> f64 {
    x.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

pub(crate) fn hessian_workers(n: usize) -> usize {
    std::thread::available_parallelism().map_or(1, usize::from).min(4).min(n)
}

// Differentiate the reverse-mode gradient along each parameter coordinate.
// Workers share the prepared tape at this point and keep separate scratch.
pub(crate) fn hessian(
    evaluator: &mut GradientEvaluator<'_>,
    point: &[f64],
    workers: usize,
) -> Result<Vec<f64>, String> {
    let n = point.len();
    let prepared = evaluator.prepare_hessian(point).ok_or("cannot prepare Model 26.0 AD Hessian")?;
    let columns_per_worker = n.div_ceil(workers);
    let mut matrix = vec![0.0; n * n];
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (block, columns) in matrix.chunks_mut(n * columns_per_worker).enumerate() {
            let prepared = &prepared;
            handles.push(scope.spawn(move || {
                let mut scratch = prepared.scratch();
                for (offset, column) in columns.chunks_exact_mut(n).enumerate() {
                    let j = block * columns_per_worker + offset;
                    prepared.column(j, &mut scratch, column);
                }
            }));
        }
        for handle in handles {
            handle.join().map_err(|_| "Model 26.0 Hessian worker panicked")?;
        }
        Ok::<(), String>(())
    })?;
    if matrix.iter().any(|entry| !entry.is_finite()) {
        return Err("non-finite Model 26.0 AD Hessian".into());
    }
    // Check raw columns before averaging away floating-point roundoff.
    for row in 0..n {
        for col in 0..row {
            let a = matrix[row * n + col];
            let b = matrix[col * n + row];
            if (a - b).abs() > 1e-8 * (1.0 + a.abs().max(b.abs())) {
                return Err(format!("asymmetric Model 26.0 AD Hessian at ({}, {})", row + 1, col + 1));
            }
            let symmetric = 0.5 * a + 0.5 * b;
            matrix[row * n + col] = symmetric;
            matrix[col * n + row] = symmetric;
        }
    }
    Ok(matrix)
}

pub(crate) struct Cholesky {
    lower: Vec<f64>,
    n: usize,
    pub(crate) min_pivot: f64,
}

impl Cholesky {
    pub(crate) fn factor(matrix: &[f64], n: usize, damping: f64, scales: &[f64]) -> Option<Self> {
        let mut lower = vec![0.0; n * n];
        let mut min_pivot = f64::INFINITY;
        for row in 0..n {
            let row_start = row * n;
            for col in 0..=row {
                let col_start = col * n;
                let product: f64 = lower[row_start..row_start + col].iter()
                    .zip(&lower[col_start..col_start + col])
                    .map(|(x, y)| x * y).sum();
                let remaining = matrix[row_start + col] - product;
                lower[row_start + col] = if row == col {
                    let shift = if damping == 0.0 { 0.0 } else { damping * scales[row] };
                    let pivot = (remaining + shift).sqrt();
                    if !pivot.is_finite() || pivot <= 0.0 {
                        return None;
                    }
                    min_pivot = min_pivot.min(pivot);
                    pivot
                } else {
                    remaining / lower[col_start + col]
                };
            }
        }
        Some(Self { lower, n, min_pivot })
    }

    pub(crate) fn negative_step(&self, score: &[f64]) -> Vec<f64> {
        let mut step = Vec::with_capacity(self.n);
        for (row, gradient) in score.iter().enumerate() {
            let start = row * self.n;
            let product: f64 = step.iter().zip(&self.lower[start..start + row])
                .map(|(x, y)| x * y).sum();
            step.push((-gradient - product) / self.lower[start + row]);
        }
        self.solve_transpose(&mut step);
        step
    }

    pub(crate) fn solve_transpose(&self, rhs: &mut [f64]) {
        for row in (0..self.n).rev() {
            let mut remaining = rhs[row];
            for (col, &value) in rhs.iter().enumerate().skip(row + 1) {
                remaining -= self.lower[col * self.n + row] * value;
            }
            rhs[row] = remaining / self.lower[row * self.n + row];
        }
    }

    pub(crate) fn half_log_determinant(&self) -> f64 {
        self.lower.iter().step_by(self.n + 1).map(|x| x.ln()).sum()
    }
}

pub(crate) fn damping_scales(matrix: &[f64], n: usize) -> Vec<f64> {
    let diagonal = matrix.iter().step_by(n + 1).map(|x| x.abs());
    let largest = diagonal.clone().fold(0.0_f64, f64::max);
    let floor = f64::max(largest * 1e-8, 1.0);
    diagonal.map(|value| value.max(floor)).collect()
}

pub(crate) fn increase_damping(damping: f64) -> f64 {
    (DAMPING_GROWTH * damping).max(INITIAL_DAMPING)
}

struct Step {
    point: Vec<f64>,
    objective: f64,
    gradient: Vec<f64>,
    scale: f64,
}

fn backtrack(
    evaluator: &mut GradientEvaluator<'_>,
    point: &[f64],
    objective: f64,
    maximum_gradient: f64,
    direction: &[f64],
    slope: f64,
    bounds: Option<&Bounds<'_>>,
) -> Option<Step> {
    let mut scale = bounds.map_or(1.0, |limits| limits.step(point, direction));
    let roundoff = 64.0 * f64::EPSILON * (1.0 + objective.abs());
    for _ in 0..MAX_BACKTRACKS {
        let candidate: Vec<_> = point.iter().zip(direction).map(|(x, d)| x + scale * d).collect();
        if bounds.is_none_or(|limits| limits.contains(&candidate)) {
            if let Ok((value, gradient)) = finite_evaluation(evaluator, &candidate) {
                let reduction = objective - value;
                if (reduction > 0.0 && reduction >= -1e-4 * scale * slope)
                    || (reduction.abs() <= roundoff && max_abs(&gradient) < 0.5 * maximum_gradient)
                {
                    return Some(Step { point: candidate, objective: value, gradient, scale });
                }
            }
        }
        scale *= 0.5;
    }
    None
}

fn damping_after_step(damping: f64, scales: &[f64], direction: &[f64], slope: f64,
                      previous_objective: f64, step: &Step) -> f64 {
    // The step solves (H + damping * D) d = -g, which gives d' H d
    // without multiplying by the full Hessian again.
    let correction = if damping == 0.0 { 0.0 } else {
        damping * direction.iter().zip(scales).map(|(d, w)| w * d * d).sum::<f64>()
    };
    let scale = step.scale;
    let predicted = -scale * (slope + 0.5 * scale * (-slope - correction));
    let agreement = (previous_objective - step.objective) / predicted;
    if scale >= 0.75 && agreement >= 0.75 {
        let reduced = damping / DAMPING_GROWTH;
        if reduced < 1e-4 { 0.0 } else { reduced }
    } else if scale < 0.25 || agreement < 0.25 {
        increase_damping(damping)
    } else {
        damping
    }
}

fn persistent_saturation(streak: &mut [u8; YEAR], saturated: [bool; YEAR]) -> bool {
    let mut stalled = false;
    for (count, flat) in streak.iter_mut().zip(saturated) {
        *count = if flat { count.saturating_add(1) } else { 0 };
        stalled |= *count >= STALL_STEPS;
    }
    stalled
}

/// Fit with damped Newton steps on the Rust objective. Success requires an
/// interior stationary point with a positive-definite unshifted AD Hessian.
pub fn refit(fixture: &Fixture, p: &[f64]) -> Result<Refit, String> {
    refit_with_timing(fixture, p).map(|fit| fit.result)
}

pub(crate) fn refit_with_timing(fixture: &Fixture, p: &[f64]) -> Result<TimedRefit, String> {
    attempt_refit(fixture, p).map_err(|failure| failure.message)
}

pub(crate) fn attempt_refit(fixture: &Fixture, p: &[f64]) -> Result<TimedRefit, FailedRefit> {
    attempt_refit_with_stall_detection(fixture, p, true)
}

pub(crate) fn attempt_refit_with_stall_detection(
    fixture: &Fixture,
    p: &[f64],
    detect_stall: bool,
) -> Result<TimedRefit, FailedRefit> {
    let began = Instant::now();
    let mut original = match run_newton(fixture, p, detect_stall) {
        Err(failure) if matches!(failure.stop, RefitStop::Regularization | RefitStop::NonDescent
            | RefitStop::LineSearch | RefitStop::StepLimit | RefitStop::SelectivityStall) => failure,
        outcome => return outcome,
    };
    let Some(last) = &original.last else { return Err(original) };
    let mut fallback = FallbackInfo {
        trigger: original.stop,
        newton_steps: last.iterations,
        quasi_newton_steps: 0,
        first_polish_steps: 0,
        capped_quasi_newton_steps: None,
    };
    let initial_objective = last.initial_objective;
    let initial_gradient = last.initial_maximum_gradient;
    let mut search_hessian_seconds = original.search_hessian_seconds;
    let finish = |mut fit: TimedRefit, preceding_seconds, preceding_hessians, phase| {
        fit.result.initial_objective = initial_objective;
        fit.result.initial_maximum_gradient = initial_gradient;
        fit.fit_seconds += preceding_seconds;
        fit.search_hessian_seconds += preceding_hessians;
        fit.fallback = Some(phase);
        fit
    };
    // Restart at the original parameters. The failed Newton endpoint can be
    // nearly stationary in a region with negative curvature.
    let bounds = Bounds::read(fixture, p.len()).expect("bounds already validated by Newton");
    let (warm, steps) = match quasi_newton::warm_start(fixture, p, bounds.as_ref()) {
        Ok(warm) => warm,
        Err(message) => {
            original.message.push_str("; L-BFGS restart: ");
            original.message.push_str(&message);
            original.fallback = Some(fallback);
            original.elapsed_seconds = began.elapsed().as_secs_f64();
            return Err(original);
        }
    };
    fallback.quasi_newton_steps = steps;
    // Once the fitted BTS logits have collapsed toward zero together, skip
    // the first polish and take a different route from the caller's start.
    if !bts_logistic_has_collapsed(fixture, &warm) {
        let elapsed = began.elapsed().as_secs_f64();
        match run_newton(fixture, &warm, false) {
            Ok(fit) => return Ok(finish(fit, elapsed, search_hessian_seconds, fallback)),
            Err(mut failure) => {
                fallback.first_polish_steps = failure.last.as_ref().map_or(0, |last| last.iterations);
                search_hessian_seconds += failure.search_hessian_seconds;
                failure.last = failure.last.or(original.last);
                original = failure;
            }
        }
    }

    fallback.capped_quasi_newton_steps = Some(0);
    let (warm, steps) = match quasi_newton::capped_warm_start(fixture, p, bounds.as_ref()) {
        Ok(warm) => warm,
        Err(message) => {
            original.message.push_str("; capped L-BFGS restart: ");
            original.message.push_str(&message);
            if let Some(endpoint) = &mut original.last {
                endpoint.initial_objective = initial_objective;
                endpoint.initial_maximum_gradient = initial_gradient;
            }
            original.fallback = Some(fallback);
            original.elapsed_seconds = began.elapsed().as_secs_f64();
            return Err(original);
        }
    };
    fallback.capped_quasi_newton_steps = Some(steps);
    let elapsed = began.elapsed().as_secs_f64();
    match run_newton(fixture, &warm, false) {
        Ok(fit) => Ok(finish(fit, elapsed, search_hessian_seconds, fallback)),
        Err(mut failure) => {
            failure.last = failure.last.or(original.last);
            if let Some(endpoint) = &mut failure.last {
                endpoint.initial_objective = initial_objective;
                endpoint.initial_maximum_gradient = initial_gradient;
            }
            failure.elapsed_seconds = began.elapsed().as_secs_f64();
            failure.fallback = Some(fallback);
            Err(failure)
        }
    }
}

fn run_newton(fixture: &Fixture, p: &[f64], detect_stall: bool) -> Result<TimedRefit, FailedRefit> {
    let began = Instant::now();
    let early_stop = |stop, message| FailedRefit {
        stop,
        message,
        last: None,
        elapsed_seconds: began.elapsed().as_secs_f64(),
        search_hessian_seconds: 0.0,
        fallback: None,
    };
    if p.len() != fixture.parameters().len() || p.is_empty() || p.iter().any(|x| !x.is_finite()) {
        return Err(early_stop(RefitStop::InvalidStart, "wrong length or non-finite Model 26.0 starting point".into()));
    }
    let n = p.len();
    let workers = hessian_workers(n);
    let bounds = Bounds::read(fixture, n).map_err(|message| early_stop(RefitStop::InvalidStart, message))?;
    if bounds.as_ref().is_some_and(|limits| !limits.contains(p)) {
        return Err(early_stop(RefitStop::InvalidStart, "Model 26.0 starting point is not strictly within bounds".into()));
    }
    let mut point = p.to_vec();
    let mut evaluator = GradientEvaluator::new(fixture);
    let (mut objective, mut gradient) = finite_evaluation(&mut evaluator, &point)
        .map_err(|message| early_stop(RefitStop::NonFiniteStart, message))?;
    let initial_objective = objective;
    let initial_maximum_gradient = max_abs(&gradient);
    let mut search_hessian_time = Duration::ZERO;
    let mut iterations = 0;
    let mut damping = 0.0;
    let mut saturated_streak = [0; YEAR];

    loop {
        let maximum_gradient = max_abs(&gradient);
        let endpoint = |min_cholesky_pivot| Refit {
            parameters: point.clone(),
            objective,
            maximum_gradient,
            min_cholesky_pivot,
            iterations,
            initial_objective,
            initial_maximum_gradient,
        };
        let stopped = |stop, message, pivot| FailedRefit {
            stop,
            message,
            last: Some(endpoint(pivot)),
            elapsed_seconds: began.elapsed().as_secs_f64(),
            search_hessian_seconds: search_hessian_time.as_secs_f64(),
            fallback: None,
        };
        let hessian_start = Instant::now();
        let matrix = hessian(&mut evaluator, &point, workers)
            .map_err(|message| stopped(RefitStop::Hessian, message, f64::NAN))?;
        let hessian_time = hessian_start.elapsed();
        let stalled = detect_stall && iterations > 0 && persistent_saturation(
            &mut saturated_streak, bts_saturated_years(fixture, &point, &gradient),
        );
        let cholesky_start = Instant::now();
        // The unshifted factor supplies either a Newton step or a convergence
        // check. During a damped search with a large gradient, only the
        // shifted system is needed.
        let unshifted = if damping == 0.0 || maximum_gradient < GRADIENT_TOLERANCE
            || iterations == MAX_STEPS || stalled
        {
            Cholesky::factor(&matrix, n, 0.0, &[])
        } else {
            None
        };
        let cholesky_time = cholesky_start.elapsed();
        let finish = |factor: &Cholesky, final_hessian| TimedRefit {
            result: endpoint(factor.min_pivot),
            final_hessian,
            workers,
            fit_seconds: (began.elapsed() - hessian_time - cholesky_time).as_secs_f64(),
            search_hessian_seconds: search_hessian_time.as_secs_f64(),
            final_hessian_seconds: hessian_time.as_secs_f64(),
            final_cholesky_seconds: cholesky_time.as_secs_f64(),
            fallback: None,
        };
        if let Some(factor) = &unshifted {
            if maximum_gradient < POLISH_TOLERANCE
                || (iterations == MAX_STEPS && maximum_gradient < GRADIENT_TOLERANCE)
            {
                return Ok(finish(factor, matrix));
            }
        }
        let pivot = unshifted.as_ref().map_or(f64::NAN, |factor| factor.min_pivot);
        if stalled && unshifted.is_none() {
            return Err(stopped(RefitStop::SelectivityStall, format!(
                "Model 26.0 Newton step {iterations}: persistent BTS selectivity saturation with an unshifted Hessian that failed Cholesky"
            ), pivot));
        }
        if iterations == MAX_STEPS {
            return Err(stopped(RefitStop::StepLimit, format!(
                "Model 26.0 refit reached its {MAX_STEPS}-step limit; max gradient {maximum_gradient:.6e}"
            ), pivot));
        }
        let scales = damping_scales(&matrix, n);
        let mut stop = RefitStop::Regularization;
        let mut accepted = None;
        for _ in 0..MAX_DAMPING_TRIES {
            let shifted;
            let factor = if damping == 0.0 {
                unshifted.as_ref()
            } else {
                shifted = Cholesky::factor(&matrix, n, damping, &scales);
                shifted.as_ref()
            };
            if let Some(factor) = factor {
                let direction = factor.negative_step(&gradient);
                let slope: f64 = direction.iter().zip(&gradient).map(|(d, g)| d * g).sum();
                if slope.is_finite() && slope < 0.0 {
                    if let Some(step) = backtrack(&mut evaluator, &point, objective, maximum_gradient,
                                                  &direction, slope, bounds.as_ref()) {
                        damping = damping_after_step(damping, &scales, &direction, slope, objective, &step);
                        accepted = Some(step);
                        break;
                    }
                    stop = RefitStop::LineSearch;
                } else {
                    stop = RefitStop::NonDescent;
                }
            }
            damping = increase_damping(damping);
        }
        if let Some(step) = accepted {
            point = step.point;
            objective = step.objective;
            gradient = step.gradient;
            search_hessian_time += hessian_time;
            iterations += 1;
        } else if let Some(factor) = unshifted.as_ref().filter(|_| maximum_gradient < GRADIENT_TOLERANCE) {
            return Ok(finish(factor, matrix));
        } else {
            let reason = match stop {
                RefitStop::Regularization => "curvature is not positive definite after adaptive damping",
                RefitStop::NonDescent => "could not find a descent direction after adaptive damping",
                _ => "adaptive damping and backtracking failed to reduce the objective",
            };
            return Err(stopped(stop, format!("Model 26.0 Newton step {iterations}: {reason}"), pivot));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saturation_must_persist_for_the_same_year() {
        let mut streak = [0; YEAR];
        let saturation = |year| std::array::from_fn(|index| index == year);
        assert!(!persistent_saturation(&mut streak, saturation(0)));
        assert!(!persistent_saturation(&mut streak, saturation(0)));
        assert!(!persistent_saturation(&mut streak, saturation(1)));
        assert!(!persistent_saturation(&mut streak, saturation(1)));
        assert!(persistent_saturation(&mut streak, saturation(1)));
        assert!(!persistent_saturation(&mut streak, [false; YEAR]));
    }

    #[test]
    fn diagonal_damping_can_repair_strongly_indefinite_curvature() {
        let matrix = [-1.0, -100.0, -100.0, 0.1];
        assert!(Cholesky::factor(&matrix, 2, 0.0, &[]).is_none());
        let scales = damping_scales(&matrix, 2);
        let score = [2.0, -1.0];
        let mut damping = 0.0;
        let factor = (0..MAX_DAMPING_TRIES).find_map(|_| {
            damping = increase_damping(damping);
            Cholesky::factor(&matrix, 2, damping, &scales)
        }).unwrap();
        let direction = factor.negative_step(&score);
        assert!(score.iter().zip(&direction).map(|(g, d)| g * d).sum::<f64>() < 0.0);
        for row in 0..2 {
            let residual = matrix[2 * row..2 * row + 2].iter().zip(&direction)
                .map(|(h, d)| h * d).sum::<f64>()
                + damping * scales[row] * direction[row] + score[row];
            assert!(residual.abs() < 1e-12);
        }
    }

    #[test]
    fn good_undamped_newton_step_keeps_zero_damping() {
        let matrix = [2.0, 0.0, 0.0, 8.0];
        let direction = Cholesky::factor(&matrix, 2, 0.0, &[]).unwrap().negative_step(&[4.0, -4.0]);
        assert!((direction[0] + 2.0).abs() < 1e-12);
        assert!((direction[1] - 0.5).abs() < 1e-12);
        let step = Step { point: vec![0.0, 0.0], objective: 0.0, gradient: vec![0.0, 0.0], scale: 1.0 };
        assert_eq!(damping_after_step(0.0, &[], &direction, -10.0, 5.0, &step), 0.0);
    }
}
