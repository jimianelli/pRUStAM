//! Gaussian SPDE with both log tau and log kappa estimated.
use super::{sparse::SparsePrecision, Band, Factor, Grid, Precision, Spde};
use std::cell::RefCell;
use std::f64::consts::PI;
use std::panic::{catch_unwind, AssertUnwindSafe};

const REF_KAPPA: f64 = 3.0;

/// Diagonal and nearest-neighbor additions to Q0 when A becomes A + delta I.
pub(super) fn precision_shifts(grid: &Grid, area: f64, delta: f64) -> (f64, f64) {
    // h² (A + delta I)² = h² A² + 2 h² delta A + h² delta² I.
    (area * delta * (2.0 * grid.center + delta), 2.0 * area * delta * grid.neighbor)
}

/// The Dirichlet sine basis supplies the exact spectrum of the unshifted
/// two-dimensional finite-difference operator B, where A = B + kappa² I.
pub(super) struct LaplacianSpectrum {
    lambda: Vec<f64>,
    log_area: f64,
}

impl LaplacianSpectrum {
    pub(super) fn new(side: usize, h: f64) -> Self {
        let area = h * h;
        let angle = PI / (2.0 * (side + 1) as f64);
        let one_dimension: Vec<_> = (1..=side)
            .map(|i| 4.0 * (angle * i as f64).sin().powi(2) / area)
            .collect();
        let lambda = one_dimension.iter()
            .flat_map(|a| one_dimension.iter().map(move |b| a + b))
            .collect();
        Self { lambda, log_area: area.ln() }
    }

    /// Return log(det Q) and half its derivative with respect to log kappa.
    pub(super) fn prior_log_det(&self, log_tau: f64, kappa_squared: f64) -> (f64, f64) {
        let (log_det_a, inverse_trace_a) = self.lambda.iter().fold((0.0, 0.0), |(log_det, trace), value| {
            let shifted = value + kappa_squared;
            (log_det + shifted.ln(), trace + 1.0 / shifted)
        });
        let n = self.lambda.len() as f64;
        (n * (2.0 * log_tau + self.log_area) + 2.0 * log_det_a, 2.0 * kappa_squared * inverse_trace_a)
    }
}

enum ReferencePrecision {
    Banded(Band),
    Sparse { precision: SparsePrecision, nearest_entries: Vec<usize> },
}

struct Model {
    y: Vec<f64>,
    reference_grid: Grid,
    reference_precision: ReferencePrecision,
    spectrum: LaplacianSpectrum,
    area: f64,
    error_precision: f64,
    observation_constant: f64,
}

struct Evaluation {
    theta: [f64; 2],
    value: f64,
    mode: Vec<f64>,
    factor: Factor,
    prior_quadratic: f64,
    operator_quadratic: f64,
    half_prior_log_det_score: f64,
    score: Option<[f64; 2]>,
}

impl Model {
    fn new(y: &[f64], side: usize, h: f64, sigma: f64, sparse: bool) -> Option<Self> {
        let fixed = Spde::new(y, side, h, REF_KAPPA, sigma, sparse)?;
        let reference_precision = match fixed.precision {
            Precision::Banded { at_tau_one, .. } => ReferencePrecision::Banded(at_tau_one),
            Precision::Sparse(precision) => {
                let nearest_entries = precision.nearest_entries();
                ReferencePrecision::Sparse { precision, nearest_entries }
            }
        };
        let inverse_area = 1.0 / fixed.area;
        let reference_grid = Grid {
            side,
            center: REF_KAPPA.powi(2) + 4.0 * inverse_area,
            neighbor: -inverse_area,
        };
        Some(Self {
            y: fixed.y,
            reference_grid,
            reference_precision,
            spectrum: LaplacianSpectrum::new(side, h),
            area: fixed.area,
            error_precision: fixed.error_precision,
            observation_constant: fixed.observation_constant,
        })
    }

    fn evaluate(&self, theta: [f64; 2]) -> Option<Evaluation> {
        let [log_tau, log_kappa] = theta;
        let tau_squared = (2.0 * log_tau).exp();
        let kappa_squared = (2.0 * log_kappa).exp();
        if !tau_squared.is_finite() || tau_squared <= 0.0 || !kappa_squared.is_finite() || kappa_squared <= 0.0 {
            return None;
        }
        let delta = kappa_squared - REF_KAPPA.powi(2);
        let (prior_diagonal_shift, prior_adjacent_shift) = precision_shifts(&self.reference_grid, self.area, delta);
        let mut mode: Vec<_> = self.y.iter().map(|y| self.error_precision * y).collect();
        let (factor, log_det) = match &self.reference_precision {
            ReferencePrecision::Banded(at_tau_one) => {
                let mut hessian = at_tau_one.clone();
                for entry in &mut hessian.values {
                    *entry *= tau_squared;
                }
                let side = self.reference_grid.side;
                let diagonal = self.error_precision + tau_squared * prior_diagonal_shift;
                let adjacent = tau_squared * prior_adjacent_shift;
                for i in 0..hessian.n {
                    hessian.add(i, i, diagonal);
                    if i % side > 0 {
                        hessian.add(i, i - 1, adjacent);
                    }
                    if i >= side {
                        hessian.add(i, i - side, adjacent);
                    }
                }
                let factor = hessian.cholesky()?;
                factor.solve(&mut mode);
                let log_det = factor.log_det();
                (Factor::Banded(factor), log_det)
            }
            ReferencePrecision::Sparse { precision, .. } => {
                let factor = precision.factor_shifted(
                    tau_squared, prior_diagonal_shift, prior_adjacent_shift, |_| self.error_precision,
                )?;
                precision.solve_factored(&factor, &mut mode);
                let log_det = factor.log_det();
                (Factor::Sparse(factor), log_det)
            }
        };

        let grid = Grid {
            side: self.reference_grid.side,
            center: self.reference_grid.center + delta,
            neighbor: self.reference_grid.neighbor,
        };
        let mut innovation = 0.0;
        let mut operator_quadratic = 0.0;
        for (i, &u) in mode.iter().enumerate() {
            let au: f64 = grid.stencil(i).into_iter().flatten().map(|(j, a)| a * mode[j]).sum();
            innovation += au * au;
            operator_quadratic += u * au;
        }
        let residual: f64 = self.y.iter().zip(&mode).map(|(y, u)| (y - u).powi(2)).sum();
        let prior_quadratic = tau_squared * self.area * innovation;
        let (prior_log_det, half_prior_log_det_score) = self.spectrum.prior_log_det(log_tau, kappa_squared);
        let value = 0.5 * (self.error_precision * residual + prior_quadratic
            + self.observation_constant + log_det - prior_log_det);
        value.is_finite().then_some(Evaluation {
            theta, value, mode, factor, prior_quadratic, operator_quadratic, half_prior_log_det_score, score: None,
        })
    }

    fn score(&self, evaluation: &mut Evaluation) -> [f64; 2] {
        *evaluation.score.get_or_insert_with(|| {
            let (trace, adjacent) = match (&self.reference_precision, &evaluation.factor) {
                (ReferencePrecision::Banded(_), Factor::Banded(factor)) => {
                    let selected = factor.selected_inverse();
                    let side = self.reference_grid.side;
                    let mut trace = 0.0;
                    let mut adjacent = 0.0;
                    for i in 0..selected.n {
                        trace += selected.lower(i, i);
                        if i % side > 0 {
                            adjacent += selected.lower(i, i - 1);
                        }
                        if i >= side {
                            adjacent += selected.lower(i, i - side);
                        }
                    }
                    (trace, adjacent)
                }
                (ReferencePrecision::Sparse { precision, nearest_entries }, Factor::Sparse(factor)) => {
                    let selected = factor.selected_inverse();
                    let trace = precision.inverse_diagonal(&selected).into_iter().sum();
                    let adjacent = nearest_entries.iter().map(|&i| selected[i]).sum();
                    (trace, adjacent)
                }
                _ => unreachable!("factor and reference precision use different storage"),
            };
            let [log_tau, log_kappa] = evaluation.theta;
            let kappa_squared = (2.0 * log_kappa).exp();
            let center = self.reference_grid.center + kappa_squared - REF_KAPPA.powi(2);
            let trace_operator = center * trace + 2.0 * self.reference_grid.neighbor * adjacent;
            // Q_kappa = 4 tau² h² kappa² A. Only the diagonal and grid edges
            // of H⁻¹ contribute to its trace contraction with A.
            let half_scale = 2.0 * (2.0 * log_tau).exp() * self.area * kappa_squared;
            [
                evaluation.prior_quadratic - self.error_precision * trace,
                half_scale * (evaluation.operator_quadratic + trace_operator) - evaluation.half_prior_log_det_score,
            ]
        })
    }
}

struct Loaded {
    model: Model,
    evaluation: Option<Evaluation>,
}

thread_local! {
    static BANDED: RefCell<Option<Loaded>> = const { RefCell::new(None) };
    static SPARSE: RefCell<Option<Loaded>> = const { RefCell::new(None) };
}

type Slot = std::thread::LocalKey<RefCell<Option<Loaded>>>;

fn slot(sparse: i32) -> Option<&'static Slot> {
    match sparse {
        0 => Some(&BANDED),
        1 => Some(&SPARSE),
        _ => None,
    }
}

fn with_evaluation(sparse: i32, theta: [f64; 2], f: impl FnOnce(&Model, &mut Evaluation)) -> Option<()> {
    catch_unwind(AssertUnwindSafe(|| slot(sparse)?.with_borrow_mut(|loaded| {
        let state = loaded.as_mut()?;
        if !state.evaluation.as_ref().is_some_and(|evaluation| evaluation.theta == theta) {
            state.evaluation = state.model.evaluate(theta);
        }
        f(&state.model, state.evaluation.as_mut()?);
        Some(())
    }))).ok().flatten()
}

/// # Safety
/// `y` points to `side` squared doubles and `side`, `h`, `sigma` and `sparse`
/// point to readable scalars. `status` points to a disjoint writable integer.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_kappa_load(
    y: *const f64, side: *const i32, h: *const f64, sigma: *const f64, sparse: *const i32, status: *mut i32,
) {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let backend = unsafe { *sparse };
        let slot = slot(backend)?;
        let side = usize::try_from(unsafe { *side }).ok()?;
        let count = side.checked_mul(side)?;
        let y = unsafe { std::slice::from_raw_parts(y, count) };
        let model = Model::new(y, side, unsafe { *h }, unsafe { *sigma }, backend == 1)?;
        slot.with_borrow_mut(|state| *state = Some(Loaded { model, evaluation: None }));
        Some(())
    }));
    unsafe { *status = i32::from(!matches!(result, Ok(Some(())))) };
}

/// # Safety
/// `sparse` points to a readable integer and `status` to a disjoint writable integer.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_kappa_reset(sparse: *const i32, status: *mut i32) {
    let result = catch_unwind(AssertUnwindSafe(|| slot(unsafe { *sparse })?.with_borrow_mut(|loaded| {
        loaded.as_mut()?.evaluation = None;
        Some(())
    })));
    unsafe { *status = i32::from(!matches!(result, Ok(Some(())))) };
}

/// # Safety
/// `sparse` points to a readable integer, `theta` to two readable doubles,
/// and `out` to a disjoint writable double.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_kappa_value(sparse: *const i32, theta: *const f64, out: *mut f64) {
    let mut value = f64::NAN;
    let _ = with_evaluation(unsafe { *sparse }, unsafe { *theta.cast::<[f64; 2]>() }, |_, evaluation| {
        value = evaluation.value;
    });
    unsafe { *out = value };
}

/// # Safety
/// `sparse` points to a readable integer, `theta` to two readable doubles,
/// and `out` to two disjoint writable doubles.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_kappa_gradient(sparse: *const i32, theta: *const f64, out: *mut f64) {
    let mut score = [f64::NAN; 2];
    let _ = with_evaluation(unsafe { *sparse }, unsafe { *theta.cast::<[f64; 2]>() }, |model, evaluation| {
        score = model.score(evaluation);
    });
    unsafe { *out.cast::<[f64; 2]>() = score };
}

/// # Safety
/// `sparse` and `count` each point to a readable integer and `theta` to two
/// readable doubles. `out` points to `count` disjoint writable doubles.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_kappa_mode(sparse: *const i32, theta: *const f64, out: *mut f64, count: *const i32) {
    let Ok(count) = usize::try_from(unsafe { *count }) else { return; };
    let out = unsafe { std::slice::from_raw_parts_mut(out, count) };
    out.fill(f64::NAN);
    let _ = with_evaluation(unsafe { *sparse }, unsafe { *theta.cast::<[f64; 2]>() }, |_, evaluation| {
        if evaluation.mode.len() == out.len() {
            out.copy_from_slice(&evaluation.mode);
        }
    });
}

/// # Safety
/// `out` points to two writable doubles for the precision and factor counts.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_kappa_sparse_pattern(out: *mut f64) {
    let counts = SPARSE.with_borrow(|state| match state.as_ref().map(|loaded| &loaded.model.reference_precision) {
        Some(ReferencePrecision::Sparse { precision, .. }) => precision.entry_counts(),
        _ => [f64::NAN; 2],
    });
    unsafe { std::slice::from_raw_parts_mut(out, 2) }.copy_from_slice(&counts);
}

#[cfg(test)]
mod tests {
    use super::{Model, Spde};

    #[test]
    fn varying_kappa_matches_fixed_models_and_numerical_score() {
        let side = 7;
        let h = 1.0 / (side + 1) as f64;
        let y: Vec<_> = (0..side * side).map(|i| 0.1 * (i as f64).cos()).collect();
        for sparse in [false, true] {
            let model = Model::new(&y, side, h, 0.05, sparse).unwrap();
            for kappa in [0.2_f64, 3.0, 12.0] {
                let fixed = Spde::new(&y, side, h, kappa, 0.05, sparse).unwrap();
                let theta = [-0.2, kappa.ln()];
                let mut varying = model.evaluate(theta).unwrap();
                let mut fixed_evaluation = fixed.evaluate(theta[0]).unwrap();
                assert!((varying.value - fixed_evaluation.value).abs() < 1e-10);
                assert!(varying.mode.iter().zip(&fixed_evaluation.mode).all(|(a, b)| (a - b).abs() < 1e-11));
                let score = model.score(&mut varying);
                assert!((score[0] - fixed_evaluation.gradient(fixed.error_precision)).abs() < 1e-10);
                let step = 1e-5;
                let lhs = model.evaluate([theta[0], theta[1] - step]).unwrap().value;
                let rhs = model.evaluate([theta[0], theta[1] + step]).unwrap().value;
                assert!((score[1] - (rhs - lhs) / (2.0 * step)).abs() < 1e-7);
            }
        }
    }
}
