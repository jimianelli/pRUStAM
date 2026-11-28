//! A Gaussian spatial field with a finite-difference SPDE precision.
use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(target_os = "macos")]
mod accelerate;
mod ordering;
mod kappa;
mod poisson;
mod selected_inverse;
mod sparse;
mod sparse_factor;

use sparse::{SparseCholesky, SparsePrecision};

struct Grid {
    side: usize,
    center: f64,
    neighbor: f64,
}

impl Grid {
    fn stencil(&self, i: usize) -> [Option<(usize, f64)>; 5] {
        let col = i % self.side;
        let row = i / self.side;
        // Missing neighbors are on the zero boundary. The center coefficient
        // stays the same at every interior node.
        [
            Some((i, self.center)),
            (col > 0).then(|| (i - 1, self.neighbor)),
            (col + 1 < self.side).then(|| (i + 1, self.neighbor)),
            (row > 0).then(|| (i - self.side, self.neighbor)),
            (row + 1 < self.side).then(|| (i + self.side, self.neighbor)),
        ]
    }
}

/// Lower triangle of a symmetric band matrix. A row starts with its
/// diagonal, then stores entries at distances 1 through `width` below it.
#[derive(Clone)]
struct Band {
    n: usize,
    width: usize,
    values: Vec<f64>,
}

impl Band {
    fn zeros(n: usize, width: usize) -> Self {
        let width = width.min(n - 1);
        Self { n, width, values: vec![0.0; n * (width + 1)] }
    }

    fn lower(&self, row: usize, col: usize) -> f64 {
        self.values[row * (self.width + 1) + row - col]
    }

    fn symmetric(&self, first: usize, second: usize) -> f64 {
        self.lower(first.max(second), first.min(second))
    }

    fn set(&mut self, row: usize, col: usize, value: f64) {
        self.values[row * (self.width + 1) + row - col] = value;
    }

    fn add(&mut self, first: usize, second: usize, value: f64) {
        let row = first.max(second);
        let col = first.min(second);
        self.set(row, col, self.lower(row, col) + value);
    }

    fn multiply(&self, x: &[f64]) -> Vec<f64> {
        let mut answer = vec![0.0; self.n];
        for row in 0..self.n {
            answer[row] += self.lower(row, row) * x[row];
            for col in row.saturating_sub(self.width)..row {
                let value = self.lower(row, col);
                answer[row] += value * x[col];
                answer[col] += value * x[row];
            }
        }
        answer
    }

    fn cholesky(mut self) -> Option<Cholesky> {
        for row in 0..self.n {
            let first = row.saturating_sub(self.width);
            for col in first..row {
                let cross: f64 = (first..col).map(|k| self.lower(row, k) * self.lower(col, k)).sum();
                self.set(row, col, (self.lower(row, col) - cross) / self.lower(col, col));
            }
            let squared: f64 = (first..row).map(|k| self.lower(row, k).powi(2)).sum();
            let pivot = self.lower(row, row) - squared;
            if !pivot.is_finite() || pivot <= 0.0 {
                return None;
            }
            self.set(row, row, pivot.sqrt());
        }
        Some(Cholesky(self))
    }
}

struct Cholesky(Band);

impl Cholesky {
    fn log_det(&self) -> f64 {
        2.0 * (0..self.0.n).map(|i| self.0.lower(i, i).ln()).sum::<f64>()
    }

    fn solve(&self, x: &mut [f64]) {
        let l = &self.0;
        for i in 0..l.n {
            let below: f64 = (i.saturating_sub(l.width)..i).map(|j| l.lower(i, j) * x[j]).sum();
            x[i] = (x[i] - below) / l.lower(i, i);
        }
        for i in (0..l.n).rev() {
            let above: f64 = (i + 1..(i + l.width + 1).min(l.n)).map(|j| l.lower(j, i) * x[j]).sum();
            x[i] = (x[i] - above) / l.lower(i, i);
        }
    }

    /// Trace of (L L')^-1 by selected inversion. The identity L' S = L^-1
    /// gives each needed off-diagonal of S from rows already computed. The
    /// diagonal then follows from that column's off-diagonals.
    fn inverse_trace(&self) -> f64 {
        let selected = self.selected_inverse();
        (0..selected.n).rev().map(|i| selected.lower(i, i)).sum()
    }

    fn selected_inverse(&self) -> Band {
        let l = &self.0;
        let mut selected = Band::zeros(l.n, l.width);
        for i in (0..l.n).rev() {
            let later = i + 1..(i + l.width + 1).min(l.n);
            let inverse_pivot = 1.0 / l.lower(i, i);
            for j in later.clone() {
                let weighted: f64 = later.clone()
                    .map(|k| l.lower(k, i) * selected.symmetric(k, j))
                    .sum();
                selected.set(j, i, -inverse_pivot * weighted);
            }
            let weighted: f64 = later.map(|k| l.lower(k, i) * selected.lower(k, i)).sum();
            let diagonal = inverse_pivot * (inverse_pivot - weighted);
            selected.set(i, i, diagonal);
        }
        selected
    }
}

struct Spde {
    y: Vec<f64>,
    error_precision: f64,
    observation_constant: f64,
    area: f64,
    precision: Precision,
    log_det_at_tau_one: f64,
}

enum Precision {
    Banded { operator: Band, at_tau_one: Band },
    Sparse(SparsePrecision),
}

enum Factor {
    Banded(Cholesky),
    Sparse(SparseCholesky),
}

impl Spde {
    fn new(y: &[f64], side: usize, h: f64, kappa: f64, sigma: f64, sparse: bool) -> Option<Self> {
        let n = side.checked_mul(side)?;
        if side == 0 || n != y.len() || !y.iter().all(|value| value.is_finite())
            || ![h, kappa, sigma].iter().all(|x| x.is_finite() && *x > 0.0)
        {
            return None;
        }
        let area = h * h;
        let inverse_area = 1.0 / area;
        let grid = Grid { side, center: kappa * kappa + 4.0 * inverse_area, neighbor: -inverse_area };
        let (precision, log_det_at_tau_one) = if sparse {
            let (precision, log_det) = SparsePrecision::new(grid, area, n)?;
            (Precision::Sparse(precision), log_det)
        } else {
            Self::banded_precision(&grid, area, n)?
        };
        let error_precision = 1.0 / sigma.powi(2);
        let observation_constant = (n as f64) * ((2.0 * std::f64::consts::PI).ln() + 2.0 * sigma.ln());
        Some(Self { y: y.to_vec(), error_precision, observation_constant, area, precision,
                    log_det_at_tau_one })
    }

    fn banded_precision(grid: &Grid, area: f64, n: usize) -> Option<(Precision, f64)> {
        let side = grid.side;
        let mut operator = Band::zeros(n, side);
        let mut precision = Band::zeros(n, 2 * side);
        for i in 0..n {
            let stencil = grid.stencil(i);
            for (index, &(j, a)) in stencil.iter().flatten().enumerate() {
                if j <= i {
                    operator.set(i, j, a);
                }
                // The area-weighted outer products of A's rows sum to
                // Q0 = h² A'A = h² A².
                for &(k, b) in stencil.iter().flatten().take(index + 1) {
                    precision.add(j, k, area * a * b);
                }
            }
        }
        let log_det = (n as f64) * area.ln() + 2.0 * operator.clone().cholesky()?.log_det();
        Some((Precision::Banded { operator, at_tau_one: precision }, log_det))
    }

    fn evaluate(&self, eta: f64) -> Option<Evaluation> {
        let tau_squared = (2.0 * eta).exp();
        let mut mode = self.y.iter().map(|y| self.error_precision * y).collect::<Vec<_>>();
        let (factor, log_det, innovation) = match &self.precision {
            Precision::Banded { operator, at_tau_one } => {
                let mut hessian = at_tau_one.clone();
                for value in &mut hessian.values {
                    *value *= tau_squared;
                }
                for i in 0..hessian.n {
                    hessian.add(i, i, self.error_precision);
                }
                let factor = hessian.cholesky()?;
                factor.solve(&mut mode);
                let log_det = factor.log_det();
                let innovation = operator.multiply(&mode).iter().map(|z| z.powi(2)).sum::<f64>();
                (Factor::Banded(factor), log_det, innovation)
            }
            Precision::Sparse(precision) => {
                let factor = precision.solve(tau_squared, self.error_precision, &mut mode)?;
                let log_det = factor.log_det();
                let innovation = precision.innovation(&mode);
                (Factor::Sparse(factor), log_det, innovation)
            }
        };
        let residual: f64 = self.y.iter().zip(&mode).map(|(y, u)| (y - u).powi(2)).sum();
        let prior_quadratic = tau_squared * self.area * innovation;
        let prior_log_det = self.log_det_at_tau_one + 2.0 * self.y.len() as f64 * eta;
        let value = 0.5 * (self.error_precision * residual + prior_quadratic
            + self.observation_constant + log_det - prior_log_det);
        value.is_finite().then_some(Evaluation {
            eta, value, mode, prior_quadratic, factor, score: None,
        })
    }
}

struct Evaluation {
    eta: f64,
    value: f64,
    mode: Vec<f64>,
    prior_quadratic: f64,
    factor: Factor,
    score: Option<f64>,
}

impl Evaluation {
    fn gradient(&mut self, error_precision: f64) -> f64 {
        // With H = Q + sigma^-2 I, the determinant derivative simplifies
        // from tr(H^-1 Q) - n to -sigma^-2 tr(H^-1).
        *self.score.get_or_insert_with(|| {
            let trace = match &self.factor {
                Factor::Banded(factor) => factor.inverse_trace(),
                Factor::Sparse(factor) => factor.inverse_trace(),
            };
            self.prior_quadratic - error_precision * trace
        })
    }
}

struct LoadedSpde {
    model: Spde,
    evaluation: Option<Evaluation>,
}

thread_local! {
    static SPDE: RefCell<Option<LoadedSpde>> = const { RefCell::new(None) };
    static SPDE_SPARSE: RefCell<Option<LoadedSpde>> = const { RefCell::new(None) };
}

type SpdeSlot = std::thread::LocalKey<RefCell<Option<LoadedSpde>>>;

/// # Safety
/// `side`, `h`, `kappa` and `sigma` each point to a readable scalar. `y`
/// points to `side` squared readable doubles. `status` points to one
/// disjoint writable integer.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_load(
    y: *const f64, side: *const i32, h: *const f64, kappa: *const f64,
    sigma: *const f64, status: *mut i32,
) {
    unsafe { load(&SPDE, false, y, side, h, kappa, sigma, status) };
}

/// # Safety
/// The argument buffers follow the same contract as `rust_spde_load`.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_sparse_load(
    y: *const f64, side: *const i32, h: *const f64, kappa: *const f64,
    sigma: *const f64, status: *mut i32,
) {
    unsafe { load(&SPDE_SPARSE, true, y, side, h, kappa, sigma, status) };
}

unsafe fn load(
    slot: &'static SpdeSlot, sparse: bool, y: *const f64, side: *const i32,
    h: *const f64, kappa: *const f64, sigma: *const f64, status: *mut i32,
) {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let side = usize::try_from(unsafe { *side }).ok()?;
        let count = side.checked_mul(side)?;
        let y = unsafe { std::slice::from_raw_parts(y, count) };
        let model = Spde::new(y, side, unsafe { *h }, unsafe { *kappa }, unsafe { *sigma }, sparse)?;
        slot.with_borrow_mut(|state| *state = Some(LoadedSpde { model, evaluation: None }));
        Some(())
    }));
    unsafe { *status = i32::from(!matches!(result, Ok(Some(())))) };
}

/// # Safety
/// `status` points to a writable integer.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_reset(status: *mut i32) {
    unsafe { reset(&SPDE, status) };
}

/// # Safety
/// `status` points to a writable integer.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_sparse_reset(status: *mut i32) {
    unsafe { reset(&SPDE_SPARSE, status) };
}

unsafe fn reset(slot: &'static SpdeSlot, status: *mut i32) {
    let result = catch_unwind(AssertUnwindSafe(|| slot.with_borrow_mut(|state| {
        state.as_mut()?.evaluation = None;
        Some(())
    })));
    unsafe { *status = i32::from(!matches!(result, Ok(Some(())))) };
}

fn with_evaluation(slot: &'static SpdeSlot, eta: f64, evaluate: impl FnOnce(&mut Evaluation, f64)) -> bool {
    let result = catch_unwind(AssertUnwindSafe(|| slot.with_borrow_mut(|state| {
        let state = state.as_mut()?;
        if !state.evaluation.as_ref().is_some_and(|evaluation| evaluation.eta == eta) {
            state.evaluation = state.model.evaluate(eta);
        }
        evaluate(state.evaluation.as_mut()?, state.model.error_precision);
        Some(())
    })));
    matches!(result, Ok(Some(())))
}

/// # Safety
/// `eta` points to a readable scalar. `out` points to a disjoint writable
/// scalar.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_value(eta: *const f64, out: *mut f64) {
    unsafe { value(&SPDE, eta, out) };
}

/// # Safety
/// `eta` points to a readable scalar and `out` to a disjoint writable scalar.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_sparse_value(eta: *const f64, out: *mut f64) {
    unsafe { value(&SPDE_SPARSE, eta, out) };
}

unsafe fn value(slot: &'static SpdeSlot, eta: *const f64, out: *mut f64) {
    let mut value = f64::NAN;
    with_evaluation(slot, unsafe { *eta }, |evaluation, _| value = evaluation.value);
    unsafe { *out = value };
}

/// # Safety
/// `eta` points to a readable scalar. `out` points to a disjoint writable
/// scalar.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_gradient(eta: *const f64, out: *mut f64) {
    unsafe { gradient(&SPDE, eta, out) };
}

/// # Safety
/// `eta` points to a readable scalar and `out` to a disjoint writable scalar.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_sparse_gradient(eta: *const f64, out: *mut f64) {
    unsafe { gradient(&SPDE_SPARSE, eta, out) };
}

unsafe fn gradient(slot: &'static SpdeSlot, eta: *const f64, out: *mut f64) {
    let mut score = f64::NAN;
    with_evaluation(slot, unsafe { *eta }, |evaluation, error_precision| {
        score = evaluation.gradient(error_precision);
    });
    unsafe { *out = score };
}

/// # Safety
/// `eta` and `count` each point to readable scalars. `count` is nonnegative.
/// `out` points to `count` writable doubles disjoint from those inputs.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_mode(eta: *const f64, out: *mut f64, count: *const i32) {
    unsafe { mode(&SPDE, eta, out, count) };
}

/// # Safety
/// The argument buffers follow the same contract as `rust_spde_mode`.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_sparse_mode(eta: *const f64, out: *mut f64, count: *const i32) {
    unsafe { mode(&SPDE_SPARSE, eta, out, count) };
}

unsafe fn mode(slot: &'static SpdeSlot, eta: *const f64, out: *mut f64, count: *const i32) {
    let Ok(count) = usize::try_from(unsafe { *count }) else { return; };
    let out = unsafe { std::slice::from_raw_parts_mut(out, count) };
    let ok = with_evaluation(slot, unsafe { *eta }, |evaluation, _| {
        if evaluation.mode.len() == out.len() {
            out.copy_from_slice(&evaluation.mode);
        } else {
            out.fill(f64::NAN);
        }
    });
    if !ok {
        out.fill(f64::NAN);
    }
}

/// # Safety
/// `out` points to two writable doubles for the precision and factor counts.
#[no_mangle]
pub unsafe extern "C" fn rust_spde_sparse_pattern(out: *mut f64) {
    let counts = SPDE_SPARSE.with_borrow(|state| match state.as_ref().map(|s| &s.model.precision) {
        Some(Precision::Sparse(precision)) => precision.entry_counts(),
        _ => [f64::NAN; 2],
    });
    unsafe { std::slice::from_raw_parts_mut(out, 2) }.copy_from_slice(&counts);
}

#[cfg(test)]
mod tests {
    use super::{Factor, Spde};

    #[test]
    fn selected_inverse_trace_matches_solves() {
        let model = Spde::new(&[0.0; 16], 4, 0.2, 2.0, 0.15, false).unwrap();
        let Factor::Banded(factor) = model.evaluate(-0.2).unwrap().factor else { unreachable!() };
        let exact: f64 = (0..16).map(|i| {
            let mut direction = [0.0; 16];
            direction[i] = 1.0;
            factor.solve(&mut direction);
            direction[i]
        }).sum();
        assert!((exact - factor.inverse_trace()).abs() < 1e-12);
    }

    #[test]
    fn marginal_gradient_matches_objective_difference() {
        let y: Vec<_> = (0..16).map(|i| 0.2 * (i as f64).sin()).collect();
        for sparse in [false, true] {
            let model = Spde::new(&y, 4, 0.2, 2.0, 0.15, sparse).unwrap();
            let eta = -0.2;
            let step = 1e-4;
            let plus = model.evaluate(eta + step).unwrap().value;
            let minus = model.evaluate(eta - step).unwrap().value;
            let numerical = (plus - minus) / (2.0 * step);
            let analytic = model.evaluate(eta).unwrap().gradient(model.error_precision);
            assert!((analytic - numerical).abs() < 1e-7);
        }
    }

    #[test]
    fn reordered_sparse_model_matches_banded_model() {
        let y: Vec<_> = (0..81).map(|i| (i as f64).sin()).collect();
        let banded = Spde::new(&y, 9, 0.1, 3.0, 0.05, false).unwrap();
        let sparse = Spde::new(&y, 9, 0.1, 3.0, 0.05, true).unwrap();
        for eta in [-3.0, 0.2, 2.9] {
            let mut b = banded.evaluate(eta).unwrap();
            let mut s = sparse.evaluate(eta).unwrap();
            assert!((b.value - s.value).abs() < 1e-9);
            assert!((b.gradient(banded.error_precision) - s.gradient(sparse.error_precision)).abs() < 1e-9);
            assert!(b.mode.iter().zip(s.mode).all(|(a, b)| (a - b).abs() < 1e-11));
        }
    }
}
