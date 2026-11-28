//! C entry points for benchmarking the native evaluator from R.
use crate::refit::{attempt_refit_with_stall_detection, hessian, hessian_workers, refit_with_timing};
use crate::{Fixture, GradientEvaluator, PARAMETERS};
use std::cell::RefCell;
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::OnceLock;

static FIXTURE: OnceLock<Fixture> = OnceLock::new();
thread_local! {
    static GRADIENT: RefCell<Option<GradientEvaluator<'static>>> = const { RefCell::new(None) };
}

fn with_evaluator<T>(fixture: &'static Fixture, evaluate: impl FnOnce(&mut GradientEvaluator<'static>) -> T) -> T {
    GRADIENT.with(|cache| {
        let mut cache = cache.borrow_mut();
        evaluate(cache.get_or_insert_with(|| GradientEvaluator::new(fixture)))
    })
}

/// Load one fixture before starting a benchmark. Status values are 0 on
/// success, 1 for an invalid path argument, 2 for a rejected fixture, and
/// 3 if this library instance already has a fixture.
///
/// # Safety
/// `path` must point to a valid C string pointer, as in R's `.C` interface.
/// `status` must point to a writable integer and must not overlap `path`
/// or the path string.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_load(path: *const *const c_char, status: *mut i32) {
    let code = match catch_unwind(|| {
        let path = unsafe { *path };
        if path.is_null() {
            return 1;
        }
        let Ok(path) = (unsafe { CStr::from_ptr(path) }).to_str() else {
            return 1;
        };
        if FIXTURE.get().is_some() {
            return 3;
        }
        let Ok(fixture) = Fixture::read(path) else {
            return 2;
        };
        if FIXTURE.set(fixture).is_err() { 3 } else { 0 }
    }) {
        Ok(code) => code,
        Err(_) => 2,
    };
    unsafe { *status = code };
}

fn evaluate_into(p: &[f64], out: &mut [f64], kind: Output) {
    let Some(fixture) = FIXTURE.get() else {
        out.fill(f64::NAN);
        return;
    };
    let result = catch_unwind(AssertUnwindSafe(|| match kind {
        Output::Value => out[0] = with_evaluator(fixture, |evaluator| evaluator.value(p)),
        Output::Gradient => {
            let (_, gradient) = with_evaluator(fixture, |evaluator| evaluator.evaluate(p));
            out.copy_from_slice(&gradient);
        }
        Output::ValueGradient => {
            let (value, gradient) = with_evaluator(fixture, |evaluator| evaluator.evaluate(p));
            out[0] = value;
            out[1..].copy_from_slice(&gradient);
        }
    }));
    if result.is_err() {
        out.fill(f64::NAN);
    }
}

/// Return counts of recordings, successful replays and rejected replays.
///
/// # Safety
/// `out` must point to three writable consecutive doubles.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_tape_stats(out: *mut f64) {
    let out = unsafe { std::slice::from_raw_parts_mut(out, 3) };
    let counts = GRADIENT.with(|cache| {
        cache.borrow().as_ref().map_or_else(Default::default, GradientEvaluator::tape_usage)
    });
    out.copy_from_slice(&[counts.recordings as f64, counts.replays as f64, counts.rejected_replays as f64]);
}

enum Output {
    Value,
    Gradient,
    ValueGradient,
}

/// Evaluate the objective, or write NaN if evaluation fails.
///
/// # Safety
/// `p` must point to 1,266 consecutive f64 parameters in native TMB
/// order, and `out` must point to one writable f64 outside that buffer.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_value(p: *const f64, out: *mut f64) {
    let p = unsafe { std::slice::from_raw_parts(p, PARAMETERS) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, 1) };
    evaluate_into(p, out, Output::Value);
}

/// Evaluate the gradient in native TMB order, or fill with NaNs on failure.
///
/// # Safety
/// `p` and `out` must point to disjoint buffers of 1,266 f64 entries.
/// The input must use native TMB order and the output must be writable.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_gradient(p: *const f64, out: *mut f64) {
    let p = unsafe { std::slice::from_raw_parts(p, PARAMETERS) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, PARAMETERS) };
    evaluate_into(p, out, Output::Gradient);
}

/// Evaluate the objective followed by the gradient in a single pass.
///
/// # Safety
/// `p` must point to 1,266 consecutive f64 parameters in native TMB order.
/// `out` must point to 1,267 writable f64 values outside the input buffer.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_value_gradient(p: *const f64, out: *mut f64) {
    let p = unsafe { std::slice::from_raw_parts(p, PARAMETERS) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, PARAMETERS + 1) };
    evaluate_into(p, out, Output::ValueGradient);
}

/// Return the AD Hessian at a supplied point for cross-engine checks.
/// # Safety
/// `p` must point to 1,266 doubles in native TMB order, `out` to 1,266
/// squared writable doubles, and `status` to one writable integer. All
/// buffers must be valid and disjoint. Results are valid on status zero.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_hessian(p: *const f64, out: *mut f64, status: *mut i32) {
    let Some(fixture) = FIXTURE.get() else {
        unsafe { *status = 1 };
        return;
    };
    let p = unsafe { std::slice::from_raw_parts(p, PARAMETERS) };
    match catch_unwind(|| {
        let mut evaluator = GradientEvaluator::new(fixture);
        hessian(&mut evaluator, p, hessian_workers(PARAMETERS))
    }) {
        Ok(Ok(matrix)) => unsafe {
            std::slice::from_raw_parts_mut(out, PARAMETERS * PARAMETERS).copy_from_slice(&matrix);
            *status = 0;
        },
        Ok(Err(message)) => {
            eprintln!("Model 26.0 AD Hessian: {message}");
            unsafe { *status = 2 };
        }
        Err(_) => unsafe { *status = 3 },
    }
}

/// Run the native Newton refit and return its endpoint, final Hessian, and
/// timings in the order used by `benchmark_model26_newton.R`.
/// # Safety
/// `p` must point to 1,266 input doubles in native TMB order. The writable
/// buffers `endpoint`, `hessian`, and `stats` must hold 1,266, 1,266 squared,
/// and 12 doubles respectively. `status` must point to one writable integer.
/// All buffers must be valid and disjoint. Results are valid on status zero.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_newton_refit(
    p: *const f64,
    endpoint: *mut f64,
    hessian: *mut f64,
    stats: *mut f64,
    status: *mut i32,
) {
    let Some(fixture) = FIXTURE.get() else {
        unsafe { *status = 1 };
        return;
    };
    let p = unsafe { std::slice::from_raw_parts(p, PARAMETERS) };
    match catch_unwind(|| refit_with_timing(fixture, p)) {
        Ok(Ok(fit)) => {
            let result = fit.result;
            let metrics = [
                result.initial_objective,
                result.initial_maximum_gradient,
                result.objective,
                result.maximum_gradient,
                result.min_cholesky_pivot,
                result.iterations as f64,
                fit.workers as f64,
                (result.iterations + fit.fallback.map_or(0, |phase| phase.newton_steps + phase.first_polish_steps)) as f64,
                fit.fit_seconds,
                fit.search_hessian_seconds,
                fit.final_hessian_seconds,
                fit.final_cholesky_seconds,
            ];
            unsafe {
                std::slice::from_raw_parts_mut(endpoint, PARAMETERS).copy_from_slice(&result.parameters);
                std::slice::from_raw_parts_mut(hessian, PARAMETERS * PARAMETERS).copy_from_slice(&fit.final_hessian);
                std::slice::from_raw_parts_mut(stats, metrics.len()).copy_from_slice(&metrics);
                *status = 0;
            }
        }
        Ok(Err(message)) => {
            eprintln!("Model 26.0 Newton refit: {message}");
            unsafe { *status = 2 };
        }
        Err(_) => unsafe { *status = 3 },
    }
}

/// Run the native Newton refit and return its last accepted point, including
/// when the solver stops before convergence. The eight stats are initial
/// objective and maximum gradient, endpoint objective and maximum gradient,
/// smallest unshifted Cholesky diagonal, accepted steps, fit seconds, and
/// final curvature seconds. Unavailable quantities are NaN. On solver
/// failure, fit seconds include all work up to the stop.
///
/// Status codes are 0 for convergence, 1 for missing fixture, 2 for invalid
/// start or bounds, 3 for a non-finite starting evaluation, 4 for Hessian
/// construction failure, 5 for failed curvature regularization, 6 for a
/// non-descent step, 7 for line search failure, 8 for the iteration limit,
/// 9 for a panic, and 10 for a detected selectivity stall before the limit.
/// # Safety
/// `p` must point to 1,266 input doubles in native TMB order. `endpoint` and
/// `stats` must point to 1,266 and 8 writable doubles, respectively. `status`
/// must point to one writable integer. All buffers must be valid and disjoint.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_newton_attempt(
    p: *const f64,
    endpoint: *mut f64,
    stats: *mut f64,
    status: *mut i32,
) {
    unsafe { write_attempt(p, endpoint, stats, None, status, true) };
}

/// Same as `rust_ebs26_newton_attempt`, with three additional outputs for
/// when the fallback ran: the first Newton stop code, its accepted step
/// count, and the L-BFGS step count. All three are zero on the direct path.
/// # Safety
/// The original buffers satisfy the requirements of `rust_ebs26_newton_attempt`.
/// `fallback` must point to three writable doubles disjoint from those buffers.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_newton_attempt_with_fallback(
    p: *const f64,
    endpoint: *mut f64,
    stats: *mut f64,
    fallback: *mut f64,
    status: *mut i32,
) {
    let fallback = unsafe { std::slice::from_raw_parts_mut(fallback, 3) };
    unsafe { write_attempt(p, endpoint, stats, Some(fallback), status, true) };
}

/// Benchmark the same Newton solver with additional diagnostics for the
/// capped restart: first polish steps, whether the capped restart was
/// attempted, and its L-BFGS step count.
/// # Safety
/// The buffers satisfy `rust_ebs26_newton_attempt_with_fallback`, except
/// that `fallback` must hold six writable doubles rather than three.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_newton_attempt_with_rescue(
    p: *const f64,
    endpoint: *mut f64,
    stats: *mut f64,
    fallback: *mut f64,
    status: *mut i32,
) {
    let fallback = unsafe { std::slice::from_raw_parts_mut(fallback, 6) };
    unsafe { write_attempt(p, endpoint, stats, Some(fallback), status, true) };
}

/// Benchmark the Newton fallback with early selectivity-stall detection
/// disabled. The Newton step limit and other fallback conditions still apply.
/// # Safety
/// The buffers satisfy the requirements of `rust_ebs26_newton_attempt_with_fallback`.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_newton_attempt_step_limit(
    p: *const f64,
    endpoint: *mut f64,
    stats: *mut f64,
    fallback: *mut f64,
    status: *mut i32,
) {
    let fallback = unsafe { std::slice::from_raw_parts_mut(fallback, 3) };
    unsafe { write_attempt(p, endpoint, stats, Some(fallback), status, false) };
}

unsafe fn write_attempt(
    p: *const f64,
    endpoint: *mut f64,
    stats: *mut f64,
    mut fallback_stats: Option<&mut [f64]>,
    status: *mut i32,
    detect_stall: bool,
) {
    let endpoint = unsafe { std::slice::from_raw_parts_mut(endpoint, PARAMETERS) };
    let stats = unsafe { std::slice::from_raw_parts_mut(stats, 8) };
    endpoint.fill(f64::NAN);
    stats.fill(f64::NAN);
    if let Some(out) = &mut fallback_stats {
        out.fill(0.0);
    }
    let Some(fixture) = FIXTURE.get() else {
        unsafe { *status = 1 };
        return;
    };
    let p = unsafe { std::slice::from_raw_parts(p, PARAMETERS) };
    let fit = catch_unwind(|| attempt_refit_with_stall_detection(fixture, p, detect_stall));
    let (last, fit_seconds, final_curvature_seconds, code, fallback) = match fit {
        Ok(Ok(fit)) => (Some(fit.result), fit.fit_seconds, fit.final_hessian_seconds + fit.final_cholesky_seconds, 0, fit.fallback),
        Ok(Err(failure)) => (failure.last, failure.elapsed_seconds, f64::NAN, failure.stop as i32, failure.fallback),
        Err(_) => (None, f64::NAN, f64::NAN, 9, None),
    };
    if let Some(last) = last {
        endpoint.copy_from_slice(&last.parameters);
        stats[..6].copy_from_slice(&[
            last.initial_objective,
            last.initial_maximum_gradient,
            last.objective,
            last.maximum_gradient,
            last.min_cholesky_pivot,
            last.iterations as f64,
        ]);
    }
    stats[6] = fit_seconds;
    stats[7] = final_curvature_seconds;
    if let (Some(out), Some(phase)) = (fallback_stats, fallback) {
        out[..3].copy_from_slice(&[phase.trigger as i32 as f64, phase.newton_steps as f64, phase.quasi_newton_steps as f64]);
        if out.len() == 6 {
            out[3..].copy_from_slice(&[
                phase.first_polish_steps as f64,
                f64::from(u8::from(phase.capped_quasi_newton_steps.is_some())),
                phase.capped_quasi_newton_steps.unwrap_or(0) as f64,
            ]);
        }
    }
    unsafe { *status = code };
}
