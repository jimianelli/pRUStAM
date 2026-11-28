//! Timers for the Laplace solver's disjoint native stages.

#[derive(Clone, Copy)]
pub(super) enum Stage {
    TapeValue,
    TapeGradient,
    HessianSetup,
    HessianColumns,
    Cholesky,
    NewtonDirection,
    MarginalGradient,
    #[cfg(feature = "laplace-profile")]
    ReusedStep,
}

#[inline(always)]
pub(super) fn measure<T>(stage: Stage, operation: impl FnOnce() -> T) -> T {
    #[cfg(feature = "laplace-profile")]
    {
        let start = std::time::Instant::now();
        let result = operation();
        let elapsed = start.elapsed().as_secs_f64();
        SAMPLES.with_borrow_mut(|samples| {
            let sample = &mut samples[stage as usize];
            sample.seconds += elapsed;
            sample.calls += 1;
        });
        result
    }
    #[cfg(not(feature = "laplace-profile"))]
    {
        let _ = stage;
        operation()
    }
}

#[cfg(feature = "laplace-profile")]
const STAGES: usize = Stage::ReusedStep as usize + 1;

#[inline(always)]
pub(super) fn record_reused_step() {
    #[cfg(feature = "laplace-profile")]
    SAMPLES.with_borrow_mut(|samples| samples[Stage::ReusedStep as usize].calls += 1);
}

#[cfg(feature = "laplace-profile")]
pub(super) fn reuse_factor_enabled() -> bool {
    std::env::var_os("EBS_LAPLACE_PROFILE_DISABLE_REUSE").as_deref()
        != Some(std::ffi::OsStr::new("1"))
}

#[cfg(feature = "laplace-profile")]
pub(super) fn configure_trace() {
    let scalar = std::env::var_os("EBS_LAPLACE_PROFILE_SCALAR_TRACE").as_deref()
        == Some(std::ffi::OsStr::new("1"));
    SCALAR_TRACE.with(|setting| setting.set(scalar));
}

#[cfg(feature = "laplace-profile")]
pub(super) fn use_scalar_trace() -> bool {
    SCALAR_TRACE.with(|setting| setting.get())
}

#[cfg(feature = "laplace-profile")]
#[derive(Clone, Copy, Default)]
struct Sample {
    seconds: f64,
    calls: u64,
}

#[cfg(feature = "laplace-profile")]
thread_local! {
    static SCALAR_TRACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SAMPLES: std::cell::RefCell<[Sample; STAGES]> = const {
        std::cell::RefCell::new([Sample { seconds: 0.0, calls: 0 }; STAGES])
    };
}

/// Read and reset the profile counters for this thread.
///
/// # Safety
/// `out` must point to 16 writable doubles. Each stage contributes consecutive
/// elapsed seconds and call count in the order defined by `Stage`.
#[cfg(feature = "laplace-profile")]
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_laplace_profile(out: *mut f64) {
    let out = unsafe { std::slice::from_raw_parts_mut(out, 2 * STAGES) };
    SAMPLES.with_borrow_mut(|samples| {
        for (row, sample) in out.chunks_exact_mut(2).zip(std::mem::take(samples)) {
            row[0] = sample.seconds;
            row[1] = sample.calls as f64;
        }
    });
}
