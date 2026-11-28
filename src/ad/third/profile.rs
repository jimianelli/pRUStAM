//! Feature-gated timings for the trace differentiation kernel.

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Prepare,
    Forward,
    Reverse,
}

#[inline(always)]
pub(super) fn measure<T>(stage: Stage, run: impl FnOnce() -> T) -> T {
    #[cfg(feature = "laplace-profile")]
    {
        let start = std::time::Instant::now();
        let result = run();
        let seconds = start.elapsed().as_secs_f64();
        SUMMARIES.with_borrow_mut(|items| {
            let summary = &mut items[stage as usize];
            summary.0 += seconds;
            summary.1 += 1;
        });
        result
    }
    #[cfg(not(feature = "laplace-profile"))]
    {
        let _ = stage;
        run()
    }
}

#[cfg(feature = "laplace-profile")]
thread_local! {
    static SUMMARIES: std::cell::RefCell<[(f64, u64); 3]> = const {
        std::cell::RefCell::new([(0.0, 0); 3])
    };
}

/// Drain elapsed seconds and pass counts for preparation, forward, and reverse.
/// Reverse includes clearing its adjoint workspace.
/// # Safety
/// `out` must point to six writable doubles, one (seconds, count) pair per stage.
#[cfg(feature = "laplace-profile")]
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_laplace_trace_profile(out: *mut f64) {
    let out = unsafe { std::slice::from_raw_parts_mut(out, 6) };
    SUMMARIES.with_borrow_mut(|items| {
        for (pair, (seconds, count)) in out.chunks_exact_mut(2).zip(std::mem::take(items)) {
            pair[0] = seconds;
            pair[1] = count as f64;
        }
    });
}
