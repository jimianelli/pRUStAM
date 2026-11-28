//! Laplace integration over the Model 26.0 recruitment deviations.
use super::{load_tape, PARAMETERS};
use crate::ad::Replay;
use crate::refit::{damping_scales, increase_damping, Cholesky};
use crate::{HALF_LOG_2PI, YEAR};
use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};

mod profiling;
use profiling::{measure, Stage};

const RANDOM: usize = YEAR - 1;
const FIXED: usize = PARAMETERS - RANDOM;
const INNER_SCORE_TOLERANCE: f64 = 2e-9;
const MAX_INNER_STEPS: usize = 30;
const MAX_REUSED_FACTOR_STEPS: usize = 6;
const NLL_ROUNDING_TOLERANCE: f64 = 5e-10;

struct Mode {
    point: Vec<f64>,
    joint_value: f64,
    joint_gradient: Vec<f64>,
    cross_hessian: Vec<f64>,
    factor: Cholesky,
    steps: usize,
    marginal_gradient: Option<Vec<f64>>,
}

impl Mode {
    fn marginal_value(&self) -> f64 {
        self.joint_value + self.factor.half_log_determinant() - RANDOM as f64 * HALF_LOG_2PI
    }

    fn gradient(&mut self, tape: &mut Replay) -> Option<&[f64]> {
        if self.marginal_gradient.is_none() {
            // H_uu = L L'. The columns of L^-T form directions d such that
            // H_uu^-1 = sum(d d'). Differentiate the log-determinant using
            // d log|H| = tr(H^-1 dH), treating these directions as fixed.
            let directions = (0..RANDOM).map(|j| {
                let mut direction = vec![0.0; PARAMETERS];
                direction[FIXED + j] = 1.0;
                self.factor.solve_transpose(&mut direction[FIXED..]);
                direction
            });
            let mut score = measure(Stage::MarginalGradient, || {
                #[cfg(feature = "laplace-profile")]
                if profiling::use_scalar_trace() {
                    return tape.hessian_trace_gradient_scalar(&self.point, directions);
                }
                tape.hessian_trace_gradient(&self.point, directions)
            })?;
            for (s, g) in score.iter_mut().zip(&self.joint_gradient) {
                *s += g;
            }

            // The mode solves f_u = 0, so du*/dtheta = -H_uu^-1 H_u,theta.
            // Apply the transpose of that derivative to the inner score of
            // the curvature correction (plus numerical residual in f_u).
            let implicit = self.factor.negative_step(&score[FIXED..]);
            for (cross_column, weight) in self.cross_hessian.chunks_exact(FIXED).zip(implicit) {
                for (s, cross) in score[..FIXED].iter_mut().zip(cross_column) {
                    *s += weight * cross;
                }
            }
            score.truncate(FIXED);
            if !score.iter().all(|s| s.is_finite()) {
                return None;
            }
            self.marginal_gradient = Some(score);
        }
        self.marginal_gradient.as_deref()
    }
}

struct Laplace {
    tape: Replay,
    initial_devs: [f64; RANDOM],
    current: Option<Mode>,
    #[cfg(feature = "laplace-profile")]
    reuse_factor: bool,
}

impl Laplace {
    fn find_mode(&mut self, fixed: &[f64]) -> Option<()> {
        if !self.current.as_ref().is_some_and(|mode| fixed == &mode.point[..FIXED]) {
            let previous = self.current.as_ref();
            let start = previous.map_or(&self.initial_devs[..], |mode| &mode.point[FIXED..]);
            let factor = previous.map(|mode| &mode.factor);
            #[cfg(feature = "laplace-profile")]
            let factor = factor.filter(|_| self.reuse_factor);
            let candidate = solve_mode(&mut self.tape, fixed, start, factor).or_else(|| {
                previous.and_then(|_| solve_mode(&mut self.tape, fixed, &self.initial_devs, None))
            })?;
            self.current = Some(candidate);
        }
        Some(())
    }
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |a, b| a.max(b.abs()))
}

fn solve_mode(tape: &mut Replay, fixed: &[f64], start: &[f64], previous_factor: Option<&Cholesky>) -> Option<Mode> {
    let mut point = [fixed, start].concat();
    let (mut value, mut gradient) = measure(Stage::TapeGradient, || tape.evaluate(&point))?;
    let mut reused_steps = 0;
    if let Some(factor) = previous_factor {
        // The previous mode's Hessian can be a good approximation at a
        // nearby outer vector. Require progress on the current objective
        // and score before continuing with the same factor.
        for _ in 0..MAX_REUSED_FACTOR_STEPS {
            let score = &gradient[FIXED..];
            let score_norm = max_abs(score);
            if score_norm < INNER_SCORE_TOLERANCE {
                break;
            }
            let direction = measure(Stage::NewtonDirection, || factor.negative_step(score));
            let Some(next) = line_search(tape, &point, value, score, &direction) else {
                break;
            };
            let next_norm = max_abs(&next.2[FIXED..]);
            if next_norm >= score_norm {
                break;
            }
            (point, value, gradient) = next;
            reused_steps += 1;
            profiling::record_reused_step();
            if next_norm > score_norm * 0.5 {
                break;
            }
        }
    }

    // Always rebuild the exact inner and cross Hessian blocks at the accepted
    // mode for the Laplace correction and marginal gradient. If the reuse
    // steps did not converge, the same exact curvature drives damped Newton.
    for steps in reused_steps..=MAX_INNER_STEPS {
        let prepared = measure(Stage::HessianSetup, || tape.prepare_hessian(&point))?;
        let (inner_hessian, cross_hessian) = measure(Stage::HessianColumns, || {
            let mut scratch = prepared.scratch();
            let mut column = [0.0; PARAMETERS];
            let mut inner_hessian = vec![0.0; RANDOM * RANDOM];
            let mut cross_hessian = vec![0.0; FIXED * RANDOM];
            for j in 0..RANDOM {
                prepared.column(FIXED + j, &mut scratch, &mut column);
                inner_hessian[j * RANDOM..(j + 1) * RANDOM].copy_from_slice(&column[FIXED..]);
                cross_hessian[j * FIXED..(j + 1) * FIXED].copy_from_slice(&column[..FIXED]);
            }
            for i in 0..RANDOM {
                for j in 0..i {
                    let shared = 0.5 * (inner_hessian[i * RANDOM + j] + inner_hessian[j * RANDOM + i]);
                    inner_hessian[i * RANDOM + j] = shared;
                    inner_hessian[j * RANDOM + i] = shared;
                }
            }
            (inner_hessian, cross_hessian)
        });

        let score = &gradient[FIXED..];
        let undamped = measure(Stage::Cholesky, || {
            Cholesky::factor(&inner_hessian, RANDOM, 0.0, &[])
        });
        if max_abs(score) < INNER_SCORE_TOLERANCE {
            return Some(Mode {
                point, joint_value: value, joint_gradient: gradient, cross_hessian,
                factor: undamped?, steps, marginal_gradient: None,
            });
        }
        if steps == MAX_INNER_STEPS {
            return None;
        }

        let scales = measure(Stage::NewtonDirection, || damping_scales(&inner_hessian, RANDOM));
        let mut damping = 0.0;
        let mut next = None;
        for _ in 0..12 {
            let regularized;
            let factor = if damping == 0.0 {
                undamped.as_ref()
            } else {
                regularized = measure(Stage::Cholesky, || {
                    Cholesky::factor(&inner_hessian, RANDOM, damping, &scales)
                });
                regularized.as_ref()
            };
            if let Some(factor) = factor {
                let direction = measure(Stage::NewtonDirection, || factor.negative_step(score));
                next = line_search(tape, &point, value, score, &direction);
                if next.is_some() {
                    break;
                }
            }
            damping = increase_damping(damping);
        }
        (point, value, gradient) = next?;
    }
    None
}

fn line_search(
    tape: &mut Replay, point: &[f64], value: f64, score: &[f64], direction: &[f64],
) -> Option<(Vec<f64>, f64, Vec<f64>)> {
    let slope: f64 = direction.iter().zip(score).map(|(d, s)| d * s).sum();
    if !slope.is_finite() || slope >= 0.0 {
        return None;
    }
    let mut candidate = point.to_vec();
    for attempt in 0..15 {
        let scale = 0.5_f64.powi(attempt);
        for ((x, start), step) in candidate[FIXED..].iter_mut().zip(&point[FIXED..]).zip(direction) {
            *x = start + scale * step;
        }
        if let Some(candidate_value) = measure(Stage::TapeValue, || tape.value_at(&candidate)) {
            let armijo = value + 1e-4 * scale * slope;
            if candidate_value <= armijo + NLL_ROUNDING_TOLERANCE {
                let (_, gradient) = measure(Stage::TapeGradient, || tape.evaluate(&candidate))?;
                if candidate_value < armijo - NLL_ROUNDING_TOLERANCE
                    || max_abs(&gradient[FIXED..]) < max_abs(score)
                {
                    return Some((candidate, candidate_value, gradient));
                }
            }
        }
    }
    None
}

thread_local! {
    static LAPLACE: RefCell<Option<Laplace>> = const { RefCell::new(None) };
}

/// # Safety
/// `input` and `start` must point to `*size` and 131 readable doubles,
/// respectively. `size` must point to a readable nonnegative integer.
/// `status` must point to one disjoint writable integer.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_laplace_load(
    input: *const f64, size: *const i32, start: *const f64, status: *mut i32,
) {
    let ok = catch_unwind(AssertUnwindSafe(|| {
        let size = usize::try_from(unsafe { *size }).ok()?;
        let input = unsafe { std::slice::from_raw_parts(input, size) };
        let start = unsafe { std::slice::from_raw_parts(start, PARAMETERS) };
        let tape = load_tape(input, start)?;
        let initial_devs = start[FIXED..].try_into().ok()?;
        #[cfg(feature = "laplace-profile")]
        profiling::configure_trace();
        LAPLACE.with_borrow_mut(|state| *state = Some(Laplace {
            tape,
            initial_devs,
            current: None,
            #[cfg(feature = "laplace-profile")]
            reuse_factor: profiling::reuse_factor_enabled(),
        }));
        Some(())
    }));
    unsafe { *status = i32::from(!matches!(ok, Ok(Some(())))) };
}

/// # Safety
/// `devs` must point to 62 readable doubles and `status` to one disjoint
/// writable integer. This resets the mode warm start for the current thread.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_laplace_reset(devs: *const f64, status: *mut i32) {
    let ok = catch_unwind(AssertUnwindSafe(|| {
        let initial_devs = unsafe { *devs.cast::<[f64; RANDOM]>() };
        if initial_devs.iter().any(|x| !x.is_finite()) {
            return false;
        }
        LAPLACE.with_borrow_mut(|state| {
            let Some(state) = state else { return false; };
            state.initial_devs = initial_devs;
            state.current = None;
            true
        })
    }));
    unsafe { *status = i32::from(!matches!(ok, Ok(true))) };
}

fn evaluate(p: &[f64], out: &mut [f64], write: impl FnOnce(&mut Mode, &mut Replay, &mut [f64]) -> Option<()>) {
    let ok = catch_unwind(AssertUnwindSafe(|| LAPLACE.with_borrow_mut(|state| {
        let state = state.as_mut()?;
        state.find_mode(p)?;
        write(state.current.as_mut()?, &mut state.tape, out)
    })));
    if !matches!(ok, Ok(Some(()))) {
        out.fill(f64::NAN);
    }
}

/// # Safety
/// `p` must point to 69 readable doubles and `out` to one disjoint writable double.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_laplace_value(p: *const f64, out: *mut f64) {
    let p = unsafe { std::slice::from_raw_parts(p, FIXED) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, 1) };
    evaluate(p, out, |mode, _, out| {
        out[0] = mode.marginal_value();
        Some(())
    });
}

/// # Safety
/// `p` and `out` must be disjoint buffers of 69 doubles. The output must be writable.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_laplace_gradient(p: *const f64, out: *mut f64) {
    let p = unsafe { std::slice::from_raw_parts(p, FIXED) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, FIXED) };
    evaluate(p, out, |mode, tape, out| {
        out.copy_from_slice(mode.gradient(tape)?);
        Some(())
    });
}

/// # Safety
/// `p` must point to 69 readable doubles and `out` to 67 disjoint writable doubles.
/// Output contains the mode, joint objective, score norm, minimum Cholesky
/// diagonal, log determinant, and number of inner solver steps.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_laplace_inner(p: *const f64, out: *mut f64) {
    let p = unsafe { std::slice::from_raw_parts(p, FIXED) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, RANDOM + 5) };
    evaluate(p, out, |mode, _, out| {
        out[..RANDOM].copy_from_slice(&mode.point[FIXED..]);
        out[RANDOM..].copy_from_slice(&[
            mode.joint_value, max_abs(&mode.joint_gradient[FIXED..]), mode.factor.min_pivot,
            2.0 * mode.factor.half_log_determinant(), mode.steps as f64,
        ]);
        Some(())
    });
}
