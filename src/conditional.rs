//! Benchmark model conditional on the saved EBS pollock life history and
//! selectivities. Survey timing uses the saved within-year survival factors.
use crate::ad::{Replay, Tape};
use crate::{AGE, YEAR};
use laplace_prototype::Real;
use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};

mod laplace;

const SURVEYS: usize = 5;
const MEAN_LOG_RECRUITMENT: usize = YEAR + SURVEYS;
const PARAMETERS: usize = MEAN_LOG_RECRUITMENT + YEAR;

struct Index {
    survey: usize,
    lognormal: bool,
    observed: f64,
    inverse_sd: f64,
    selectivity: [f64; AGE],
}

struct Composition {
    fishery: bool,
    selectivity: [f64; AGE],
    counts: [f64; AGE],
}

struct Year {
    mortality: [f64; AGE],
    fishery_selectivity: [f64; AGE],
    catch_weights: [f64; AGE],
    log_catch: f64,
    inverse_catch_sd: f64,
    indices: Vec<Index>,
    compositions: Vec<Composition>,
}

struct Model {
    initial_numbers: [f64; AGE],
    inverse_recruitment_sd: f64,
    likelihood_constant: f64,
    years: Vec<Year>,
}

impl Model {
    fn objective<T: Real>(&self, p: &[T]) -> T {
        let q: [T; SURVEYS] = std::array::from_fn(|survey| p[YEAR + survey].exp());
        let mean_log_recruitment = p[MEAN_LOG_RECRUITMENT];
        let mut numbers = self.initial_numbers.map(T::c);
        let mut nll = T::c(self.likelihood_constant);
        for (year, data) in self.years.iter().enumerate() {
            if year > 0 {
                let deviation = p[MEAN_LOG_RECRUITMENT + year];
                numbers[0] = (mean_log_recruitment + deviation).exp();
                let standardized = deviation * T::c(self.inverse_recruitment_sd);
                nll = nll + T::c(0.5) * standardized * standardized;
            }

            let annual_f = p[year].exp();
            let mut survivors = [T::c(0.0); AGE];
            let mut catch_at_age = [T::c(0.0); AGE];
            let mut catch = T::c(0.0);
            for age in 0..AGE {
                let fishing = annual_f * T::c(data.fishery_selectivity[age]);
                let total_mortality = T::c(data.mortality[age]) + fishing;
                let survival = (-total_mortality).exp();
                survivors[age] = numbers[age] * survival;
                catch_at_age[age] = fishing / total_mortality * numbers[age] * (T::c(1.0) - survival);
                catch = catch + catch_at_age[age] * T::c(data.catch_weights[age]);
            }
            let residual = (T::c(data.log_catch) - catch.ln()) * T::c(data.inverse_catch_sd);
            nll = nll + T::c(0.5) * residual * residual;

            // The fixed survey curves already include saved observation-month
            // survival and, for biomass indices, the survey's weights at age.
            for index in &data.indices {
                let mut prediction = T::c(0.0);
                for (&number, &selectivity) in numbers.iter().zip(&index.selectivity) {
                    prediction = prediction + q[index.survey] * T::c(selectivity) * number;
                }
                let expected = if index.lognormal { prediction.ln() } else { prediction };
                let residual = (T::c(index.observed) - expected) * T::c(index.inverse_sd);
                nll = nll + T::c(0.5) * residual * residual;
            }

            for composition in &data.compositions {
                let selected = if composition.fishery {
                    catch_at_age
                } else {
                    std::array::from_fn(|age| numbers[age] * T::c(composition.selectivity[age]))
                };
                let total = selected.into_iter().fold(T::c(0.0), |sum, x| sum + x);
                for (&number, &count) in selected.iter().zip(&composition.counts) {
                    if count > 0.0 {
                        nll = nll - T::c(count) * (number / total).ln();
                    }
                }
            }

            // Age the survivors and keep all fish age 15 and older together.
            numbers[1..].copy_from_slice(&survivors[..AGE - 1]);
            numbers[AGE - 1] = numbers[AGE - 1] + survivors[AGE - 1];
        }
        nll
    }

    fn compile(&self, start: &[f64]) -> Replay {
        let tape = Tape::new();
        let p: Vec<_> = start.iter().map(|&x| tape.independent(x)).collect();
        let nll = self.objective(&p);
        tape.compile(nll, PARAMETERS)
    }
}

// The R adapter packs fixed data once. A year record holds age-fast vectors,
// then its catch, index rows and composition rows in that order.
struct Packed<'a>(&'a [f64]);

impl Packed<'_> {
    fn take<const N: usize>(&mut self) -> Option<[f64; N]> {
        let (values, rest) = self.0.split_first_chunk::<N>()?;
        self.0 = rest;
        Some(*values)
    }

    fn index(&mut self) -> Option<Index> {
        let [survey, lognormal, observed, inverse_sd] = self.take()?;
        if !(0.0..SURVEYS as f64).contains(&survey) || survey.fract() != 0.0
            || ![0.0, 1.0].contains(&lognormal) || inverse_sd <= 0.0
        {
            return None;
        }
        Some(Index { survey: survey as usize, lognormal: lognormal == 1.0, observed,
                     inverse_sd, selectivity: self.take()? })
    }

    fn composition(&mut self) -> Option<Composition> {
        let [fishery] = self.take()?;
        if ![0.0, 1.0].contains(&fishery) {
            return None;
        }
        Some(Composition { fishery: fishery == 1.0, selectivity: self.take()?, counts: self.take()? })
    }

    fn year(&mut self) -> Option<Year> {
        let mortality = self.take()?;
        let fishery_selectivity = self.take()?;
        let catch_weights = self.take()?;
        let [log_catch, inverse_catch_sd, n_indices, n_compositions] = self.take()?;
        if !(0.0..=SURVEYS as f64).contains(&n_indices) || n_indices.fract() != 0.0
            || !(0.0..=SURVEYS as f64).contains(&n_compositions) || n_compositions.fract() != 0.0
            || inverse_catch_sd <= 0.0
        {
            return None;
        }
        let indices = (0..n_indices as usize).map(|_| self.index()).collect::<Option<_>>()?;
        let compositions = (0..n_compositions as usize).map(|_| self.composition()).collect::<Option<_>>()?;
        Some(Year { mortality, fishery_selectivity, catch_weights, log_catch, inverse_catch_sd,
                    indices, compositions })
    }

    fn model(mut self) -> Option<Model> {
        if self.0.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let initial_numbers = self.take()?;
        let [inverse_recruitment_sd, likelihood_constant] = self.take()?;
        let years = (0..YEAR).map(|_| self.year()).collect::<Option<_>>()?;
        if !self.0.is_empty() || inverse_recruitment_sd <= 0.0 {
            return None;
        }
        Some(Model { initial_numbers, inverse_recruitment_sd, likelihood_constant, years })
    }
}

thread_local! {
    static TAPE: RefCell<Option<Replay>> = const { RefCell::new(None) };
}

fn load_tape(input: &[f64], start: &[f64]) -> Option<Replay> {
    let model = Packed(input).model()?;
    let mut tape = model.compile(start);
    tape.evaluate(start)?;
    Some(tape)
}

/// Load one conditional Model 26.0 into the current benchmark thread.
///
/// # Safety
/// `input` and `start` must point to `*size` and 131 readable doubles,
/// respectively. `size` must point to a readable nonnegative integer.
/// `status` must point to one writable integer disjoint from those inputs.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_conditional_load(
    input: *const f64, size: *const i32, start: *const f64, status: *mut i32,
) {
    let ok = catch_unwind(AssertUnwindSafe(|| {
        let size = usize::try_from(unsafe { *size }).ok()?;
        let input = unsafe { std::slice::from_raw_parts(input, size) };
        let start = unsafe { std::slice::from_raw_parts(start, PARAMETERS) };
        let tape = load_tape(input, start)?;
        TAPE.with_borrow_mut(|cache| *cache = Some(tape));
        Some(())
    }));
    unsafe { *status = i32::from(!matches!(ok, Ok(Some(())))) };
}

fn evaluate(p: &[f64], output: &mut [f64], f: impl FnOnce(&mut Replay, &[f64], &mut [f64]) -> Option<()>) {
    let ok = catch_unwind(AssertUnwindSafe(|| {
        TAPE.with_borrow_mut(|cache| f(cache.as_mut()?, p, output))
    }));
    if !matches!(ok, Ok(Some(()))) {
        output.fill(f64::NAN);
    }
}

/// # Safety
/// `p` must point to 131 canonical parameters and `out` to one writable double.
/// The buffers must be valid and disjoint.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_conditional_value(p: *const f64, out: *mut f64) {
    let p = unsafe { std::slice::from_raw_parts(p, PARAMETERS) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, 1) };
    evaluate(p, out, |tape, p, out| {
        out[0] = tape.value_at(p)?;
        Some(())
    });
}

/// # Safety
/// `p` and `out` must point to disjoint buffers of 131 doubles. The output
/// must be writable.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_conditional_gradient(p: *const f64, out: *mut f64) {
    let p = unsafe { std::slice::from_raw_parts(p, PARAMETERS) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, PARAMETERS) };
    evaluate(p, out, |tape, p, out| {
        let (_, gradient) = tape.evaluate(p)?;
        out.copy_from_slice(&gradient);
        Some(())
    });
}

/// # Safety
/// `p` must point to 131 readable doubles and `out` to 131 squared writable
/// doubles. The buffers must be valid and disjoint.
#[no_mangle]
pub unsafe extern "C" fn rust_ebs26_conditional_hessian(p: *const f64, out: *mut f64) {
    let p = unsafe { std::slice::from_raw_parts(p, PARAMETERS) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, PARAMETERS * PARAMETERS) };
    evaluate(p, out, |tape, p, out| {
        let prepared = tape.prepare_hessian(p)?;
        let mut scratch = prepared.scratch();
        for (parameter, column) in out.chunks_exact_mut(PARAMETERS).enumerate() {
            prepared.column(parameter, &mut scratch, column);
        }
        out.iter().all(|x| x.is_finite()).then_some(())
    });
}
