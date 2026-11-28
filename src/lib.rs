//! Native Rust evaluator for the selected Rceattle Model 26.0 hindcast.
mod ad;
mod benchmark_ffi;
mod conditional;
mod fixture;
mod observations;
mod population;
mod refit;
mod selectivity;
mod spde;

pub use fixture::Fixture;
pub use refit::{refit, Refit};
use fixture::{Array, Store};
use laplace_prototype::Real;
use observations::Observations;
use population::Population;

const AGE: usize = 15;
const YEAR: usize = 63;
const FLEET: usize = 7;
const PARAMETERS: usize = 1266;
const LIKELIHOOD_ROWS: usize = 22;
const HALF_LOG_2PI: f64 = 0.9189385332046727;

pub(crate) trait Scalar: Real {
    fn primal(self) -> f64;
    fn lt(self, rhs: Self) -> bool {
        self.primal() < rhs.primal()
    }
    fn gt(self, rhs: Self) -> bool {
        self.primal() > rhs.primal()
    }
    fn ge(self, rhs: Self) -> bool {
        self.primal() >= rhs.primal()
    }
    /// A numerical shift for log-sum-exp, with no derivative of its own.
    fn detached_max(values: &[Self]) -> Self {
        Self::c(values.iter().map(|x| x.primal()).fold(f64::NEG_INFINITY, f64::max))
    }
    fn abs(self) -> Self {
        if self.primal() > 0.0 {
            self
        } else if self.primal() < 0.0 {
            -self
        } else {
            Self::c(self.primal().abs())
        }
    }
}

impl Scalar for f64 {
    fn primal(self) -> f64 {
        self
    }
}

struct Evaluation<T> {
    objective: T,
    components: [[T; LIKELIHOOD_ROWS]; FLEET],
    population: Population<T>,
    observations: Observations<T>,
}

fn evaluate<T: Scalar>(fixture: &Fixture, p: &[T]) -> Evaluation<T> {
    let data = &fixture.data;
    let par = fixture.mapped(p);
    let selectivity = selectivity::evaluate(data, &par);
    let pop = population::evaluate(data, &par, selectivity.values);
    let obs = observations::evaluate(data, &par, &pop);

    let mut components = [[T::c(0.0); LIKELIHOOD_ROWS]; FLEET];
    for (fleet, row) in components.iter_mut().enumerate() {
        row[0] = obs.index_nll[fleet];
        row[1] = obs.catch_nll[fleet];
        row[2] = obs.age_nll[fleet];
        row[4] = selectivity.nonparam_penalty[fleet];
        row[5] = selectivity.deviation_penalty[fleet];
    }
    let log_sd = par.get("R_log_sd").at(&[0]);
    let normal = |x: T| {
        let z = x / log_sd.exp();
        log_sd + T::c(HALF_LOG_2PI) + T::c(0.5) * z * z
    };
    let initial = par.get("init_dev");
    let annual = par.get("rec_dev");
    components[0][9] = (0..AGE - 1).fold(T::c(0.0), |nll, age| nll + normal(initial.at(&[0, age])));
    components[0][10] = (0..YEAR).fold(T::c(0.0), |nll, year| nll + normal(annual.at(&[0, year])));
    components[0][13] = pop.floor_penalty;

    let objective = components.iter().flatten().copied().fold(T::c(0.0), |sum, value| sum + value);
    Evaluation { objective, components, population: pop, observations: obs }
}

/// Evaluate the joint objective at a free parameter vector in native TMB
/// order. The source checkpoint supplies observations and fixed assumptions.
pub fn objective(fixture: &Fixture, p: &[f64]) -> f64 {
    evaluate(fixture, p).objective
}

/// Compute the same objective and its gradient with one reverse sweep.
pub fn objective_gradient(fixture: &Fixture, p: &[f64]) -> (f64, Vec<f64>) {
    let tape = ad::Tape::new();
    let result = trace(fixture, p, &tape);
    (result.primal(), tape.gradient(result, p.len()))
}

fn trace<'a>(fixture: &Fixture, p: &[f64], tape: &'a ad::Tape) -> ad::Var<'a> {
    let vars: Vec<_> = p.iter().copied().map(|value| tape.independent(value)).collect();
    evaluate(fixture, &vars).objective
}

/// The history of a reusable gradient evaluator over its lifetime.
#[derive(Clone, Copy, Default)]
pub struct TapeUsage {
    pub recordings: u64,
    pub replays: u64,
    pub rejected_replays: u64,
}

/// Holds one tape for a fixed Model 26.0 fixture. Reuse this evaluator when
/// changing the parameter vector and create a new one for a different fixture.
pub struct GradientEvaluator<'a> {
    fixture: &'a Fixture,
    tape: Option<ad::Replay>,
    usage: TapeUsage,
}

impl<'a> GradientEvaluator<'a> {
    pub fn new(fixture: &'a Fixture) -> Self {
        Self { fixture, tape: None, usage: TapeUsage::default() }
    }

    /// Prepare the forward values for a possible gradient at the same point.
    /// When no tape is valid for this point, evaluate the objective directly.
    pub fn value(&mut self, p: &[f64]) -> f64 {
        self.tape.as_mut().and_then(|tape| tape.value_at(p))
            .unwrap_or_else(|| objective(self.fixture, p))
    }

    pub fn evaluate(&mut self, p: &[f64]) -> (f64, Vec<f64>) {
        if let Some(tape) = &mut self.tape {
            if let Some(result) = tape.evaluate(p) {
                self.usage.replays += 1;
                return result;
            }
            self.usage.rejected_replays += 1;
        }
        let tape = ad::Tape::new();
        let result = trace(self.fixture, p, &tape);
        let value = result.primal();
        let gradient = tape.gradient(result, p.len());
        if value.is_finite() && gradient.iter().all(|x| x.is_finite()) {
            self.tape = Some(tape.compile(result, p.len()));
            self.usage.recordings += 1;
        }
        (value, gradient)
    }

    pub fn tape_usage(&self) -> TapeUsage {
        self.usage
    }

    pub(crate) fn prepare_hessian(&mut self, p: &[f64]) -> Option<ad::HessianPoint> {
        if let Some(prepared) = self.tape.as_mut().and_then(|tape| tape.prepare_hessian(p)) {
            return Some(prepared);
        }
        let tape = ad::Tape::new();
        let result = trace(self.fixture, p, &tape);
        let mut replay = tape.compile(result, p.len());
        let prepared = replay.prepare_hessian(p)?;
        self.tape = Some(replay);
        self.usage.recordings += 1;
        Some(prepared)
    }
}

pub struct Check {
    pub quantity: &'static str,
    pub cells: usize,
    pub max_absolute: f64,
    pub max_scaled: f64,
}

pub struct Comparison {
    pub quantity: &'static str,
    pub rust: f64,
    pub rceattle: f64,
}

pub struct PopulationSeriesRow {
    pub year: i32,
    pub engine: &'static str,
    pub ssb: f64,
    pub recruitment: f64,
}

/// Annual spawning biomass (kt) and age-1 recruitment (million fish).
/// Rust evaluates the fixture parameters. The reference columns use TMB's
/// report evaluated at the same parameters by `export_model26.R`.
pub fn population_series(fixture: &Fixture) -> Result<Vec<PopulationSeriesRow>, String> {
    let population = evaluate(fixture, fixture.parameters()).population;
    // The native report can append projection years after the hindcast.
    let (Some(reference_ssb), Some(reference_recruitment)) = (
        fixture.reports.get("ssb").values.get(..YEAR),
        fixture.reports.get("R").values.get(..YEAR),
    ) else {
        return Err("reference population series do not span the hindcast".into());
    };
    for (label, values, reference) in [
        ("ssb", population.ssb.as_slice(), reference_ssb),
        ("R", population.recruitment.as_slice(), reference_recruitment),
    ] {
        let check = check_values(label, values.iter().copied(), reference.iter().copied());
        if check.max_scaled > 1e-8 {
            return Err(format!("{label} hindcast differs from TMB by {:.6e} on the scaled check",
                               check.max_scaled));
        }
    }
    let first_year = fixture.data.get("styr").values[0] as i32;
    let mut rows = Vec::with_capacity(2 * YEAR);
    for (engine, ssb, recruitment) in [
        ("Rust", population.ssb.as_slice(), population.recruitment.as_slice()),
        ("Rceattle", reference_ssb, reference_recruitment),
    ] {
        for (offset, (&ssb, &recruitment)) in ssb.iter().zip(recruitment).enumerate() {
            rows.push(PopulationSeriesRow { year: first_year + offset as i32, engine, ssb, recruitment });
        }
    }
    Ok(rows)
}

/// Return model statistics and likelihood contributions in their reporting units.
pub fn comparison(fixture: &Fixture) -> Vec<Comparison> {
    let p = fixture.parameters();
    let result = evaluate(fixture, p);
    let (_, gradient) = objective_gradient(fixture, p);
    let expected = &fixture.reports;
    let max_score = |x: &[f64]| x.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let mut rows = vec![
        Comparison { quantity: "Joint negative log likelihood", rust: result.objective,
                     rceattle: fixture.fit.get("nll").values[0] },
        Comparison { quantity: "Maximum absolute gradient", rust: max_score(&gradient),
                     rceattle: max_score(&fixture.fit.get("gradient").values) },
    ];
    for (quantity, name, values) in [
        ("2026 spawning biomass (kt)", "ssb", result.population.ssb),
        ("2026 total biomass (kt)", "biomass", result.population.biomass),
        ("2026 age-1 recruitment (millions)", "R", result.population.recruitment),
    ] {
        rows.push(Comparison { quantity, rust: values[YEAR - 1],
                               rceattle: expected.get(name).values[YEAR - 1] });
    }
    let expected_components = expected.get("jnll_comp");
    for (quantity, row) in [
        ("Survey index likelihood", 0), ("Catch likelihood", 1),
        ("Age composition likelihood", 2), ("Selectivity shape penalty", 4),
        ("Selectivity deviation penalty", 5), ("Initial abundance deviation density", 9),
        ("Recruitment deviation density", 10),
    ] {
        let rust = result.components.iter().map(|x| x[row]).sum();
        let rceattle = (0..FLEET).map(|fleet| expected_components.at(&[row, fleet])).sum();
        rows.push(Comparison { quantity, rust, rceattle });
    }
    rows
}

fn check_values(
    label: &'static str,
    rust: impl Iterator<Item = f64>,
    reference: impl Iterator<Item = f64>,
) -> Check {
    let rust: Vec<_> = rust.collect();
    let reference: Vec<_> = reference.collect();
    assert_eq!(rust.len(), reference.len(), "{label} counts differ");
    let mut check = Check { quantity: label, cells: rust.len(), max_absolute: 0.0, max_scaled: 0.0 };
    for (a, b) in rust.into_iter().zip(reference) {
        let difference = if a.is_finite() && b.is_finite() { (a - b).abs() } else { f64::INFINITY };
        check.max_absolute = check.max_absolute.max(difference);
        let scaled = if difference.is_finite() { difference / (1.0 + b.abs()) } else { difference };
        check.max_scaled = check.max_scaled.max(scaled);
    }
    check
}

/// Compare the full hindcast and objective to independent native reports.
/// Array reordering is used here only for comparing native report layouts.
pub fn verify(fixture: &Fixture) -> Vec<Check> {
    let p = fixture.parameters();
    let evaluation = evaluate(fixture, p);
    let (ad_value, gradient) = objective_gradient(fixture, p);
    let expected = &fixture.reports;
    let stock = &evaluation.population;
    let obs = &evaluation.observations;
    let mut checks = vec![
        check_values("joint NLL", [evaluation.objective].into_iter(), fixture.fit.get("nll").values.iter().copied()),
        check_values("AD joint NLL", [ad_value].into_iter(), fixture.fit.get("nll").values.iter().copied()),
        check_values("gradient", gradient.into_iter(), fixture.fit.get("gradient").values.iter().copied()),
        check_values("objective components", evaluation.components.into_iter().flatten(), expected.get("jnll_comp").values.iter().copied()),
    ];
    for (name, values) in [
        ("N_at_age", &stock.numbers),
        ("Z_at_age", &stock.z),
        ("M_at_age", &stock.natural_mortality),
        ("R", &stock.recruitment),
        ("ssb", &stock.ssb),
        ("biomass", &stock.biomass),
        ("catch_hat", &obs.catch),
        ("index_hat", &obs.index),
    ] {
        let reference = expected.get(name);
        checks.push(check_values(name, values.iter().copied(), reference.values[..values.len()].iter().copied()));
    }
    for (name, values) in [("sel_at_age", &stock.selectivity), ("F_flt_age", &stock.fishing)] {
        let reference = expected.get(name);
        let expected_values = (0..YEAR).flat_map(|year| (0..FLEET).flat_map(move |fleet|
            (0..AGE).map(move |age| reference.at(&[fleet, 0, age, year]))));
        checks.push(check_values(name, values.iter().copied(), expected_values));
    }
    for (name, values) in [("age_hat", &obs.age), ("comp_hat", &obs.composition)] {
        let reference = expected.get(name);
        let expected_ages = (0..reference.dims[0]).flat_map(|row|
            (0..AGE).map(move |age| reference.at(&[row, age])));
        checks.push(check_values(name, values.iter().copied(), expected_ages));
    }
    // The analytically estimated q for the unused BTS age-1 fleet has
    // neither a numerator nor a denominator in the selected fit.
    let q_reference = expected.get("index_q");
    let paired_q = obs.index_q.iter().zip(&q_reference.values).enumerate().map(|(i, (&a, &b))| {
        if i % FLEET == 4 && a.is_nan() && b.is_nan() { (0.0, 0.0) } else { (a, b) }
    });
    checks.push(check_values("index_q", paired_q.clone().map(|pair| pair.0), paired_q.map(|pair| pair.1)));
    checks
}
