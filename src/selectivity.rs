//! Selected age selectivity from Rceattle 5.64.0.9001.
//!
//! Source: selectivity.hpp, cases 0, 9 and 11, plus the corresponding
//! lead-fleet penalties in ceattle.cpp, likelihood slots 4 and 5.
use crate::{Array, Fixture, Scalar, Store, AGE, FLEET, YEAR};

pub(crate) struct Selectivity<T> {
    // Age is the fastest-varying index, then fleet, then hindcast year.
    pub(crate) values: Vec<T>,
    pub(crate) nonparam_penalty: [T; FLEET],
    pub(crate) deviation_penalty: [T; FLEET],
}

fn offset(year: usize, fleet: usize) -> usize {
    (year * FLEET + fleet) * AGE
}

fn square<T: Scalar>(value: T) -> T {
    value * value
}

fn positive<T: Scalar>(value: T) -> T {
    (value + value.abs()) / T::c(2.0)
}

fn log_mean_exp<T: Scalar>(values: &[T]) -> T {
    let shift = T::detached_max(values);
    let total = values.iter().fold(T::c(0.0), |sum, &value| sum + (value - shift).exp());
    shift + (total / T::c(values.len() as f64)).ln()
}

fn control(data: &Store<f64>, field: &str, fleet: usize) -> i32 {
    data.get(field).values[fleet] as i32
}

// Mean-one nonparametric curves. The centered, uncapped curve remains the
// walk state. Penalties use the capped, re-centered log curve before ages
// below the first selected bin are removed from the natural-scale output.
fn nonparametric<T: Scalar>(
    data: &Store<f64>,
    par: &Store<T>,
    fleet: usize,
    score: bool,
    output: &mut Selectivity<T>,
) {
    let n_bins = control(data, "flt_n_sel_bins", fleet) as usize;
    let first = control(data, "bin_first_selected", fleet) as usize;
    let start = control(data, "flt_sel_start_yr", fleet) as usize;
    let cap = control(data, "flt_sel_cap_bin", fleet);
    let norm_first = control(data, "sel_norm_bin1", fleet);
    let norm_last = control(data, "sel_norm_bin2", fleet);
    let shape_first = control(data, "flt_sel_pen_first_bin", fleet);
    let shape_last = control(data, "flt_sel_pen_last_bin", fleet);
    let shape_first = if shape_first < 0 { first } else { shape_first as usize };
    let shape_last = if shape_last < 0 { AGE - 2 } else { (shape_last as usize).min(AGE - 2) };
    let two_sided_shape = control(data, "flt_sel_shape_mode", fleet) == 1;
    let n_penalty_years = if control(data, "flt_varying_sel", fleet) == 4 { YEAR } else { 1 };
    let coefficients = par.get("sel_coff");
    let increments = par.get("sel_coff_dev");
    let penalties = par.get("sel_curve_pen");
    let shape_weight = penalties.at(&[fleet, 0]);
    let curvature_weight = penalties.at(&[fleet, 1]);
    let increment_weight = penalties.at(&[fleet, 2]);
    let sd = par.get("sel_dev_log_sd").at(&[fleet]).exp();
    let walk_denominator = T::c(2.0) * sd * sd;
    let base: [T; AGE] = std::array::from_fn(|age| coefficients.at(&[fleet, 0, age.min(n_bins - 1)]));
    let mut uncapped = base;
    let mut previous_log = [T::c(0.0); AGE];

    for year in 0..YEAR {
        if year <= start {
            uncapped = base;
        }
        for (age, coefficient) in uncapped[..n_bins].iter_mut().enumerate() {
            *coefficient = *coefficient + increments.at(&[fleet, 0, age, year]);
        }
        let last = uncapped[n_bins - 1];
        uncapped[n_bins..].fill(last);
        uncapped[..first].fill(T::c(0.0));
        let mean = log_mean_exp(&uncapped);
        for x in &mut uncapped {
            *x = *x - mean;
        }
        let mut realized = uncapped;
        if cap >= 0 {
            let bin = cap as usize;
            let level = realized[bin];
            realized[bin + 1..].fill(level);
        }
        let mean_realized = log_mean_exp(&realized);
        let log_curve = realized.map(|x| x - mean_realized);
        let mut curve = log_curve.map(|x| x.exp());
        curve[..first].fill(T::c(0.0));
        // A configured upper normalization bin alone does not activate the
        // Rceattle normalizer. Model 26.0 therefore keeps native mean-one
        // fishery and CPUE scale even though the upper bin is set there.
        if norm_first > -500 {
            let reference = normalization_reference(&curve, norm_first, norm_last);
            curve = curve.map(|value| value / reference);
        }
        let begin = offset(year, fleet);
        output.values[begin..begin + AGE].copy_from_slice(&curve);

        if score && year >= start && year < n_penalty_years {
            for age in shape_first..=shape_last {
                let difference = log_curve[age] - log_curve[age + 1];
                let term = if two_sided_shape {
                    shape_weight * square(difference)
                } else if shape_weight.ge(T::c(0.0)) {
                    shape_weight * square(positive(difference))
                } else {
                    -shape_weight * square(positive(-difference))
                };
                output.nonparam_penalty[fleet] = output.nonparam_penalty[fleet] + term;
            }
            if year > start || start == 0 {
                for window in log_curve.windows(3) {
                    let d2 = (window[2] - window[1]) - (window[1] - window[0]);
                    output.deviation_penalty[fleet] =
                        output.deviation_penalty[fleet] + curvature_weight * square(d2);
                }
            }
            if year > start {
                for age in 0..AGE {
                    output.deviation_penalty[fleet] =
                        output.deviation_penalty[fleet] + square(log_curve[age] - previous_log[age]) / walk_denominator;
                }
            }
        }
        previous_log = log_curve;
    }
    if score {
        for age in 0..n_bins {
            for year in start..n_penalty_years {
                let increment = increments.at(&[fleet, 0, age, year]);
                output.deviation_penalty[fleet] =
                    output.deviation_penalty[fleet] + increment_weight * square(increment);
            }
        }
        let weight = data.get("flt_sel_avgsel_pen").values[fleet];
        if weight > 0.0 {
            output.nonparam_penalty[fleet] =
                output.nonparam_penalty[fleet] + T::c(weight) * square(log_mean_exp(&base[first..n_bins]));
        }
    }
}

fn normalization_reference<T: Scalar>(curve: &[T; AGE], first: i32, last: i32) -> T {
    match (first, last) {
        (first, last) if first >= 0 && last >= 0 => {
            let count = T::c((last - first + 1) as f64);
            curve[first as usize..=last as usize].iter().fold(T::c(0.0), |sum, &value| sum + value / count)
        }
        (first, _) if first >= 0 => {
            let value = curve[first as usize];
            if value.ge(T::c(0.001)) { value } else { T::c(0.001) }
        }
        _ => curve.iter().copied().fold(T::c(0.0), |max, value| {
            if value.gt(max) { value } else { max }
        }),
    }
}

fn annual_logistic_shape<T: Scalar>(log_slope: T, slope_dev: T, inflection: T, inflection_dev: T) -> (T, T) {
    ((log_slope + slope_dev).exp(), inflection * inflection_dev.exp())
}

fn steep_logistic_is_saturated(slope: f64, inflection: f64, first_age: usize) -> bool {
    const MIN_STEEP_SLOPE: f64 = 10.0;
    const MIN_SATURATED_LOGIT: f64 = 20.0;
    slope >= MIN_STEEP_SLOPE && first_age < AGE && (first_age..AGE).all(|age| {
        let logit = slope * (age as f64 + 1.5 - inflection);
        logit.abs() >= MIN_SATURATED_LOGIT
    })
}

// Check the fitted BTS slope deviations. Age 1 uses its own selectivity,
// so only the bins evaluated by the logistic curve enter this diagnostic.
pub(crate) fn bts_saturated_years(fixture: &Fixture, p: &[f64], gradient: &[f64]) -> [bool; YEAR] {
    const MAX_SLOPE_GRADIENT: f64 = 1e-6;
    let Some(fleet) = fixture.data.get("flt_sel_type").values.iter().position(|&kind| kind == 11.0)
        else { return [false; YEAR] };
    let Some(free_slopes) = fixture.maps.find("log_sel_slp_dev") else { return [false; YEAR] };
    let first_age = control(&fixture.data, "bin_first_selected", fleet).max(1) as usize;
    let par = fixture.mapped(p);
    let log_slope = par.get("log_sel_slp").at(&[0, fleet, 0]);
    let slope_dev = par.get("log_sel_slp_dev");
    let inflection = par.get("sel_inf").at(&[0, fleet, 0]);
    let inflection_dev = par.get("sel_inf_dev");
    std::array::from_fn(|year| {
        let slope_index = free_slopes.at(&[0, fleet, 0, year]);
        if slope_index == 0 || gradient[slope_index - 1].abs() > MAX_SLOPE_GRADIENT {
            return false;
        }
        let (slope, midpoint) = annual_logistic_shape(log_slope, slope_dev.at(&[0, fleet, 0, year]),
                                                      inflection, inflection_dev.at(&[0, fleet, 0, year]));
        steep_logistic_is_saturated(slope, midpoint, first_age)
    })
}

// A nearly zero logit puts selectivity near 0.5 and makes a change in the
// log slope ineffective. Check every estimated year before skipping polish.
pub(crate) fn bts_logistic_has_collapsed(fixture: &Fixture, p: &[f64]) -> bool {
    let Some(fleet) = fixture.data.get("flt_sel_type").values.iter().position(|&kind| kind == 11.0)
        else { return false };
    let Some(free_slopes) = fixture.maps.find("log_sel_slp_dev") else { return false };
    let first_age = control(&fixture.data, "bin_first_selected", fleet).max(1) as usize;
    let par = fixture.mapped(p);
    let log_slope = par.get("log_sel_slp").at(&[0, fleet, 0]);
    let slope_dev = par.get("log_sel_slp_dev");
    let inflection = par.get("sel_inf").at(&[0, fleet, 0]);
    let inflection_dev = par.get("sel_inf_dev");
    let mut fitted_years = (0..YEAR).filter(|&year| free_slopes.at(&[0, fleet, 0, year]) != 0).peekable();
    first_age < AGE && fitted_years.peek().is_some() && fitted_years.all(|year| {
        let (slope, midpoint) = annual_logistic_shape(log_slope, slope_dev.at(&[0, fleet, 0, year]),
                                                      inflection, inflection_dev.at(&[0, fleet, 0, year]));
        (first_age..AGE).all(|age| (slope * (age as f64 + 1.5 - midpoint)).abs() <= 1e-8)
    })
}

fn logistic_pm<T: Scalar>(
    data: &Store<f64>,
    par: &Store<T>,
    fleet: usize,
    score: bool,
    output: &mut Selectivity<T>,
) {
    let log_slope = par.get("log_sel_slp").at(&[0, fleet, 0]);
    let slope_dev = par.get("log_sel_slp_dev");
    let inflection_parameters = par.get("sel_inf");
    let inflection_dev = par.get("sel_inf_dev");
    let base_inflection = inflection_parameters.at(&[0, fleet, 0]);
    let base_log_age_one = inflection_parameters.at(&[1, fleet, 0]);
    let first = control(data, "bin_first_selected", fleet) as usize;
    let start = control(data, "flt_sel_start_yr", fleet) as usize;
    let penalty_first = control(data, "sel_norm_bin1", fleet);
    let penalty_last = control(data, "sel_norm_bin2", fleet);
    let penalty_first = if penalty_first < 0 { first } else { penalty_first as usize };
    let penalty_last = if penalty_last < 0 { AGE - 1 } else { penalty_last as usize };
    let penalties = par.get("sel_curve_pen");
    let curve_weight = penalties.at(&[fleet, 0]);
    let age_one_weight = penalties.at(&[fleet, 2]);
    for year in 0..YEAR {
        let (slope, inflection) = annual_logistic_shape(log_slope, slope_dev.at(&[0, fleet, 0, year]),
                                                       base_inflection, inflection_dev.at(&[0, fleet, 0, year]));
        let age_one_dev = inflection_dev.at(&[1, fleet, 0, year]);
        let begin = offset(year, fleet);
        output.values[begin] = (base_log_age_one * age_one_dev.exp()).exp();
        for age in 1..AGE {
            let mid_age = T::c(age as f64 + 1.5);
            output.values[begin + age] = T::c(1.0) / (T::c(1.0) + (-slope * (mid_age - inflection)).exp());
        }
        output.values[begin..begin + first].fill(T::c(0.0));
        if score && year > start {
            let previous = offset(year - 1, fleet);
            for age in penalty_first..=penalty_last {
                let d = output.values[begin + age].ln() - output.values[previous + age].ln();
                output.deviation_penalty[fleet] =
                    output.deviation_penalty[fleet] + curve_weight * square(d);
            }
            let d = age_one_dev - inflection_dev.at(&[1, fleet, 0, year - 1]);
            output.deviation_penalty[fleet] = output.deviation_penalty[fleet] + age_one_weight * square(d);
        }
    }
}

fn fixed<T: Scalar>(ctl: &Array<f64>, obs: &Array<f64>, data: &Store<f64>, output: &mut Selectivity<T>) {
    let start = data.get("styr").values[0] as i32;
    for row in 0..obs.dims[0] {
        let fleet = ctl.at(&[row, 0]) as usize - 1;
        let year = ctl.at(&[row, 3]) as i32 - start;
        if (0..YEAR as i32).contains(&year) && control(data, "flt_sel_type", fleet) == 0 {
            let begin = offset(year as usize, fleet);
            for age in 0..AGE {
                let s = obs.at(&[row, age]);
                if !s.is_nan() {
                    output.values[begin + age] = T::c(s);
                }
            }
        }
    }
}

pub(crate) fn evaluate<T: Scalar>(data: &Store<f64>, par: &Store<T>) -> Selectivity<T> {
    let mut output = Selectivity {
        values: vec![T::c(0.0); YEAR * FLEET * AGE],
        nonparam_penalty: [T::c(0.0); FLEET],
        deviation_penalty: [T::c(0.0); FLEET],
    };
    fixed(data.get("emp_sel_ctl"), data.get("emp_sel_obs"), data, &mut output);
    for fleet in 0..FLEET {
        let score = control(data, "flt_type", fleet) > 0 && control(data, "flt_sel_lead", fleet) == 1;
        match control(data, "flt_sel_type", fleet) {
            0 => (),
            9 => nonparametric(data, par, fleet, score, &mut output),
            11 => logistic_pm(data, par, fleet, score, &mut output),
            other => panic!("unsupported Model 26.0 selectivity code {other} for fleet {}", fleet + 1),
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saturation_requires_a_steep_curve_away_from_every_logistic_bin() {
        assert!(steep_logistic_is_saturated(100.0, 3.0, 1));
        assert!(!steep_logistic_is_saturated(100.0, 3.5, 1));
        assert!(!steep_logistic_is_saturated(2.0, 100.0, 1));
    }
}
