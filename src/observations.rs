//! Observation model for the selected deterministic EBS pollock hindcast.
use crate::{Array, Population, Scalar, Store, AGE, FLEET, YEAR};

const LOG_SQRT_TWO_PI: f64 = 0.9189385332046727;

pub(crate) struct Observations<T> {
    pub(crate) catch: Vec<T>,
    pub(crate) index: Vec<T>,
    /// Observed-row-major prediction of numbers at true age, before ageing error.
    pub(crate) age: Vec<T>,
    /// Observed-row-major proportions after applying the ageing error matrix.
    pub(crate) composition: Vec<T>,
    /// Year-major, fleet-fastest catchability. An unused fleet may be undefined.
    pub(crate) index_q: Vec<T>,
    pub(crate) catch_nll: [T; FLEET],
    pub(crate) index_nll: [T; FLEET],
    pub(crate) age_nll: [T; FLEET],
}

fn normal_nll<T: Scalar>(observation: f64, prediction: T, sd: f64) -> T {
    let residual = (T::c(observation) - prediction) / T::c(sd);
    T::c(0.5) * residual * residual + T::c(sd.ln() + LOG_SQRT_TWO_PI)
}

fn fleet(ctl: &Array<f64>, row: usize) -> usize {
    ctl.at(&[row, 0]) as usize - 1
}

fn year_index(year: f64, start_year: i32) -> usize {
    let year = year as i32;
    usize::try_from(year.abs() - start_year).expect("observation year before the hindcast")
}

fn stock_index(year: usize, age: usize) -> usize {
    year * AGE + age
}

fn fleet_index(year: usize, fleet: usize, age: usize) -> usize {
    (year * FLEET + fleet) * AGE + age
}

fn catch_at_age<T: Scalar>(pop: &Population<T>, y: usize, f: usize, a: usize) -> T {
    let stock = stock_index(y, a);
    let z = pop.z[stock];
    pop.fishing[fleet_index(y, f, a)] / z * (T::c(1.0) - (-z).exp()) * pop.numbers[stock]
}

fn survey_at_age<T: Scalar>(pop: &Population<T>, y: usize, f: usize, a: usize, month: f64) -> T {
    let stock = stock_index(y, a);
    pop.numbers[stock] * (-T::c(month / 12.0) * pop.z[stock]).exp()
        * pop.selectivity[fleet_index(y, f, a)]
}

// Rceattle's fixed BTS covariance is paired with analytical arithmetic q.
// Model 26.0 uses the bare quadratic form, so no log determinant or density
// constant enters the objective. Factor and whiten, rather than invert.
fn bts_nll<T: Scalar>(covariance: &Array<f64>, residuals: &[T]) -> T {
    let n = residuals.len();
    assert_eq!(covariance.dims, [n, n], "BTS covariance does not match observations");
    let mut lower = vec![0.0_f64; n * n];
    let mut whitened = vec![T::c(0.0); n];
    let mut sum_squares = T::c(0.0);
    for i in 0..n {
        for j in 0..=i {
            let product = (0..j).map(|k| lower[i * n + k] * lower[j * n + k]).sum::<f64>();
            let covariance_remainder = covariance.at(&[i, j]) - product;
            lower[i * n + j] = if i == j {
                assert!(covariance_remainder > 0.0, "BTS covariance is not positive definite");
                covariance_remainder.sqrt()
            } else {
                covariance_remainder / lower[j * n + j]
            };
        }
        let mut residual = residuals[i];
        for j in 0..i {
            residual = residual - T::c(lower[i * n + j]) * whitened[j];
        }
        whitened[i] = residual / T::c(lower[i * n + i]);
        sum_squares = sum_squares + whitened[i] * whitened[i];
    }
    T::c(0.5) * sum_squares
}

fn survey_indices<T: Scalar>(
    data: &Store<f64>,
    par: &Store<T>,
    pop: &Population<T>,
    start_year: i32,
) -> (Vec<T>, Vec<T>, [T; FLEET]) {
    let ctl = data.get("index_ctl");
    let index_month = data.get("index_n");
    let observations = data.get("index_obs");
    let obsvec = data.get("obsvec");
    let obsvec_idx = data.get("index_obsvec_idx");
    let units = data.get("flt_units");
    let kinds = data.get("flt_type");
    let weight = data.get("weight_obs");
    let weight_index = data.get("flt_wt_index");
    let q_method = data.get("est_index_q");
    let index_family = data.get("index_ll_type");
    let estimated_q = par.get("index_log_q");
    let q_dev = par.get("index_q_dev");
    let rows = ctl.dims[0];
    let mut prediction = Vec::with_capacity(rows);
    let mut log_q_sum = [T::c(0.0); FLEET];
    let mut log_q_weight = [0.0; FLEET];
    let mut index_sum = [0.0; FLEET];
    let mut prediction_sum = [T::c(0.0); FLEET];

    for row in 0..rows {
        let f = fleet(ctl, row);
        let calendar_year = ctl.at(&[row, 2]);
        let y = year_index(calendar_year, start_year);
        assert!(y < YEAR && kinds.at(&[f]) == 2.0, "unexpected index year or fleet type");
        let month = index_month.at(&[row, 0]);
        let s = (0..AGE).fold(T::c(0.0), |sum, a| {
            let vulnerable = survey_at_age(pop, y, f, a, month);
            if units.at(&[f]) == 1.0 {
                sum + vulnerable * T::c(weight.at(&[weight_index.at(&[f]) as usize, 0, a, y]))
            } else {
                sum + vulnerable
            }
        });
        prediction.push(s);
        if calendar_year > 0.0 {
            let obs = observations.at(&[row, 0]);
            match q_method.at(&[f]) as i32 {
                3 => {
                    let sd = observations.at(&[row, 1]);
                    let w = 1.0 / (sd * sd);
                    log_q_sum[f] = log_q_sum[f] + (T::c(obs) / s).ln() * T::c(w);
                    log_q_weight[f] += w;
                }
                7 => {
                    prediction_sum[f] = prediction_sum[f] + s;
                    index_sum[f] += obs;
                }
                1 => {}
                code => panic!("unsupported index q method {code}"),
            }
        }
    }

    let mut q = Vec::with_capacity(FLEET * YEAR);
    for y in 0..YEAR {
        for f in 0..FLEET {
            q.push(match q_method.at(&[f]) as i32 {
                1 => (estimated_q.at(&[f]) + q_dev.at(&[f, y])).exp(),
                // Native report has undefined analytical catchability for
                // unused BTS_1, which has no observations or compositions.
                3 if log_q_weight[f] == 0.0 => T::c(f64::NAN),
                3 => (log_q_sum[f] / T::c(log_q_weight[f])).exp(),
                7 => T::c(index_sum[f]) / prediction_sum[f],
                code => panic!("unsupported fleet q method {code}"),
            });
        }
    }

    let mut nll = [T::c(0.0); FLEET];
    let mut residuals = Vec::new();
    for (row, pred) in prediction.iter_mut().enumerate() {
        let f = fleet(ctl, row);
        let calendar_year = ctl.at(&[row, 2]);
        let y = year_index(calendar_year, start_year);
        *pred = q[y * FLEET + f] * *pred;
        let observation = observations.at(&[row, 0]);
        if calendar_year <= 0.0 || observation <= 0.0 {
            continue;
        }
        let sd = observations.at(&[row, 1]);
        match index_family.at(&[f]) as i32 {
            0 => {
                let pos = obsvec_idx.at(&[row]) as isize;
                if pos >= 0 {
                    nll[f] = nll[f] + normal_nll(obsvec.at(&[pos as usize]), pred.ln(), sd);
                }
            }
            1 => {
                assert_eq!(f, 2, "only the BTS uses the selected covariance");
                residuals.push(T::c(observation) - *pred);
            }
            3 => nll[f] = nll[f] + normal_nll(observation, *pred, sd),
            code => panic!("unsupported index likelihood {code}"),
        }
    }
    nll[2] = bts_nll(data.get("index_cov_mat_bts"), &residuals);
    (prediction, q, nll)
}

fn catches<T: Scalar>(
    data: &Store<f64>,
    pop: &Population<T>,
    start_year: i32,
) -> (Vec<T>, [T; FLEET]) {
    let ctl = data.get("catch_ctl");
    let observations = data.get("catch_obs");
    let obsvec = data.get("obsvec");
    let obsvec_idx = data.get("catch_obsvec_idx");
    let units = data.get("flt_units");
    let weight = data.get("weight_obs");
    let weight_index = data.get("flt_wt_index");
    let mut prediction = vec![T::c(0.0); ctl.dims[0]];
    let mut nll = [T::c(0.0); FLEET];
    for (row, pred) in prediction.iter_mut().enumerate() {
        let f = fleet(ctl, row);
        let calendar_year = ctl.at(&[row, 2]);
        let y = year_index(calendar_year, start_year);
        // The native reports pad catch through 2050. Forecasting is off.
        if y >= YEAR {
            continue;
        }
        *pred = (0..AGE).fold(T::c(0.0), |sum, a| {
            let n = catch_at_age(pop, y, f, a);
            if units.at(&[f]) == 1.0 {
                sum + n * T::c(weight.at(&[weight_index.at(&[f]) as usize, 0, a, y]))
            } else {
                sum + n
            }
        });
        let pos = obsvec_idx.at(&[row]) as isize;
        if calendar_year > 0.0 && observations.at(&[row, 0]) > 0.0 && pos >= 0 {
            nll[f] = nll[f] + normal_nll(obsvec.at(&[pos as usize]), pred.ln(), observations.at(&[row, 1]));
        }
    }
    (prediction, nll)
}

fn compositions<T: Scalar>(
    data: &Store<f64>,
    par: &Store<T>,
    pop: &Population<T>,
    q: &[T],
    start_year: i32,
) -> (Vec<T>, Vec<T>, [T; FLEET]) {
    let ctl = data.get("comp_ctl");
    let sample = data.get("comp_n");
    let observed = data.get("comp_obs");
    let aging = data.get("age_error");
    let aging_index = data.get("flt_ageing_error_index");
    let kinds = data.get("flt_type");
    let offset = data.get("comp_offset").values[0];
    let weights = par.get("comp_weights");
    let mut raw = Vec::with_capacity(ctl.dims[0] * AGE);
    let mut proportion = Vec::with_capacity(ctl.dims[0] * AGE);
    let mut nll = [T::c(0.0); FLEET];
    for row in 0..ctl.dims[0] {
        let f = fleet(ctl, row);
        let calendar_year = ctl.at(&[row, 4]);
        let y = year_index(calendar_year, start_year);
        let month = sample.at(&[row, 0]);
        let n = sample.at(&[row, 1]);
        let true_age: [T; AGE] = std::array::from_fn(|age| {
            if kinds.at(&[f]) == 1.0 {
                catch_at_age(pop, y, f, age)
            } else {
                survey_at_age(pop, y, f, age, month) * q[y * FLEET + f]
            }
        });
        raw.extend(true_age);
        let matrix = aging_index.at(&[f]) as usize;
        let observed_age: [T; AGE] = std::array::from_fn(|age| {
            true_age.iter().enumerate().fold(T::c(0.0), |sum, (a, &v)| {
                let probability = aging.at(&[matrix, a, age]);
                if probability == 0.0 { sum } else { sum + v * T::c(probability) }
            })
        });
        let total = observed_age.iter().copied().fold(T::c(0.0), |sum, value| sum + value);
        let epsilon = T::c(0.001);
        // Same smooth positive denominator as ceattle.cpp uses for age/length
        // compositions. The penalty produced by the native helper is discarded.
        let denominator = if total.ge(epsilon) {
            total
        } else {
            epsilon / (T::c(2.0) - total / epsilon)
        };
        for (a, value) in observed_age.into_iter().enumerate() {
            let pred = value / denominator;
            proportion.push(pred);
            if calendar_year > 0.0 && n > 0.0 && kinds.at(&[f]) > 0.0 {
                let obs = observed.at(&[row, a]) + offset;
                // The selected AFSC composition objective uses the observed
                // proportions as a normalizing reference, without a factorial
                // constant or rescaling after adding the offset.
                nll[f] = nll[f] - weights.at(&[f]) * T::c(n) * T::c(obs)
                    * ((pred + T::c(offset)) / T::c(obs)).ln();
            }
        }
    }
    (raw, proportion, nll)
}

pub(crate) fn evaluate<T: Scalar>(
    data: &Store<f64>,
    par: &Store<T>,
    pop: &Population<T>,
) -> Observations<T> {
    let start_year = data.get("styr").values[0] as i32;
    let (index, index_q, index_nll) = survey_indices(data, par, pop, start_year);
    let (catch, catch_nll) = catches(data, pop, start_year);
    let (age, composition, age_nll) = compositions(data, par, pop, &index_q, start_year);
    Observations { catch, index, age, composition, index_q, catch_nll, index_nll, age_nll }
}
