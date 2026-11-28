use crate::{Scalar, Store, AGE, FLEET, YEAR};

pub(crate) struct Population<T> {
    pub(crate) numbers: Vec<T>,
    pub(crate) z: Vec<T>,
    pub(crate) fishing: Vec<T>,
    pub(crate) selectivity: Vec<T>,
    pub(crate) recruitment: Vec<T>,
    pub(crate) ssb: Vec<T>,
    pub(crate) biomass: Vec<T>,
    pub(crate) natural_mortality: Vec<T>,
    pub(crate) floor_penalty: T,
}

pub(crate) fn evaluate<T: Scalar>(
    data: &Store<f64>,
    par: &Store<T>,
    selectivity: Vec<T>,
) -> Population<T> {
    let mut result = Population {
        numbers: vec![T::c(0.0); YEAR * AGE],
        z: vec![T::c(0.0); YEAR * AGE],
        fishing: vec![T::c(0.0); YEAR * FLEET * AGE],
        selectivity,
        recruitment: vec![T::c(0.0); YEAR],
        ssb: vec![T::c(0.0); YEAR],
        biomass: vec![T::c(0.0); YEAR],
        natural_mortality: vec![T::c(0.0); YEAR * AGE],
        floor_penalty: T::c(0.0),
    };
    let log_m = par.get("log_M1");
    let log_m_dev = par.get("log_M1_dev");
    let log_f = par.get("log_F");
    let fleet_type = data.get("flt_type");
    let weights = data.get("weight_obs");
    let w_pop = data.get("pop_wt_index").values[0] as usize - 1;
    let w_spawn = data.get("ssb_wt_index").values[0] as usize - 1;
    let maturity = data.get("maturity");
    let sex_ratio = data.get("sex_ratio");
    let spawn_fraction = data.get("spawn_month").values[0] / 12.0;
    let mean_rec = par.get("rec_pars").at(&[0, 0]).exp();
    let rec_dev = par.get("rec_dev");
    let init_dev = par.get("init_dev");

    for year in 0..YEAR {
        for age in 0..AGE {
            let cell = year * AGE + age;
            let m = (log_m.at(&[0, 0, age]) + log_m_dev.at(&[0, 0, age, year])).exp();
            result.natural_mortality[cell] = m;
            let mut total_f = T::c(0.0);
            for fleet in 0..FLEET {
                if fleet_type.at(&[fleet]) == 1.0 {
                    let offset = (year * FLEET + fleet) * AGE + age;
                    let f = result.selectivity[offset] * log_f.at(&[fleet, year]).exp();
                    result.fishing[offset] = f;
                    total_f = total_f + f;
                }
            }
            result.z[cell] = m + total_f;
        }
    }

    let mut cumulative_m = T::c(0.0);
    for year in 0..YEAR {
        let start = year * AGE;
        let recruits = mean_rec * rec_dev.at(&[0, year]).exp();
        result.recruitment[year] = recruits;
        for age in 0..AGE {
            let cell = start + age;
            let oldest = age == AGE - 1;
            let mut number = if age == 0 {
                recruits
            } else if year == 0 {
                // NonEquilibrium: age-specific departures from the F=0
                // equilibrium. At equilibrium the plus group accumulates.
                cumulative_m = cumulative_m + result.natural_mortality[age - 1];
                let initial = mean_rec * (init_dev.at(&[0, age - 1]) - cumulative_m).exp();
                if oldest {
                    initial / (T::c(1.0) - (-result.natural_mortality[age]).exp())
                } else {
                    initial
                }
            } else {
                let prior = cell - AGE - 1;
                let arriving = result.numbers[prior] * (-result.z[prior]).exp();
                if oldest {
                    arriving + result.numbers[prior + 1] * (-result.z[prior + 1]).exp()
                } else {
                    arriving
                }
            };
            if year > 0 && number.lt(T::c(0.001)) {
                let shortfall = number - T::c(0.001);
                result.floor_penalty = result.floor_penalty + T::c(0.01) * shortfall * shortfall;
                number = T::c(0.001) / (T::c(2.0) - number / T::c(0.001));
            }
            result.numbers[cell] = number;
            let pop_weight = weights.at(&[w_pop, 0, age, year]);
            let mature_females = maturity.at(&[0, age]) * sex_ratio.at(&[0, age]);
            let spawning_weight = weights.at(&[w_spawn, 0, age, year]) * mature_females;
            result.biomass[year] = result.biomass[year] + number * T::c(pop_weight);
            result.ssb[year] = result.ssb[year]
                + number * (-result.z[cell] * T::c(spawn_fraction)).exp() * T::c(spawning_weight);
        }
    }
    result
}
