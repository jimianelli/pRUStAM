use crate::{Scalar, AGE, FLEET, PARAMETERS, YEAR};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Clone)]
pub(crate) struct Array<T> {
    pub(crate) dims: Vec<usize>,
    pub(crate) values: Vec<T>,
}

impl<T: Copy> Array<T> {
    pub(crate) fn at(&self, indices: &[usize]) -> T {
        assert_eq!(indices.len(), self.dims.len(), "array rank mismatch");
        let mut stride = 1;
        let mut position = 0;
        for (&index, &extent) in indices.iter().zip(&self.dims) {
            assert!(index < extent, "array subscript {index} exceeds {extent}");
            position += index * stride;
            stride *= extent;
        }
        self.values[position]
    }
}

pub(crate) struct Store<T>(BTreeMap<String, Array<T>>);

impl<T> Store<T> {
    pub(crate) fn get(&self, key: &str) -> &Array<T> {
        self.0.get(key).unwrap_or_else(|| panic!("snapshot is missing {key}"))
    }

    pub(crate) fn find(&self, key: &str) -> Option<&Array<T>> {
        self.0.get(key)
    }
}

pub struct Fixture {
    pub(crate) data: Store<f64>,
    pub(crate) params: Store<f64>,
    pub(crate) maps: Store<usize>,
    pub(crate) reports: Store<f64>,
    pub(crate) fit: Store<f64>,
}

impl Fixture {
    pub fn read(path: impl AsRef<Path>) -> Result<Self, String> {
        let reader = BufReader::new(std::fs::File::open(path).map_err(|err| err.to_string())?);
        let mut data = BTreeMap::new();
        let mut params = BTreeMap::new();
        let mut maps = BTreeMap::new();
        let mut reports = BTreeMap::new();
        let mut fit = BTreeMap::new();
        for (row, result) in reader.lines().enumerate() {
            let line = result.map_err(|err| err.to_string())?;
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let mut fields = line.splitn(3, '\t');
            let key = fields.next().unwrap();
            let Some((group, name)) = key.split_once('.') else {
                return Err(format!("Line {} has an invalid field name", row + 1));
            };
            let dims: Vec<usize> = fields.next().ok_or("missing dimensions")?
                .split(',').map(str::parse).collect::<Result<_, _>>()
                .map_err(|_| format!("invalid dimensions for {key}"))?;
            let values = fields.next().ok_or("missing values field")?;
            let length = dims.iter().try_fold(1_usize, |n, &d| n.checked_mul(d))
                .ok_or_else(|| format!("dimensions overflow for {key}"))?;
            if group == "map" {
                let values: Vec<usize> = values.split_whitespace().map(str::parse)
                    .collect::<Result<_, _>>()
                    .map_err(|_| format!("invalid parameter map for {key}"))?;
                if values.len() != length || values.iter().any(|&j| j > PARAMETERS)
                    || maps.insert(name.to_owned(), Array { dims, values }).is_some()
                {
                    return Err(format!("invalid map length, index, or repeated key: {key}"));
                }
            } else {
                let values: Vec<f64> = values.split_whitespace().map(str::parse)
                    .collect::<Result<_, _>>()
                    .map_err(|_| format!("invalid number for {key}"))?;
                let store = match group {
                    "data" => &mut data,
                    "param" => &mut params,
                    "report" => &mut reports,
                    "fit" => &mut fit,
                    _ => return Err(format!("invalid snapshot field {key}")),
                };
                if values.len() != length
                    || store.insert(name.to_owned(), Array { dims, values }).is_some()
                {
                    return Err(format!("invalid value count or repeated key: {key}"));
                }
            }
        }
        let fixture = Self {
            data: Store(data), params: Store(params), maps: Store(maps),
            reports: Store(reports), fit: Store(fit),
        };
        fixture.check()?;
        Ok(fixture)
    }

    fn check(&self) -> Result<(), String> {
        // Reject snapshots that would require a different model branch.
        for (name, expected) in [
            ("styr", 1964.), ("endyr", 2026.), ("nages", AGE as f64),
            ("nsex", 1.), ("nspp", 1.), ("minage", 1.),
            ("forecast", 0.), ("estimateMode", 0.), ("msmMode", 0.),
            ("srr_fun", 0.), ("srr_pred_fun", 0.), ("initMode", 2.),
            ("estDynamics", 0.), ("growth_model", 0.), ("mat_len_use", 0.),
            ("bias_adjust_obs", 0.), ("bias_adjust_proc", 0.),
            ("M1_model", 0.), ("M1_re", 0.), ("M1_use_prior", 0.), ("HCR", 0.),
            ("random_rec", 0.), ("random_sel", 0.), ("random_q", 0.), ("osa_mode", 0.),
        ] {
            if self.data.find(name).map(|x| x.values.as_slice()) != Some(&[expected]) {
                return Err(format!("unsupported Model 26.0 control {name}"));
            }
        }
        for (name, expected) in [
            ("flt_type", [1., 2., 2., 2., 0., 2., 2.]),
            ("flt_sel_type", [9., 9., 11., 9., 0., 0., 9.]),
            ("index_ll_type", [0., 3., 1., 0., 0., 0., 3.]),
            ("est_index_q", [1., 1., 7., 1., 3., 3., 1.]),
            ("comp_ll_type", [-1.; FLEET]),
            ("comp_accum_young", [1.; FLEET]),
            ("comp_accum_old", [0.; FLEET]),
            ("index_varying_q", [0.; FLEET]),
            ("est_sigma_index", [0.; FLEET]),
        ] {
            if self.data.find(name).map(|x| x.values.as_slice()) != Some(&expected) {
                return Err(format!("unsupported Model 26.0 fleet control {name}"));
            }
        }
        if !self.data.get("linkage_process").values.is_empty()
            || self.data.get("est_sigma_fsh").values[0] != 0.0
            || self.params.get("log_F").dims.as_slice() != [FLEET, YEAR]
            || self.fit.get("par").values.len() != PARAMETERS
        {
            return Err("snapshot does not match the selected hindcast design".to_owned());
        }
        let mut found = [false; PARAMETERS];
        let p = self.parameters();
        for (name, array) in &self.params.0 {
            if let Some(map) = self.maps.find(name) {
                if map.dims != array.dims {
                    return Err(format!("parameter map shape differs for {name}"));
                }
                for (&index, &value) in map.values.iter().zip(&array.values) {
                    if index != 0 {
                        if (value - p[index - 1]).abs() > 1e-9 || !value.is_finite() {
                            return Err(format!("parameter map fails to reproduce {name}"));
                        }
                        found[index - 1] = true;
                    }
                }
            }
        }
        if !found.into_iter().all(|seen| seen) {
            return Err("snapshot does not map every active parameter".to_owned());
        }
        Ok(())
    }

    pub fn parameters(&self) -> &[f64] {
        &self.fit.get("par").values
    }

    pub(crate) fn mapped<T: Scalar>(&self, p: &[T]) -> Store<T> {
        assert_eq!(p.len(), PARAMETERS, "wrong Model 26.0 parameter count");
        Store(self.params.0.iter().map(|(name, array)| {
            let map = self.maps.find(name);
            let values = array.values.iter().enumerate().map(|(i, &value)| {
                let index = map.map_or(0, |m| m.values[i]);
                if index == 0 { T::c(value) } else { p[index - 1] }
            }).collect();
            (name.clone(), Array { dims: array.dims.clone(), values })
        }).collect())
    }
}
