//! Sparse precision for the squared SPDE stencil, in nested dissection order.
use super::{ordering, selected_inverse, sparse_factor::Symbolic, Grid};
use std::rc::Rc;

pub(super) struct SparsePrecision {
    grid: Grid,
    order: Vec<usize>,
    pattern: Rc<Symbolic>,
    precision_entries: usize,
}

impl SparsePrecision {
    pub(super) fn new(grid: Grid, area: f64, n: usize) -> Option<(Self, f64)> {
        let order = ordering::nested_dissection(grid.side);
        let mut position = vec![0; n];
        for (i, &node) in order.iter().enumerate() {
            position[node] = i;
        }

        let mut operator = vec![Vec::new(); n];
        let mut precision = vec![Vec::new(); n];
        for i in 0..n {
            let stencil = grid.stencil(i);
            for (index, &(j, a)) in stencil.iter().flatten().enumerate() {
                if j <= i {
                    add_to_lower(&mut operator, position[i], position[j], a);
                }
                for &(k, b) in stencil.iter().flatten().take(index + 1) {
                    add_to_lower(&mut precision, position[j], position[k], area * a * b);
                }
            }
        }
        for column in operator.iter_mut().chain(&mut precision) {
            column.sort_unstable_by_key(|&(row, _)| row);
        }

        // The prior precision is area * A'A. Factor A once to obtain its
        // log determinant without squaring the operator's condition number.
        let operator = Symbolic::analyze(&operator)?;
        let log_det = n as f64 * area.ln() + 2.0 * operator.log_det(&operator.factor(1.0, 0.0)?);
        let precision_entries = precision.iter().map(Vec::len).sum();
        let pattern = Rc::new(Symbolic::analyze(&precision)?);
        Some((Self { grid, order, pattern, precision_entries }, log_det))
    }

    pub(super) fn solve(&self, scale: f64, diagonal: f64, rhs: &mut [f64]) -> Option<SparseCholesky> {
        let factor = SparseCholesky {
            values: self.pattern.factor(scale, diagonal)?,
            pattern: Rc::clone(&self.pattern),
        };
        self.solve_factored(&factor, rhs);
        Some(factor)
    }

    pub(super) fn factor_shifted(
        &self,
        scale: f64,
        prior_diagonal_shift: f64,
        prior_adjacent_shift: f64,
        obs_diagonal: impl Fn(usize) -> f64,
    ) -> Option<SparseCholesky> {
        let side = self.grid.side;
        let values = self.pattern.factor_with(
            scale,
            |i| obs_diagonal(self.order[i]) + scale * prior_diagonal_shift,
            |i, j, value| {
                let (a, b) = (self.order[i], self.order[j]);
                let distance = a.abs_diff(b);
                let adjacent = distance == side || (distance == 1 && a / side == b / side);
                if adjacent { value + prior_adjacent_shift } else { value }
            },
        )?;
        Some(SparseCholesky { values, pattern: Rc::clone(&self.pattern) })
    }

    pub(super) fn solve_factored(&self, factor: &SparseCholesky, rhs: &mut [f64]) {
        let mut ordered: Vec<_> = self.order.iter().map(|&i| rhs[i]).collect();
        self.pattern.solve_in_place(&factor.values, &mut ordered);
        for (&i, value) in self.order.iter().zip(ordered) {
            rhs[i] = value;
        }
    }

    pub(super) fn nearest_entries(&self) -> Vec<usize> {
        let mut positions = vec![0; self.order.len()];
        for (position, &i) in self.order.iter().enumerate() {
            positions[i] = position;
        }
        let side = self.grid.side;
        let mut entries = Vec::with_capacity(2 * side * (side - 1));
        for i in 0..positions.len() {
            let right = (i % side + 1 < side).then(|| i + 1);
            let below = (i / side + 1 < side).then(|| i + side);
            for j in [right, below].into_iter().flatten() {
                let a = positions[i].min(positions[j]);
                let b = positions[i].max(positions[j]);
                let first = self.pattern.offsets[a];
                let column = &self.pattern.rows[first..self.pattern.offsets[a + 1]];
                // Every original stencil edge is in the filled pattern.
                entries.push(first + column.binary_search(&b).expect("missing stencil edge"));
            }
        }
        entries
    }

    pub(super) fn inverse_diagonal(&self, selected: &[f64]) -> Vec<f64> {
        let mut diagonal = vec![0.0; self.order.len()];
        for (position, &i) in self.order.iter().enumerate() {
            diagonal[i] = selected[self.pattern.offsets[position]];
        }
        diagonal
    }

    pub(super) fn innovation(&self, mode: &[f64]) -> f64 {
        (0..mode.len()).map(|i| {
            self.grid.stencil(i).into_iter().flatten()
                .map(|(j, coefficient)| coefficient * mode[j])
                .sum::<f64>().powi(2)
        }).sum()
    }

    pub(super) fn entry_counts(&self) -> [f64; 2] {
        [self.precision_entries as f64, self.pattern.rows.len() as f64]
    }
}

// Each original stencil column has a bounded number of entries. Accumulate
// repeated row products here before sorting each column for symbolic analysis.
fn add_to_lower(columns: &mut [Vec<(usize, f64)>], a: usize, b: usize, value: f64) {
    let column = &mut columns[a.min(b)];
    let row = a.max(b);
    match column.iter_mut().find(|(i, _)| *i == row) {
        Some((_, entry)) => *entry += value,
        None => column.push((row, value)),
    }
}

pub(super) struct SparseCholesky {
    pattern: Rc<Symbolic>,
    values: Vec<f64>,
}

impl SparseCholesky {
    pub(super) fn log_det(&self) -> f64 {
        self.pattern.log_det(&self.values)
    }

    pub(super) fn inverse_trace(&self) -> f64 {
        selected_inverse::inverse_trace(&self.pattern.offsets, &self.pattern.rows, &self.values)
    }

    pub(super) fn selected_inverse(&self) -> Vec<f64> {
        selected_inverse::selected_inverse(&self.pattern.offsets, &self.pattern.rows, &self.values)
    }
}
