//! Sparse Cholesky of a fixed symmetric pattern, in elimination order.

#[cfg(target_os = "macos")]
mod supernodes;

/// The suffix of a preceding column starting at its entry in the row
/// of the current pivot. This suffix contributes to the current column.
#[derive(Clone, Copy)]
struct Contribution {
    start: usize,
    first_run: usize,
}

/// A span of a filled column, split out when consecutive rows allow a
/// vector update of the factor workspace without indirect indexing.
#[derive(Clone, Copy)]
struct RowRun {
    end: usize,
    column_end: usize,
    consecutive: bool,
}

pub(super) struct Symbolic {
    // The filled lower CSC pattern. Every column starts with its diagonal.
    pub(super) offsets: Vec<usize>,
    pub(super) rows: Vec<usize>,
    original: Vec<Vec<(usize, f64)>>,
    contributors: Vec<Vec<Contribution>>,
    runs: Vec<RowRun>,
    #[cfg(target_os = "macos")]
    supernodes: Option<supernodes::Plan>,
}

impl Symbolic {
    /// Analyze sorted lower-triangular columns in elimination order. The
    /// original matrix and structural fill are reused across numeric fits.
    pub(super) fn analyze(columns: &[Vec<(usize, f64)>]) -> Option<Self> {
        let n = columns.len();
        if n == 0 {
            return None;
        }
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut rows = Vec::<usize>::new();
        let mut contributors = vec![Vec::<Contribution>::new(); n];
        let mut runs = Vec::<RowRun>::new();
        let mut mark = vec![n; n];
        let mut pattern = Vec::new();

        for (column, original) in columns.iter().enumerate() {
            if original.first()?.0 != column
                || original.windows(2).any(|pair| pair[0].0 >= pair[1].0)
                || original.iter().any(|&(row, value)| row >= n || !value.is_finite())
            {
                return None;
            }
            pattern.clear();
            for &(row, _) in original {
                mark[row] = column;
                pattern.push(row);
            }
            // A preceding column that reaches this pivot connects it to
            // every later row in that column, whether or not a numeric
            // value eventually cancels to zero.
            for &Contribution { start, first_run } in &contributors[column] {
                let end = runs[first_run].column_end;
                for &row in &rows[start..end] {
                    if mark[row] != column {
                        mark[row] = column;
                        pattern.push(row);
                    }
                }
            }
            pattern.sort_unstable();
            let start = rows.len();
            rows.extend_from_slice(&pattern);
            let end = rows.len();
            let mut first_run = runs.len();
            record_runs(&pattern, start, &mut runs);
            for (position, &row) in pattern.iter().enumerate().skip(1) {
                let entry = start + position;
                if entry == runs[first_run].end {
                    first_run += 1;
                }
                contributors[row].push(Contribution { start: entry, first_run });
            }
            offsets.push(end);
        }

        #[cfg(target_os = "macos")]
        let supernodes = supernodes::Plan::new(&offsets, &rows);
        Some(Self {
            offsets, rows, original: columns.to_vec(), contributors, runs,
            #[cfg(target_os = "macos")]
            supernodes,
        })
    }

    /// Compute the numeric factor of `scale * original + diagonal * I`.
    pub(super) fn factor(&self, scale: f64, diagonal: f64) -> Option<Vec<f64>> {
        self.factor_with(scale, |_| diagonal, |_, _, value| value)
    }

    /// Update the original entries within their existing symbolic pattern.
    pub(super) fn factor_with(
        &self,
        scale: f64,
        diagonal: impl Fn(usize) -> f64,
        update: impl Fn(usize, usize, f64) -> f64,
    ) -> Option<Vec<f64>> {
        if !scale.is_finite() {
            return None;
        }
        #[cfg(target_os = "macos")]
        if let Some(plan) = &self.supernodes {
            return plan.factor(self, scale, &diagonal, &update);
        }
        self.factor_by_column(scale, &diagonal, &update)
    }

    fn factor_by_column(
        &self, scale: f64, diagonal: &impl Fn(usize) -> f64,
        update: &impl Fn(usize, usize, f64) -> f64,
    ) -> Option<Vec<f64>> {
        let mut factor = vec![0.0; self.rows.len()];
        let mut work = vec![0.0; self.original.len()];
        for column in 0..self.original.len() {
            self.factor_scalar_column(column, scale, diagonal, update, &mut factor, &mut work)?;
        }
        Some(factor)
    }

    fn factor_scalar_column(
        &self, column: usize, scale: f64, diagonal: &impl Fn(usize) -> f64,
        update: &impl Fn(usize, usize, f64) -> f64, factor: &mut [f64], work: &mut [f64],
    ) -> Option<()> {
        for &(row, value) in &self.original[column] {
            work[row] = scale * update(row, column, value);
        }
        work[column] += diagonal(column);
        for &Contribution { start, first_run } in &self.contributors[column] {
            let multiplier = factor[start];
            let mut from = start;
            for &run in &self.runs[first_run..] {
                let values = &factor[from..run.end];
                if run.consecutive {
                    let first_row = self.rows[from];
                    for (entry, &value) in work[first_row..first_row + values.len()].iter_mut().zip(values) {
                        *entry -= multiplier * value;
                    }
                } else {
                    for (&row, &value) in self.rows[from..run.end].iter().zip(values) {
                        work[row] -= multiplier * value;
                    }
                }
                if run.end == run.column_end {
                    break;
                }
                from = run.end;
            }
        }
        let pivot = work[column];
        if !pivot.is_finite() || pivot <= 0.0 {
            return None;
        }
        let start = self.offsets[column];
        let end = self.offsets[column + 1];
        let diag = pivot.sqrt();
        factor[start] = diag;
        work[column] = 0.0;
        for (&row, value) in self.rows[start + 1..end].iter().zip(&mut factor[start + 1..end]) {
            *value = work[row] / diag;
            work[row] = 0.0;
        }
        Some(())
    }

    /// Solve `L L' x = rhs` in elimination order.
    pub(super) fn solve_in_place(&self, factor: &[f64], rhs: &mut [f64]) {
        assert_eq!(factor.len(), self.rows.len());
        assert_eq!(rhs.len(), self.original.len());
        for (column, bounds) in self.offsets.windows(2).enumerate() {
            let (start, end) = (bounds[0], bounds[1]);
            let solved = rhs[column] / factor[start];
            rhs[column] = solved;
            for (&row, &value) in self.rows[start + 1..end].iter().zip(&factor[start + 1..end]) {
                rhs[row] -= value * solved;
            }
        }
        for (column, bounds) in self.offsets.windows(2).enumerate().rev() {
            let (start, end) = (bounds[0], bounds[1]);
            let dot: f64 = self.rows[start + 1..end].iter().zip(&factor[start + 1..end])
                .map(|(&row, &value)| value * rhs[row]).sum();
            rhs[column] = (rhs[column] - dot) / factor[start];
        }
    }

    pub(super) fn log_det(&self, factor: &[f64]) -> f64 {
        2.0 * self.offsets[..self.original.len()].iter().map(|&start| factor[start].ln()).sum::<f64>()
    }
}

fn record_runs(rows: &[usize], offset: usize, runs: &mut Vec<RowRun>) {
    // Keep short runs together so the scalar path needs few branches.
    const MIN_CONSECUTIVE_ROWS: usize = 16;
    let column_end = offset + rows.len();
    let mut scattered_start = 0;
    let mut next = 0;
    while next < rows.len() {
        let start = next;
        next += 1;
        while next < rows.len() && rows[next] == rows[next - 1] + 1 {
            next += 1;
        }
        if next - start >= MIN_CONSECUTIVE_ROWS {
            if scattered_start < start {
                runs.push(RowRun { end: offset + start, column_end, consecutive: false });
            }
            runs.push(RowRun { end: offset + next, column_end, consecutive: true });
            scattered_start = next;
        }
    }
    if scattered_start < rows.len() {
        runs.push(RowRun { end: column_end, column_end, consecutive: false });
    }
}

#[cfg(test)]
mod tests {
    use super::Symbolic;

    #[test]
    fn four_cycle_fill_and_scaled_shifted_factor() {
        let matrix = vec![
            vec![(0, 4.0), (1, -1.0), (3, -1.0)],
            vec![(1, 4.0), (2, -1.0)],
            vec![(2, 4.0), (3, -1.0)],
            vec![(3, 4.0)],
        ];
        let symbolic = Symbolic::analyze(&matrix).unwrap();
        assert_eq!(symbolic.offsets, [0, 3, 6, 8, 9]);
        assert_eq!(symbolic.rows, [0, 1, 3, 1, 2, 3, 2, 3, 3]);

        let factor = symbolic.factor(1.5, 2.0).unwrap();
        let expected_solution = [1.0, -2.0, 3.0, -4.0];
        let mut rhs = [17.0, -22.0, 33.0, -38.0];
        symbolic.solve_in_place(&factor, &mut rhs);
        for (actual, expected) in rhs.into_iter().zip(expected_solution) {
            assert!((actual - expected).abs() < 1e-12);
        }
        // The eigenvalues of the shifted four-cycle are 5, 8, 8, and 11.
        assert!((symbolic.log_det(&factor) - (5.0_f64 * 8.0 * 8.0 * 11.0).ln()).abs() < 1e-12);
        assert!(symbolic.factor(1.0, -3.0).is_none());
    }

    #[test]
    fn solves_with_mixed_consecutive_and_scattered_runs() {
        let size = 60;
        let edges = (1..=20).chain([30]).chain(34..=55).chain([59]);
        let mut matrix: Vec<_> = (0..size).map(|row| vec![(row, 4.0)]).collect();
        matrix[0].extend(edges.clone().map(|row| (row, -0.05)));
        let symbolic = Symbolic::analyze(&matrix).unwrap();
        assert!(symbolic.runs.iter().any(|run| run.consecutive));
        assert!(symbolic.runs.iter().any(|run| !run.consecutive));

        let scale = 1.2;
        let diagonal = 0.3;
        let factor = symbolic.factor(scale, diagonal).unwrap();
        let solution: Vec<_> = (0..size).map(|row| (row as f64 - 30.0) * 0.125).collect();
        let mut rhs: Vec<_> = solution.iter().map(|value| (4.0 * scale + diagonal) * value).collect();
        for row in edges {
            rhs[0] -= 0.05 * scale * solution[row];
            rhs[row] -= 0.05 * scale * solution[0];
        }
        symbolic.solve_in_place(&factor, &mut rhs);
        assert!(rhs.iter().zip(&solution).all(|(actual, expected)| (actual - expected).abs() < 1e-12));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn supernodes_match_column_factor_with_sparse_overlap_and_numeric_shifts() {
        // The first block reaches subsets of two later blocks in a large
        // enough panel for GEMM. Column 24 still uses the scalar update.
        let size = 76;
        let columns: Vec<_> = (0..size).map(|column| {
            let rows: Vec<_> = match column {
                0..=23 => (column..24).chain((25..48).step_by(2)).chain((49..76).step_by(2)).collect(),
                24 => vec![24],
                25..=47 => (column..48).chain((49..76).step_by(2)).collect(),
                _ => (column..size).collect(),
            };
            rows.into_iter().map(|row| {
                let value = if row == column { 4.0 } else { ((row + column) % 7) as f64 * 0.02 - 0.05 };
                (row, value)
            }).collect()
        }).collect();
        let symbolic = Symbolic::analyze(&columns).unwrap();
        assert!(symbolic.supernodes.is_some());

        let scale = 1.25;
        let shift = |column| 0.1 + column as f64 * 0.002;
        let update = |row, column, value| value + ((row + column) % 3) as f64 * 0.003;
        let expected = symbolic.factor_by_column(scale, &shift, &update).unwrap();
        let actual = symbolic.factor_with(scale, shift, update).unwrap();
        assert!(actual.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-12));

        let solution: Vec<_> = (0..size).map(|row| (row as f64 - 37.0) * 0.375).collect();
        let mut rhs: Vec<_> = solution.iter().enumerate().map(|(column, x)| shift(column) * x).collect();
        for (column, entries) in columns.iter().enumerate() {
            for &(row, value) in entries {
                let entry = scale * update(row, column, value);
                rhs[row] += entry * solution[column];
                if row != column {
                    rhs[column] += entry * solution[row];
                }
            }
        }
        symbolic.solve_in_place(&actual, &mut rhs);
        assert!(rhs.iter().zip(solution).all(|(a, b)| (a - b).abs() < 1e-12));
        assert!(symbolic.factor(1.0, -4.1).is_none());
        assert!(symbolic.factor_with(1.0, |i| if i == 36 { f64::NAN } else { 0.0 }, |_, _, v| v).is_none());
    }
}
