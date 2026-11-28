//! Takahashi selected inversion on the filled lower Cholesky pattern.

#[cfg(target_os = "macos")]
mod supernodes;

/// Sum the diagonal of `(L Lᵀ)⁻¹` using the filled CSC columns of `L`.
pub(super) fn inverse_trace(offsets: &[usize], rows: &[usize], factor: &[f64]) -> f64 {
    let selected = selected_inverse(offsets, rows, factor);
    offsets[..offsets.len() - 1].iter().map(|&start| selected[start]).sum()
}

pub(super) fn selected_inverse(offsets: &[usize], rows: &[usize], factor: &[f64]) -> Vec<f64> {
    debug_assert_eq!(offsets.last(), Some(&rows.len()));
    debug_assert_eq!(rows.len(), factor.len());
    #[cfg(target_os = "macos")]
    {
        supernodes::selected_inverse(offsets, rows, factor)
    }
    #[cfg(not(target_os = "macos"))]
    {
        selected_inverse_by_column(offsets, rows, factor)
    }
}

#[cfg(any(not(target_os = "macos"), test))]
fn selected_inverse_by_column(offsets: &[usize], rows: &[usize], factor: &[f64]) -> Vec<f64> {
    let mut selected = vec![0.0; rows.len()];
    let mut weighted = Vec::new();
    for i in (0..offsets.len() - 1).rev() {
        scalar_column(i, offsets, rows, factor, &mut selected, &mut weighted);
    }
    selected
}

fn scalar_column(
    i: usize, offsets: &[usize], rows: &[usize], factor: &[f64], selected: &mut [f64],
    weighted: &mut Vec<f64>,
) {
    let start = offsets[i];
    let tail = start + 1..offsets[i + 1];
    debug_assert_eq!(rows[start], i);
    let neighbor_rows = &rows[tail.clone()];
    let column = &factor[tail.clone()];
    let reciprocal = 1.0 / factor[start];
    weighted.resize(column.len(), 0.0);
    weighted.fill(0.0);

    // If R is the set of rows below the diagonal in column i, the
    // Takahashi update is Z[R,i] = -Z[R,R] L[R,i] / L[i,i]. R is a
    // clique in the filled pattern, and all of Z[R,R] is available.
    for (j, (&row, &coefficient)) in neighbor_rows.iter().zip(column).enumerate() {
        let diagonal = offsets[row];
        let source = diagonal + 1..offsets[row + 1];
        let source_rows = &rows[source.clone()];
        let source_values = &selected[source];
        let mut source_position = 0;
        let mut value = weighted[j] + selected[diagonal] * coefficient;

        // The required rows form an ordered subsequence of the source.
        // Once their cursors agree, use a slice for a run of matches.
        let required = &neighbor_rows[j + 1..];
        let coefficients = &column[j + 1..];
        let updates = &mut weighted[j + 1..];
        let mut target = 0;
        while target < required.len() {
            let row = required[target];
            while source_rows[source_position] < row {
                source_position += 1;
            }
            debug_assert_eq!(source_rows[source_position], row);
            let count = aligned_run(&source_rows[source_position..], &required[target..]);
            let entries = &source_values[source_position..source_position + count];
            let end = target + count;
            value = accumulate_run(value, entries, &coefficients[target..end], &mut updates[target..end], coefficient);
            source_position += count;
            target = end;
        }
        weighted[j] = value;
    }

    let mut diagonal_correction = 0.0;
    for ((entry, &coefficient), &value) in selected[tail].iter_mut().zip(column).zip(&*weighted) {
        *entry = -reciprocal * value;
        diagonal_correction += coefficient * *entry;
    }
    selected[start] = reciprocal * (reciprocal - diagonal_correction);
}

fn accumulate_run(
    mut dot: f64, entries: &[f64], coefficients: &[f64], updates: &mut [f64], coefficient: f64,
) -> f64 {
    const LANES: usize = 4;
    let vector_end = if entries.len() >= 2 * LANES { entries.len() / LANES * LANES } else { 0 };
    if vector_end > 0 {
        // Independent sums let the compiler use vector instructions for
        // both halves of the symmetric matrix-vector update.
        let mut sums = [0.0; LANES];
        for ((entry, factor), update) in entries[..vector_end].chunks_exact(LANES)
            .zip(coefficients[..vector_end].chunks_exact(LANES))
            .zip(updates[..vector_end].chunks_exact_mut(LANES))
        {
            for lane in 0..LANES {
                sums[lane] += entry[lane] * factor[lane];
                update[lane] += entry[lane] * coefficient;
            }
        }
        dot += (sums[0] + sums[1]) + (sums[2] + sums[3]);
    }
    for ((&entry, &later_coefficient), later_value) in entries[vector_end..].iter()
        .zip(&coefficients[vector_end..]).zip(&mut updates[vector_end..])
    {
        dot += entry * later_coefficient;
        *later_value += entry * coefficient;
    }
    dot
}

fn aligned_run(source: &[usize], required: &[usize]) -> usize {
    const MIN_RUN: usize = 8;
    let len = required.len();
    if source[len - 1] == required[len - 1] {
        return len;
    }
    if len <= MIN_RUN || source[MIN_RUN - 1] != required[MIN_RUN - 1] {
        return 1;
    }

    // If the rows at an offset match, every intervening row matches too.
    // After the source has an extra row, the cursors cannot align again at
    // the same offset. Find the end of the aligned prefix by bisection.
    let mut low = MIN_RUN;
    let mut high = len - 1;
    while low < high {
        let middle = low + (high - low + 1) / 2;
        if source[middle - 1] == required[middle - 1] {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    low
}

#[cfg(test)]
mod tests {
    use super::{aligned_run, inverse_trace, selected_inverse};

    #[test]
    fn matches_dense_triangular_solves_on_irregular_fill() {
        // Column zero's neighbors omit rows three and five, which occur in
        // column two. The filled pattern also contains a numeric zero.
        let columns: &[&[(usize, f64)]] = &[
            &[(0, 2.0), (2, 0.1), (4, -0.3), (6, 0.2)],
            &[(1, 1.8), (3, 0.2), (5, -0.2)],
            &[(2, 1.6), (3, 0.3), (4, -0.1), (5, 0.1), (6, 0.0)],
            &[(3, 1.4), (4, 0.2), (5, -0.2), (6, 0.1)],
            &[(4, 1.2), (5, -0.3), (6, 0.3)],
            &[(5, 1.7), (6, 0.1)],
            &[(6, 1.9)],
        ];
        let n = columns.len();
        let mut offsets = vec![0];
        let mut rows = Vec::new();
        let mut factor = Vec::new();
        let mut dense = vec![vec![0.0; n]; n];
        for (j, column) in columns.iter().enumerate() {
            for &(row, value) in *column {
                rows.push(row);
                factor.push(value);
                dense[row][j] = value;
            }
            offsets.push(rows.len());
        }

        let actual = selected_inverse(&offsets, &rows, &factor);
        let mut expected_trace = 0.0;
        for (j, column) in columns.iter().enumerate() {
            let mut rhs = vec![0.0; n];
            rhs[j] = 1.0;
            for i in 0..n {
                let row = &dense[i];
                let lower: f64 = row[..i].iter().zip(&rhs[..i]).map(|(a, b)| a * b).sum();
                rhs[i] = (rhs[i] - lower) / row[i];
            }
            for i in (0..n).rev() {
                let above: f64 = (i + 1..n).map(|k| dense[k][i] * rhs[k]).sum();
                rhs[i] = (rhs[i] - above) / dense[i][i];
            }
            for ((row, _), computed) in column.iter().zip(&actual[offsets[j]..offsets[j + 1]]) {
                assert!((rhs[*row] - computed).abs() < 1e-14, "entry ({row}, {j})");
            }
            expected_trace += rhs[j];
        }
        assert!((inverse_trace(&offsets, &rows, &factor) - expected_trace).abs() < 1e-14);
    }

    #[test]
    fn aligned_runs_follow_offsets_even_when_row_numbers_have_gaps() {
        let source: Vec<_> = (0..20).map(|i| 2 * i).collect();
        let required: Vec<_> = source.iter().copied().filter(|&row| row != 18).collect();
        assert_eq!(aligned_run(&source, &required), 9);
        assert_eq!(aligned_run(&source[10..], &required[9..]), 10);
        assert_eq!(aligned_run(&source[..5], &source[..5]), 5);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn packed_blocks_and_scalar_columns_agree_on_selected_entries() {
        // Two dense diagonal blocks. The first reaches a subset of the
        // second block's rows. Column eight uses the scalar update.
        let n = 20;
        let mut offsets = vec![0];
        let mut rows = Vec::new();
        let mut factor = Vec::new();
        for column in 0..n {
            let start = rows.len();
            if column < 8 {
                rows.extend(column..8);
                rows.extend([10, 12, 13, 17, 19]);
            } else if column == 8 {
                rows.extend([8, 9]);
            } else {
                rows.extend(column..n);
            }
            factor.extend(rows[start..].iter().map(|&row| {
                if row == column { 1.5 + row as f64 * 0.03 }
                else { ((row + column) % 7) as f64 * 0.03 - 0.09 }
            }));
            offsets.push(rows.len());
        }
        let packed = selected_inverse(&offsets, &rows, &factor);
        let by_column = super::selected_inverse_by_column(&offsets, &rows, &factor);
        for (a, b) in packed.iter().zip(by_column) {
            assert!((a - b).abs() < 1e-14);
        }
    }
}
