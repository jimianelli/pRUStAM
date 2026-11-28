//! A fill-reducing ordering for the square SPDE grid.

use std::ops::Range;

// The operator is squared, so its stencil connects grid vertices up to two
// steps apart. Two grid lines separate regions with a gap of three steps.
const SEPARATOR_WIDTH: usize = 2;
const LEAF_SIDE: usize = 4;

/// Return the original row-major grid vertex at each ordered position.
pub(super) fn nested_dissection(side: usize) -> Vec<usize> {
    let mut order = Vec::with_capacity(side * side);
    order_region(side, 0..side, 0..side, &mut order);
    order
}

fn order_region(side: usize, rows: Range<usize>, cols: Range<usize>, order: &mut Vec<usize>) {
    if rows.len().max(cols.len()) <= LEAF_SIDE {
        // Sweep along the longer axis, visiting the shorter axis together.
        let row_major = cols.len() <= rows.len();
        append_rectangle(side, rows, cols, row_major, order);
    } else if cols.len() >= rows.len() {
        let separator_start = cols.start + (cols.len() - SEPARATOR_WIDTH) / 2;
        let separator_end = separator_start + SEPARATOR_WIDTH;
        order_region(side, rows.clone(), cols.start..separator_start, order);
        order_region(side, rows.clone(), separator_end..cols.end, order);
        append_rectangle(side, rows, separator_start..separator_end, true, order);
    } else {
        let separator_start = rows.start + (rows.len() - SEPARATOR_WIDTH) / 2;
        let separator_end = separator_start + SEPARATOR_WIDTH;
        order_region(side, rows.start..separator_start, cols.clone(), order);
        order_region(side, separator_end..rows.end, cols.clone(), order);
        append_rectangle(side, separator_start..separator_end, cols, false, order);
    }
}

fn append_rectangle(
    side: usize,
    rows: Range<usize>,
    cols: Range<usize>,
    row_major: bool,
    order: &mut Vec<usize>,
) {
    if row_major {
        for row in rows {
            for col in cols.clone() {
                order.push(row * side + col);
            }
        }
    } else {
        for col in cols {
            for row in rows.clone() {
                order.push(row * side + col);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::nested_dissection;

    #[test]
    fn ordering_visits_every_grid_vertex_once() {
        for side in [1, 2, 4, 5, 8, 11, 32, 100] {
            let mut order = nested_dissection(side);
            order.sort_unstable();
            assert_eq!(order, (0..side * side).collect::<Vec<_>>());
        }
    }

    #[test]
    fn top_level_separator_follows_the_two_interior_regions() {
        let side = 11;
        let order = nested_dissection(side);
        let (left, rest) = order.split_at(4 * side);
        let (right, separator) = rest.split_at(5 * side);
        assert!(left.iter().all(|vertex| vertex % side < 4));
        assert!(right.iter().all(|vertex| vertex % side >= 6));
        assert!(separator.iter().all(|vertex| (4..6).contains(&(vertex % side))));
    }
}
