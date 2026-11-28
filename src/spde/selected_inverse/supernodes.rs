//! Block Takahashi updates for consecutive columns with identical trailing rows.
use crate::spde::accelerate::{
    cblas_dgemm, cblas_dsymm, cblas_dsyrk, cblas_dtrsm, COLUMN_MAJOR, LEFT, LOWER_TRIANGLE,
    NON_UNIT_DIAGONAL, NO_TRANSPOSE, RIGHT, TRANSPOSE,
};
use std::ffi::c_int;
use std::ops::Range;

const MIN_BLOCK_WIDTH: usize = 8;
const MAX_BLOCK_DIMENSION: usize = 1024;

pub(super) fn selected_inverse(offsets: &[usize], rows: &[usize], factor: &[f64]) -> Vec<f64> {
    let mut selected = vec![0.0; rows.len()];
    let mut weighted = Vec::new();
    let mut workspace = DenseWorkspace::default();
    let mut end = offsets.len() - 1;
    while end > 0 {
        let mut start = end - 1;
        // Extending an exact supernode by one column is valid when removing
        // that column's diagonal leaves precisely the next column's pattern.
        while start > 0
            && rows[offsets[start - 1] + 1..offsets[start]] == rows[offsets[start]..offsets[start + 1]]
        {
            start -= 1;
        }
        let trailing_rows = &rows[offsets[end - 1] + 1..offsets[end]];
        if (MIN_BLOCK_WIDTH..=MAX_BLOCK_DIMENSION).contains(&(end - start))
            && trailing_rows.len() <= MAX_BLOCK_DIMENSION
        {
            workspace.update(start..end, trailing_rows, offsets, rows, factor, &mut selected);
        } else {
            for i in (start..end).rev() {
                super::scalar_column(i, offsets, rows, factor, &mut selected, &mut weighted);
            }
        }
        end = start;
    }
    selected
}

#[derive(Default)]
struct DenseWorkspace {
    factor_block: Vec<f64>,
    inverse_factor: Vec<f64>,
    multipliers: Vec<f64>,
    trailing_inverse: Vec<f64>,
    cross_inverse: Vec<f64>,
    diagonal_inverse: Vec<f64>,
}

impl DenseWorkspace {
    fn update(
        &mut self, block: Range<usize>, trailing_rows: &[usize], offsets: &[usize], rows: &[usize],
        factor: &[f64], selected: &mut [f64],
    ) {
        let b = block.len();
        let r = trailing_rows.len();
        self.factor_block.resize(b * b, 0.0);
        self.inverse_factor.resize(b * b, 0.0);
        self.inverse_factor.fill(0.0);
        self.multipliers.resize(r * b, 0.0);
        self.trailing_inverse.resize(r * r, 0.0);
        self.cross_inverse.resize(r * b, 0.0);
        self.diagonal_inverse.resize(b * b, 0.0);

        for (j, column) in block.clone().enumerate() {
            let start = offsets[column];
            let split = start + b - j;
            self.factor_block[j * b + j..(j + 1) * b].copy_from_slice(&factor[start..split]);
            self.inverse_factor[j * b + j] = 1.0;
            self.multipliers[j * r..(j + 1) * r].copy_from_slice(&factor[split..offsets[column + 1]]);
        }
        // The trailing rows form a clique and their selected inverse has
        // already been computed. Pack its lower triangle in column order.
        for (j, &column) in trailing_rows.iter().enumerate() {
            let mut source = offsets[column];
            let packed = &mut self.trailing_inverse[j * r + j..(j + 1) * r];
            for (&row, entry) in trailing_rows[j..].iter().zip(packed) {
                while rows[source] < row {
                    source += 1;
                }
                debug_assert_eq!(rows[source], row);
                *entry = selected[source];
                source += 1;
            }
        }

        self.multiply_blocks(b as c_int, r as c_int);
        for (j, column) in block.enumerate() {
            let start = offsets[column];
            let split = start + b - j;
            selected[start..split].copy_from_slice(&self.diagonal_inverse[j * b + j..(j + 1) * b]);
            selected[split..offsets[column + 1]].copy_from_slice(&self.cross_inverse[j * r..(j + 1) * r]);
        }
    }

    fn multiply_blocks(&mut self, b: c_int, r: c_int) {
        // In Z L = L^(-T), let U be the lower diagonal block of L, V its
        // trailing rectangle, and W = V U^(-1). Then Z_RB = -Z_RR W and
        // Z_BB = U^(-T) U^(-1) - W^T Z_RB, where B marks the current block.
        //
        // Safety: update sizes all disjoint, initialized column-major buffers
        // to their matrix dimensions, with leading dimensions b or r. The
        // caller bounds b and r before conversion to c_int. The lower-triangle
        // routines read the packed triangle and the calls using r skip r = 0.
        unsafe {
            cblas_dtrsm(
                COLUMN_MAJOR, LEFT, LOWER_TRIANGLE, NO_TRANSPOSE, NON_UNIT_DIAGONAL,
                b, b, 1.0, self.factor_block.as_ptr(), b, self.inverse_factor.as_mut_ptr(), b,
            );
            cblas_dsyrk(
                COLUMN_MAJOR, LOWER_TRIANGLE, TRANSPOSE, b, b, 1.0, self.inverse_factor.as_ptr(),
                b, 0.0, self.diagonal_inverse.as_mut_ptr(), b,
            );
            if r != 0 {
                cblas_dtrsm(
                    COLUMN_MAJOR, RIGHT, LOWER_TRIANGLE, NO_TRANSPOSE, NON_UNIT_DIAGONAL,
                    r, b, 1.0, self.factor_block.as_ptr(), b, self.multipliers.as_mut_ptr(), r,
                );
                cblas_dsymm(
                    COLUMN_MAJOR, LEFT, LOWER_TRIANGLE, r, b, -1.0, self.trailing_inverse.as_ptr(),
                    r, self.multipliers.as_ptr(), r, 0.0, self.cross_inverse.as_mut_ptr(), r,
                );
                cblas_dgemm(
                    COLUMN_MAJOR, TRANSPOSE, NO_TRANSPOSE, b, b, r, -1.0, self.multipliers.as_ptr(),
                    r, self.cross_inverse.as_ptr(), r, 1.0, self.diagonal_inverse.as_mut_ptr(), b,
                );
            }
        }
    }
}
