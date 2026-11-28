//! Left-looking numeric Cholesky using dense panels of the filled CSC factor.

use super::Symbolic;
use crate::spde::accelerate::{
    cblas_dgemm, cblas_dtrsm, dpotrf_, COLUMN_MAJOR, LOWER_TRIANGLE, NON_UNIT_DIAGONAL,
    NO_TRANSPOSE, RIGHT, TRANSPOSE,
};
use std::ffi::{c_char, c_int};
use std::ops::Range;

const MIN_BLOCK_WIDTH: usize = 8;
const MAX_BLOCK_DIMENSION: usize = 1024;
const MAX_UPDATES: usize = 1 << 18;
const MAX_SCATTER_RUNS: usize = 1 << 20;

pub(super) struct Plan {
    blocks: Vec<Block>,
    scatter: Vec<ScatterRun>,
}

struct Block {
    columns: Range<usize>,
    blocked: bool,
    updates: Vec<Update>,
}

struct Update {
    source_columns: Range<usize>,
    suffix: Range<usize>,
    overlap: usize,
    scatter: Range<usize>,
}

/// Corresponding consecutive positions in a source suffix and a target panel.
struct ScatterRun {
    end: u16,
    target: u16,
}

impl Plan {
    pub(super) fn new(offsets: &[usize], rows: &[usize]) -> Option<Self> {
        let n = offsets.len() - 1;
        let mut blocks = Vec::new();
        let mut block_by_column = vec![0; n];
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            while end < n
                && end - start < MAX_BLOCK_DIMENSION
                && rows[offsets[end - 1] + 1..offsets[end]] == rows[offsets[end]..offsets[end + 1]]
            {
                end += 1;
            }
            let trailing = offsets[end] - offsets[end - 1] - 1;
            let blocked = end - start >= MIN_BLOCK_WIDTH && trailing <= MAX_BLOCK_DIMENSION;
            block_by_column[start..end].fill(blocks.len());
            blocks.push(Block { columns: start..end, blocked, updates: Vec::new() });
            start = end;
        }
        if !blocks.iter().any(|block| block.blocked) {
            return None;
        }

        let mut scatter = Vec::new();
        let mut update_count = 0;
        for source in 0..blocks.len() {
            let source_columns = blocks[source].columns.clone();
            // Exact supernodes have the same external rows in every column.
            let last_column = source_columns.end - 1;
            let mut first = offsets[last_column] + 1;
            let end = offsets[last_column + 1];
            while first < end {
                let target = block_by_column[rows[first]];
                let mut next = first + 1;
                while next < end && block_by_column[rows[next]] == target {
                    next += 1;
                }
                if blocks[target].blocked {
                    update_count += 1;
                    if update_count > MAX_UPDATES {
                        return None;
                    }
                    let panel_start = blocks[target].columns.start;
                    let panel_rows = &rows[offsets[panel_start]..offsets[panel_start + 1]];
                    let scatter_start = scatter.len();
                    // The suffix begins in the target block. Fill closure
                    // places every remaining row in that block's panel.
                    record_scatter(panel_rows, &rows[first..end], &mut scatter)?;
                    blocks[target].updates.push(Update {
                        source_columns: source_columns.clone(),
                        suffix: first..end,
                        overlap: next - first,
                        scatter: scatter_start..scatter.len(),
                    });
                }
                first = next;
            }
        }
        Some(Self { blocks, scatter })
    }

    pub(super) fn factor(
        &self, symbolic: &Symbolic, scale: f64, diagonal: &impl Fn(usize) -> f64,
        update: &impl Fn(usize, usize, f64) -> f64,
    ) -> Option<Vec<f64>> {
        let mut factor = vec![0.0; symbolic.rows.len()];
        let mut scalar_work = vec![0.0; symbolic.original.len()];
        let mut dense = Workspace::default();
        for block in &self.blocks {
            if block.blocked {
                dense.factor_panel(block, &self.scatter, symbolic, scale, diagonal, update, &mut factor)?;
            } else {
                for column in block.columns.clone() {
                    symbolic.factor_scalar_column(column, scale, diagonal, update, &mut factor, &mut scalar_work)?;
                }
            }
        }
        Some(factor)
    }
}

fn record_scatter(panel: &[usize], suffix: &[usize], scatter: &mut Vec<ScatterRun>) -> Option<()> {
    let mut previous = None;
    let mut target = panel.partition_point(|&row| row < suffix[0]);
    let mut start = target;
    for (index, &row) in suffix.iter().enumerate() {
        while panel.get(target).is_some_and(|&candidate| candidate < row) {
            target += 1;
        }
        if panel.get(target) != Some(&row) {
            return None;
        }
        if previous.is_some_and(|last| target != last + 1) {
            add_run(scatter, index, start)?;
            start = target;
        }
        previous = Some(target);
    }
    add_run(scatter, suffix.len(), start)
}

fn add_run(scatter: &mut Vec<ScatterRun>, end: usize, target: usize) -> Option<()> {
    if scatter.len() >= MAX_SCATTER_RUNS {
        return None;
    }
    scatter.push(ScatterRun { end: u16::try_from(end).ok()?, target: u16::try_from(target).ok()? });
    Some(())
}

#[derive(Default)]
struct Workspace {
    panel: Vec<f64>,
    source: Vec<f64>,
    product: Vec<f64>,
}

impl Workspace {
    fn factor_panel(
        &mut self, block: &Block, scatter: &[ScatterRun], symbolic: &Symbolic, scale: f64,
        diagonal: &impl Fn(usize) -> f64, update: &impl Fn(usize, usize, f64) -> f64,
        factor: &mut [f64],
    ) -> Option<()> {
        let rows = &symbolic.rows;
        let offsets = &symbolic.offsets;
        let first = block.columns.start;
        let panel_rows = &rows[offsets[first]..offsets[first + 1]];
        let width = block.columns.len();
        let height = panel_rows.len();
        self.panel.resize(height * width, 0.0);
        self.panel.fill(0.0);
        for (local, column) in block.columns.clone().enumerate() {
            for &(row, value) in &symbolic.original[column] {
                let position = panel_rows.binary_search(&row).expect("original row is in the filled panel");
                self.panel[local * height + position] = scale * update(row, column, value);
            }
            self.panel[local * height + local] += diagonal(column);
        }
        for update in &block.updates {
            self.subtract_update(update, &scatter[update.scatter.clone()], symbolic, factor, first, height);
        }

        // The panel contains the Schur complement columns for this block.
        // Factor its top square, then solve the rectangular trailing block.
        factor_dense_panel(&mut self.panel, width, height)?;
        for (local, column) in block.columns.clone().enumerate() {
            let values = &self.panel[local * height + local..(local + 1) * height];
            if values.iter().any(|value| !value.is_finite()) {
                return None;
            }
            factor[offsets[column]..offsets[column + 1]].copy_from_slice(values);
        }
        Some(())
    }

    fn subtract_update(
        &mut self, update: &Update, scatter: &[ScatterRun], symbolic: &Symbolic,
        factor: &[f64], first: usize, height: usize,
    ) {
        let m = update.suffix.len();
        let k = update.overlap;
        let width = update.source_columns.len();
        let target_rows = &symbolic.rows[update.suffix.start..update.suffix.start + k];
        let source_column = |column| {
            let end = symbolic.offsets[column + 1];
            &factor[end - m..end]
        };
        if width < 4 || m * k * width < 4096 {
            for column in update.source_columns.clone() {
                let values = source_column(column);
                for (j, &row) in target_rows.iter().enumerate() {
                    let target = (row - first) * height;
                    subtract_column(&mut self.panel[target..target + height], values, scatter, j, values[j]);
                }
            }
            return;
        }

        self.source.resize(m * width, 0.0);
        for (output, column) in self.source.chunks_exact_mut(m).zip(update.source_columns.clone()) {
            output.copy_from_slice(source_column(column));
        }
        self.product.resize(m * k, 0.0);
        // Safety: source is m by width, its first k rows form the second
        // operand, and the separate product is m by k. The plan bounds the
        // source width and the suffix fits within the bounded target panel.
        unsafe {
            cblas_dgemm(
                COLUMN_MAJOR, NO_TRANSPOSE, TRANSPOSE, m as c_int, k as c_int, width as c_int,
                1.0, self.source.as_ptr(), m as c_int, self.source.as_ptr(), m as c_int,
                0.0, self.product.as_mut_ptr(), m as c_int,
            );
        }
        for (j, (&row, values)) in target_rows.iter().zip(self.product.chunks_exact(m)).enumerate() {
            let target = (row - first) * height;
            subtract_column(&mut self.panel[target..target + height], values, scatter, j, 1.0);
        }
    }
}

fn subtract_column(output: &mut [f64], values: &[f64], scatter: &[ScatterRun], skip: usize, scale: f64) {
    let mut start = 0;
    for run in scatter {
        let end = run.end as usize;
        let first = start.max(skip);
        if first < end {
            let target = run.target as usize + first - start;
            for (entry, &value) in output[target..target + end - first].iter_mut().zip(&values[first..end]) {
                *entry -= scale * value;
            }
        }
        start = end;
    }
}

fn factor_dense_panel(panel: &mut [f64], width: usize, height: usize) -> Option<()> {
    let b = width as c_int;
    let leading = height as c_int;
    let lower = b'L' as c_char;
    let mut info = 0;
    // Safety: the checked plan bounds both dimensions. The initialized panel
    // has height * width values, with leading dimension height >= width.
    unsafe { dpotrf_(&lower, &b, panel.as_mut_ptr(), &leading, &mut info) };
    if info != 0 || (0..width).any(|j| {
        let pivot = panel[j * height + j];
        !pivot.is_finite() || pivot <= 0.0
    }) {
        return None;
    }
    let trailing = height - width;
    if trailing > 0 {
        // Safety: the lower triangular top square and the trailing rectangle
        // occupy disjoint rows of the same initialized column-major panel.
        unsafe {
            let matrix = panel.as_mut_ptr();
            cblas_dtrsm(
                COLUMN_MAJOR, RIGHT, LOWER_TRIANGLE, TRANSPOSE, NON_UNIT_DIAGONAL,
                trailing as c_int, b, 1.0, matrix, leading, matrix.add(width), leading,
            );
        }
    }
    Some(())
}
