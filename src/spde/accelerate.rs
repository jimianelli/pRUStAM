//! Accelerate's CBLAS and LAPACK interfaces used by the sparse block kernels.
use std::ffi::{c_char, c_int};

pub(super) const COLUMN_MAJOR: c_int = 102;
pub(super) const NO_TRANSPOSE: c_int = 111;
pub(super) const TRANSPOSE: c_int = 112;
pub(super) const LOWER_TRIANGLE: c_int = 122;
pub(super) const NON_UNIT_DIAGONAL: c_int = 131;
pub(super) const LEFT: c_int = 141;
pub(super) const RIGHT: c_int = 142;

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    pub(super) fn cblas_dtrsm(
        order: c_int, side: c_int, triangle: c_int, transpose: c_int, diagonal: c_int,
        rows: c_int, columns: c_int, alpha: f64, a: *const f64, lda: c_int, b: *mut f64,
        ldb: c_int,
    );
    pub(super) fn cblas_dsyrk(
        order: c_int, triangle: c_int, transpose: c_int, n: c_int, k: c_int, alpha: f64,
        a: *const f64, lda: c_int, beta: f64, c: *mut f64, ldc: c_int,
    );
    pub(super) fn cblas_dsymm(
        order: c_int, side: c_int, triangle: c_int, rows: c_int, columns: c_int, alpha: f64,
        a: *const f64, lda: c_int, b: *const f64, ldb: c_int, beta: f64, c: *mut f64,
        ldc: c_int,
    );
    pub(super) fn cblas_dgemm(
        order: c_int, transpose_a: c_int, transpose_b: c_int, rows: c_int, columns: c_int,
        inner: c_int, alpha: f64, a: *const f64, lda: c_int, b: *const f64, ldb: c_int,
        beta: f64, c: *mut f64, ldc: c_int,
    );
    pub(super) fn dpotrf_(
        triangle: *const c_char, n: *const c_int, a: *mut f64, lda: *const c_int,
        info: *mut c_int,
    );
}
