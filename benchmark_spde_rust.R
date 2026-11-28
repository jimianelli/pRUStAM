# R interface to the native Rust finite-difference SPDE likelihood.
open_spde_rust <- function(library, y, side, h, kappa, sigma, start, backend = c("banded", "sparse")) {
  backend <- match.arg(backend)
  side <- as.integer(side)
  count <- length(y)
  stopifnot(length(side) == 1L, side > 0L, count == side^2,
            all(is.finite(y)), length(start) == 1L, is.finite(start),
            length(h) == 1L, length(kappa) == 1L, length(sigma) == 1L,
            all(is.finite(c(h, kappa, sigma))), all(c(h, kappa, sigma) > 0))
  dll <- dyn.load(library)
  prefix <- if (backend == "sparse") "rust_spde_sparse_" else "rust_spde_"
  address <- function(operation) {
    getNativeSymbolInfo(paste0(prefix, operation), PACKAGE = dll)$address
  }
  load <- address("load")
  value <- address("value")
  gradient <- address("gradient")
  mode <- address("mode")
  reset <- address("reset")
  stopifnot(.C(load, as.double(y), side, as.double(h), as.double(kappa),
               as.double(sigma), status = 1L)$status == 0L)
  pattern <- if (backend == "sparse") {
    setNames(.C(address("pattern"), out = double(2L))$out, c("precision_entries", "factor_slots"))
  }
  list(par = as.double(start),
       pattern = pattern,
       fn = function(x) {
         stopifnot(length(x) == 1L)
         .C(value, as.double(x), out = double(1L))$out
       },
       gr = function(x) {
         stopifnot(length(x) == 1L)
         .C(gradient, as.double(x), out = double(1L))$out
       },
       mode = function(x) {
         stopifnot(length(x) == 1L)
         .C(mode, as.double(x), out = double(count), count)$out
       },
       reset = function() {
         stopifnot(.C(reset, status = 1L)$status == 0L)
         invisible(NULL)
       })
}
