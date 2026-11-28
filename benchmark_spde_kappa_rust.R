# Native Gaussian SPDE with both log tau and log kappa estimated.
open_spde_kappa_rust <- function(library, y, side, h, sigma, start,
                                 backend = c("banded", "sparse")) {
  backend <- match.arg(backend)
  sparse <- as.integer(backend == "sparse")
  side <- as.integer(side)
  n <- length(y)
  stopifnot(length(side) == 1L, side > 0L, n == side^2L, all(is.finite(y)),
            length(start) == 2L, all(is.finite(start)), length(h) == 1L,
            length(sigma) == 1L, all(is.finite(c(h, sigma))), all(c(h, sigma) > 0))

  dll <- dyn.load(library)
  address <- function(operation) {
    getNativeSymbolInfo(paste0("rust_spde_kappa_", operation), PACKAGE = dll)$address
  }
  load <- address("load")
  value <- address("value")
  gradient <- address("gradient")
  mode <- address("mode")
  reset <- address("reset")
  stopifnot(.C(load, as.double(y), side, as.double(h), as.double(sigma), sparse,
               status = 1L)$status == 0L)
  pattern <- if (sparse == 1L) {
    setNames(.C(address("sparse_pattern"), out = double(2L))$out,
             c("precision_entries", "factor_slots"))
  }
  list(par = setNames(as.double(start), c("log_tau", "log_kappa")),
       pattern = pattern,
       fn = function(x) {
         stopifnot(length(x) == 2L)
         .C(value, sparse, as.double(x), out = double(1L))$out
       },
       gr = function(x) {
         stopifnot(length(x) == 2L)
         .C(gradient, sparse, as.double(x), out = double(2L))$out
       },
       mode = function(x) {
         stopifnot(length(x) == 2L)
         .C(mode, sparse, as.double(x), out = double(n), as.integer(n))$out
       },
       reset = function() {
         stopifnot(.C(reset, sparse, status = 1L)$status == 0L)
         invisible(NULL)
       })
}
