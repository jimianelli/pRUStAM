# R interface to the native sparse Poisson SPDE and its kappa delta method.
open_spde_poisson_rust <- function(library, y, side, h, log_exposure, start) {
  side <- as.integer(side)
  n <- length(y)
  start <- as.double(start)
  stopifnot(length(side) == 1L, side > 0L, n == side^2,
            all(is.finite(y) & y >= 0 & y == trunc(y)),
            length(h) == 1L, is.finite(h), h > 0,
            length(log_exposure) == 1L, is.finite(log_exposure),
            length(start) == 2L, all(is.finite(start)))
  # The native inner solve uses Poisson deviance relative to the saturated
  # model. This constant restores the fully normalized likelihood for TMB.
  saturated_nll <- sum(lgamma(y + 1) + y - y * log(pmax(y, 1)))
  dll <- dyn.load(library)
  address <- function(operation) {
    getNativeSymbolInfo(paste0("rust_spde_poisson_", operation), PACKAGE = dll)$address
  }
  load <- address("load")
  value <- address("value")
  gradient <- address("gradient")
  mode <- address("mode")
  reset <- address("reset")
  delta <- address("delta")
  stopifnot(.C(load, as.double(y), side, as.double(h), as.double(log_exposure),
               as.double(saturated_nll), status = 1L)$status == 0L)
  evaluate <- function(symbol, theta, size) {
    stopifnot(length(theta) == 2L)
    .C(symbol, as.double(theta), out = double(size))$out
  }
  list(par = start,
       fn = function(theta) evaluate(value, theta, 1L),
       gr = function(theta) evaluate(gradient, theta, 2L),
       mode = function(theta) {
         stopifnot(length(theta) == 2L)
         .C(mode, as.double(theta), out = double(n), n)$out
       },
       uncertainty = function(eta, hessian) {
         stopifnot(length(eta) == 2L, identical(dim(hessian), c(2L, 2L)),
                   all(is.finite(c(eta, hessian))))
         result <- .C(delta, as.double(eta), as.double(hessian), out = double(7L))$out
         stopifnot(all(is.finite(result)))
         list(fixed_covariance = matrix(result[1:4], 2L, 2L),
              kappa = result[5L], se_log_kappa = result[6L], se_kappa = result[7L])
       },
       reset = function() {
         stopifnot(.C(reset, status = 1L)$status == 0L)
         invisible(NULL)
       })
}
