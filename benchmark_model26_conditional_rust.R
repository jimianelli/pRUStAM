# Pack the fixed data shared by the joint and Laplace Rust evaluators.
pack_rust_conditional <- function(d) {
  stopifnot(d$ny == 63L, d$na == 15L, length(d$indices) == 5L)
  # Undo FIMS's global selectivity scaling but retain the positive floor used
  # before converting each coefficient into a native logit.
  effective_curve <- function(selectivity) {
    normalizer <- max(selectivity) * (1 + 1e-10)
    normalizer * plogis(qlogis(pmax(selectivity / normalizer, 1e-12)))
  }
  fishery_curve <- effective_curve(d$fishery_selectivity)
  index_curves <- lapply(d$indices, function(index) effective_curve(index$selectivity))
  composition_curves <- lapply(d$compositions, function(comp) effective_curve(comp$selectivity))

  # Retain the Gaussian normalization, original-scale lognormal Jacobians,
  # and the multinomial coefficient for the observed effective counts.
  gaussian_constant <- function(sd) sum(log(sd) + log(2 * pi) / 2)
  index_constant <- function(index) {
    observed <- index$observed[index$year_index]
    gaussian_constant(index$sd[index$year_index]) +
      if (index$lognormal) sum(log(observed)) else 0
  }
  composition_constant <- function(comp) {
    counts <- comp$observed[, comp$year_index, drop = FALSE]
    sum(colSums(lgamma(counts + 1)) - lgamma(colSums(counts) + 1))
  }
  likelihood_constant <- gaussian_constant(d$catch_sd) + sum(log(d$catch)) +
    sum(vapply(d$indices, index_constant, numeric(1L))) +
    sum(vapply(d$compositions, composition_constant, numeric(1L))) +
    (d$ny - 1L) * gaussian_constant(d$rec_sd)

  pack_year <- function(year) {
    indices <- which(vapply(d$indices, function(index) year %in% index$year_index, logical(1L)))
    compositions <- which(vapply(d$compositions, function(comp) year %in% comp$year_index, logical(1L)))
    pack_index <- function(i) {
      index <- d$indices[[i]]
      observed <- index$observed[year]
      if (index$lognormal) observed <- log(observed)
      c(i - 1L, index$lognormal, observed, 1 / index$sd[year], index_curves[[i]][, year])
    }
    pack_composition <- function(i) {
      comp <- d$compositions[[i]]
      c(comp$fleet == d$fishery, composition_curves[[i]][, year], comp$observed[, year])
    }
    c(d$mortality[, year], fishery_curve[, year], d$catch_weights[, year],
      log(d$catch[year]), 1 / d$catch_sd[year], length(indices), length(compositions),
      unlist(lapply(indices, pack_index)), unlist(lapply(compositions, pack_composition)))
  }
  as.double(c(d$initial_numbers, 1 / d$rec_sd, likelihood_constant,
              unlist(lapply(seq_len(d$ny), pack_year))))
}

# Adapter for the native Rust objective in canonical conditional-model units.
open_rust_conditional <- function(library, d, start) {
  n <- 131L
  stopifnot(length(start) == n, all(is.finite(start)))
  packed <- pack_rust_conditional(d)
  dll <- dyn.load(library)
  address <- function(op) getNativeSymbolInfo(paste0("rust_ebs26_conditional_", op), PACKAGE = dll)$address
  load <- address("load")
  value <- address("value")
  gradient <- address("gradient")
  hessian <- address("hessian")
  stopifnot(.C(load, packed, length(packed), as.double(start), status = 1L)$status == 0L)

  # Use one R process for each setup. Each DLL keeps one reusable tape for
  # its loaded conditional model on the benchmark thread.
  list(fn = function(x) {
    stopifnot(length(x) == n)
    .C(value, as.double(x), out = double(1L))$out
  }, gr = function(x) {
    stopifnot(length(x) == n)
    .C(gradient, as.double(x), out = double(n))$out
  }, he = function(x) {
    stopifnot(length(x) == n)
    matrix(.C(hessian, as.double(x), out = double(n * n))$out, nrow = n)
  })
}

open_rust_laplace <- function(library, d, start) {
  n_fixed <- 69L
  n_random <- 62L
  stopifnot(length(start) == n_fixed + n_random, all(is.finite(start)))
  packed <- pack_rust_conditional(d)
  dll <- dyn.load(library)
  address <- function(op) getNativeSymbolInfo(paste0("rust_ebs26_laplace_", op), PACKAGE = dll)$address
  load <- address("load")
  reset <- address("reset")
  value <- address("value")
  gradient <- address("gradient")
  diagnostics <- address("inner")
  stopifnot(.C(load, packed, length(packed), as.double(start), status = 1L)$status == 0L)
  fixed <- seq_len(n_fixed)
  random <- n_fixed + seq_len(n_random)
  fields <- c("joint_nll", "max_abs_gradient", "min_cholesky_diagonal", "log_determinant", "iterations")
  inspect <- function(x) {
    stopifnot(length(x) == n_fixed)
    .C(diagnostics, as.double(x), out = double(n_random + length(fields)))$out
  }

  free <- rep(Inf, length(d$indices) + 1L)
  list(par = start[fixed], lower = c(d$f_lower, -free), upper = c(d$f_upper, free),
       mode = function(x) inspect(x)[seq_len(n_random)],
       inner = function(x) setNames(inspect(x)[-seq_len(n_random)], fields),
       reset = function() {
         stopifnot(.C(reset, as.double(start[random]), status = 1L)$status == 0L)
         invisible(NULL)
       },
       fn = function(x) {
         stopifnot(length(x) == n_fixed)
         .C(value, as.double(x), out = double(1L))$out
       },
       gr = function(x) {
         stopifnot(length(x) == n_fixed)
         .C(gradient, as.double(x), out = double(n_fixed))$out
       })
}
