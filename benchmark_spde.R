#!/usr/bin/env Rscript
# Simulated Gaussian spatial random effects on successively finer square grids.
# Give one grid side length to write a separate run, for example 100 for 10,000 effects.
# Add --sparse to include the reordered sparse Rust solver in the comparison.

simulate_spde <- function(side, domain_side = 1) {
  stopifnot(length(domain_side) == 1L, is.finite(domain_side), domain_side > 0)
  unit_spacing <- 1 / (side + 1)
  h <- domain_side * unit_spacing
  kappa <- 3
  tau <- 0.7
  sigma <- 0.05
  n <- side^2L
  stencil <- Matrix::bandSparse(side, k = c(0L, 1L), symmetric = TRUE,
                               diagonals = list(rep(2, side), rep(-1, side - 1L)))
  id <- Matrix::Diagonal(side)
  a <- Matrix::forceSymmetric(Matrix::Diagonal(n, kappa^2) +
                               (kronecker(id, stencil) + kronecker(stencil, id)) / h^2)
  q0 <- Matrix::forceSymmetric(Matrix::tcrossprod(h * a))
  set.seed(6631L + side)
  u <- as.double(Matrix::solve(a, rnorm(n) / (h * tau)))
  y <- u + rnorm(n, sd = sigma)
  j <- seq_len(side)
  sine_basis <- sqrt(2 * unit_spacing) * sin(pi * unit_spacing * outer(j, j))
  eigen_1d <- 4 * sin(pi * unit_spacing * j / 2)^2 / h^2
  q0_eigenvalues <- h^2 * (kappa^2 + outer(eigen_1d, eigen_1d, "+"))^2
  list(side = side, domain_side = domain_side, h = h, kappa = kappa, tau = tau, sigma = sigma,
       q0 = q0, u = u, y = y,
       sine_basis = sine_basis, q0_eigenvalues = q0_eigenvalues,
       sine_y = crossprod(sine_basis, matrix(y, side) %*% sine_basis))
}

simulate_spde_poisson <- function(side, domain_side = 1) {
  case <- simulate_spde(side, domain_side)
  exposure <- 400
  set.seed(38000L + side)
  list(case = case, exposure = exposure, y = stats::rpois(length(case$u), exposure * exp(case$u)))
}

gaussian_reference <- function(case, eta) {
  n <- length(case$y)
  # The sine basis diagonalizes the Dirichlet finite-difference precision.
  # This evaluates the Gaussian integral independently of the two solvers.
  variance_u <- exp(-2 * eta) / case$q0_eigenvalues
  variance_y <- variance_u + case$sigma^2
  weight <- variance_u / variance_y
  values <- case$sine_y^2 / variance_y
  mode <- case$sine_basis %*% (weight * case$sine_y) %*% t(case$sine_basis)
  list(nll = sum(log(2 * pi * variance_y) + values) / 2,
       score = sum(weight * (values - 1)), mode = as.double(mode),
       hessian = exp(2 * eta) * case$q0 + Matrix::Diagonal(n, 1 / case$sigma^2))
}

run_spde_case <- function(case, engines, trials, benchmark) {
  start <- log(1.2)
  space <- list(start = start, lower = log(0.02), upper = log(20))
  control <- list(rel.tol = 1e-12, x.tol = 1e-12, sing.tol = 1e-12,
                  eval.max = 1000L, iter.max = 500L)
  sparse <- "Rust sparse" %in% names(engines)
  large_grid <- case$side >= 200L
  # The determinant and score sum contributions from the full field. Give
  # the 40k case room for accumulated roundoff, while checking the mode
  # against the same per-cell tolerance at every resolution.
  objective_tolerance <- if (large_grid) 5e-7 else 1e-7
  gradient_tolerance <- if (large_grid) 1e-6 else 1e-7
  for (name in names(engines)) {
    engine <- engines[[name]]
    stopifnot(identical(as.double(engine$par), start))
    engines[[name]]$he <- local({
      gradient <- engine$gr
      function(x) matrix((gradient(x + 1e-4) - gradient(x - 1e-4)) / 2e-4, 1L)
    })
  }
  probes <- list(start = start, lower_tau = start - 0.3, higher_tau = start + 0.3)
  compare <- function(points) {
    do.call(rbind, lapply(names(points), function(label) {
      eta <- points[[label]]
      truth <- gaussian_reference(case, eta)
      results <- lapply(engines, function(e) {
        list(nll = e$fn(eta), score = as.double(e$gr(eta)), mode = as.double(e$mode(eta)))
      })
      objectives <- vapply(results, `[[`, 0.0, "nll")
      scores <- vapply(results, `[[`, 0.0, "score")
      modes <- lapply(results, `[[`, "mode")
      reference_nll_difference <- max(abs(objectives - truth$nll))
      reference_gradient_difference <- max(abs(scores - truth$score))
      reference_mode_difference <- max(vapply(modes, function(mode) max(abs(mode - truth$mode)), 0.0))
      objective_difference <- diff(range(objectives))
      gradient_difference <- diff(range(scores))
      mode_difference <- max(Reduce(pmax, modes) - Reduce(pmin, modes))
      stopifnot(all(is.finite(c(reference_nll_difference, reference_gradient_difference, reference_mode_difference))),
                reference_nll_difference < objective_tolerance, reference_gradient_difference < gradient_tolerance,
                reference_mode_difference < 1e-8, gradient_difference < gradient_tolerance)
      data.frame(effects = length(case$y), point = label, objective_difference,
                 gradient_difference, mode_difference, reference_nll_difference,
                 reference_gradient_difference, reference_mode_difference)
    }))
  }
  agreement <- compare(probes)
  cat("Shared-point checks passed. Timing evaluations.\n")
  evaluations <- data.frame(effects = length(case$y), benchmark$time_evaluations(
    engines, probes, trials, fixed_cycles = if (large_grid) 1L))
  cat("Evaluation timings complete. Running bounded refits.\n")
  fitted <- lapply(seq_len(trials), function(trial) {
    order <- benchmark$rotate_engines(engines, trial)
    setNames(lapply(order, function(name) {
      e <- engines[[name]]
      result <- benchmark$fit_conditional(e, space, control, polish_tolerance = gradient_tolerance)
      mode <- as.double(e$mode(result$par))
      reference <- gaussian_reference(case, result$par)
      inner_score <- max(abs(reference$hessian %*% mode - case$y / case$sigma^2))
      inner_min_eigenvalue <- exp(2 * result$par) * min(case$q0_eigenvalues) + 1 / case$sigma^2
      stopifnot(inner_score < 1e-7, max(abs(mode - reference$mode)) < 1e-8,
                is.finite(inner_min_eigenvalue), inner_min_eigenvalue > 0)
      result$stats <- data.frame(effects = length(case$y), side = case$side, engine = name, trial,
                                 tau = exp(result$par), sim_tau = case$tau, kappa = case$kappa,
                                 sigma = case$sigma, mode_rmse = sqrt(mean((mode - case$u)^2)),
                                 inner_max_abs_gradient = inner_score, result$stats)
      if (sparse) result$stats$inner_min_eigenvalue <- inner_min_eigenvalue
      cat(sprintf("Trial %d, %s: %.3f s total, outer score %.3g, inner score %.3g\n",
                  trial, name, result$stats$total_seconds, result$stats$max_abs_gradient, inner_score))
      result
    }), order)
  })
  fits <- do.call(rbind, unlist(lapply(fitted, function(trial) lapply(trial, "[[", "stats")),
                                recursive = FALSE))
  stopifnot(diff(range(fits$tau)) < 1e-6, diff(range(fits$final_nll)) < objective_tolerance)
  ends <- lapply(fitted[[1L]], `[[`, "par")
  agreement <- rbind(agreement, compare(setNames(ends, paste0("fit_", names(ends)))))
  print(aggregate(milliseconds ~ engine + operation, evaluations, median), row.names = FALSE)
  print(fits[fits$trial == 1L, c("effects", "engine", "tau", "mode_rmse", "final_nll",
                                  "max_abs_gradient", "inner_max_abs_gradient")], row.names = FALSE, digits = 9L)
  list(evaluations = evaluations, fits = fits, agreement = agreement)
}

main <- function(crate, side = NULL, sparse = FALSE) {
  sides <- if (is.null(side)) c(8L, 16L, 32L) else side
  result_prefix <- if (is.null(side)) "spde_" else paste0("spde_", side^2, "_")
  if (sparse) result_prefix <- paste0(result_prefix, "sparse_")
  benchmark <- new.env(parent = environment())
  for (script in c("benchmark_model26_conditional.R", "benchmark_spde_rust.R", "benchmark_spde_tmb.R")) {
    sys.source(file.path(crate, script), envir = benchmark)
  }
  Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1", MKL_NUM_THREADS = "1")
  tmb_lib <- Sys.getenv("EBS_MODEL26_FIMS_LIBRARY", "/private/tmp/fims-rust-reference/lib")
  .libPaths(c(tmb_lib, path.expand("~/Library/R/4.6/library"), .libPaths()))
  stopifnot(as.character(utils::packageVersion("TMB")) == "1.9.21")
  library_suffix <- if (Sys.info()[["sysname"]] == "Darwin") ".dylib" else ".so"
  library <- normalizePath(Sys.getenv("EBS_MODEL26_BENCHMARK_LIBRARY",
                            file.path(crate, "target", "release",
                                      paste0("libebs_pollock_rust", library_suffix))), mustWork = TRUE)
  scratch <- tempfile("spde-benchmark-")
  dir.create(scratch)
  on.exit(unlink(scratch, recursive = TRUE))
  benchmark$compile_spde_tmb(crate, scratch)
  cat(sprintf("R %s (%s), TMB %s, single-threaded; one fixed parameter; random-effect counts: %s\n",
              getRversion(), R.version$platform, utils::packageVersion("TMB"),
              paste(sides^2, collapse = ", ")))
  fits <- lapply(sides, function(side) {
    case <- simulate_spde(side)
    start <- log(1.2)
    open_rust <- function(backend) benchmark$open_spde_rust(library, case$y, side, case$h,
                                                           case$kappa, case$sigma, start, backend)
    builders <- list(Rust = function() open_rust("banded"),
                     TMB = function() benchmark$open_spde_tmb(case$q0, case$y, case$sigma, start))
    if (sparse) builders <- list(`Rust banded` = builders$Rust,
                                 `Rust sparse` = function() open_rust("sparse"), TMB = builders$TMB)
    setup <- lapply(builders, function(build) {
      began <- benchmark$clock()
      engine <- build()
      list(engine = engine, setup_seconds = benchmark$clock() - began)
    })
    engines <- lapply(setup, `[[`, "engine")
    if (sparse) {
      pattern <- engines[["Rust sparse"]]$pattern
      stopifnot(pattern[["precision_entries"]] == (Matrix::nnzero(case$q0) + length(case$y)) / 2,
                pattern[["factor_slots"]] >= pattern[["precision_entries"]])
      cat(sprintf("Rust sparse symbolic pattern: %d precision entries, %d factor slots\n",
                  as.integer(pattern[["precision_entries"]]), as.integer(pattern[["factor_slots"]])))
    }
    trials <- if (side >= 200L) 3L else 5L
    result <- run_spde_case(case, engines, trials, benchmark)
    if (sparse) {
      result$setup <- data.frame(effects = length(case$y), engine = names(engines),
                                 seconds = vapply(setup, `[[`, 0.0, "setup_seconds"),
                                 precision_entries = c(NA, pattern[["precision_entries"]], NA),
                                 factor_slots = c(NA, pattern[["factor_slots"]], NA))
    }
    result
  })
  for (table in names(fits[[1L]])) {
    result <- do.call(rbind, lapply(fits, "[[", table))
    utils::write.csv(result, file.path(crate, "results", paste0(result_prefix, table, ".csv")), row.names = FALSE)
  }
  cat("PASS: exact Gaussian integral, marginal objective and derivative agreement, interior fits.\n")
}

if (sys.nframe() == 0L) {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  args <- commandArgs(trailingOnly = TRUE)
  sparse <- "--sparse" %in% args
  args <- args[args != "--sparse"]
  stopifnot(length(args) <= 1L)
  side <- if (length(args)) {
    stopifnot(grepl("^[0-9]+$", args))
    parsed <- as.integer(args)
    stopifnot(!is.na(parsed), parsed >= 2L)
    parsed
  }
  main(dirname(normalizePath(script, mustWork = TRUE)), side, sparse)
}
