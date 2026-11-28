#!/usr/bin/env Rscript
# Compare the two optimizers with terminal curvature included, using the
# pinned Model 26.0 start, bounds and Rceattle build from benchmark_model26.R.

open_newton <- function(library, n) {
  dll <- dyn.load(library)
  refit_address <- getNativeSymbolInfo("rust_ebs26_newton_refit", PACKAGE = dll)$address
  hessian_address <- getNativeSymbolInfo("rust_ebs26_hessian", PACKAGE = dll)$address
  fields <- c("initial_nll", "initial_max_abs_gradient", "final_nll", "max_abs_gradient",
              "min_cholesky_diagonal", "iterations", "workers", "search_hessian_builds",
              "fit_seconds", "search_hessian_seconds", "final_hessian_seconds",
              "final_cholesky_seconds")
  refit <- function(p) {
    out <- .C(refit_address, as.double(p), endpoint = double(n), hessian = double(n * n),
              stats = double(length(fields)), status = integer(1L))
    if (out$status != 0L) stop(sprintf("Rust Newton refit failed with status %d", out$status))
    stats <- as.list(setNames(out$stats, fields))
    stats$total_seconds <- stats$fit_seconds + stats$final_hessian_seconds + stats$final_cholesky_seconds
    stats$convergence_code <- out$status
    stats$optimizer_status <- "Interior stationary point"
    fit <- list(par = out$endpoint, objective = stats$final_nll, convergence = out$status,
                message = stats$optimizer_status)
    dim(out$hessian) <- c(n, n)
    stopifnot(all(is.finite(out$stats)), stats$search_hessian_seconds <= stats$fit_seconds,
              stats$search_hessian_builds >= stats$iterations, stats$workers >= 1)
    list(fit = fit, hessian = out$hessian, stats = as.data.frame(stats))
  }
  hessian <- function(p) {
    out <- .C(hessian_address, as.double(p), matrix = double(n * n), status = integer(1L))
    if (out$status != 0L) stop(sprintf("Rust AD Hessian failed with status %d", out$status))
    matrix(out$matrix, n, n)
  }
  list(refit = refit, hessian = hessian)
}

fit_nlminb <- function(engine, start, initial_nll, initial_score, control, seconds) {
  began <- seconds()
  fit <- stats::nlminb(start$par, engine$fn, engine$gr, lower = start$lower,
                       upper = start$upper, control = control)
  fit_seconds <- seconds() - began
  began <- seconds()
  hessian <- engine$he(fit$par)
  final_hessian_seconds <- seconds() - began
  began <- seconds()
  factor <- chol(hessian)
  final_cholesky_seconds <- seconds() - began
  stats <- data.frame(
    initial_nll, initial_max_abs_gradient = initial_score, final_nll = fit$objective,
    max_abs_gradient = max(abs(engine$gr(fit$par))), min_cholesky_diagonal = min(diag(factor)),
    iterations = fit$iterations, workers = 1L, search_hessian_builds = 0L, fit_seconds,
    search_hessian_seconds = 0, final_hessian_seconds, final_cholesky_seconds,
    total_seconds = fit_seconds + final_hessian_seconds + final_cholesky_seconds,
    convergence_code = fit$convergence, optimizer_status = fit$message
  )
  list(fit = fit, hessian = hessian, stats = stats)
}

check_trial <- function(result, start, initial_nll, initial_score, check_refit_solution) {
  stats <- result$stats
  check_refit_solution(result$fit, start, stats$max_abs_gradient)
  stopifnot(abs(stats$initial_nll - initial_nll) < 1e-7,
            abs(stats$initial_max_abs_gradient - initial_score) < 1e-7,
            stats$min_cholesky_diagonal > 0,
            stats$fit_seconds > 0, stats$search_hessian_seconds >= 0,
            stats$final_hessian_seconds > 0, stats$final_cholesky_seconds >= 0)
}

check_hessians <- function(actual, exact) {
  stopifnot(identical(dim(actual), dim(exact)), all(is.finite(actual)), all(is.finite(exact)),
            max(abs(actual - t(actual))) < 1e-8, max(abs(exact - t(exact))) < 1e-8)
  difference <- abs(actual - exact)
  max_absolute <- max(difference)
  max_scaled <- max(difference / (1 + abs(exact)))
  if (max_scaled >= 1e-8) {
    stop(sprintf("AD Hessian differs from TMB: max absolute %.6g, max scaled %.6g",
                 max_absolute, max_scaled))
  }
  c(max_absolute = max_absolute, max_scaled = max_scaled)
}

check_final_pair <- function(engines, pair, start_hessian_error) {
  rust <- pair[["Rust Newton"]]
  native <- pair[["Rceattle nlminb"]]
  reference <- engines$Rceattle
  parameter_gap <- max(abs(rust$fit$par - native$fit$par))
  nll_gap <- abs(rust$fit$objective - native$fit$objective)
  stopifnot(parameter_gap < 1e-5, nll_gap < 1e-7)
  rust_reference_hessian <- reference$he(rust$fit$par)

  rows <- lapply(names(pair), function(name) {
    result <- pair[[name]]
    p <- result$fit$par
    is_rust <- name == "Rust Newton"
    used_gradient <- if (is_rust) engines$Rust$gr(p) else reference$gr(p)
    reference_gradient <- if (is_rust) reference$gr(p) else used_gradient
    exact <- if (is_rust) rust_reference_hessian else result$hessian
    gradient_error <- max(abs(used_gradient - reference_gradient))
    score <- max(abs(used_gradient))
    hessian_error <- check_hessians(result$hessian, exact)
    exact_pivot <- min(diag(chol(exact)))
    stopifnot(gradient_error < 1e-7,
              score < 1e-4, max(abs(reference_gradient)) < 1e-4,
              abs(score - result$stats$max_abs_gradient) < 1e-7,
              abs(reference$fn(p) - result$fit$objective) < 1e-7,
              is.finite(exact_pivot), exact_pivot > 0)
    data.frame(engine = name, result$stats, positive_definite_hessian = TRUE,
               max_abs_parameter_difference_vs_saved = max(abs(p - reference$saved)),
               max_abs_parameter_difference_between_engines = parameter_gap,
               abs_nll_difference_between_engines = nll_gap,
               gradient_error_vs_rceattle = gradient_error,
               max_abs_hessian_difference_vs_rceattle = hessian_error[["max_absolute"]],
               max_scaled_hessian_difference_vs_rceattle = hessian_error[["max_scaled"]],
               max_abs_hessian_difference_at_start = start_hessian_error[["max_absolute"]],
               max_scaled_hessian_difference_at_start = start_hessian_error[["max_scaled"]],
               min_exact_rceattle_cholesky_diagonal = exact_pivot)
  })
  do.call(rbind, rows)
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) > 3L) {
    stop("Usage: Rscript --vanilla benchmark_model26_newton.R [assessment_root] [perturbed.tsv] [trials]")
  }
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  crate <- dirname(normalizePath(script, mustWork = TRUE))
  helpers <- new.env(parent = globalenv())
  sys.source(file.path(crate, "benchmark_model26.R"), envir = helpers)
  root <- if (length(args) >= 1L) args[[1L]] else Sys.getenv(
    "EBS_MODEL26_ROOT", path.expand("~/_mymods/pollock/ebswp_rceattle")
  )
  root <- normalizePath(root, mustWork = TRUE)
  snapshot <- if (length(args) >= 2L) args[[2L]] else file.path(crate, "local-fixtures", "perturbed.tsv")
  snapshot <- normalizePath(snapshot, mustWork = TRUE)
  ext <- if (Sys.info()[["sysname"]] == "Darwin") ".dylib" else ".so"
  library <- normalizePath(Sys.getenv("EBS_MODEL26_BENCHMARK_LIBRARY",
    file.path(crate, "target", "release", paste0("libebs_pollock_rust", ext))), mustWork = TRUE)
  results <- Sys.getenv("EBS_MODEL26_BENCHMARK_OUTPUT", file.path(crate, "results"))
  dir.create(results, recursive = TRUE, showWarnings = FALSE)
  results <- normalizePath(results, mustWork = TRUE)
  n_trials <- if (length(args) == 3L) as.integer(args[[3L]]) else 5L
  stopifnot(is.finite(n_trials), n_trials >= 3L)
  Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1",
             VECLIB_MAXIMUM_THREADS = "1", MKL_NUM_THREADS = "1")
  old_dir <- getwd()
  scratch <- tempfile("model26-newton-bench-")
  dir.create(scratch)
  setwd(scratch)
  on.exit({ setwd(old_dir); unlink(scratch, recursive = TRUE) })

  start <- helpers$read_start(snapshot)
  n <- length(start$par)
  engines <- list(Rust = helpers$open_rust(library, snapshot, n),
                  Rceattle = helpers$open_rceattle(root, start))
  newton <- open_newton(library, n)
  initial_nll <- engines$Rceattle$fn(start$par)
  initial_score <- max(abs(engines$Rceattle$gr(start$par)))
  errors <- helpers$probe_agreement(engines, list(start$par))
  cat(sprintf("Model 26.0 start, %d free parameters, NLL %.12f, max |gradient| %.6g\n",
              n, initial_nll, initial_score))
  cat(sprintf("At the start, |Δobjective| %.4g and max |Δgradient| %.4g\n",
              errors[["objective"]], errors[["gradient"]]))
  cat(sprintf("R %s, %s; Rceattle %s; TMB %s; %d paired trials\n",
              getRversion(), R.version$platform, packageVersion("Rceattle"),
              packageVersion("TMB"), n_trials))
  cat("R LAPACK:", La_library(), "\n")
  # The first he request prepares TMB's gradient tape for its exact Hessian.
  # Report this setup and first matrix separately from the repeated refits.
  began <- helpers$seconds()
  initial_hessian <- engines$Rceattle$he(start$par)
  first_hessian_seconds <- helpers$seconds() - began
  stopifnot(identical(dim(initial_hessian), rep.int(n, 2L)), all(is.finite(initial_hessian)))
  cat(sprintf("Rceattle first exact Hessian at the start, including tape setup: %.3f s\n",
              first_hessian_seconds))
  start_hessian_error <- check_hessians(newton$hessian(start$par), initial_hessian)
  cat(sprintf("Starting Hessian: max absolute difference %.6g, max scaled difference %.6g\n",
              start_hessian_error[["max_absolute"]], start_hessian_error[["max_scaled"]]))
  control <- list(eval.max = 5000L, iter.max = 4000L, rel.tol = 1e-12,
                  x.tol = 1e-12, sing.tol = 1e-12)
  cat("Bounded nlminb controls",
      paste(names(control), unlist(control), sep = "=", collapse = ", "), "\n")
  fitters <- list("Rust Newton" = function() newton$refit(start$par),
                  "Rceattle nlminb" = function() fit_nlminb(engines$Rceattle, start, initial_nll,
                                                            initial_score, control, helpers$seconds))
  final_pair <- list()
  trials <- do.call(rbind, lapply(seq_len(n_trials), function(trial) {
    order <- if (trial %% 2L) names(fitters) else rev(names(fitters))
    do.call(rbind, lapply(seq_along(order), function(i) {
      name <- order[[i]]
      result <- fitters[[name]]()
      check_trial(result, start, initial_nll, initial_score, helpers$check_refit_solution)
      if (trial == n_trials) final_pair[[name]] <<- result
      cat(sprintf("Trial %d, %s, %.3f s including final Hessian and Cholesky\n",
                  trial, name, result$stats$total_seconds))
      flush.console()
      data.frame(trial, engine = name, order_in_trial = i, result$stats)
    }))
  }))
  checks <- check_final_pair(engines, final_pair[names(fitters)], start_hessian_error)
  stages <- c("fit_seconds", "search_hessian_seconds", "final_hessian_seconds",
              "final_cholesky_seconds", "total_seconds")
  medians <- do.call(rbind, lapply(names(fitters), function(name) {
    elapsed <- trials[trials$engine == name, stages]
    data.frame(engine = name, as.list(vapply(elapsed, median, numeric(1L))))
  }))
  write.csv(medians, file.path(results, "model26_newton_benchmark.csv"), row.names = FALSE)
  write.csv(trials, file.path(results, "model26_newton_benchmark_trials.csv"), row.names = FALSE)
  write.csv(checks, file.path(results, "model26_newton_benchmark_fit_checks.csv"), row.names = FALSE)
  print(medians, row.names = FALSE, digits = 7L)
  print(checks[c("engine", "iterations", "workers", "search_hessian_builds", "final_nll",
                 "max_abs_gradient", "min_cholesky_diagonal", "max_scaled_hessian_difference_vs_rceattle",
                 "optimizer_status")], row.names = FALSE, digits = 7L)
  cat("PASS: both refits passed the objective, gradient, parameter and positive-definite Hessian checks.\n")
}

if (sys.nframe() == 0L) main()
