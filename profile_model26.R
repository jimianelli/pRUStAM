#!/usr/bin/env Rscript
# Instrument a bounded refit separately from the uninstrumented benchmark.
# Usage: Rscript --vanilla profile_model26.R [label] [Rust library] [trials]

profile_refit <- function(engine, start, control, check_refit_solution) {
  # Measure just each delegated callback. The residual includes optimizer
  # bookkeeping, R dispatch, and the instrumentation outside these timers.
  now <- function() as.double(Sys.time())
  objective_seconds <- gradient_seconds <- 0
  objective_calls <- gradient_calls <- 0L
  gradient_after_objective <- gradient_at_last_objective <- 0L
  previous_was_objective <- FALSE
  last_objective_parameters <- NULL
  fn <- function(p) {
    began <- now()
    result <- engine$fn(p)
    objective_seconds <<- objective_seconds + (now() - began)
    objective_calls <<- objective_calls + 1L
    # Store a copy because the optimizer controls and may reuse its buffers.
    last_objective_parameters <<- as.double(p) * 1
    previous_was_objective <<- TRUE
    result
  }
  gr <- function(p) {
    began <- now()
    result <- engine$gr(p)
    gradient_seconds <<- gradient_seconds + (now() - began)
    gradient_calls <<- gradient_calls + 1L
    if (identical(as.double(p), last_objective_parameters, num.eq = FALSE)) {
      gradient_at_last_objective <<- gradient_at_last_objective + 1L
      if (previous_was_objective) gradient_after_objective <<- gradient_after_objective + 1L
    }
    previous_was_objective <<- FALSE
    result
  }

  began <- now()
  fit <- stats::nlminb(start$par, fn, gr, lower = start$lower, upper = start$upper,
                       control = control)
  elapsed <- now() - began
  remaining <- elapsed - objective_seconds - gradient_seconds
  final_score <- max(abs(engine$gr(fit$par)))
  check_refit_solution(fit, start, final_score)
  stopifnot(min(objective_seconds, gradient_seconds, remaining) >= 0)
  list(
    fit = fit,
    profile = data.frame(
      elapsed_seconds = elapsed,
      objective_seconds = objective_seconds,
      gradient_seconds = gradient_seconds,
      other_seconds = remaining,
      other_fraction = remaining / elapsed,
      objective_calls = objective_calls,
      gradient_calls = gradient_calls,
      nlminb_objective_evaluations = unname(fit$evaluations[["function"]]),
      nlminb_gradient_evaluations = unname(fit$evaluations[["gradient"]]),
      gradient_at_last_objective = gradient_at_last_objective,
      gradient_after_objective = gradient_after_objective,
      optimizer_iterations = fit$iterations,
      convergence_code = fit$convergence,
      final_nll = fit$objective,
      max_abs_gradient = final_score
    )
  )
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) > 3L) {
    stop("Usage: Rscript --vanilla profile_model26.R [label] [Rust library] [trials]")
  }
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  crate <- dirname(normalizePath(script, mustWork = TRUE))
  helpers <- new.env(parent = globalenv())
  sys.source(file.path(crate, "benchmark_model26.R"), envir = helpers)
  label <- if (length(args) >= 1L) args[[1L]] else "current"
  stopifnot(grepl("^[[:alnum:]_-]+$", label))
  ext <- if (Sys.info()[["sysname"]] == "Darwin") ".dylib" else ".so"
  library <- normalizePath(if (length(args) >= 2L) args[[2L]] else
    file.path(crate, "target", "release", paste0("libebs_pollock_rust", ext)), mustWork = TRUE)
  n_trials <- if (length(args) >= 3L) as.integer(args[[3L]]) else 3L
  stopifnot(is.finite(n_trials), n_trials >= 1L)
  root <- normalizePath(Sys.getenv("EBS_MODEL26_ROOT",
    path.expand("~/_mymods/pollock/ebswp_rceattle")), mustWork = TRUE)
  snapshot <- normalizePath(file.path(crate, "local-fixtures", "perturbed.tsv"), mustWork = TRUE)
  selected <- strsplit(Sys.getenv("EBS_MODEL26_PROFILE_ENGINES", "Rust,Rceattle"), ",",
                       fixed = TRUE)[[1L]]
  stopifnot(length(selected) > 0L, !anyDuplicated(selected),
            all(selected %in% c("Rust", "Rceattle")))
  Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1",
             VECLIB_MAXIMUM_THREADS = "1", MKL_NUM_THREADS = "1")
  old_dir <- getwd()
  scratch <- tempfile("model26-profile-")
  dir.create(scratch)
  setwd(scratch)
  on.exit({ setwd(old_dir); unlink(scratch, recursive = TRUE) })

  start <- helpers$read_start(snapshot)
  engines <- list(Rust = helpers$open_rust(library, snapshot, length(start$par)),
                  Rceattle = helpers$open_rceattle(root, start))
  errors <- helpers$probe_agreement(engines, list(start$par))
  cat(sprintf("Same Model 26.0 start, objective error %.4g, gradient error %.4g\n",
              errors[["objective"]], errors[["gradient"]]))
  control <- list(eval.max = 5000L, iter.max = 4000L, rel.tol = 1e-12,
                  x.tol = 1e-12, sing.tol = 1e-12)
  fits <- list()
  samples <- do.call(rbind, lapply(seq_len(n_trials), function(trial) {
    order <- if (trial %% 2L) selected else rev(selected)
    do.call(rbind, lapply(order, function(name) {
      result <- profile_refit(engines[[name]], start, control, helpers$check_refit_solution)
      if (trial == n_trials) fits[[name]] <<- result$fit
      data.frame(label, trial, engine = name, result$profile)
    }))
  }))
  if (length(fits) == 2L) {
    diagnostics <- helpers$check_refits(engines, fits)
    print(diagnostics[c("engine", "nll", "max_abs_gradient",
                        "positive_definite_rceattle_hessian")], row.names = FALSE)
  }
  print(samples, row.names = FALSE, digits = 5)
  profile <- stats::aggregate(cbind(elapsed_seconds, objective_seconds, gradient_seconds,
                                   other_seconds, other_fraction, objective_calls,
                                   gradient_calls, gradient_at_last_objective,
                                   gradient_after_objective) ~ label + engine,
                              samples, median)
  print(profile, row.names = FALSE, digits = 5)
  write.csv(samples, file.path(crate, "results", paste0("model26_profile_", label,
                                                       "_trials.csv")), row.names = FALSE)
  write.csv(profile, file.path(crate, "results", paste0("model26_profile_", label, ".csv")),
            row.names = FALSE)
}

main()
