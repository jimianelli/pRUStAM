#!/usr/bin/env Rscript
# Paired stress test of the existing Model 26.0 Newton and PORT solvers.

make_starts <- function(saved, near, lower, upper, seed = 2600L) {
  set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion")
  directions <- matrix(rnorm(4L * length(saved)), ncol = 4L)
  directions <- sweep(directions, 2L, sqrt(colMeans(directions^2)), "/")
  scale <- c(0.025, 0.075, 0.225, 0.675)
  points <- if (is.null(near)) list() else list(list(id = "near", start_group = "Near reference", p = near))
  for (amplitude in scale) {
    label <- sprintf("%.3f", amplitude)
    for (direction in seq_len(ncol(directions))) {
      p <- saved + amplitude * directions[, direction]
      stopifnot(abs(sqrt(mean((p - saved)^2)) - amplitude) < 1e-12)
      points[[length(points) + 1L]] <- list(id = paste(label, direction, sep = "-"),
                                            start_group = label, p = p)
    }
  }
  stopifnot(all(vapply(points, function(x) all(x$p > lower & x$p < upper), logical(1L))))
  points
}

open_attempt <- function(library, n, step_limit_only = FALSE, rescue_details = FALSE) {
  dll <- dyn.load(library)
  with_fallback <- if (rescue_details) {
    getNativeSymbolInfo("rust_ebs26_newton_attempt_with_rescue", PACKAGE = dll)$address
  } else if (step_limit_only) {
    getNativeSymbolInfo("rust_ebs26_newton_attempt_step_limit", PACKAGE = dll)$address
  } else tryCatch(
    getNativeSymbolInfo("rust_ebs26_newton_attempt_with_fallback", PACKAGE = dll)$address,
    error = function(e) NULL
  )
  legacy <- if (is.null(with_fallback)) getNativeSymbolInfo("rust_ebs26_newton_attempt", PACKAGE = dll)$address
  statuses <- c("Interior stationary point", "Fixture unavailable", "Invalid start or bounds",
                "Nonfinite initial objective or gradient", "Hessian construction failed",
                "Curvature regularization failed", "Non-descent Newton direction",
                "Line search failed", "Step limit", "Rust panic", "Early selectivity stall")
  function(p) {
    out <- if (is.null(with_fallback)) {
      .C(legacy, as.double(p), endpoint = double(n), stats = double(8L), status = integer(1L))
    } else {
      .C(with_fallback, as.double(p), endpoint = double(n), stats = double(8L),
         fallback = double(if (rescue_details) 6L else 3L), status = integer(1L))
    }
    stopifnot(out$status %in% 0:10)
    list(p = out$endpoint, code = out$status, status = statuses[out$status + 1L],
         objective = out$stats[3L], score = out$stats[4L], iterations = out$stats[6L],
         fallback = out$fallback, warning = "")
  }
}

attempt_nlminb <- function(reference, p, lower, upper, control) {
  warnings <- character()
  fit <- tryCatch(withCallingHandlers(
    nlminb(p, reference$fn, reference$gr, lower = lower, upper = upper, control = control),
    warning = function(warning) {
      warnings <<- unique(c(warnings, conditionMessage(warning)))
      invokeRestart("muffleWarning")
    }
  ), error = identity)
  warning <- paste(warnings, collapse = " | ")
  if (inherits(fit, "error")) {
    return(list(p = rep(NA_real_, length(p)), code = NA_integer_, status = conditionMessage(fit),
                objective = NA_real_, score = NA_real_, iterations = NA_real_, warning = warning))
  }
  list(p = fit$par, code = fit$convergence, status = fit$message, objective = fit$objective,
       score = NA_real_, iterations = fit$iterations, warning = warning)
}

check_endpoint <- function(reference, fit, start, saved_nll, seconds) {
  result <- list(endpoint_nll = NA_real_, final_nll_gap = NA_real_, max_abs_gradient = NA_real_,
                 max_abs_parameter_gap = NA_real_, inside_bounds = FALSE,
                 min_cholesky_diagonal = NA_real_, positive_definite_hessian = NA,
                 curvature_check_seconds = 0, curvature_status = "No finite endpoint",
                 verified_convergence = FALSE, saved_fit_recovered = FALSE)
  p <- fit$p
  if (length(p) != length(start$par) || any(!is.finite(p))) return(result)
  result$inside_bounds <- all(p > start$lower & p < start$upper)
  result$max_abs_parameter_gap <- max(abs(p - reference$saved))
  result$endpoint_nll <- tryCatch(reference$fn(p), error = function(e) NA_real_)
  result$final_nll_gap <- result$endpoint_nll - saved_nll
  result$max_abs_gradient <- tryCatch(max(abs(reference$gr(p))), error = function(e) NA_real_)

  began <- seconds()
  curvature <- tryCatch({
    h <- reference$he(p)
    if (!all(is.finite(h))) stop("Nonfinite Hessian")
    if (max(abs(h - t(h))) > 1e-8 * (1 + max(abs(h)))) stop("Asymmetric Hessian")
    min(diag(chol(h)))
  }, error = identity)
  result$curvature_check_seconds <- seconds() - began
  result$positive_definite_hessian <- is.numeric(curvature) && is.finite(curvature) && curvature > 0
  if (isTRUE(result$positive_definite_hessian)) {
    result$min_cholesky_diagonal <- curvature
    result$curvature_status <- "Positive definite"
  } else {
    result$curvature_status <- if (inherits(curvature, "error")) conditionMessage(curvature) else
      "Invalid Cholesky diagonal"
  }
  result$verified_convergence <- result$inside_bounds && is.finite(result$endpoint_nll) &&
    is.finite(result$max_abs_gradient) && result$max_abs_gradient < 1e-4 &&
    isTRUE(result$positive_definite_hessian)
  result$saved_fit_recovered <- result$verified_convergence && abs(result$final_nll_gap) < 1e-7
  result
}

summarize_trials <- function(trials) {
  paired <- tapply(trials$saved_fit_recovered, trials$start_id, all)
  common <- unname(paired[trials$start_id])
  engines <- unique(trials$engine)
  flag <- if (length(engines) == 2L) "both_saved_fit_recovered" else "all_saved_fit_recovered"
  trials[[flag]] <- common
  rows <- lapply(unique(trials$start_group), function(group) {
    do.call(rbind, lapply(engines, function(engine) {
      selected <- trials[trials$start_group == group & trials$engine == engine, ]
      shared <- selected[[flag]]
      data.frame(start_group = group, rms_shift = median(selected$rms_shift), engine,
                 starts = nrow(selected), optimizer_successes = sum(selected$optimizer_success),
                 verified_convergences = sum(selected$verified_convergence),
                 saved_fit_recoveries = sum(selected$saved_fit_recovered),
                 median_attempt_seconds = median(selected$attempt_seconds),
                 paired_recoveries = sum(shared),
                 median_paired_recovery_seconds = median(selected$attempt_seconds[shared]),
                 min_initial_nll_gap = min(selected$initial_nll_gap),
                 max_initial_nll_gap = max(selected$initial_nll_gap))
    }))
  })
  list(summary = do.call(rbind, rows), trials = trials)
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  fresh_rescue <- identical(args, "--fresh-rescue")
  fresh <- identical(args, "--fresh") || fresh_rescue
  if (length(args) && !fresh) stop("Usage: Rscript benchmark_model26_starts.R [--fresh|--fresh-rescue]")
  seed <- if (fresh) 6200L else 2600L
  output_stem <- if (fresh_rescue) "model26_fresh_rescue" else if (fresh) "model26_fresh_starts" else "model26_starts"
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  crate <- dirname(normalizePath(script, mustWork = TRUE))
  helpers <- new.env(parent = globalenv())
  sys.source(file.path(crate, "benchmark_model26.R"), envir = helpers)
  root <- normalizePath(Sys.getenv("EBS_MODEL26_ROOT",
    path.expand("~/_mymods/pollock/ebswp_rceattle")), mustWork = TRUE)
  snapshot <- normalizePath(file.path(crate, "local-fixtures", "perturbed.tsv"), mustWork = TRUE)
  ext <- if (Sys.info()[["sysname"]] == "Darwin") ".dylib" else ".so"
  library <- normalizePath(Sys.getenv("EBS_MODEL26_BENCHMARK_LIBRARY",
    file.path(crate, "target", "release", paste0("libebs_pollock_rust", ext))), mustWork = TRUE)
  results <- Sys.getenv("EBS_MODEL26_BENCHMARK_OUTPUT", file.path(crate, "results"))
  dir.create(results, recursive = TRUE, showWarnings = FALSE)
  results <- normalizePath(results, mustWork = TRUE)
  Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1",
             VECLIB_MAXIMUM_THREADS = "1", MKL_NUM_THREADS = "1")
  old_dir <- getwd()
  scratch <- tempfile("model26-starts-")
  dir.create(scratch)
  setwd(scratch)
  on.exit({ setwd(old_dir); unlink(scratch, recursive = TRUE) })

  start <- helpers$read_start(snapshot)
  reference <- helpers$open_rceattle(root, start)
  rust <- helpers$open_rust(library, snapshot, length(start$par))
  rust_attempt <- open_attempt(library, length(start$par), rescue_details = fresh_rescue)
  seconds <- helpers$seconds
  saved_nll <- reference$fn(reference$saved)
  # Keep the first TMB Hessian tape recording outside every attempt timer.
  began <- seconds()
  warm <- reference$he(reference$saved)
  stopifnot(all(is.finite(warm)))
  cat(sprintf("Initial TMB Hessian including tape setup %.3f s (outside attempt timing)\n",
              seconds() - began))
  rm(warm)
  near <- if (fresh) NULL else start$par
  points <- make_starts(reference$saved, near, start$lower, start$upper, seed)
  if (fresh) {
    earlier <- make_starts(reference$saved, NULL, start$lower, start$upper)
    stopifnot(length(points) == 16L, !any(vapply(seq_along(points), function(i) {
      identical(points[[i]]$p, earlier[[i]]$p)
    }, logical(1L))))
  }
  control <- list(eval.max = 5000L, iter.max = 4000L, rel.tol = 1e-12,
                  x.tol = 1e-12, sing.tol = 1e-12)
  native_attempt <- function(p) attempt_nlminb(reference, p, start$lower, start$upper, control)
  fitters <- if (fresh_rescue) {
    list("Rust early trigger" = rust_attempt, "Rceattle nlminb" = native_attempt)
  } else if (fresh) {
    list("Rust early trigger" = rust_attempt,
         "Rust 100-step fallback" = open_attempt(library, length(start$par), step_limit_only = TRUE),
         "Rceattle nlminb" = native_attempt)
  } else list("Rust Newton" = rust_attempt, "Rceattle nlminb" = native_attempt)
  # Use each of the six orders, in reversal pairs, for the three-way timings.
  permutations <- rbind(c(1L, 2L, 3L), c(3L, 2L, 1L), c(2L, 3L, 1L),
                        c(1L, 3L, 2L), c(3L, 1L, 2L), c(2L, 1L, 3L))
  cat(sprintf("Pinned Model 26.0, %d free coordinates, %d starts, %d methods, seed %d, saved NLL %.12f\n",
              length(start$par), length(points), length(fitters), seed, saved_nll))
  cat(sprintf("R %s, %s; Rceattle %s; TMB %s\n", getRversion(), R.version$platform,
              packageVersion("Rceattle"), packageVersion("TMB")))
  rows <- lapply(seq_along(points), function(i) {
    point <- points[[i]]
    p <- point$p
    nll <- reference$fn(p)
    gradient <- reference$gr(p)
    initial_nll_error <- abs(rust$fn(p) - nll)
    initial_gradient_error <- max(abs(rust$gr(p) - gradient))
    stopifnot(is.finite(nll), all(is.finite(gradient)),
              initial_nll_error < 1e-7, initial_gradient_error < 1e-7)
    difference <- p - reference$saved
    start_row <- data.frame(start_id = point$id, start_group = point$start_group,
                            rms_shift = sqrt(mean(difference^2)), max_abs_shift = max(abs(difference)),
                            initial_nll = nll, initial_nll_gap = nll - saved_nll,
                            initial_max_abs_gradient = max(abs(gradient)),
                            initial_nll_error, initial_gradient_error)
    order <- if (fresh && !fresh_rescue) {
      names(fitters)[permutations[(i - 1L) %% nrow(permutations) + 1L, ]]
    } else if (i %% 2L) names(fitters) else rev(names(fitters))
    do.call(rbind, lapply(seq_along(order), function(j) {
      engine <- order[[j]]
      began <- seconds()
      fit <- fitters[[engine]](p)
      solver_seconds <- seconds() - began
      diagnostic <- check_endpoint(reference, fit, start, saved_nll, seconds)
      attempt_seconds <- if (engine == "Rceattle nlminb") {
        solver_seconds + diagnostic$curvature_check_seconds
      } else solver_seconds
      optimizer_success <- isTRUE(fit$code == 0L)
      fallback <- if (is.null(fit$fallback)) numeric(3L) else fit$fallback
      fallback_used <- fallback[1L] != 0
      fallback_log <- if (fallback_used) sprintf(", fallback code %d after %d Newton steps, %d L-BFGS steps",
                                                  as.integer(fallback[1L]), as.integer(fallback[2L]),
                                                  as.integer(fallback[3L])) else ""
      if (length(fallback) == 6L && fallback[5L] == 1) {
        fallback_log <- paste0(fallback_log, sprintf(", %d first polish steps, %d capped L-BFGS steps",
                                                     as.integer(fallback[4L]), as.integer(fallback[6L])))
      }
      cat(sprintf("%s, %s: %.3f s, %s, iterations %s, max |gradient| %.5g, recovered %s%s\n",
                  point$id, engine, attempt_seconds, fit$status, fit$iterations, diagnostic$max_abs_gradient,
                  diagnostic$saved_fit_recovered, fallback_log))
      flush.console()
      row <- data.frame(start_row, engine, order_in_pair = j, convergence_code = fit$code,
                 optimizer_status = fit$status, optimizer_success, iterations = fit$iterations,
                 solver_seconds, attempt_seconds, fallback_used, fallback_trigger_code = fallback[1L],
                 pre_fallback_newton_steps = fallback[2L], fallback_quasi_newton_steps = fallback[3L],
                 reported_nll = fit$objective,
                 reported_max_abs_gradient = fit$score, optimizer_warning = fit$warning,
                 as.data.frame(diagnostic))
      if (fresh_rescue) {
        row$first_polish_newton_steps <- if (length(fallback) == 6L) fallback[4L] else 0
        row$capped_restart_used <- length(fallback) == 6L && fallback[5L] == 1
        row$capped_lbfgs_steps <- if (row$capped_restart_used) fallback[6L] else 0
      }
      row
    }))
  })
  comparison <- summarize_trials(do.call(rbind, rows))
  stopifnot(nrow(comparison$trials) == length(fitters) * length(points),
            all(comparison$trials$attempt_seconds > 0))
  if (fresh) {
    names(comparison$trials)[names(comparison$trials) == "order_in_pair"] <- "order_within_start"
    if (!fresh_rescue) {
      names(comparison$summary)[names(comparison$summary) == "paired_recoveries"] <- "all_method_recoveries"
      names(comparison$summary)[names(comparison$summary) == "median_paired_recovery_seconds"] <-
        "median_all_method_recovery_seconds"
    }
    comparison$trials$start_seed <- seed
    stopifnot(!any(comparison$trials$fallback_trigger_code[comparison$trials$engine == "Rust 100-step fallback"] == 10L))
  } else {
    stopifnot(all(comparison$trials$saved_fit_recovered[comparison$trials$start_id == "near"]))
  }
  write.csv(comparison$trials, file.path(results, paste0(output_stem, "_trials.csv")), row.names = FALSE)
  write.csv(comparison$summary, file.path(results, paste0(output_stem, "_summary.csv")), row.names = FALSE)
  print(comparison$summary, row.names = FALSE, digits = 4L)
  cat("PASS: every scheduled attempt was recorded with the common endpoint checks.\n")
}

if (sys.nframe() == 0L) main()
