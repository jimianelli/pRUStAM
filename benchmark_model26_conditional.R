#!/usr/bin/env Rscript
# Fit and time the same 131 free parameters in all three engines.
# Rscript --vanilla benchmark_model26_conditional.R [--check]

clock <- function() as.numeric(Sys.time())

parameter_space <- function(d) {
  survey <- vapply(d$indices, function(x) x$fleet, numeric(1L))
  rec_years <- d$years[-1L]
  parameter <- c(paste0("log_F[", d$years, "]"), paste0("log_q[fleet ", survey, "]"),
                 "mean_log_R", paste0("rec_dev[", rec_years, "]"))
  free <- rep(Inf, length(survey) + 1L)
  start <- c(d$fishery_log_f, vapply(d$indices, function(x) x$log_q, numeric(1L)),
             d$mean_log_recruitment, d$log_recruitment_devs)
  space <- list(start = start, lower = c(d$f_lower, -free, d$dev_lower),
                upper = c(d$f_upper, free, d$dev_upper), parameter = parameter)
  stopifnot(length(start) == 131L, all(is.finite(start)),
            all(start > space$lower & start < space$upper))
  space
}

evaluate <- function(engine, point) {
  value <- engine$fn(point)
  gradient <- as.double(engine$gr(point))
  hessian <- engine$he(point)
  stopifnot(length(value) == 1L, length(gradient) == length(point),
            identical(dim(hessian), rep(length(point), 2L)),
            all(is.finite(c(value, gradient, hessian))),
            max(abs(hessian - t(hessian)) / (1 + abs(hessian))) < 1e-8)
  list(objective = value, gradient = gradient, hessian = hessian)
}

check_agreement <- function(engines, points) {
  rows <- lapply(names(points), function(label) {
    evaluated <- lapply(engines, evaluate, point = points[[label]])
    pairs <- combn(names(evaluated), 2L, simplify = FALSE)
    do.call(rbind, lapply(pairs, function(pair) {
      first <- evaluated[[pair[1L]]]
      second <- evaluated[[pair[2L]]]
      error <- Map(function(x, y) abs(x - y), first, second)
      scaled <- Map(function(e, x, y) max(e / (1 + pmax(abs(x), abs(y)))),
                    error, first, second)
      data.frame(point = label, engine = pair[1L], comparison = pair[2L],
                 objective = first$objective,
                 objective_difference = error$objective,
                 gradient_difference = max(error$gradient),
                 hessian_difference = max(error$hessian),
                 scaled_gradient_difference = scaled$gradient,
                 scaled_hessian_difference = scaled$hessian)
    }))
  })
  checks <- do.call(rbind, rows)
  print(checks, row.names = FALSE, digits = 5L)
  stopifnot(all(checks$objective_difference < 1e-7),
            all(checks$scaled_gradient_difference < 1e-8),
            all(checks$scaled_hessian_difference < 1e-8))
  checks
}

rotate_engines <- function(engines, trial) {
  names(engines)[(seq_along(engines) + trial - 2L) %% length(engines) + 1L]
}

time_evaluations <- function(engines, points, trials, hessian_points = NULL, fixed_cycles = NULL) {
  run_batch <- function(fn, cycles, points) {
    began <- clock()
    for (i in seq_len(cycles)) for (point in points) fn(point)
    clock() - began
  }
  methods <- c(objective = "fn", gradient = "gr", hessian = "he")
  do.call(rbind, lapply(names(methods), function(operation) {
    method <- methods[[operation]]
    operation_points <- points
    # Use one cycle when the caller specifies a dedicated Hessian probe set.
    if (operation == "hessian" && !is.null(hessian_points)) {
      operation_points <- hessian_points
      cycles <- setNames(rep(1L, length(engines)), names(engines))
    } else if (!is.null(fixed_cycles)) {
      cycles <- setNames(rep(fixed_cycles, length(engines)), names(engines))
    } else {
      # Every engine cycles over the same points in the same order. Calibrate
      # the number of cycles to keep wall-clock resolution small for each engine.
      pilot <- vapply(engines, function(e) {
        if (is.function(e$reset)) e$reset()
        run_batch(e[[method]], 3L, operation_points)
      }, numeric(1L))
      cycles <- setNames(pmax(2L, pmin(4096L, ceiling(0.15 * 3L / pmax(pilot, 1e-6)))), names(engines))
    }
    do.call(rbind, lapply(seq_len(trials), function(trial) {
      do.call(rbind, lapply(rotate_engines(engines, trial), function(name) {
        engine <- engines[[name]]
        if (is.function(engine$reset)) engine$reset()
        elapsed <- run_batch(engine[[method]], cycles[[name]], operation_points)
        evaluations <- cycles[[name]] * length(operation_points)
        stopifnot(elapsed > 0)
        data.frame(engine = name, operation = operation, trial = trial, evaluations,
                   seconds = elapsed, milliseconds = 1000 * elapsed / evaluations)
      }))
    }))
  }))
}

fit_conditional <- function(engine, space, control, polish_tolerance = 1e-7, on_stage = NULL) {
  if (is.function(engine$reset)) engine$reset()
  began <- clock()
  fit <- stats::nlminb(space$start, engine$fn, engine$gr, lower = space$lower,
                       upper = space$upper, control = control)
  optimizer_seconds <- clock() - began
  if (!is.null(on_stage)) on_stage("optimizer", optimizer_seconds)
  p <- fit$par

  # Apply the same Newton polish after PORT when its step/objective criterion
  # leaves a nontrivial score. Include any such Hessians in the refit clock.
  polished <- 0L
  polish_hessians <- 0L
  began <- clock()
  for (i in seq_len(5L)) {
    gradient <- as.double(engine$gr(p))
    if (max(abs(gradient)) < polish_tolerance) break
    factor <- chol(engine$he(p))
    polish_hessians <- polish_hessians + 1L
    direction <- backsolve(factor, forwardsolve(t(factor), -gradient))
    value <- engine$fn(p)
    accepted <- FALSE
    for (j in 0:12) {
      candidate <- p + direction * 2^-j
      if (all(candidate > space$lower & candidate < space$upper) &&
          engine$fn(candidate) <= value + 1e-9 &&
          max(abs(engine$gr(candidate))) < max(abs(gradient))) {
        p <- candidate
        polished <- polished + 1L
        accepted <- TRUE
        break
      }
    }
    if (!accepted) break
  }
  polish_seconds <- clock() - began
  if (!is.null(on_stage)) on_stage("polish", polish_seconds)

  began <- clock()
  hessian <- engine$he(p)
  final_hessian_seconds <- clock() - began
  if (!is.null(on_stage)) on_stage("final_hessian", final_hessian_seconds)
  began <- clock()
  factor <- chol(hessian)
  final_cholesky_seconds <- clock() - began
  min_cholesky_diagonal <- min(diag(factor))
  max_abs_gradient <- max(abs(engine$gr(p)))
  final_nll <- engine$fn(p)
  min_bound_margin <- min(p - space$lower, space$upper - p)
  stopifnot(all(is.finite(c(hessian, final_nll, max_abs_gradient))),
            max(abs(hessian - t(hessian)) / (1 + abs(hessian))) < 1e-8,
            max_abs_gradient < 1e-4, min_cholesky_diagonal > 0, min_bound_margin > 0,
            fit$convergence %in% c(0L, 1L),
            final_nll <= engine$fn(space$start), optimizer_seconds > 0,
            final_hessian_seconds > 0)
  refit_seconds <- optimizer_seconds + polish_seconds
  list(par = p, stats = data.frame(
    optimizer_seconds, polish_seconds, refit_seconds, final_hessian_seconds,
    final_cholesky_seconds, total_seconds = refit_seconds + final_hessian_seconds + final_cholesky_seconds,
    optimizer_code = fit$convergence, optimizer_message = fit$message,
    iterations = fit$iterations, objective_calls = fit$evaluations[["function"]],
    gradient_calls = fit$evaluations[["gradient"]], polish_steps = polished, polish_hessians,
    final_nll, max_abs_gradient, min_cholesky_diagonal, min_bound_margin
  ))
}

load_conditional_benchmark <- function(crate) {
  root <- normalizePath(Sys.getenv("EBS_MODEL26_ROOT", path.expand("~/_mymods/pollock/ebswp_rceattle")),
                        mustWork = TRUE)
  library_suffix <- if (Sys.info()[["sysname"]] == "Darwin") ".dylib" else ".so"
  library <- normalizePath(Sys.getenv("EBS_MODEL26_BENCHMARK_LIBRARY",
                            file.path(crate, "target", "release",
                                      paste0("libebs_pollock_rust", library_suffix))), mustWork = TRUE)
  results <- normalizePath(file.path(crate, "results"), mustWork = TRUE)
  Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1",
             VECLIB_MAXIMUM_THREADS = "1", MKL_NUM_THREADS = "1")
  fims_lib <- Sys.getenv("EBS_MODEL26_FIMS_LIBRARY", "/private/tmp/fims-rust-reference/lib")
  .libPaths(c(fims_lib, path.expand("~/Library/R/4.6/library"), .libPaths()))
  stopifnot(as.character(utils::packageVersion("FIMS")) == "0.11.0",
            as.character(utils::packageVersion("TMB")) == "1.9.21",
            identical(utils::packageDescription("FIMS", fields = "RemoteSha"),
                      "b8c02834df503103cbbff928aa0368a7a33f34ee"))
  helpers <- new.env(parent = parent.frame())
  for (script in c("benchmark_model26_fims.R", "conditional_model26_fims.R",
                   "conditional_model26_rceattle.R", "benchmark_model26_conditional_rust.R")) {
    sys.source(file.path(crate, script), envir = helpers)
  }
  sys.source(file.path(crate, "..", "fims-rust", "export_reference.R"), envir = helpers)
  saved <- helpers$read_snapshot(file.path(crate, "local-fixtures", "base.tsv"))
  perturbed <- helpers$read_snapshot(file.path(crate, "local-fixtures", "perturbed.tsv"))
  stopifnot(abs(saved[["fit.nll"]][1L] - 751.9895784077122) < 1e-8,
            identical(perturbed[["fit.perturb_scale"]][1L], 0.01),
            max(abs(saved[["fit.par"]] + 0.01 * sin(seq_along(saved[["fit.par"]])) -
                      perturbed[["fit.par"]])) < 1e-14)
  d <- helpers$prepare_inputs(saved, perturbed)
  stopifnot(length(d$catch) == 63L,
            sum(lengths(lapply(d$indices, "[[", "rows"))) == 116L,
            sum(lengths(lapply(d$compositions, "[[", "rows"))) == 126L)
  list(crate = crate, root = root, library = library, results = results, helpers = helpers,
       saved = saved, data = d, space = parameter_space(d))
}

main <- function(check_only = FALSE) {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  setup <- load_conditional_benchmark(dirname(normalizePath(script, mustWork = TRUE)))
  helpers <- setup$helpers
  saved <- setup$saved
  d <- setup$data
  space <- setup$space
  scratch <- tempfile("model26-conditional-")
  dir.create(scratch)
  previous <- setwd(scratch)
  on.exit({ FIMS::clear(); setwd(previous); unlink(scratch, recursive = TRUE) })
  engines <- list(
    Rust = helpers$open_rust_conditional(setup$library, d, space$start),
    Rceattle = helpers$initialize_conditional_rceattle(setup$root, d, saved),
    FIMS = helpers$initialize_conditional_fims(d, helpers$set_real, helpers$set_variables)
  )
  stopifnot(as.character(utils::packageVersion("Rceattle")) == "5.64.0.9001")
  for (engine in engines[c("FIMS", "Rceattle")]) {
    stopifnot(max(abs(engine$par - space$start)) < 1e-10,
              identical(engine$lower, space$lower), identical(engine$upper, space$upper))
  }
  cat(sprintf("R %s (%s), FIMS %s, Rceattle %s, TMB %s\n", getRversion(), R.version$platform,
              utils::packageVersion("FIMS"), utils::packageVersion("Rceattle"),
              utils::packageVersion("TMB")))
  cat("R LAPACK:", La_library(), "\n")
  cat("1964–2026, 15 ages, 63 catches, 116 indices, 126 age compositions, 131 free parameters.\n")
  saved_space <- parameter_space(helpers$prepare_inputs(saved, saved))
  # Test beyond the nearby fitted start and the saved parameters, too.
  j <- seq_along(space$start)
  probes <- list(start = space$start, saved = saved_space$start,
                 shifted = space$start + 0.15 * cos(j),
                 shifted_other = space$start - 0.15 * sin(j))
  stopifnot(all(vapply(probes, function(p) all(p > space$lower & p < space$upper), logical(1L))))
  checks <- check_agreement(engines, probes)
  cat(sprintf("Shared start NLL %.12f, maximum absolute gradient %.8g\n",
              engines$FIMS$fn(space$start), max(abs(engines$FIMS$gr(space$start)))))
  if (check_only) return(invisible(checks))

  trials <- 5L
  evaluations <- time_evaluations(engines, probes, trials)
  control <- list(rel.tol = 1e-12, x.tol = 1e-12, sing.tol = 1e-12,
                  eval.max = 5000L, iter.max = 4000L)
  fitted <- lapply(seq_len(trials), function(trial) {
    order <- rotate_engines(engines, trial)
    setNames(lapply(seq_along(order), function(position) {
      name <- order[[position]]
      result <- fit_conditional(engines[[name]], space, control)
      result$stats <- data.frame(engine = name, trial, order_in_trial = position, result$stats)
      cat(sprintf("Trial %d, %s: %.4f s including final Hessian and Cholesky, score %.4g\n",
                  trial, name, result$stats$total_seconds, result$stats$max_abs_gradient))
      flush.console()
      result
    }), order)
  })
  fits <- do.call(rbind, unlist(lapply(fitted, function(trial) lapply(trial, "[[", "stats")),
                                recursive = FALSE))
  endpoints <- setNames(lapply(names(engines), function(name) fitted[[1L]][[name]]$par), names(engines))
  stopifnot(all(vapply(fitted, function(trial) {
    max(vapply(names(engines), function(name) max(abs(trial[[name]]$par - endpoints[[name]])),
               numeric(1L))) < 1e-6
  }, logical(1L))))
  checks <- rbind(checks, check_agreement(engines, setNames(endpoints, paste0("fit_", names(endpoints)))))
  endpoint_matrix <- do.call(cbind, endpoints)
  gap <- max(apply(endpoint_matrix, 1L, function(x) diff(range(x))))
  stopifnot(gap < 1e-6, diff(range(fits$final_nll)) < 1e-7)
  cat(sprintf("Maximum difference in fitted log parameters across engines %.4g\n", gap))
  for (name in names(engines)) {
    stopifnot(all(vapply(endpoints, function(p) max(abs(engines[[name]]$gr(p))) < 1e-4, logical(1L))))
  }
  coefficients <- data.frame(parameter = space$parameter, start = space$start,
                             lower = space$lower, upper = space$upper, endpoint_matrix)
  tables <- list(evaluations = evaluations, fits = fits, agreement = checks, coefficients = coefficients)
  for (name in names(tables)) {
    utils::write.csv(tables[[name]], file.path(setup$results, paste0("model26_conditional_", name, ".csv")),
                     row.names = FALSE)
  }
  print(aggregate(milliseconds ~ engine + operation, evaluations, median), row.names = FALSE)
  print(aggregate(cbind(refit_seconds, final_hessian_seconds, total_seconds) ~ engine, fits, median),
        row.names = FALSE)
  print(fits[fits$trial == 1L, c("engine", "final_nll", "max_abs_gradient", "min_cholesky_diagonal",
                                  "optimizer_code", "optimizer_message")], row.names = FALSE, digits = 10L)
  cat("PASS: matched objective and derivatives, equivalent interior optima, positive-definite Hessians.\n")
}

if (sys.nframe() == 0L) main("--check" %in% commandArgs(trailingOnly = TRUE))
