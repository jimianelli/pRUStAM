#!/usr/bin/env Rscript
# Compare the same Laplace-marginal likelihood in Rust, Rceattle and FIMS.
# Rscript --vanilla benchmark_model26_laplace.R [--check]

marginal_hessian <- function(gradient, x, step = 1e-4) {
  columns <- vapply(seq_along(x), function(i) {
    plus <- minus <- x
    plus[i] <- x[i] + step
    minus[i] <- x[i] - step
    (as.double(gradient(plus)) - as.double(gradient(minus))) / (2 * step)
  }, numeric(length(x)))
  asymmetry <- scaled_difference(columns, t(columns))
  stopifnot(all(is.finite(columns)), asymmetry < 2e-5)
  structure((columns + t(columns)) / 2, raw_asymmetry = asymmetry)
}

scaled_difference <- function(x, y) max(abs(x - y) / (1 + pmax(abs(x), abs(y))))

conditional_mode_check <- function(engine, joint, theta) {
  nll <- engine$fn(theta)
  score <- as.double(engine$gr(theta))
  mode <- as.double(engine$mode(theta))
  p <- c(theta, mode)
  random <- length(theta) + seq_along(mode)
  joint_nll <- joint$fn(p)
  conditional_score <- max(abs(joint$gr(p)[random]))
  factor <- chol(joint$he(p)[random, random, drop = FALSE])
  log_determinant <- 2 * sum(log(diag(factor)))
  reconstructed <- joint_nll + (log_determinant - length(mode) * log(2 * pi)) / 2
  stopifnot(length(score) == 69L, length(mode) == 62L,
            all(is.finite(c(nll, score, mode, reconstructed))),
            conditional_score < 1e-7, abs(nll - reconstructed) < 1e-7)
  list(nll = nll, score = score, mode = mode, joint_nll = joint_nll,
       conditional_score = conditional_score, min_chol = min(diag(factor)),
       log_determinant = log_determinant, reconstruction_error = abs(nll - reconstructed))
}

compare_laplace <- function(engines, joint, points, hessian_point = NULL) {
  comparisons <- list()
  for (label in names(points)) {
    theta <- points[[label]]
    evaluated <- lapply(engines, function(engine) conditional_mode_check(engine, joint, theta))
    if (identical(label, hessian_point)) {
      for (name in names(engines)) evaluated[[name]]$hessian <- engines[[name]]$he(theta)
    }
    comparisons[[label]] <- do.call(rbind, lapply(combn(names(evaluated), 2L, simplify = FALSE), function(pair) {
      a <- evaluated[[pair[1L]]]
      b <- evaluated[[pair[2L]]]
      data.frame(point = label, engine = pair[1L], comparison = pair[2L], nll = a$nll,
                 objective_difference = abs(a$nll - b$nll),
                 gradient_difference = max(abs(a$score - b$score)),
                 scaled_gradient_difference = scaled_difference(a$score, b$score),
                 mode_difference = max(abs(a$mode - b$mode)),
                 conditional_gradient = max(a$conditional_score, b$conditional_score),
                 reconstruction_error = max(a$reconstruction_error, b$reconstruction_error),
                 scaled_hessian_difference = if (is.null(a$hessian)) NA_real_ else
                   scaled_difference(a$hessian, b$hessian))
    }))
  }
  checks <- do.call(rbind, comparisons)
  rownames(checks) <- NULL
  print(checks, row.names = FALSE, digits = 6L)
  stopifnot(all(checks$objective_difference < 1e-7),
            all(checks$scaled_gradient_difference < 2e-7),
            all(checks$mode_difference < 1e-7),
            all(checks$scaled_hessian_difference < 2e-5, na.rm = TRUE))
  checks
}

check_mode_history <- function(engine, joint, points) {
  cold <- lapply(points, function(theta) {
    engine$reset()
    conditional_mode_check(engine, joint, theta)
  })
  orders <- list(forward = names(points), reverse = rev(names(points)))
  checks <- do.call(rbind, lapply(names(orders), function(order) {
    engine$reset()
    do.call(rbind, lapply(orders[[order]], function(label) {
      warm <- conditional_mode_check(engine, joint, points[[label]])
      reference <- cold[[label]]
      data.frame(order, point = label, objective_difference = abs(warm$nll - reference$nll),
                 scaled_gradient_difference = scaled_difference(warm$score, reference$score),
                 mode_difference = max(abs(warm$mode - reference$mode)),
                 max_inner_score = max(warm$conditional_score, reference$conditional_score))
    }))
  }))
  stopifnot(all(checks$objective_difference < 1e-7),
            all(checks$scaled_gradient_difference < 2e-7), all(checks$mode_difference < 1e-7))
  print(checks, row.names = FALSE, digits = 5L)
  checks
}

fitted_series <- function(d, p) {
  n <- matrix(0, d$na, d$ny)
  n[, 1L] <- d$initial_numbers
  n[1L, -1L] <- exp(p[d$ny + length(d$indices) + 1L] + tail(p, d$ny - 1L))
  z <- d$mortality + sweep(d$fishery_selectivity, 2L, exp(p[seq_len(d$ny)]), "*")
  for (year in seq_len(d$ny - 1L)) {
    survivors <- n[, year] * exp(-z[, year])
    n[-1L, year + 1L] <- survivors[-d$na]
    n[d$na, year + 1L] <- n[d$na, year + 1L] + survivors[d$na]
  }
  data.frame(year = d$years, recruitment = n[1L, ],
             ssb = colSums(n * exp(-z * d$spawn_fraction) * d$spawning_weights * d$female * d$maturity))
}

run_laplace <- function(crate, check_only = FALSE) {
  setup <- load_conditional_benchmark(crate)
  helpers <- setup$helpers
  d <- setup$data
  whole <- setup$space
  fixed <- seq_len(d$ny + length(d$indices) + 1L)
  random <- setdiff(seq_along(whole$start), fixed)
  space <- lapply(whole, "[", fixed)
  stopifnot(length(fixed) == 69L, length(random) == 62L)
  scratch <- tempfile("model26-laplace-")
  dir.create(scratch)
  previous <- setwd(scratch)
  on.exit({ FIMS::clear(); setwd(previous); unlink(scratch, recursive = TRUE) })
  engines <- list(
    Rust = helpers$open_rust_laplace(setup$library, d, whole$start),
    Rceattle = helpers$initialize_laplace_rceattle(setup$root, d, setup$saved),
    FIMS = helpers$initialize_laplace_fims(d, helpers$set_real, helpers$set_variables)
  )
  # An ordinary joint tape is an independent check of the inner gradients,
  # curvature and Laplace correction used by the three marginal evaluators.
  joint <- engines$Rceattle$joint
  for (name in names(engines)) {
    engine <- engines[[name]]
    stopifnot(length(engine$par) == length(fixed), max(abs(engine$par - space$start)) < 1e-10)
    if (!is.null(engine$lower)) {
      stopifnot(identical(engine$lower, space$lower), identical(engine$upper, space$upper))
    }
    engines[[name]]$he <- local({
      gradient <- engine$gr
      function(x) marginal_hessian(gradient, x)
    })
    engines[[name]]$reset()
  }
  cat(sprintf("R %s (%s), FIMS %s, Rceattle %s, TMB %s\n", getRversion(), R.version$platform,
              utils::packageVersion("FIMS"), utils::packageVersion("Rceattle"),
              utils::packageVersion("TMB")))
  cat("1964–2026, 69 outer parameters and 62 untruncated Gaussian recruitment deviations.\n")
  saved <- parameter_space(helpers$prepare_inputs(setup$saved, setup$saved))$start[fixed]
  j <- seq_along(fixed)
  probes <- list(start = space$start, saved = saved, shift = space$start + 0.15 * cos(j),
                 shift_other = space$start - 0.15 * sin(j))
  stopifnot(all(vapply(probes, function(x) all(x > space$lower & x < space$upper), logical(1L))))
  checks <- compare_laplace(engines, joint, probes, hessian_point = "start")
  history <- check_mode_history(engines$Rust, joint, probes)
  reference <- engines$Rceattle
  hessian_step_check <- scaled_difference(reference$he(space$start),
                                         marginal_hessian(reference$gr, space$start, step = 5e-5))
  stopifnot(hessian_step_check < 2e-5)
  cat(sprintf("Marginal Hessian check at half the difference step: %.6g scaled difference\n", hessian_step_check))
  direction <- cos(j)
  direction <- direction / sqrt(sum(direction^2))
  for (name in names(engines)) {
    engine <- engines[[name]]
    delta <- 1e-4
    slope <- (engine$fn(space$start + delta * direction) - engine$fn(space$start - delta * direction)) / (2 * delta)
    analytic <- sum(as.double(engine$gr(space$start)) * direction)
    stopifnot(scaled_difference(slope, analytic) < 1e-6)
    cat(sprintf("%s directional derivative versus central objective difference: %.6g absolute\n",
                name, abs(slope - analytic)))
  }
  if (check_only) {
    cat("PASS: marginal objective and derivative parity at the shared probes.\n")
    return(invisible(checks))
  }

  trials <- 3L
  cat("Timing warm evaluation batches, including one pass over the four marginal Hessians per trial and engine.\n")
  evaluations <- time_evaluations(engines, probes, trials, hessian_points = probes)
  control <- list(rel.tol = 1e-12, x.tol = 1e-12, sing.tol = 1e-12,
                  eval.max = 5000L, iter.max = 4000L)
  fitted <- lapply(seq_len(trials), function(trial) {
    order <- rotate_engines(engines, trial)
    setNames(lapply(seq_along(order), function(position) {
      name <- order[position]
      engine <- engines[[name]]
      result <- fit_conditional(engine, space, control, polish_tolerance = 1e-6)
      inner <- conditional_mode_check(engine, joint, result$par)
      result$mode <- inner$mode
      result$stats <- data.frame(engine = name, trial, order_in_trial = position, result$stats,
                                 joint_nll_at_mode = inner$joint_nll,
                                 inner_max_abs_gradient = inner$conditional_score,
                                 inner_min_cholesky_diagonal = inner$min_chol,
                                 inner_log_determinant = inner$log_determinant,
                                 laplace_reconstruction_error = inner$reconstruction_error)
      cat(sprintf("Trial %d, %s: %.4f s including final Hessian and Cholesky; outer score %.4g, inner score %.4g\n",
                  trial, name, result$stats$total_seconds, result$stats$max_abs_gradient, inner$conditional_score))
      flush.console()
      result
    }), order)
  })
  fits <- do.call(rbind, unlist(lapply(fitted, function(trial) lapply(trial, "[[", "stats")),
                                recursive = FALSE))
  fitted_parameters <- function(result) c(result$par, result$mode)
  reference_fit <- fitted_parameters(fitted[[1L]]$Rceattle)
  for (trial in fitted) {
    stopifnot(all(vapply(trial, function(result) max(abs(fitted_parameters(result) - reference_fit)) < 2e-5,
                         logical(1L))))
  }
  stopifnot(diff(range(fits$final_nll)) < 1e-7)
  endpoints <- setNames(lapply(names(engines), function(name) fitted[[1L]][[name]]$par), names(engines))
  checks <- rbind(checks, compare_laplace(engines, joint, setNames(endpoints, paste0("fit_", names(endpoints)))))

  joint_estimates <- utils::read.csv(file.path(setup$results, "model26_conditional_coefficients.csv"))
  stopifnot(identical(joint_estimates$parameter, whole$parameter),
            max(abs(joint_estimates$start - whole$start)) < 1e-10,
            identical(joint_estimates$lower, whole$lower), identical(joint_estimates$upper, whole$upper))
  coefficients <- data.frame(parameter = whole$parameter,
                             role = c(rep("estimated", length(fixed)), rep("mode", length(random))),
                             start = whole$start, lower = c(space$lower, rep(-Inf, length(random))),
                             upper = c(space$upper, rep(Inf, length(random))))
  for (name in names(engines)) {
    coefficients[[paste0(name, "_joint")]] <- joint_estimates[[name]]
    coefficients[[paste0(name, "_laplace")]] <- fitted_parameters(fitted[[1L]][[name]])
  }
  series <- do.call(rbind, lapply(names(engines), function(name) {
    do.call(rbind, lapply(c("joint", "laplace"), function(method) {
      data.frame(engine = name, method = method, fitted_series(d, coefficients[[paste(name, method, sep = "_")]]))
    }))
  }))
  tables <- list(evaluations = evaluations, fits = fits, agreement = checks, mode_history = history,
                 coefficients = coefficients, series = series)
  for (name in names(tables)) {
    utils::write.csv(tables[[name]], file.path(setup$results, paste0("model26_laplace_", name, ".csv")),
                     row.names = FALSE)
  }
  print(aggregate(milliseconds ~ engine + operation, evaluations, median), row.names = FALSE)
  print(aggregate(cbind(refit_seconds, final_hessian_seconds, total_seconds) ~ engine, fits, median),
        row.names = FALSE)
  print(fits[fits$trial == 1L, c("engine", "final_nll", "max_abs_gradient", "inner_max_abs_gradient",
                                  "min_cholesky_diagonal", "inner_min_cholesky_diagonal", "optimizer_message")],
        row.names = FALSE, digits = 10L)
  cat("PASS: matched marginal objectives, equivalent interior optima, positive-definite inner and outer Hessians.\n")
}

if (sys.nframe() == 0L) {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  crate <- dirname(normalizePath(script, mustWork = TRUE))
  source(file.path(crate, "benchmark_model26_conditional.R"))
  run_laplace(crate, "--check" %in% commandArgs(trailingOnly = TRUE))
}
