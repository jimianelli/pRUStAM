#!/usr/bin/env Rscript
# Run after exporting local-fixtures/perturbed.tsv and building the release
# Rust library. The benchmark uses the native Model 26.0 TMB parameter order.

read_start <- function(path) {
  lines <- readLines(path, warn = FALSE)
  field <- function(name) {
    row <- lines[startsWith(lines, paste0("fit.", name, "\t"))]
    stopifnot(length(row) == 1L)
    value <- strsplit(row, "\t", fixed = TRUE)[[1L]][[3L]]
    scan(text = value, what = double(), quiet = TRUE)
  }
  list(par = field("par"), lower = field("lower"), upper = field("upper"),
       scale = field("perturb_scale"))
}

open_rceattle <- function(root, start) {
  lib <- file.path(root, ".r-lib-rceattle-5.64.0-clean")
  .libPaths(c(lib, file.path(root, ".r-lib-rceattle-builddeps-20261023"),
              path.expand("~/Library/R/4.6/library"), .libPaths()))
  suppressPackageStartupMessages(library(Rceattle))
  stopifnot(as.character(packageVersion("Rceattle")) == "5.64.0.9001",
            as.character(packageVersion("TMB")) == "1.9.21")
  file <- file.path(root, "results", "catch-csv-20261104", "rceattle", "26_0", "fit.rds")
  hash <- "ac11f9a03fd84cb6225188b1c595e016104ccdc4bb642e350e42047efa4dae2e"
  stopifnot(digest::digest(file = file, algo = "sha256") == hash)
  fit <- readRDS(file)
  data <- fit$obj$env$data
  stopifnot(data$styr == 1964L, data$endyr == 2026L, data$nages == 15L,
            is.null(fit$obj$env$random), fit$obj$env$DLL == "ceattle",
            isTRUE(fit$sdrep$pdHess))
  obj <- TMB::MakeADFun(data = data, parameters = fit$estimated_params,
                        map = fit$map$mapFactor, random = NULL, DLL = "ceattle",
                        silent = TRUE)
  saved <- fit$opt$par
  stopifnot(length(saved) == 1266L, identical(names(obj$par), names(saved)),
            max(abs(obj$par - saved)) < 1e-10, identical(start$scale, 0.01),
            max(abs(start$par - (saved + start$scale * sin(seq_along(saved))))) < 1e-14,
            abs(obj$fn(saved) - 751.9895784077122) < 1e-8,
            max(abs(obj$gr(saved))) < 1e-4)

  # Check the exported bounds against the original mapped parameter blocks.
  tagged <- obj$env$parList(1e6 + seq_along(saved))
  bound <- function(blocks) {
    answer <- rep(NA_real_, length(saved))
    for (name in names(tagged)) {
      index <- as.double(tagged[[name]]) - 1e6
      selected <- is.finite(index) & index >= 1 & index <= length(saved) &
        index == trunc(index)
      if (!any(selected)) next
      values <- as.double(blocks[[name]])[selected]
      answer[index[selected]] <- values
      stopifnot(all(answer[index[selected]] == values))
    }
    answer
  }
  stopifnot(identical(start$lower, bound(fit$bounds$lower)),
            identical(start$upper, bound(fit$bounds$upper)),
            all(start$par > start$lower & start$par < start$upper),
            abs(obj$fn(start$par) - 761.56837873238965) < 1e-8)
  list(fn = obj$fn, gr = obj$gr, he = obj$he, saved = saved, hash = hash)
}

open_rust <- function(library, snapshot, n) {
  dll <- dyn.load(library)
  address <- function(name) getNativeSymbolInfo(name, PACKAGE = dll)$address
  load <- address("rust_ebs26_load")
  value <- address("rust_ebs26_value")
  gradient <- address("rust_ebs26_gradient")
  fused <- address("rust_ebs26_value_gradient")
  stats <- tryCatch(address("rust_ebs26_tape_stats"), error = function(e) NULL)
  stopifnot(.C(load, snapshot, status = 0L)$status == 0L)
  list(
    fn = function(x) .C(value, as.double(x), out = double(1L))$out,
    gr = function(x) .C(gradient, as.double(x), out = double(n))$out,
    fg = function(x) .C(fused, as.double(x), out = double(n + 1L))$out,
    tape_stats = if (is.null(stats)) NULL else function() {
      setNames(.C(stats, out = double(3L))$out, c("recordings", "replays", "rejected_replays"))
    }
  )
}

probe_agreement <- function(engines, points) {
  values <- vapply(points, function(x) {
    c(objective = abs(engines$Rust$fn(x) - engines$Rceattle$fn(x)),
      gradient = max(abs(engines$Rust$gr(x) - engines$Rceattle$gr(x))))
  }, numeric(2L))
  errors <- apply(values, 1L, max)
  stopifnot(all(is.finite(errors)), max(errors) < 1e-7)
  errors
}

check_tape_branches <- function(engines, start) {
  read_counts <- engines$Rust$tape_stats
  stopifnot(names(engines$Rceattle$saved)[1L] == "rec_pars")
  # This low mean recruitment drives age-1 abundance below the native floor.
  # Repeat each point to verify that the rebuilt tape is reusable in both branches.
  floored <- start
  floored[1L] <- -20
  points <- list(prime = start, repeat_start = start, cross_floor = floored,
                 repeat_floor = floored, restore = start, repeat_restored = start)
  do.call(rbind, lapply(names(points), function(label) {
    p <- points[[label]]
    before <- read_counts()
    rust <- engines$Rust$fg(p)
    used <- read_counts() - before
    reference <- c(engines$Rceattle$fn(p), as.double(engines$Rceattle$gr(p)))
    difference <- abs(rust - reference) / (1 + abs(reference))
    stopifnot(all(is.finite(difference)), max(difference) < 1e-7,
              abs(rust[1L] - engines$Rust$fn(p)) / (1 + abs(rust[1L])) < 1e-9)
    if (label %in% c("cross_floor", "restore")) {
      stopifnot(used[["rejected_replays"]] == 1, used[["recordings"]] == 1)
    } else if (startsWith(label, "repeat")) {
      stopifnot(used[["replays"]] == 1, used[["recordings"]] == 0)
    }
    data.frame(probe = label, objective_error_scaled = difference[1L],
               gradient_error_scaled = max(difference[-1L]), as.list(used))
  }))
}

seconds <- function() unname(proc.time()[["elapsed"]])

run_evaluations <- function(engines, method, operation, points, n_trials) {
  run_batch <- function(fn, cycles) {
    start <- seconds()
    for (i in seq_len(cycles)) for (p in points) fn(p)
    seconds() - start
  }
  # Reuse exactly the same sequence and count on both sides. Calibrate to
  # at least about 0.2 seconds on the faster side before measuring samples.
  pilot <- vapply(engines, function(e) run_batch(e[[method]], 4L), numeric(1L))
  cycles <- max(4L, min(2048L, ceiling(0.8 / max(min(pilot), 0.001))))
  trials <- lapply(seq_len(n_trials), function(trial) {
    order <- if (trial %% 2L) names(engines) else rev(names(engines))
    elapsed <- vapply(order, function(name)
      run_batch(engines[[name]][[method]], cycles), numeric(1L))
    calls <- cycles * length(points)
    data.frame(operation, trial, engine = order, order_in_trial = seq_along(order),
               calls, elapsed_seconds = unname(elapsed),
               seconds_per_call = unname(elapsed / calls),
               optimizer_iterations = NA_integer_, objective_evaluations = NA_integer_,
               gradient_evaluations = NA_integer_, convergence_code = NA_integer_,
               final_nll = NA_real_, max_abs_gradient = NA_real_)
  })
  do.call(rbind, trials)
}

check_refit_solution <- function(fit, start, score) {
  # PORT can report false convergence when rounding prevents further
  # progress. Preserve that status and check the stationary point directly.
  status_ok <- fit$convergence == 0L ||
    (fit$convergence == 1L && identical(fit$message, "false convergence (8)"))
  if (!status_ok || !is.finite(score) || score >= 1e-4 ||
      !is.finite(fit$objective) || abs(fit$objective - 751.9895784077122) >= 1e-7 ||
      !all(is.finite(fit$par) & fit$par > start$lower & fit$par < start$upper)) {
    stop(sprintf("Rejected refit: %s, code %d, objective %.16g, max |gradient| %.6g",
                 fit$message, fit$convergence, fit$objective, score))
  }
}

run_refits <- function(engines, start, n_trials) {
  control <- list(eval.max = 5000L, iter.max = 4000L, rel.tol = 1e-12,
                  x.tol = 1e-12, sing.tol = 1e-12)
  cat("Bounded nlminb controls",
      paste(names(control), unlist(control), sep = "=", collapse = ", "), "\n")
  ends <- list()
  trials <- lapply(seq_len(n_trials), function(trial) {
    order <- if (trial %% 2L) names(engines) else rev(names(engines))
    rows <- lapply(seq_along(order), function(i) {
      name <- order[[i]]
      engine <- engines[[name]]
      start_time <- seconds()
      fit <- stats::nlminb(start$par, engine$fn, engine$gr, lower = start$lower,
                           upper = start$upper, control = control)
      elapsed <- seconds() - start_time
      score <- max(abs(engine$gr(fit$par)))
      check_refit_solution(fit, start, score)
      if (trial == n_trials) ends[[name]] <<- fit
      data.frame(operation = "Bounded refit", trial, engine = name, order_in_trial = i,
                 calls = 1L, elapsed_seconds = elapsed, seconds_per_call = elapsed,
                 optimizer_iterations = fit$iterations,
                 objective_evaluations = unname(fit$evaluations[["function"]]),
                 gradient_evaluations = unname(fit$evaluations[["gradient"]]),
                 convergence_code = fit$convergence,
                 final_nll = fit$objective, max_abs_gradient = score)
    })
    do.call(rbind, rows)
  })
  list(trials = do.call(rbind, trials), ends = ends)
}

check_refits <- function(engines, fits) {
  reference <- engines$Rceattle
  gap <- max(abs(fits$Rust$par - fits$Rceattle$par))
  nll_gap <- abs(fits$Rust$objective - fits$Rceattle$objective)
  stopifnot(gap < 1e-5, nll_gap < 1e-7)
  rows <- lapply(names(engines), function(name) {
    engine <- engines[[name]]
    fit <- fits[[name]]
    # Use the same native exact Hessian as an untimed independent curvature
    # check at both interior solutions. Neither optimizer receives a Hessian.
    h <- reference$he(fit$par)
    stopifnot(all(is.finite(h)), max(abs(h - t(h))) < 1e-8)
    pivot <- min(diag(chol(h)))
    score <- max(abs(engine$gr(fit$par)))
    error <- max(abs(engine$gr(fit$par) - reference$gr(fit$par)))
    stopifnot(is.finite(pivot), pivot > 0, is.finite(error), error < 1e-7)
    data.frame(engine = name, nll = fit$objective, max_abs_gradient = score,
               gradient_error_vs_rceattle = error, min_rceattle_cholesky_diagonal = pivot,
               positive_definite_rceattle_hessian = pivot > 0,
               max_abs_parameter_difference_vs_saved = max(abs(fit$par - reference$saved)),
               max_abs_parameter_difference_between_engines = gap,
               abs_nll_difference_between_engines = nll_gap,
               iterations = fit$iterations, objective_evaluations = fit$evaluations[["function"]],
               gradient_evaluations = fit$evaluations[["gradient"]],
               convergence = fit$convergence, message = fit$message)
  })
  do.call(rbind, rows)
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) > 3L) {
    stop("Usage: Rscript --vanilla benchmark_model26.R [assessment_root] [perturbed.tsv] [trials]")
  }
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  crate <- dirname(normalizePath(script, mustWork = TRUE))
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
  scratch <- tempfile("model26-bench-")
  dir.create(scratch)
  setwd(scratch)
  on.exit({ setwd(old_dir); unlink(scratch, recursive = TRUE) })
  start <- read_start(snapshot)
  engines <- list(Rust = open_rust(library, snapshot, length(start$par)),
                  Rceattle = open_rceattle(root, start))
  read_counts <- engines$Rust$tape_stats
  branch_checks <- if (is.null(read_counts)) NULL else check_tape_branches(engines, start$par)
  points <- lapply(seq(-0.002, 0.002, length.out = 9L), function(delta)
    start$par + delta * cos(seq_along(start$par)))
  errors <- probe_agreement(engines, points)
  cat(sprintf("Model 26.0 warm start, |Δobjective| <= %.4g, |Δgradient| <= %.4g at %d common points\n",
              errors[["objective"]], errors[["gradient"]], length(points)))
  cat(sprintf("R %s, %s; Rceattle %s; TMB %s; %d paired trials\n",
              getRversion(), R.version$platform, packageVersion("Rceattle"),
              packageVersion("TMB"), n_trials))
  cat("Starting objective, gradient and common bounded nlminb timing\n")
  objective <- run_evaluations(engines, "fn", "Objective", points, n_trials)
  before_gradient <- if (is.null(read_counts)) NULL else read_counts()
  gradient <- run_evaluations(engines, "gr", "Gradient", points, n_trials)
  after_gradient <- if (is.null(read_counts)) NULL else read_counts()
  fits <- run_refits(engines, start, n_trials)
  after_refit <- if (is.null(read_counts)) NULL else read_counts()
  samples <- rbind(objective, gradient, fits$trials)
  diagnostics <- check_refits(engines, fits$ends)
  operations <- unique(samples$operation)
  medians <- data.frame(operation = operations)
  for (name in names(engines)) {
    medians[[paste0(tolower(name), "_seconds")]] <- vapply(operations, function(operation) {
      median(samples$seconds_per_call[samples$operation == operation & samples$engine == name])
    }, numeric(1L))
  }
  medians$rceattle_over_rust <- medians$rceattle_seconds / medians$rust_seconds
  write.csv(medians, file.path(results, "model26_benchmark.csv"), row.names = FALSE)
  write.csv(samples, file.path(results, "model26_benchmark_trials.csv"), row.names = FALSE)
  write.csv(diagnostics, file.path(results, "model26_benchmark_fit_checks.csv"), row.names = FALSE)
  if (!is.null(read_counts)) {
    usage <- rbind(after_gradient - before_gradient, after_refit - after_gradient)
    usage <- data.frame(operation = c("Gradient batches and pilot", "Bounded refit and score checks"), usage)
    write.csv(usage, file.path(results, "model26_tape_usage.csv"), row.names = FALSE)
    write.csv(branch_checks, file.path(results, "model26_tape_branch_checks.csv"), row.names = FALSE)
    print(branch_checks, row.names = FALSE)
    print(usage, row.names = FALSE)
  }
  print(medians, row.names = FALSE, digits = 7L)
  print(diagnostics, row.names = FALSE, digits = 7L)
  cat("PASS: both fits passed gradient, objective and Hessian checks. See reported optimizer status.\n")
}

if (sys.nframe() == 0L) main()
