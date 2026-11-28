#!/usr/bin/env Rscript
# Rscript --vanilla benchmark_spde_poisson_profile.R [--check-tmb|--wide]
# Profile kappa for the matched 200 by 200 Poisson SPDE experiment.
# --check-tmb checks the saved unit-domain profile against TMB.
# --wide profiles both engines on the 4 by 4 domain using the saved joint fits.

make_spde_poisson_profile <- function(engine, lower, upper, initial_tau) {
  results <- list()
  profile <- function(log_kappa) {
    key <- sprintf("%.17g", log_kappa)
    if (!is.null(results[[key]])) return(results[[key]])
    start_tau <- if (length(results)) {
      previous <- do.call(rbind, results)
      distance <- abs(previous[, "log_kappa"] - log_kappa)
      closest <- which.min(distance)
      if (distance[closest] < 1e-12) return(previous[closest, ])
      unname(previous[closest, "log_tau"])
    } else {
      initial_tau
    }
    score <- function(log_tau) as.double(engine$gr(c(log_tau, log_kappa)))[1L]
    start_score <- score(start_tau)
    stopifnot(is.finite(start_score))

    # Use the exact log(tau) score to find a nearby bracket, expanding
    # towards the appropriate search bound if the optimum moved far.
    log_tau <- start_tau
    if (abs(start_score) > 1e-6) {
      direction <- -sign(start_score)
      step <- 0.002
      repeat {
        endpoint <- min(upper[1L], max(lower[1L], start_tau + direction * step))
        endpoint_score <- score(endpoint)
        stopifnot(is.finite(endpoint_score))
        if (sign(endpoint_score) != sign(start_score)) {
          bracket <- order(c(start_tau, endpoint))
          log_tau <- stats::uniroot(score, sort(c(start_tau, endpoint)),
                                     f.lower = c(start_score, endpoint_score)[bracket[1L]],
                                     f.upper = c(start_score, endpoint_score)[bracket[2L]],
                                     tol = 1e-10)$root
          break
        }
        if (endpoint %in% c(lower[1L], upper[1L])) {
          log_tau <- endpoint
          break
        }
        step <- step * 2
      }
    }
    eta <- c(log_tau, log_kappa)
    nll <- engine$fn(eta)
    gradient <- engine$gr(eta)
    projected <- spde_kappa_project_score(gradient, eta, lower, upper)$score
    stopifnot(all(is.finite(c(nll, projected))), abs(projected[1L]) < 1e-4)
    result <- c(log_tau = log_tau, log_kappa = log_kappa, nll = nll,
                score_log_tau = gradient[1L], score_log_kappa = gradient[2L])
    results[[key]] <<- result
    cat(sprintf("Profile kappa %.8g, tau %.8g, NLL %.12f, projected tau score %.3g\n",
                exp(log_kappa), exp(log_tau), nll, projected[1L]))
    flush(stdout())
    result
  }

  list(at = profile, evaluated = function() do.call(rbind, results))
}

spde_poisson_kappa_profile <- function(engine, lower, upper, side, exposure,
                                       initial_tau = engine$par[1L]) {
  nuisance <- make_spde_poisson_profile(engine, lower, upper, initial_tau)
  profile <- nuisance$at

  best <- profile(lower[2L])
  stopifnot(best[["score_log_kappa"]] >= 0)
  cutoff <- stats::qchisq(0.95, df = 1L) / 2
  excess <- function(log_kappa) profile(log_kappa)[["nll"]] - best[["nll"]] - cutoff
  for (low in log(c(0.2, 0.75, 1.5))) profile(low)
  fixed <- profile(log(3))
  above <- log(c(3, 6, 12, 24, 48, exp(upper[2L])))
  for (high in above) {
    high_value <- excess(high)
    if (high_value >= 0) break
  }
  clipped <- high_value < 0
  crossing <- if (clipped) upper[2L] else {
    evaluated <- nuisance$evaluated()
    difference <- evaluated[, "nll"] - best[["nll"]] - cutoff
    closest <- which.min(abs(difference))
    if (abs(difference[closest]) < 1e-4) {
      evaluated[closest, "log_kappa"]
    } else {
      lo <- max(evaluated[difference <= 0 & evaluated[, "log_kappa"] < high, "log_kappa"])
      hi <- min(evaluated[difference >= 0 & evaluated[, "log_kappa"] > lo, "log_kappa"])
      stats::uniroot(excess, c(lo, hi), tol = 1e-6)$root
    }
  }
  end <- profile(crossing)
  profile_data <- as.data.frame(nuisance$evaluated(), row.names = NULL)
  profile_data <- profile_data[order(profile_data$log_kappa), , drop = FALSE]
  profile_data$effects <- side^2L
  profile_data$kappa <- exp(profile_data$log_kappa)
  profile_data$tau <- exp(profile_data$log_tau)
  profile_data$delta_nll <- profile_data$nll - best[["nll"]]
  stopifnot(min(profile_data$delta_nll) > -1e-6)
  if (!clipped) stopifnot(abs(end[["nll"]] - best[["nll"]] - cutoff) < 1e-4)

  summary <- data.frame(effects = side^2L, exposure, tau = exp(best[["log_tau"]]),
                        kappa = exp(best[["log_kappa"]]), nll = best[["nll"]],
                        kappa_search_lower = exp(lower[2L]), kappa_search_upper = exp(upper[2L]),
                        kappa_profile_lower = exp(lower[2L]), kappa_profile_upper = exp(crossing),
                        profile_lower_at_bound = TRUE, profile_upper_at_bound = clipped,
                        profile_level = 0.95, profile_nll_cutoff = cutoff,
                        upper_delta_nll = end[["nll"]] - best[["nll"]],
                        fixed_kappa_tau = exp(fixed[["log_tau"]]),
                        fixed_kappa_delta_nll = fixed[["nll"]] - best[["nll"]])
  list(profile = profile_data, profile_interval = summary)
}

spde_poisson_wide_profile <- function(engine, lower, upper, center, fit_nll) {
  if (is.function(engine$reset)) engine$reset()
  began <- proc.time()[["elapsed"]]
  nuisance <- make_spde_poisson_profile(engine, lower, upper, center[1L])
  profile <- nuisance$at
  best <- profile(center[2L])
  cutoff <- stats::qchisq(0.95, df = 1L) / 2
  score <- spde_kappa_project_score(best[c("score_log_tau", "score_log_kappa")],
                                    best[c("log_tau", "log_kappa")], lower, upper)$score
  stopifnot(abs(best[["nll"]] - fit_nll) < 1e-6, max(abs(score)) < 1e-4)
  delta <- function(log_kappa) profile(log_kappa)[["nll"]] - best[["nll"]]

  limit <- function(direction, bound) {
    inside <- center[2L]
    step <- 0.125
    repeat {
      outside <- min(upper[2L], max(lower[2L], center[2L] + direction * step))
      increase <- delta(outside)
      if (increase >= cutoff) break
      if (outside == bound) return(list(log_kappa = outside, increase = increase, at_bound = TRUE))
      inside <- outside
      step <- step * 2
    }
    root <- stats::uniroot(function(x) delta(x) - cutoff, sort(c(inside, outside)), tol = 1e-7)$root
    increase <- delta(root)
    stopifnot(abs(increase - cutoff) < 1e-4)
    profile((center[2L] + root) / 2)
    list(log_kappa = root, increase = increase, at_bound = FALSE)
  }
  low <- limit(-1, lower[2L])
  high <- limit(1, upper[2L])
  elapsed <- proc.time()[["elapsed"]] - began

  data <- as.data.frame(nuisance$evaluated(), row.names = NULL)
  data <- data[order(data$log_kappa), , drop = FALSE]
  data$kappa <- exp(data$log_kappa)
  data$tau <- exp(data$log_tau)
  data$delta_nll <- data$nll - best[["nll"]]
  stopifnot(all(data$delta_nll >= -1e-6), elapsed >= 0)
  summary <- data.frame(tau = exp(best[["log_tau"]]), kappa = exp(best[["log_kappa"]]), nll = best[["nll"]],
                        kappa_search_lower = exp(lower[2L]), kappa_search_upper = exp(upper[2L]),
                        kappa_profile_lower = exp(low$log_kappa), kappa_profile_upper = exp(high$log_kappa),
                        profile_lower_at_bound = low$at_bound, profile_upper_at_bound = high$at_bound,
                        profile_level = 0.95, profile_nll_cutoff = cutoff,
                        lower_delta_nll = low$increase, upper_delta_nll = high$increase,
                        profile_seconds = elapsed, profile_evaluations = nrow(data))
  list(profile = data, profile_interval = summary)
}

open_spde_poisson_profile_tmb <- function(crate, case, y, exposure, start) {
  source(file.path(crate, "benchmark_spde_kappa.R"), local = TRUE)
  source(file.path(crate, "benchmark_spde_kappa_tmb.R"), local = TRUE)
  .libPaths(c(Sys.getenv("EBS_MODEL26_FIMS_LIBRARY", "/private/tmp/fims-rust-reference/lib"),
              path.expand("~/Library/R/4.6/library"), .libPaths()))
  stopifnot(as.character(utils::packageVersion("TMB")) == "1.9.21")
  dll <- Sys.getenv("EBS_SPDE_KAPPA_TMB_DLL")
  if (nzchar(dll)) {
    stopifnot(identical(dyn.load(normalizePath(dll, mustWork = TRUE))[["name"]], "spde_gaussian_kappa_tmb"))
  } else {
    scratch <- tempfile("spde-profile-tmb-")
    dir.create(scratch)
    on.exit(unlink(scratch, recursive = TRUE))
    compile_spde_kappa_tmb(crate, scratch)
  }
  reference <- spde_kappa_reference(case)
  open_spde_kappa_tmb(spde_laplacian(case), reference$laplacian_eigenvalues, case$h, y,
                      case$sigma, start = start, family = "poisson", log_exposure = log(exposure))
}

run_spde_poisson_wide_profile <- function(crate, side = 200L, domain_side = 4) {
  Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1", MKL_NUM_THREADS = "1")
  source(file.path(crate, "benchmark_spde_poisson_rust.R"), local = TRUE)

  simulation <- simulate_spde_poisson(side, domain_side = domain_side)
  case <- simulation$case
  y <- simulation$y
  exposure <- simulation$exposure
  space <- spde_kappa_space()
  prefix <- file.path(crate, "results", sprintf("spde_%d_kappa_poisson_domain%s_", side^2L, domain_side))
  fit <- subset(utils::read.csv(paste0(prefix, "fits.csv")), trial == 1L)
  recorded_space <- c("start_tau", "start_kappa", "tau_lower", "kappa_lower", "tau_upper", "kappa_upper")
  expected_space <- exp(c(space$start, space$lower, space$upper))
  stopifnot(identical(sort(fit$engine), c("Rust sparse", "TMB")), all(fit$effects == side^2L),
            all(fit$domain_side == domain_side), all(fit$exposure == exposure),
            all(abs(fit$grid_spacing - case$h) < 1e-12),
            all(abs(sweep(as.matrix(fit[recorded_space]), 2L, expected_space, "-")) < 1e-12),
            diff(range(log(fit$kappa))) < 1e-4, diff(range(log(fit$tau))) < 1e-4)
  center <- c(mean(log(fit$tau)), mean(log(fit$kappa)))

  ext <- if (Sys.info()[["sysname"]] == "Darwin") ".dylib" else ".so"
  library <- Sys.getenv("EBS_MODEL26_BENCHMARK_LIBRARY",
                        file.path(crate, "target", "release", paste0("libebs_pollock_rust", ext)))
  engines <- list(`Rust sparse` = open_spde_poisson_rust(library, y, side, case$h, log(exposure), space$start),
                  TMB = open_spde_poisson_profile_tmb(crate, case, y, exposure, space$start))
  result <- lapply(names(engines), function(engine) {
    cat(sprintf("%s profile on a %g by %g domain (%d effects)\n", engine, domain_side, domain_side, side^2L))
    flush(stdout())
    engine_fit <- fit[fit$engine == engine, ]
    profiled <- spde_poisson_wide_profile(engines[[engine]], space$lower, space$upper, center, engine_fit$final_nll)
    lapply(profiled, function(table) {
      data.frame(engine, domain_side, grid_spacing = case$h, effects = side^2L, exposure, table)
    })
  })
  profile <- do.call(rbind, lapply(result, `[[`, "profile"))
  interval <- do.call(rbind, lapply(result, `[[`, "profile_interval"))
  stopifnot(diff(range(interval$kappa_profile_lower)) < 1e-4, diff(range(interval$kappa_profile_upper)) < 1e-4,
            diff(range(interval$nll)) < 1e-6, all(abs(profile$score_log_tau) < 1e-4),
            all(interval$profile_seconds > 0))
  utils::write.csv(profile, paste0(prefix, "profile.csv"), row.names = FALSE)
  utils::write.csv(interval, paste0(prefix, "profile_interval.csv"), row.names = FALSE)
  print(interval, row.names = FALSE, digits = 9L)
  cat("PASS: both engines profiled the same Poisson field and matched both kappa endpoints.\n")
}

check_spde_poisson_profile_tmb <- function(crate, case, y, exposure, prefix, space) {
  interval <- utils::read.csv(paste0(prefix, "profile_interval.csv"))
  profile <- utils::read.csv(paste0(prefix, "profile.csv"))
  stopifnot(nrow(interval) == 1L, interval$effects == length(y), interval$exposure == exposure,
            interval$profile_lower_at_bound, !interval$profile_upper_at_bound)
  ends <- log(c(interval$kappa_profile_lower, interval$kappa_profile_upper))
  points <- profile[vapply(ends, function(k) which.min(abs(profile$log_kappa - k)), integer(1L)), ]
  stopifnot(max(abs(points$log_kappa - ends)) < 1e-12, abs(points$delta_nll[1L]) < 1e-9,
            abs(points$delta_nll[2L] - interval$upper_delta_nll) < 1e-9)

  engine <- open_spde_poisson_profile_tmb(crate, case, y, exposure, space$start)
  tmb <- vapply(seq_len(nrow(points)), function(i) {
    eta <- c(points$log_tau[i], points$log_kappa[i])
    c(nll = engine$fn(eta), score = as.double(engine$gr(eta))[1L])
  }, c(nll = 0, score = 0))
  value <- tmb["nll", ]
  score <- tmb["score", ]
  delta <- value - value[1L]
  stopifnot(all(is.finite(tmb)), max(abs(value - points$nll)) < 1e-6,
            max(abs(delta - points$delta_nll)) < 1e-6, max(abs(score - points$score_log_tau)) < 1e-5,
            max(abs(score)) < 1e-4, abs(delta[2L] - interval$profile_nll_cutoff) < 1e-4)
  data.frame(endpoint = c("lower", "upper"), effects = length(y), seed = 38200L, exposure,
             tau = points$tau, kappa = points$kappa, nll_rust = points$nll, nll_tmb = value,
             nll_difference_tmb_minus_rust = value - points$nll,
             delta_nll_rust = points$delta_nll, delta_nll_tmb = delta,
             delta_nll_difference_tmb_minus_rust = delta - points$delta_nll,
             score_log_tau_rust = points$score_log_tau, score_log_tau_tmb = score,
             score_difference_tmb_minus_rust = score - points$score_log_tau,
             nominal_delta_nll_cutoff = interval$profile_nll_cutoff)
}

run_spde_poisson_profile <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  stopifnot(!length(args) || (length(args) == 1L && args %in% c("--check-tmb", "--wide")))
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  crate <- dirname(normalizePath(script, mustWork = TRUE))
  source(file.path(crate, "benchmark_spde.R"))
  source(file.path(crate, "benchmark_spde_kappa_reference.R"))
  if (identical(args, "--wide")) {
    return(run_spde_poisson_wide_profile(crate))
  }

  side <- 200L
  simulation <- simulate_spde_poisson(side)
  case <- simulation$case
  y <- simulation$y
  exposure <- simulation$exposure
  space <- spde_kappa_space()
  prefix <- file.path(crate, "results", "spde_40000_kappa_poisson_")
  if (length(args)) {
    result <- check_spde_poisson_profile_tmb(crate, case, y, exposure, prefix, space)
    utils::write.csv(result, paste0(prefix, "profile_tmb_check.csv"), row.names = FALSE)
    print(result, row.names = FALSE, digits = 12L)
    cat("PASS: TMB agrees at both native Rust Poisson profile endpoints.\n")
    return(invisible(NULL))
  }

  source(file.path(crate, "benchmark_spde_poisson_rust.R"))
  ext <- if (Sys.info()[["sysname"]] == "Darwin") ".dylib" else ".so"
  library <- file.path(crate, "target", "release", paste0("libebs_pollock_rust", ext))
  engine <- open_spde_poisson_rust(library, y, side, case$h, log(exposure), space$start)
  fit_path <- paste0(prefix, "fits.csv")
  initial_tau <- if (file.exists(fit_path)) {
    fit <- subset(read.csv(fit_path), engine == "Rust sparse" & effects == side^2L & exposure == 400)
    stopifnot(nrow(fit) == 1L, fit$tau > 0, is.finite(fit$tau))
    log(fit$tau)
  } else space$start[1L]
  result <- spde_poisson_kappa_profile(engine, space$lower, space$upper, side, exposure, initial_tau)
  for (table in names(result)) {
    path <- paste0(prefix, table, ".csv")
    utils::write.csv(result[[table]], path, row.names = FALSE)
  }
  print(result$profile_interval, row.names = FALSE, digits = 9L)
  cat("PASS: bounded nuisance-scale fits and nominal Poisson profile cutoff checked.\n")
}

if (sys.nframe() == 0L) run_spde_poisson_profile()
