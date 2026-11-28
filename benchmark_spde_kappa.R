#!/usr/bin/env Rscript
# Estimate both SPDE scales and compare their marginal uncertainty.
# Rscript --vanilla benchmark_spde_kappa.R [gaussian|poisson] [grid side] [domain side] [--boundary-only]
# EBS_SPDE_KAPPA_TMB_DLL can point to a prebuilt copy of the TMB template.

spde_laplacian <- function(case) {
  side <- case$side
  stencil <- Matrix::bandSparse(side, k = c(0L, 1L), symmetric = TRUE,
                               diagonals = list(rep(2, side), rep(-1, side - 1L)))
  id <- Matrix::Diagonal(side)
  Matrix::forceSymmetric((kronecker(id, stencil) + kronecker(stencil, id)) / case$h^2)
}

spde_kappa_marginal_hessian <- function(score, eta, step = 1e-3) {
  direction <- diag(step, length(eta))
  hessian <- vapply(seq_along(eta), function(i) {
    (as.double(score(eta + direction[, i])) - as.double(score(eta - direction[, i]))) / (2 * step)
  }, numeric(length(eta)))
  stopifnot(all(is.finite(hessian)))
  asymmetry <- max(abs(hessian - t(hessian)) / (1 + abs(hessian)))
  if (asymmetry >= 1e-4) {
    stop(sprintf("Scaled marginal Hessian asymmetry %.3g at log tau %.8g and log kappa %.8g (step %.3g): %s",
                 asymmetry, eta[1L], eta[2L], step, paste(format(hessian, digits = 9L), collapse = ", ")))
  }
  (hessian + t(hessian)) / 2
}

fit_spde_kappa_engine <- function(engine, start, lower, upper, inner_score, minimum_inner,
                                  polish, project_score, objective_roundoff = 0) {
  engine$reset()
  began <- proc.time()[["elapsed"]]
  fit <- stats::nlminb(start, engine$fn, engine$gr, lower = lower, upper = upper,
                       control = list(rel.tol = 1e-12, x.tol = 1e-12, sing.tol = 1e-12,
                                      eval.max = 1000L, iter.max = 500L))
  optimizer_seconds <- proc.time()[["elapsed"]] - began
  engine$he <- function(eta) {
    # A vanishing kappa effect near a bound can leave a small mixed slope.
    # A wider difference there keeps cancellation from dominating the check.
    at_bound <- min(eta - lower, upper - eta) <= 1e-7
    spde_kappa_marginal_hessian(engine$gr, eta, step = if (at_bound) 1e-2 else 1e-3)
  }
  polished <- polish(engine, fit$par, lower, upper, objective_roundoff = objective_roundoff)
  eta <- polished$par
  refit_seconds <- proc.time()[["elapsed"]] - began
  before_hessian <- proc.time()[["elapsed"]]
  hessian <- engine$he(eta)
  final_hessian_seconds <- proc.time()[["elapsed"]] - before_hessian
  hessian_eigenvalue <- min(eigen(hessian, symmetric = TRUE, only.values = TRUE)$values)
  final_nll <- engine$fn(eta)
  score <- as.double(engine$gr(eta))
  projected <- project_score(score, eta, lower, upper)$score
  u <- engine$mode(eta)
  latent_score <- max(abs(inner_score(eta, u)))
  min_inner <- minimum_inner(eta, u)
  margin <- min(eta - lower, upper - eta)
  if (max(abs(projected)) >= 1e-4) {
    stop(sprintf("Projected gradient %.6g at tau %.9g and kappa %.9g after %d polish steps (PORT code %d)",
                 max(abs(projected)), exp(eta[1L]), exp(eta[2L]), polished$steps, fit$convergence))
  }
  stopifnot(all(is.finite(c(final_nll, score, u, latent_score, min_inner))),
            final_nll <= engine$fn(start), max(abs(projected)) < 1e-4,
            latent_score < 1e-4, min_inner > 0, fit$convergence %in% c(0L, 1L),
            margin >= -1e-8)
  if (margin > 1e-7) stopifnot(hessian_eigenvalue > 0)
  list(par = eta, hessian = hessian,
       stats = data.frame(tau = exp(eta[1L]), kappa = exp(eta[2L]), final_nll,
                          optimizer_code = fit$convergence, optimizer_message = fit$message,
                          iterations = fit$iterations, polish_steps = polished$steps,
                          polish_hessians = polished$hessians, optimizer_seconds, refit_seconds,
                          final_hessian_seconds, max_abs_gradient = max(abs(score)),
                          max_projected_gradient = max(abs(projected)), inner_max_abs_gradient = latent_score,
                          min_outer_eigenvalue = hessian_eigenvalue, inner_eigenvalue_lower_bound = min_inner,
                          bound_active = margin <= 1e-7))
}

spde_kappa_uncertainty_row <- function(method, fit, covariance, kappa_se = NA_real_) {
  kappa <- exp(fit$par[2L])
  log_tau_se <- sqrt(covariance[1L, 1L])
  log_kappa_se <- sqrt(covariance[2L, 2L])
  if (is.na(kappa_se)) kappa_se <- kappa * log_kappa_se
  data.frame(method, tau = exp(fit$par[1L]), kappa, log_tau_se, log_kappa_se, kappa_se,
             log_scale_correlation = covariance[1L, 2L] / (log_tau_se * log_kappa_se),
             kappa_log_wald_lower = exp(fit$par[2L] - stats::qnorm(0.975) * log_kappa_se),
             kappa_log_wald_upper = exp(fit$par[2L] + stats::qnorm(0.975) * log_kappa_se))
}

spde_kappa_boundary_diagnostics <- function(engines, eta, hessian, lower, upper, modules, save) {
  stopifnot(abs(eta[2L] - lower[2L]) < 1e-7, is.function(engines[[1L]]$uncertainty))
  chol(hessian)
  rust <- engines[[1L]]$uncertainty(eta, hessian)
  tmb <- modules$spde_kappa_sdreport(engines$TMB, eta, hessian = hessian)
  tmb_kappa <- unname(tmb$kappa[1L, "Estimate"])
  tmb_se <- unname(tmb$kappa[1L, "Std. Error"])
  tmb_log_kappa_se <- unname(tmb$fixed["log_kappa", "Std. Error"])
  stopifnot(tmb$pd_hessian, abs(tmb_kappa - rust$kappa) < 1e-10,
            abs(tmb_se - rust$se_kappa) < 1e-8, abs(tmb_log_kappa_se - rust$se_log_kappa) < 1e-8)
  tmb_default <- modules$spde_kappa_sdreport(engines$TMB, eta)
  tmb_default_se <- unname(tmb_default$kappa[1L, "Std. Error"])
  stopifnot(tmb_default$pd_hessian, abs(tmb_default$kappa[1L, "Estimate"] - tmb_kappa) < 1e-10,
            abs(tmb_default_se / rust$se_kappa - 1) < 0.005)
  diagnostic <- do.call(rbind, lapply(seq_along(engines), function(i) {
    score <- as.double(engines[[i]]$gr(eta))
    projected <- modules$spde_kappa_project_score(score, eta, lower, upper)$score
    stopifnot(max(abs(projected)) < 1e-4)
    data.frame(method = c("Rust delta method", "TMB sdreport with Rust Hessian")[i],
               tau = exp(eta[1L]), kappa = c(rust$kappa, tmb_kappa)[i],
               log_kappa_se = c(rust$se_log_kappa, tmb_log_kappa_se)[i],
               kappa_se = c(rust$se_kappa, tmb_se)[i], kappa_gradient = score[2L],
               max_projected_gradient = max(abs(projected)), bound_active = TRUE)
  }))
  diagnostic <- rbind(diagnostic, transform(diagnostic[2L, ], method = "TMB sdreport with TMB Hessian",
                                            log_kappa_se = unname(tmb_default$fixed["log_kappa", "Std. Error"]),
                                            kappa_se = tmb_default_se))
  save("boundary_delta", diagnostic)
  print(diagnostic, row.names = FALSE, digits = 9L)
  flush.console()
}

run_spde_kappa <- function(crate, side, family, boundary_only = FALSE, domain_side = 1) {
  # Isolate the sourced entry points from this CLI.
  modules <- new.env(parent = environment())
  source_files <- c("benchmark_spde.R", "benchmark_spde_kappa_tmb.R",
                    "benchmark_spde_kappa_reference.R",
                    if (family == "gaussian") "benchmark_spde_kappa_rust.R" else "benchmark_spde_poisson_rust.R")
  for (file in source_files) sys.source(file.path(crate, file), envir = modules)
  Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1", MKL_NUM_THREADS = "1")
  tmb_lib <- Sys.getenv("EBS_MODEL26_FIMS_LIBRARY", "/private/tmp/fims-rust-reference/lib")
  .libPaths(c(tmb_lib, path.expand("~/Library/R/4.6/library"), .libPaths()))
  stopifnot(as.character(utils::packageVersion("TMB")) == "1.9.21")
  library_suffix <- if (Sys.info()[["sysname"]] == "Darwin") ".dylib" else ".so"
  library <- normalizePath(Sys.getenv("EBS_MODEL26_BENCHMARK_LIBRARY",
                            file.path(crate, "target", "release", paste0("libebs_pollock_rust", library_suffix))),
                           mustWork = TRUE)
  tmb_dll <- Sys.getenv("EBS_SPDE_KAPPA_TMB_DLL")
  if (nzchar(tmb_dll)) {
    dll <- dyn.load(normalizePath(tmb_dll, mustWork = TRUE))
    stopifnot(identical(dll[["name"]], "spde_gaussian_kappa_tmb"))
  } else {
    scratch <- tempfile("spde-kappa-benchmark-")
    dir.create(scratch)
    on.exit(unlink(scratch, recursive = TRUE))
    modules$compile_spde_kappa_tmb(crate, scratch)
  }

  wide <- domain_side != 1
  if (wide) sys.source(file.path(crate, "benchmark_model26_conditional.R"), envir = modules)
  poisson <- if (family == "poisson") modules$simulate_spde_poisson(side, domain_side)
  case <- if (is.null(poisson)) modules$simulate_spde(side, domain_side) else poisson$case
  space <- modules$spde_kappa_space()
  reference <- modules$spde_kappa_reference(case)
  y <- if (is.null(poisson)) case$y else poisson$y
  log_exposure <- log(if (is.null(poisson)) 400 else poisson$exposure)
  begin <- proc.time()[["elapsed"]]
  tmb <- modules$open_spde_kappa_tmb(spde_laplacian(case), reference$laplacian_eigenvalues,
                                     case$h, y, case$sigma, start = space$start,
                                     family = family, log_exposure = log_exposure)
  tmb_setup <- proc.time()[["elapsed"]] - begin
  begin <- proc.time()[["elapsed"]]
  rust <- if (family == "gaussian") {
    modules$open_spde_kappa_rust(library, y, side, case$h, case$sigma, space$start, backend = "sparse")
  } else {
    modules$open_spde_poisson_rust(library, y, side, case$h, log_exposure, space$start)
  }
  rust_setup <- proc.time()[["elapsed"]] - begin
  engines <- list(`Rust sparse` = rust, TMB = tmb)
  setup_seconds <- c(`Rust sparse` = rust_setup, TMB = tmb_setup)
  if (family == "gaussian") {
    begin <- proc.time()[["elapsed"]]
    banded <- modules$open_spde_kappa_rust(library, y, side, case$h, case$sigma,
                                          space$start, backend = "banded")
    setup_seconds <- c(setup_seconds, `Rust banded` = proc.time()[["elapsed"]] - begin)
    engines <- list(`Rust sparse` = rust, `Rust banded` = banded, TMB = tmb)
  }
  stopifnot(all(vapply(engines, function(e) identical(as.double(e$par), space$start), FALSE)))
  prefix <- paste0("spde_", side^2, "_kappa_", family, "_")
  if (wide) prefix <- paste0(prefix, "domain", domain_side, "_")
  save <- function(table, object) {
    utils::write.csv(object, file.path(crate, "results", paste0(prefix, table, ".csv")), row.names = FALSE)
  }
  if (boundary_only) {
    stopifnot(family == "poisson")
    fits <- utils::read.csv(file.path(crate, "results", paste0(prefix, "fits.csv")))
    fitted <- fits[fits$engine == "Rust sparse", ]
    stopifnot(nrow(fitted) == 1L, fitted$bound_active)
    eta <- log(c(fitted$tau, fitted$kappa))
    hessian <- spde_kappa_marginal_hessian(rust$gr, eta, step = 1e-2)
    spde_kappa_boundary_diagnostics(engines, eta, hessian, space$lower, space$upper, modules, save)
    cat("PASS: matched local delta calculations at the Poisson search bound.\n")
    return(invisible(NULL))
  }

  if (family == "gaussian") {
    inner_score <- reference$inner_score
    minimum_inner <- function(eta, u) reference$inner_min_eigenvalue(eta)
  } else {
    # The same precision applies to both observation models. Replace the
    # Gaussian observation score by the Poisson score at the same mode.
    inner_score <- function(eta, u) {
      reference$inner_score(eta, u) - (u - case$y) / case$sigma^2 + exp(log_exposure + u) - y
    }
    minimum_inner <- function(eta, u) {
      reference$inner_min_eigenvalue(eta) - 1 / case$sigma^2 + min(exp(log_exposure + u))
    }
  }
  cat(sprintf("Fitting %s observations on %d sites in a %g by %g domain, R %s and TMB %s\n",
              family, length(y), domain_side, domain_side, getRversion(), utils::packageVersion("TMB")))
  flush.console()
  probes <- list(start = space$start, shifted = space$start + c(0.1, -0.2))
  trials <- if (wide) 3L else 1L
  # Near this optimum a Newton improvement can be smaller than the rounding
  # in the summed negative log likelihood. The projected score must still fall.
  objective_roundoff <- if (wide) 512 * .Machine$double.eps else 0
  fits_by_trial <- lapply(seq_len(trials), function(trial) {
    order <- if (wide) modules$rotate_engines(engines, trial) else names(engines)
    fitted <- lapply(order, function(name) {
      result <- fit_spde_kappa_engine(engines[[name]], space$start, space$lower, space$upper, inner_score, minimum_inner,
                                     modules$polish_spde_kappa, modules$spde_kappa_project_score, objective_roundoff)
      result$stats$engine <- name
      result$stats$setup_seconds <- setup_seconds[[name]]
      if (wide) {
        result$stats$trial <- trial
        result$stats$total_seconds <- result$stats$refit_seconds + result$stats$final_hessian_seconds
      }
      print(result$stats, row.names = FALSE, digits = 9L)
      flush.console()
      result
    })
    setNames(fitted, order)
  })
  fits <- fits_by_trial[[1L]]
  fit_table <- do.call(rbind, unlist(lapply(fits_by_trial, function(trial) lapply(trial, `[[`, "stats")),
                                    recursive = FALSE))
  fit_table$effects <- length(y)
  fit_table$family <- family
  if (wide) {
    fit_table$domain_side <- domain_side
    fit_table$grid_spacing <- case$h
    fit_table$true_tau <- case$tau
    fit_table$true_kappa <- case$kappa
  }
  fit_table$start_tau <- exp(space$start[1L])
  fit_table$start_kappa <- exp(space$start[2L])
  fit_table$tau_lower <- exp(space$lower[1L])
  fit_table$tau_upper <- exp(space$upper[1L])
  fit_table$kappa_lower <- exp(space$lower[2L])
  fit_table$kappa_upper <- exp(space$upper[2L])
  if (family == "poisson") fit_table$exposure <- exp(log_exposure)
  save("fits", fit_table)

  points <- c(probes, setNames(lapply(fits, `[[`, "par"), paste0("fit_", names(fits))))
  compare <- if (family == "gaussian") c(engines, list(`Sine reference` = reference)) else engines
  agreement <- do.call(rbind, lapply(names(points), function(point) {
    eta <- points[[point]]
    evaluated <- lapply(compare, function(engine) {
      list(nll = engine$fn(eta), score = as.double(engine$gr(eta)), mode = engine$mode(eta))
    })
    do.call(rbind, lapply(combn(names(evaluated), 2L, simplify = FALSE), function(pair) {
      a <- evaluated[[pair[1L]]]
      b <- evaluated[[pair[2L]]]
      data.frame(point, tau = exp(eta[1L]), kappa = exp(eta[2L]), engine = pair[1L], comparison = pair[2L],
                 objective_difference = abs(a$nll - b$nll),
                 gradient_difference = max(abs(a$score - b$score)), mode_difference = max(abs(a$mode - b$mode)))
    }))
  }))
  reference_columns <- c("objective_difference", "gradient_difference", "mode_difference")
  print(aggregate(agreement[reference_columns], agreement[c("engine", "comparison")], max), row.names = FALSE)
  save("agreement", agreement)
  fitted_parameters <- do.call(rbind, unlist(lapply(fits_by_trial, function(trial) lapply(trial, `[[`, "par")),
                                           recursive = FALSE))
  stopifnot(all(agreement$objective_difference < 1e-6), all(agreement$gradient_difference < 1e-5),
            all(agreement$mode_difference < 1e-7), diff(range(fit_table$final_nll)) < 1e-6,
            max(apply(fitted_parameters, 2L, function(x) diff(range(x)))) < 1e-4)

  uncertainty_at_fit <- function(fits, trial) {
    report_seconds <- setNames(rep(NA_real_, length(fits)), names(fits))
    uncertainty <- do.call(rbind, lapply(names(fits), function(name) {
      fit <- fits[[name]]
      if (fit$stats$bound_active) {
        return(spde_kappa_uncertainty_row(name, fit, matrix(NA_real_, 2L, 2L)))
      }
      covariance <- chol2inv(chol(fit$hessian))
      if (name == "Rust sparse" && is.function(rust$uncertainty)) {
        began <- proc.time()[["elapsed"]]
        native <- rust$uncertainty(fit$par, fit$hessian)
        report_seconds[name] <<- proc.time()[["elapsed"]] - began
        stopifnot(abs(native$kappa - exp(fit$par[2L])) < 1e-12,
                  max(abs(native$fixed_covariance - covariance) / (1 + abs(covariance))) < 1e-10,
                  abs(native$se_log_kappa - sqrt(covariance[2L, 2L])) < 1e-10,
                  abs(native$se_kappa - native$kappa * native$se_log_kappa) < 1e-10)
        return(spde_kappa_uncertainty_row(name, fit, native$fixed_covariance, native$se_kappa))
      }
      spde_kappa_uncertainty_row(name, fit, covariance)
    }))
    tmb_fit <- fits$TMB
    if (!tmb_fit$stats$bound_active) {
      # TMB uses its own marginal differentiation for sdreport().
      if (wide) {
        tmb$reset()
        tmb$fn(tmb_fit$par)
      }
      began <- proc.time()[["elapsed"]]
      report <- modules$spde_kappa_sdreport(tmb, tmb_fit$par)
      report_seconds["TMB"] <- proc.time()[["elapsed"]] - began
      stopifnot(report$pd_hessian, report$max_abs_gradient < 1e-4)
      report_kappa <- unname(report$kappa[1L, "Estimate"])
      report_se <- unname(report$kappa[1L, "Std. Error"])
      stopifnot(abs(report_kappa - exp(tmb_fit$par[2L])) < 1e-9,
                abs(report_se - report_kappa * report$fixed["log_kappa", "Std. Error"]) < 1e-8)
      uncertainty <- rbind(uncertainty, spde_kappa_uncertainty_row("TMB sdreport", tmb_fit,
                                                                  report$fixed_covariance, report_se))
    }
    if (wide) {
      uncertainty$trial <- trial
      uncertainty$domain_side <- domain_side
      uncertainty$grid_spacing <- case$h
    }
    list(uncertainty = uncertainty, report_seconds = report_seconds)
  }
  reports <- lapply(seq_along(fits_by_trial), function(trial) uncertainty_at_fit(fits_by_trial[[trial]], trial))
  uncertainty <- do.call(rbind, lapply(reports, `[[`, "uncertainty"))
  if (family == "gaussian") {
    exact <- modules$spde_kappa_uncertainty(case)
    stopifnot(max(abs(sweep(fitted_parameters, 2L, exact$par, "-"))) < 1e-4)
    uncertainty <- rbind(uncertainty, spde_kappa_uncertainty_row("Sine reference", exact, exact$covariance))
    save("reference_fit", exact$fit)
    save("reference_profile", exact$profile)
  }
  print(uncertainty, row.names = FALSE, digits = 9L)
  save("uncertainty", uncertainty)
  finite <- uncertainty$kappa_se[is.finite(uncertainty$kappa_se)]
  if (length(finite) > 1L) stopifnot(diff(range(finite)) / max(finite) < 0.005)
  cat("PASS: agreement at matched vectors, converged modes, and matched kappa uncertainty.\n")
  if (family == "poisson" && fits[[1L]]$stats$bound_active &&
      abs(fits[[1L]]$par[2L] - space$lower[2L]) < 1e-7) {
    spde_kappa_boundary_diagnostics(engines, fits[[1L]]$par, fits[[1L]]$hessian,
                                    space$lower, space$upper, modules, save)
    cat("PASS: matched local delta calculations at the Poisson search bound.\n")
  }
  if (wide) {
    fit_table$uncertainty_seconds <- mapply(function(trial, engine) reports[[trial]]$report_seconds[[engine]],
                                            fit_table$trial, fit_table$engine)
    fit_table$uncertainty_total_seconds <- fit_table$uncertainty_seconds +
      ifelse(fit_table$engine == "Rust sparse", fit_table$final_hessian_seconds, 0)
    save("fits", fit_table)
    evaluation_engines <- lapply(engines, function(engine) {
      engine$he <- function(eta) spde_kappa_marginal_hessian(engine$gr, eta)
      engine
    })
    evaluation <- modules$time_evaluations(evaluation_engines, probes, trials, fixed_cycles = 1L)
    evaluation$effects <- length(y)
    evaluation$domain_side <- domain_side
    save("evaluations", evaluation)
    print(aggregate(milliseconds ~ engine + operation, evaluation, median), row.names = FALSE)
    cat("PASS: timed matched evaluations, refits, and uncertainty calculations.\n")
  }
}

if (sys.nframe() == 0L) {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  crate <- dirname(normalizePath(script, mustWork = TRUE))
  args <- commandArgs(trailingOnly = TRUE)
  boundary_only <- "--boundary-only" %in% args
  args <- args[args != "--boundary-only"]
  stopifnot(length(args) <= 3L)
  family <- if (length(args)) match.arg(args[1L], c("gaussian", "poisson")) else "gaussian"
  side <- if (length(args) >= 2L) as.integer(args[2L]) else 200L
  domain_side <- if (length(args) == 3L) as.double(args[3L]) else 1
  stopifnot(!is.na(side), side >= 2L, is.finite(domain_side), domain_side > 0,
            domain_side == 1 || family == "poisson")
  run_spde_kappa(crate, side, family, boundary_only, domain_side)
}
