#!/usr/bin/env Rscript
# Native FIMS refit conditional on selected Model 26.0 inputs.
# Rscript --vanilla benchmark_model26_fims.R [--check]

read_snapshot <- function(path) {
  rows <- strsplit(readLines(path), "\t", fixed = TRUE)
  rows <- rows[lengths(rows) == 3L]
  setNames(lapply(rows, function(row) {
    shape <- as.integer(strsplit(row[2L], ",", fixed = TRUE)[[1L]])
    array(scan(text = row[3L], quiet = TRUE), dim = shape)
  }), vapply(rows, "[[", character(1L), 1L))
}

prepare_inputs <- function(saved, start) {
  first <- saved[["data.styr"]][1L]
  years <- seq.int(first, saved[["data.endyr"]][1L])
  ages <- seq_len(saved[["data.nages"]][1L])
  ny <- length(years)
  na <- length(ages)
  stopifnot(identical(years, 1964:2026), na == 15L,
            identical(as.vector(saved[["data.age_error"]]), as.vector(diag(na))))
  mortality <- saved[["report.M_at_age"]][1L, 1L, , seq_len(ny)]
  total_mortality <- saved[["report.Z_at_age"]][1L, 1L, , seq_len(ny)]
  spawning_weights <- saved[["data.weight_obs"]][saved[["data.ssb_wt_index"]][1L],
                                                  1L, , seq_len(ny)]
  female <- as.vector(saved[["data.sex_ratio"]])
  maturity <- as.vector(saved[["data.maturity"]])
  spawn_fraction <- saved[["data.spawn_month"]][1L] / 12
  catch_ctl <- saved[["data.catch_ctl"]]
  catch_obs <- saved[["data.catch_obs"]]
  index_ctl <- saved[["data.index_ctl"]]
  index_obs <- saved[["data.index_obs"]]
  comp_ctl <- saved[["data.comp_ctl"]]
  comp_obs <- saved[["data.comp_obs"]]
  fishery <- which(saved[["data.flt_type"]] == 1L)
  stopifnot(length(fishery) == 1L)
  catch_rows <- which(catch_ctl[, 1L] == fishery & catch_ctl[, 3L] %in% years &
                      catch_obs[, 1L] > 0)
  stopifnot(identical(as.integer(catch_ctl[catch_rows, 3L]), years))
  catch_weights <- saved[["data.weight_obs"]][saved[["data.flt_wt_index"]][fishery] + 1L,
                                               1L, , seq_len(ny)]

  curve <- function(fleet) saved[["report.sel_at_age"]][fleet, 1L, , seq_len(ny)]
  # The native FIMS index uses beginning-of-year abundance. Keep the
  # observation-month discount fixed at the pinned Model 26.0 mortality.
  survey_curve <- function(fleet, year_index, month) {
    months <- numeric(ny)
    months[year_index] <- month
    curve(fleet) * exp(-sweep(total_mortality, 2L, months / 12, "*"))
  }
  fleet_index <- sort(unique(index_ctl[index_ctl[, 3L] %in% years & index_obs[, 1L] > 0, 1L]))
  indices <- lapply(fleet_index, function(fleet) {
    rows <- which(index_ctl[, 1L] == fleet & index_ctl[, 3L] %in% years & index_obs[, 1L] > 0)
    year_index <- match(index_ctl[rows, 3L], years)
    stopifnot(!anyDuplicated(year_index))
    selectivity <- survey_curve(fleet, year_index, saved[["data.index_n"]][rows, 1L])
    if (saved[["data.flt_units"]][fleet] == 1L) {
      weight_id <- saved[["data.flt_wt_index"]][fleet] + 1L
      selectivity <- selectivity * saved[["data.weight_obs"]][weight_id, 1L, , seq_len(ny)]
    }
    likelihood <- saved[["data.index_ll_type"]][fleet]
    observed <- rep(-999, ny)
    observed[year_index] <- index_obs[rows, 1L]
    sds <- if (likelihood == 1L) sqrt(diag(saved[["data.index_cov_mat_bts"]])) else index_obs[rows, 2L]
    stopifnot(length(year_index) == length(sds), all(sds > 0))
    sd <- rep(1, ny)
    sd[year_index] <- sds
    log_q <- log(start[["report.index_q"]][fleet, year_index[1L]])
    list(fleet = fleet, rows = rows, year_index = year_index, selectivity = selectivity,
         observed = observed, sd = sd, lognormal = likelihood == 0L, log_q = log_q)
  })
  composition_fleets <- sort(unique(comp_ctl[comp_ctl[, 5L] %in% years &
                                               saved[["data.comp_n"]][, 2L] > 0, 1L]))
  compositions <- lapply(composition_fleets, function(fleet) {
    rows <- which(comp_ctl[, 1L] == fleet & comp_ctl[, 5L] %in% years &
                  saved[["data.comp_n"]][, 2L] > 0)
    year_index <- match(comp_ctl[rows, 5L], years)
    stopifnot(!anyDuplicated(year_index))
    sample_size <- saved[["data.comp_n"]][rows, 2L] * saved[["param.comp_weights"]][fleet]
    observed <- matrix(-999, na, ny)
    observed[, year_index] <- t(comp_obs[rows, , drop = FALSE] * sample_size)
    selectivity <- survey_curve(fleet, year_index, saved[["data.comp_n"]][rows, 1L])
    list(fleet = fleet, rows = rows, year_index = year_index,
         observed = observed, selectivity = selectivity)
  })
  f_ids <- saved[["map.log_F"]][fishery, seq_len(ny)]
  dev_ids <- as.vector(saved[["map.rec_dev"]])[2:ny]
  stopifnot(all(f_ids > 0L), all(dev_ids > 0L))
  list(years = years, ages = ages, ny = ny, na = na, fishery = fishery,
       initial_numbers = saved[["report.N_at_age"]][1L, 1L, , 1L],
       mean_log_recruitment = start[["param.rec_pars"]][1L],
       log_recruitment_devs = as.vector(start[["param.rec_dev"]])[2:ny],
       dev_lower = as.vector(saved[["fit.lower"]])[dev_ids],
       dev_upper = as.vector(saved[["fit.upper"]])[dev_ids],
       rec_sd = saved[["report.R_sd"]][1L],
       fishery_log_f = start[["param.log_F"]][fishery, seq_len(ny)],
       f_lower = as.vector(saved[["fit.lower"]])[f_ids],
       f_upper = as.vector(saved[["fit.upper"]])[f_ids],
       fishery_selectivity = curve(fishery),
       mortality = mortality, catch_weights = catch_weights,
       female = female, maturity = maturity, spawning_weights = spawning_weights,
       spawn_fraction = spawn_fraction,
       catch = catch_obs[catch_rows, 1L], catch_sd = catch_obs[catch_rows, 2L],
       indices = indices, compositions = compositions)
}

initialize_fims <- function(d, set_real, set_variables, integrate_recruitment = FALSE) {
  FIMS::clear()
  # Selectivity is a probability on the FIMS interface. Scale each fleet's
  # array by one constant and transfer its inverse to F or q.
  fleet_scale <- function(s) max(s) * (1 + 1e-10)
  make_fleet <- function(s, log_f, log_q, estimate_f = FALSE, estimate_q = FALSE) {
    normalizer <- fleet_scale(s)
    stopifnot(is.finite(normalizer), normalizer > 0, min(s) >= 0)
    selectivity <- methods::new(FIMS::AgeSpecificSelectivity)
    selectivity$n_ages$set(d$na)
    set_real(selectivity$ages, d$ages)
    set_variables(selectivity$logit_sel_at_age, qlogis(pmax(s / normalizer, 1e-12)))
    fleet <- methods::new(FIMS::Fleet)
    fleet$n_years$set(d$ny)
    fleet$n_ages$set(d$na)
    fleet$n_lengths$set(0L)
    fleet$SetSelectivityID(selectivity$get_id())
    set_variables(fleet$log_Fmort, rep_len(log_f + if (estimate_f) log(normalizer) else 0, d$ny),
                  estimate = estimate_f)
    set_variables(fleet$log_q, log_q + if (estimate_q) log(normalizer) else 0,
                  estimate = estimate_q)
    fleet
  }
  density_link <- function(density, observed, prediction) {
    stopifnot(density$set_observed_data(observed$get_id()),
              density$set_distribution_links("data", prediction$get_id()))
  }
  fish <- make_fleet(d$fishery_selectivity, d$fishery_log_f, 0, estimate_f = TRUE)
  landings <- methods::new(FIMS::Catch, d$ny)
  set_real(landings$catch_data, d$catch)
  fish$SetObservedCatchDataID(landings$get_id())
  catch_density <- methods::new(FIMS::DlnormDistribution)
  set_variables(catch_density$log_sd, log(d$catch_sd))
  density_link(catch_density, landings, fish$log_catch_expected)
  fleets <- list(fish)
  for (index in d$indices) {
    # Biomass indices already contain their fleet-specific weight schedule
    # in s. Read the weighted sum from the native number-index path.
    fleet <- make_fleet(index$selectivity, -1000, index$log_q, estimate_q = TRUE)
    fleet$observed_index_units$set("number")
    observed <- methods::new(FIMS::Index, d$ny)
    set_real(observed$index_data, index$observed)
    fleet$SetObservedIndexDataID(observed$get_id())
    density <- if (index$lognormal) methods::new(FIMS::DlnormDistribution) else
      methods::new(FIMS::DnormDistribution)
    set_variables(density$log_sd, log(index$sd))
    prediction <- if (index$lognormal) fleet$log_index_expected else fleet$index_expected
    density_link(density, observed, prediction)
    fleets[[length(fleets) + 1L]] <- fleet
  }
  for (composition in d$compositions) {
    fleet <- if (composition$fleet == d$fishery) fish else
      make_fleet(composition$selectivity, -1000, 0)
    observed <- methods::new(FIMS::AgeComp, d$ny, d$na)
    set_real(observed$age_comp_data, as.vector(composition$observed))
    fleet$SetObservedAgeCompDataID(observed$get_id())
    density_link(methods::new(FIMS::DmultinomDistribution), observed, fleet$agecomp_proportion)
    if (composition$fleet != d$fishery) fleets[[length(fleets) + 1L]] <- fleet
  }
  recruitment <- methods::new(FIMS::BevertonHoltRecruitment)
  process <- methods::new(FIMS::LogDevsRecruitmentProcess)
  recruitment$SetRecruitmentProcessID(process$get_id())
  recruitment$n_years$set(d$ny)
  set_variables(recruitment$log_rzero, d$mean_log_recruitment, estimate = TRUE)
  # Model 26.0 has a constant mean. The native BH mean reduces to R0
  # at h=1 (inverse logit of 40 on [0.2, 1] in double precision).
  set_variables(recruitment$logit_steep, 40)
  set_variables(recruitment$log_devs, d$log_recruitment_devs, estimate = !integrate_recruitment)
  if (integrate_recruitment) {
    for (i in seq_along(d$log_recruitment_devs)) {
      recruitment$log_devs[i]$estimation_type$set("random_effects")
    }
  }
  rec_density <- methods::new(FIMS::DnormDistribution)
  set_variables(rec_density$log_sd, log(d$rec_sd))
  set_variables(rec_density$expected_values, numeric(d$ny - 1L))
  stopifnot(rec_density$set_distribution_links("random_effects", recruitment$log_devs$get_id()))

  growth <- methods::new(FIMS::EWAAGrowth)
  growth$n_years$set(d$ny)
  set_real(growth$ages, d$ages)
  set_real(growth$weights, c(d$catch_weights, d$catch_weights[, d$ny]))
  maturity <- methods::new(FIMS::LogisticMaturity)
  m <- optim(c(5, 1.5), function(theta) sum((plogis(theta[2L] * (d$ages - theta[1L])) -
                                             d$maturity)^2), method = "L-BFGS-B",
             lower = c(1, 0.01), upper = c(15, 15))
  stopifnot(m$convergence == 0L)
  set_variables(maturity$inflection_point, m$par[1L])
  set_variables(maturity$slope, m$par[2L])
  pop <- methods::new(FIMS::Population)
  pop$n_ages$set(d$na)
  pop$n_years$set(d$ny)
  pop$n_fleets$set(length(fleets))
  set_real(pop$ages, d$ages)
  set_variables(pop$proportion_female, d$female)
  set_variables(pop$log_init_naa, log(d$initial_numbers))
  set_variables(pop$log_M, log(d$mortality))
  set_variables(pop$log_f_multiplier, rep(0, d$ny))
  pop$SetRecruitmentID(recruitment$get_id())
  pop$SetGrowthID(growth$get_id())
  pop$SetMaturityID(maturity$get_id())
  for (fleet in fleets) pop$AddFleet(fleet$get_id())
  model <- methods::new(FIMS::CatchAtAge)
  model$AddPopulation(pop$get_id())
  stopifnot(FIMS::CreateTMBModel())
  fixed <- FIMS::get_fixed()
  parameter_names <- names(FIMS::get_parameter_names(as.list(fixed)))
  f_slots <- grepl("[.]log_Fmort[.]", parameter_names)
  dev_slots <- grepl("[.]log_devs[.]", parameter_names)
  random <- FIMS::get_random()
  n_deviations <- d$ny - 1L
  stopifnot(length(random) == if (integrate_recruitment) n_deviations else 0L,
            length(fixed) + length(random) == d$ny + length(d$indices) + d$ny,
            sum(grepl("[.]log_rzero[.]", parameter_names)) == 1L,
            sum(dev_slots) == if (integrate_recruitment) 0L else n_deviations,
            sum(f_slots) == d$ny,
            sum(grepl("[.]log_q[.]", parameter_names)) == length(d$indices))
  if (integrate_recruitment) {
    stopifnot(identical(as.double(random), as.double(d$log_recruitment_devs)))
    objective <- TMB::MakeADFun(list(), list(p = fixed, re = random), DLL = "FIMS",
                                silent = TRUE, random = "re",
                                random.start = expression(last.par[random]),
                                inner.control = list(trace = 0L, maxit = 100L, tol = 1e-10))
  } else {
    objective <- TMB::MakeADFun(list(), list(p = fixed, re = random), DLL = "FIMS", silent = TRUE)
  }
  stopifnot(identical(as.vector(objective$par), as.vector(fixed)),
            max(abs(fixed[f_slots] - d$fishery_log_f -
                      log(fleet_scale(d$fishery_selectivity)))) < 1e-10)
  objective$lower <- rep(-Inf, length(fixed))
  objective$upper <- rep(Inf, length(fixed))
  objective$lower[f_slots] <- d$f_lower + log(fleet_scale(d$fishery_selectivity))
  objective$upper[f_slots] <- d$f_upper + log(fleet_scale(d$fishery_selectivity))
  if (!integrate_recruitment) {
    stopifnot(max(abs(fixed[dev_slots] - d$log_recruitment_devs)) < 1e-10)
    objective$lower[dev_slots] <- d$dev_lower
    objective$upper[dev_slots] <- d$dev_upper
  }
  stopifnot(all(objective$par > objective$lower & objective$par < objective$upper))
  objective
}

population_series <- function(report, d) {
  n <- matrix(report$numbers_at_age[[1L]], nrow = d$na)[, seq_len(d$ny)]
  z <- matrix(report$mortality_Z[[1L]], nrow = d$na)[, seq_len(d$ny)]
  stopifnot(all(is.finite(n)), all(n > 0), all(is.finite(z)), all(z > 0))
  # Native inputs express numbers in millions and weights in kg, yielding
  # biomass in kt. Standardize to Model 26.0's March female mature biomass.
  ssb <- colSums(n * exp(-z * d$spawn_fraction) * d$spawning_weights * (d$female * d$maturity))
  data.frame(year = d$years, engine = "FIMS", ssb = ssb, recruitment = n[1L, ])
}

fit_fims_trial <- function(obj) {
  seconds <- function() as.numeric(Sys.time())
  control <- list(rel.tol = 1e-12, x.tol = 1e-12, sing.tol = 1e-12,
                  iter.max = 4000L, eval.max = 5000L)
  began <- seconds()
  opt <- nlminb(obj$par, obj$fn, obj$gr, lower = obj$lower, upper = obj$upper, control = control)
  p <- opt$par
  # Polish only if PORT's function stopping rule leaves a nontrivial score.
  polished <- 0L
  for (i in seq_len(5L)) {
    score <- as.vector(obj$gr(p))
    if (max(abs(score)) < 1e-6) break
    value <- obj$fn(p)
    factor <- chol(obj$he(p))
    direction <- backsolve(factor, forwardsolve(t(factor), -score))
    taken <- FALSE
    for (j in 0:12) {
      candidate <- p + direction * 2^-j
      if (all(candidate > obj$lower & candidate < obj$upper) &&
          obj$fn(candidate) <= value + 1e-9 &&
          max(abs(obj$gr(candidate))) < max(abs(score))) {
        p <- candidate
        polished <- polished + 1L
        taken <- TRUE
        break
      }
    }
    if (!taken) break
  }
  fit_seconds <- seconds() - began
  began <- seconds()
  hessian <- obj$he(p)
  final_hessian_seconds <- seconds() - began
  began <- seconds()
  factor <- chol(hessian)
  final_cholesky_seconds <- seconds() - began
  nll <- obj$fn(p)
  maximum_gradient <- max(abs(obj$gr(p)))
  stopifnot(all(is.finite(hessian)), max(abs(hessian - t(hessian))) < 1e-8,
            is.finite(nll), maximum_gradient < 1e-4, opt$convergence %in% c(0L, 1L),
            min(diag(factor)) > 0, fit_seconds > 0, all(p > obj$lower & p < obj$upper))
  list(par = p, stats = data.frame(
    engine = "FIMS", parameters = length(p), fit_seconds, final_hessian_seconds,
    final_cholesky_seconds, total_seconds = fit_seconds + final_hessian_seconds +
      final_cholesky_seconds, optimizer_status = opt$message, optimizer_code = opt$convergence,
    iterations = opt$iterations, polish_steps = polished, final_nll = nll,
    max_abs_gradient = maximum_gradient, min_cholesky_diagonal = min(diag(factor))
  ))
}

check_aligned_start <- function(report, d, saved) {
  scaled_error <- function(actual, reference) max(abs(actual - reference) / (1 + abs(reference)))
  history <- seq_len(d$ny)
  numbers <- matrix(report$numbers_at_age[[1L]], nrow = d$na)[, history]
  mortality <- matrix(report$mortality_Z[[1L]], nrow = d$na)[, history]
  index_error <- vapply(seq_along(d$indices), function(i) {
    input <- d$indices[[i]]
    scaled_error(report$index_expected[[i + 1L]][input$year_index],
                 saved[["report.index_hat"]][input$rows])
  }, 0.0)
  next_survey <- length(d$indices) + 1L
  comp_error <- vapply(d$compositions, function(input) {
    index <- 1L
    if (input$fleet != d$fishery) {
      next_survey <<- next_survey + 1L
      index <- next_survey
    }
    actual <- matrix(report$agecomp_proportion[[index]], nrow = d$na)[, input$year_index]
    scaled_error(t(actual), saved[["report.comp_hat"]][input$rows, ])
  }, 0.0)
  discrepancies <- c(
    numbers_at_age = scaled_error(numbers, saved[["report.N_at_age"]][1L, 1L, , history]),
    total_mortality = scaled_error(mortality, saved[["report.Z_at_age"]][1L, 1L, , history]),
    march_ssb = scaled_error(population_series(report, d)$ssb, saved[["report.ssb"]][1L, history]),
    catch = scaled_error(report$catch_expected[[1L]], saved[["report.catch_hat"]][history]),
    index = max(index_error),
    composition = max(comp_error)
  )
  stopifnot(all(is.finite(discrepancies)), max(discrepancies) < 1e-8)
  data.frame(quantity = names(discrepancies), max_scaled_difference = unname(discrepancies))
}

main <- function(check = FALSE) {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  crate <- dirname(normalizePath(script, mustWork = TRUE))
  lib <- Sys.getenv("EBS_MODEL26_FIMS_LIBRARY", "/private/tmp/fims-rust-reference/lib")
  if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
  stopifnot(as.character(utils::packageVersion("FIMS")) == "0.11.0",
            as.character(utils::packageVersion("TMB")) == "1.9.21",
            identical(utils::packageDescription("FIMS", fields = "RemoteSha"),
                      "b8c02834df503103cbbff928aa0368a7a33f34ee"))
  Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1",
             VECLIB_MAXIMUM_THREADS = "1", MKL_NUM_THREADS = "1")
  helper <- new.env(parent = globalenv())
  sys.source(file.path(crate, "..", "fims-rust", "export_reference.R"), envir = helper)
  saved <- read_snapshot(file.path(crate, "local-fixtures", "base.tsv"))
  start <- read_snapshot(file.path(crate, "local-fixtures", "perturbed.tsv"))
  stopifnot(abs(saved[["fit.nll"]][1L] - 751.9895784077122) < 1e-8,
            start[["fit.perturb_scale"]][1L] == 0.01)
  inputs <- prepare_inputs(saved, if (check) saved else start)
  scratch <- tempfile("model26-fims-")
  dir.create(scratch)
  previous <- setwd(scratch)
  on.exit({ FIMS::clear(); setwd(previous); unlink(scratch, recursive = TRUE) })
  cat(sprintf("FIMS %s, TMB %s, R %s; 1964–2026 Model 26.0 inputs\n",
              utils::packageVersion("FIMS"), utils::packageVersion("TMB"), getRversion()))
  obj <- initialize_fims(inputs, helper$set_real, helper$set_variables)
  initial_nll <- obj$fn(obj$par)
  initial_gradient <- max(abs(obj$gr(obj$par)))
  initial_report <- obj$report(obj$par)
  initial_series <- population_series(initial_report, inputs)
  stopifnot(is.finite(initial_nll), is.finite(initial_gradient))
  cat(sprintf("Initial FIMS NLL %.10f, max gradient %.8g, %d parameters\n",
              initial_nll, initial_gradient, length(obj$par)))
  rec_expected <- exp(inputs$mean_log_recruitment + inputs$log_recruitment_devs)
  stopifnot(max(abs(initial_series$recruitment[-1L] / rec_expected - 1)) < 1e-10,
            identical(inputs$years, initial_series$year),
            length(inputs$catch) == 63L,
            sum(lengths(lapply(inputs$indices, "[[", "rows"))) == 116L,
            sum(lengths(lapply(inputs$compositions, "[[", "rows"))) == 126L)
  if (check) {
    aligned <- check_aligned_start(initial_report, inputs, saved)
    utils::write.csv(aligned, file.path(crate, "results", "model26_fims_aligned_checks.csv"),
                     row.names = FALSE)
    print(aligned, row.names = FALSE)
    cat("PASS: aligned native FIMS forward predictions; trial timings skipped.\n")
    return(invisible(NULL))
  }
  # Initialize the exact Hessian evaluator before the repeated timings.
  stopifnot(all(is.finite(obj$he(obj$par))))
  trials <- lapply(seq_len(5L), function(i) {
    fit <- fit_fims_trial(obj)
    fit$stats$trial <- i
    print(fit$stats)
    fit
  })
  best <- trials[[1L]]
  stopifnot(max(vapply(trials, function(fit) max(abs(best$par - fit$par)), 0.0)) < 1e-8)
  trials <- do.call(rbind, lapply(trials, "[[", "stats"))
  comparison <- best$stats
  for (column in c("fit_seconds", "final_hessian_seconds", "final_cholesky_seconds", "total_seconds")) {
    comparison[[column]] <- median(trials[[column]])
  }
  comparison$trial <- NULL
  comparison$trials <- nrow(trials)
  series <- population_series(obj$report(best$par), inputs)
  out <- file.path(crate, "results")
  utils::write.csv(trials, file.path(out, "model26_fims_trials.csv"), row.names = FALSE)
  utils::write.csv(comparison, file.path(out, "model26_fims_comparison.csv"), row.names = FALSE)
  utils::write.csv(series, file.path(out, "model26_fims_series.csv"), row.names = FALSE)
  print(utils::tail(series, 1L))
  cat("PASS: all native FIMS fits met the gradient and exact Hessian checks.\n")
}

if (sys.nframe() == 0L) main("--check" %in% commandArgs(trailingOnly = TRUE))
