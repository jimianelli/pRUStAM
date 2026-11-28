# Native Rceattle configuration for the common Model 26.0 conditional model.
initialize_conditional_rceattle <- function(root, d, saved, laplace = FALSE) {
  .libPaths(c(file.path(root, ".r-lib-rceattle-5.64.0-clean"),
              file.path(root, ".r-lib-rceattle-builddeps-20261023"),
              path.expand("~/Library/R/4.6/library"), .libPaths()))
  suppressPackageStartupMessages(library(Rceattle))
  stopifnot(as.character(utils::packageVersion("Rceattle")) == "5.64.0.9001",
            as.character(utils::packageVersion("TMB")) == "1.9.21")
  path <- file.path(root, "results", "catch-csv-20261104", "rceattle", "26_0", "fit.rds")
  hash <- "ac11f9a03fd84cb6225188b1c595e016104ccdc4bb642e350e42047efa4dae2e"
  stopifnot(identical(digest::digest(file = path, algo = "sha256"), hash))
  fit <- readRDS(path)
  data <- fit$obj$env$data
  parameters <- fit$estimated_params
  stopifnot(identical(d$years, data$styr:data$endyr), d$na == data$nages[[1L]],
            data$nspp == 1L, data$nsex == 1L, data$msmMode == 0L, data$forecast == 0L,
            data$estDynamics == 0L, data$srr_fun == 0L, data$srr_pred_fun == 0L,
            data$M1_model == 0L, !length(parameters$beta_linkage),
            data$bias_adjust_obs == 0, data$bias_adjust_proc == 0,
            fit$obj$env$DLL == "ceattle", !length(fit$obj$env$random),
            abs(fit$opt$objective - saved[["fit.nll"]][1L]) < 1e-9)

  # Free initial numbers for ages 2–15. Rceattle still computes age 1 from the
  # first recruitment deviation. The parameter transformation below fixes it.
  data$initMode <- 0L
  data$projyr <- data$endyr
  parameters$init_dev[1L, seq_len(d$na - 1L)] <- log(d$initial_numbers[-1L])
  parameters$R_log_sd[1L] <- log(d$rec_sd)
  parameters$rec_pars[1L] <- d$mean_log_recruitment
  parameters$rec_dev[1L, seq_len(d$ny)] <-
    c(log(d$initial_numbers[1L]) - d$mean_log_recruitment, d$log_recruitment_devs)
  parameters$log_F[d$fishery, seq_len(d$ny)] <- d$fishery_log_f
  stopifnot(max(abs(d$mortality - exp(parameters$log_M1[1L, 1L, ]))) < 1e-14)

  # Empirical curves carry the fixed survey-month survival from the common
  # input. FIMS enforces a minimum relative selectivity of 10^-12.
  effective_curve <- function(s) pmax(s, max(s) * (1 + 1e-10) * 1e-12)
  n_fleet <- length(data$flt_type)
  index_fleets <- vapply(d$indices, `[[`, numeric(1L), "fleet")
  curves <- rep(list(matrix(0, d$na, d$ny)), n_fleet)
  curves[[d$fishery]] <- effective_curve(d$fishery_selectivity)
  data$flt_sel_type[] <- 0L
  data$flt_sel_dim[] <- 0L
  data$flt_varying_sel[] <- 0L
  data$bin_first_selected[] <- 0L
  data$est_index_q[] <- 1L
  data$est_sigma_index[] <- 0L
  data$index_ll_type[] <- 0L
  data$comp_ll_type[] <- 0L
  data$comp_offset <- 0
  parameters$index_q_dev[,] <- 0

  for (index in d$indices) {
    fleet <- index$fleet
    yr <- index$year_index
    data$index_obs[index$rows, ] <- cbind(index$observed[yr], index$sd[yr])
    data$index_ll_type[fleet] <- if (index$lognormal) 0L else 3L
    parameters$index_log_q[fleet] <- index$log_q
    curves[[fleet]] <- effective_curve(index$selectivity)
    # Retain Rceattle's biomass-weighted prediction so a survey index and its
    # composition can share a curve wherever their age-specific terms agree.
    if (data$flt_units[fleet] == 1L) {
      weights <- data$weight_obs[data$flt_wt_index[fleet] + 1L, 1L, , seq_len(d$ny)]
      stopifnot(all(weights[, yr] > 0))
      curves[[fleet]][, yr] <- curves[[fleet]][, yr] / weights[, yr]
    }
  }
  data$index_n[, 1L] <- 0

  unused <- which(data$flt_type == 0L)
  for (composition in d$compositions) {
    fleet <- composition$fleet
    yr <- composition$year_index
    if (fleet != d$fishery) {
      selectivity <- effective_curve(composition$selectivity)
      occupied <- d$indices[[match(fleet, index_fleets)]]$year_index
      shared <- intersect(yr, occupied)
      # The FIMS floor acts on weighted index curves and unweighted age
      # composition curves separately. Use the unused fleet slot if needed.
      if (length(shared) && max(abs(curves[[fleet]][, shared] -
                                    selectivity[, shared])) > 1e-14) {
        stopifnot(length(unused) == 1L)
        fleet <- unused
        unused <- integer()
        data$flt_type[fleet] <- 2L
        parameters$index_log_q[fleet] <- 0
      }
      curves[[fleet]][, yr] <- selectivity[, yr]
      data$comp_ctl[composition$rows, 1L] <- fleet
    }
    counts <- t(composition$observed[, yr, drop = FALSE])
    data$comp_n[composition$rows, ] <- cbind(0, rowSums(counts))
    data$comp_obs[composition$rows, ] <- counts / rowSums(counts)
  }
  stopifnot(all(data$comp_accum_young <= 1L), all(data$comp_accum_old == 0L))
  parameters$comp_weights[] <- 1
  data$emp_sel_ctl <- cbind(rep(seq_len(n_fleet), each = d$ny), 1L, 1L,
                            rep(d$years, n_fleet))
  data$emp_sel_obs <- do.call(rbind, lapply(curves, t))

  catch_rows <- which(data$catch_ctl[, 1L] == d$fishery & data$catch_ctl[, 3L] %in% d$years)
  stopifnot(identical(as.integer(data$catch_ctl[catch_rows, 3L]), d$years),
            identical(as.double(data$catch_obs[catch_rows, 1L]), as.double(d$catch)),
            identical(as.double(data$catch_obs[catch_rows, 2L]), as.double(d$catch_sd)),
            all(data$est_sigma_catch == 0L))
  data$catch_ctl <- data$catch_ctl[catch_rows, , drop = FALSE]
  data$catch_obs <- data$catch_obs[catch_rows, , drop = FALSE]
  index_rows <- unlist(lapply(d$indices, `[[`, "rows"), use.names = FALSE)
  composition_rows <- unlist(lapply(d$compositions, `[[`, "rows"), use.names = FALSE)
  stopifnot(identical(sort(index_rows), seq_len(nrow(data$index_obs))),
            identical(sort(composition_rows), seq_len(nrow(data$comp_obs))))
  log_obs <- unlist(lapply(d$indices, function(index) {
    if (index$lognormal) log(index$observed[index$year_index])
  }), use.names = FALSE)
  lognormal_rows <- unlist(lapply(d$indices, function(index) {
    if (index$lognormal) index$rows
  }), use.names = FALSE)
  data$obsvec <- c(log(d$catch), log_obs)
  data$catch_obsvec_idx <- seq_along(d$catch) - 1L
  data$index_obsvec_idx[] <- -1L
  data$index_obsvec_idx[lognormal_rows] <- length(d$catch) + seq_along(log_obs) - 1L
  lognormal_jacobian <- sum(data$obsvec)

  # Only these blocks vary. The native object has one extra entry for the
  # constrained first-year deviate. Expose the 131 shared coordinates.
  map <- lapply(parameters, function(block) factor(rep(NA_integer_, length(block))))
  free <- function(block, index) {
    ids <- rep(NA_integer_, length(block))
    ids[index] <- seq_along(index)
    factor(ids)
  }
  fishing_slots <- d$fishery + n_fleet * (seq_len(d$ny) - 1L)
  map$log_F <- free(parameters$log_F, fishing_slots)
  map$index_log_q <- free(parameters$index_log_q, index_fleets)
  map$rec_pars <- free(parameters$rec_pars, 1L)
  map$rec_dev <- free(parameters$rec_dev, seq_len(d$ny))
  attr(data, "check.passed") <- NULL
  native <- TMB::MakeADFun(data, parameters, map = map, DLL = "ceattle", silent = TRUE)
  tags <- native$env$parList(1e6 + seq_along(native$par))
  canonical <- c(tags$log_F[d$fishery, seq_len(d$ny)], tags$index_log_q[index_fleets],
                 tags$rec_pars[1L], tags$rec_dev[1L, 2:d$ny]) - 1e6
  initial <- tags$rec_dev[1L, 1L] - 1e6
  mean_r <- d$ny + length(index_fleets) + 1L
  stopifnot(length(canonical) == 131L, length(native$par) == 132L,
            identical(sort(as.integer(c(canonical, initial))), seq_along(native$par)))

  native_parameters <- function(x) {
    z <- native$par
    z[canonical] <- x
    z[initial] <- log(d$initial_numbers[1L]) - x[mean_r]
    z
  }
  variance <- d$rec_sd^2
  joint <- list(
    par = unname(native$par[canonical]),
    lower = c(d$f_lower, rep(-Inf, length(index_fleets) + 1L), d$dev_lower),
    upper = c(d$f_upper, rep(Inf, length(index_fleets) + 1L), d$dev_upper),
    fn = function(x) {
      z <- native_parameters(x)
      # Rceattle scores log observations and includes the constructed first
      # deviate in its process likelihood. Restore the lognormal Jacobian and
      # remove the deviate density to recover the common likelihood.
      native$fn(z) + lognormal_jacobian + stats::dnorm(z[[initial]], 0, d$rec_sd, log = TRUE)
    },
    gr = function(x) {
      z <- native_parameters(x)
      g <- as.double(native$gr(z))
      answer <- g[canonical]
      answer[mean_r] <- answer[mean_r] - g[initial] + z[initial] / variance
      answer
    },
    he = function(x) {
      h <- native$he(native_parameters(x))
      answer <- h[canonical, canonical]
      answer[mean_r, ] <- answer[mean_r, ] - h[initial, canonical]
      answer[, mean_r] <- answer[, mean_r] - h[canonical, initial]
      answer[mean_r, mean_r] <- answer[mean_r, mean_r] + h[initial, initial] - 1 / variance
      answer
    },
    report = function(x) native$report(native_parameters(x))
  )
  if (!laplace) return(joint)

  # Only the 62 deviations after 1964 are integrated. The first-year
  # deviation is still a fixed function of mean log recruitment, so its
  # density correction commutes with the Laplace integral.
  fixed <- seq_len(mean_r)
  random <- as.integer(canonical[-fixed])
  stopifnot(length(random) == 62L, identical(random, sort(random)))
  marginal <- TMB::MakeADFun(data, parameters, map = map, DLL = "ceattle", silent = TRUE,
                             random = random, random.start = expression(last.par[random]),
                             inner.control = list(trace = 0L, maxit = 100L, tol = 1e-10))
  native_fixed <- setdiff(seq_along(native$par), random)
  position <- match(canonical[fixed], native_fixed)
  initial_position <- match(initial, native_fixed)
  initial_log_number <- log(d$initial_numbers[1L])
  stopifnot(length(marginal$par) == 70L, identical(marginal$par, native$par[native_fixed]),
            identical(as.integer(marginal$env$random), random))

  mapped_fixed <- function(theta) {
    z <- marginal$par
    z[position] <- theta
    z[initial_position] <- initial_log_number - theta[mean_r]
    z
  }
  fn <- function(theta) {
    z <- mapped_fixed(theta)
    marginal$fn(z) + lognormal_jacobian +
      stats::dnorm(z[[initial_position]], 0, d$rec_sd, log = TRUE)
  }
  conditional_full <- function(theta) {
    stopifnot(is.finite(fn(theta)))
    full <- marginal$env$last.par
    stopifnot(identical(unname(full[native_fixed]), unname(mapped_fixed(theta))))
    full
  }
  mode <- function(theta) unname(conditional_full(theta)[random])
  list(
    par = joint$par[fixed], lower = joint$lower[fixed], upper = joint$upper[fixed],
    fn = fn,
    gr = function(theta) {
      z <- mapped_fixed(theta)
      g <- as.double(marginal$gr(z))
      answer <- g[position]
      answer[mean_r] <- answer[mean_r] - g[initial_position] + z[[initial_position]] / variance
      answer
    },
    mode = mode,
    inner = function(theta) {
      full <- conditional_full(theta)
      u <- unname(full[random])
      canonical_parameters <- c(theta, u)
      H <- as.matrix(marginal$env$spHess(full, random = TRUE))
      factor <- chol(H)
      list(mode = u, joint_nll = joint$fn(canonical_parameters),
           max_abs_gradient = max(abs(joint$gr(canonical_parameters)[-fixed])),
           min_cholesky_diagonal = min(diag(factor)),
           log_determinant = 2 * sum(log(diag(factor))), hessian = H)
    },
    reset = function() invisible(marginal$env$last.par <- native$par),
    report = function(theta) marginal$report(conditional_full(theta)),
    joint = joint
  )
}

initialize_laplace_rceattle <- function(root, d, saved) {
  initialize_conditional_rceattle(root, d, saved, laplace = TRUE)
}
