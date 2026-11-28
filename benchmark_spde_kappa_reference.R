#!/usr/bin/env Rscript
# Independent Gaussian sine-spectrum reference with an estimated kappa.
# Rscript --vanilla benchmark_spde_kappa_reference.R [grid side]

spde_kappa_space <- function() {
  list(start = log(c(1.2, 3)), lower = log(c(0.02, 0.05)), upper = log(c(20, 100)))
}

spde_kappa_project_score <- function(score, eta, lower, upper) {
  active <- ((eta - lower < 1e-7 & score > 0) | (upper - eta < 1e-7 & score < 0))
  score[active] <- 0
  list(score = score, free = !active)
}

polish_spde_kappa <- function(engine, eta, lower, upper, tol = 1e-7, objective_roundoff = 0) {
  polished <- 0L
  hessian_builds <- 0L
  for (i in seq_len(5L)) {
    projected <- spde_kappa_project_score(as.double(engine$gr(eta)), eta, lower, upper)
    norm <- max(abs(projected$score))
    if (norm < tol) break
    hessian <- engine$he(eta)[projected$free, projected$free, drop = FALSE]
    factor <- tryCatch(chol(hessian), error = function(e) NULL)
    hessian_builds <- hessian_builds + 1L
    if (is.null(factor)) break
    direction <- numeric(length(eta))
    direction[projected$free] <- backsolve(factor, forwardsolve(t(factor), -projected$score[projected$free]))
    nll <- engine$fn(eta)
    allowance <- max(1e-9, objective_roundoff * (1 + abs(nll)))
    accepted <- FALSE
    for (j in 0:12) {
      candidate <- pmin(upper, pmax(lower, eta + direction * 2^-j))
      if (all(candidate == eta)) next
      candidate_nll <- engine$fn(candidate)
      if (!is.finite(candidate_nll) || candidate_nll > nll + allowance) next
      next_score <- spde_kappa_project_score(as.double(engine$gr(candidate)), candidate, lower, upper)$score
      if (max(abs(next_score)) < norm) {
        eta <- candidate
        polished <- polished + 1L
        accepted <- TRUE
        break
      }
    }
    if (!accepted) break
  }
  list(par = eta, steps = polished, hessians = hessian_builds)
}

spde_kappa_reference <- function(case) {
  n <- length(case$y)
  indices <- seq_len(case$side)
  eigen_1d <- 4 * sin(pi / (case$side + 1) * indices / 2)^2 / case$h^2
  laplacian_eigenvalues <- as.double(outer(eigen_1d, eigen_1d, "+"))
  observed_square <- as.double(case$sine_y)^2
  space <- spde_kappa_space()

  spectrum <- function(eta) {
    stopifnot(length(eta) == 2L, all(is.finite(eta)))
    kappa_squared <- exp(2 * eta[2L])
    operator <- laplacian_eigenvalues + kappa_squared
    variance_u <- exp(-2 * eta[1L]) / (case$h * operator)^2
    variance_y <- variance_u + case$sigma^2
    list(variance_y = variance_y, weight = variance_u / variance_y,
         standardized_square = observed_square / variance_y,
         kappa_fraction = kappa_squared / operator)
  }

  # The derivative of log(var(u)) in each spectral mode is -2 for log(tau)
  # and -4 kappa^2 / (kappa^2 + eigenvalue(-Delta)) for log(kappa).
  fn <- function(eta) {
    s <- spectrum(eta)
    sum(log(2 * pi * s$variance_y) + s$standardized_square) / 2
  }
  gr <- function(eta) {
    s <- spectrum(eta)
    residual <- s$weight * (s$standardized_square - 1)
    c(sum(residual), 2 * sum(residual * s$kappa_fraction))
  }
  he <- function(eta) {
    s <- spectrum(eta)
    weight <- s$weight
    square <- s$standardized_square
    kappa <- s$kappa_fraction
    curvature <- weight * ((1 - weight) * (1 - square) + weight * square)
    tau_tau <- 2 * sum(curvature)
    tau_kappa <- 4 * sum(curvature * kappa)
    kappa_kappa <- 8 * sum(curvature * kappa^2) -
      4 * sum(weight * (1 - square) * kappa * (1 - kappa))
    matrix(c(tau_tau, tau_kappa, tau_kappa, kappa_kappa), 2L, 2L)
  }
  mode <- function(eta) {
    weight <- spectrum(eta)$weight
    as.double(case$sine_basis %*% (weight * case$sine_y) %*% t(case$sine_basis))
  }
  inner_score <- function(eta, u) {
    stopifnot(length(u) == n)
    side <- case$side
    inverse_h_squared <- 1 / case$h^2
    center <- exp(2 * eta[2L]) + 4 * inverse_h_squared
    # Apply the two-dimensional zero-boundary stencil twice to form Q u.
    operator <- function(field) {
      answer <- center * field
      answer[-1L, ] <- answer[-1L, ] - inverse_h_squared * field[-side, ]
      answer[-side, ] <- answer[-side, ] - inverse_h_squared * field[-1L, ]
      answer[, -1L] <- answer[, -1L] - inverse_h_squared * field[, -side]
      answer[, -side] <- answer[, -side] - inverse_h_squared * field[, -1L]
      answer
    }
    qu <- exp(2 * eta[1L]) * case$h^2 * operator(operator(matrix(u, side)))
    as.double(qu) + (u - case$y) / case$sigma^2
  }
  inner_min_eigenvalue <- function(eta) {
    exp(2 * eta[1L]) * (case$h * (min(laplacian_eigenvalues) + exp(2 * eta[2L])))^2 +
      1 / case$sigma^2
  }
  list(par = space$start, lower = space$lower, upper = space$upper,
       fn = fn, gr = gr, he = he, mode = mode, inner_score = inner_score,
       inner_min_eigenvalue = inner_min_eigenvalue, laplacian_eigenvalues = laplacian_eigenvalues)
}

spde_kappa_uncertainty <- function(case) {
  engine <- spde_kappa_reference(case)
  lower <- engine$lower
  upper <- engine$upper
  fit <- stats::nlminb(engine$par, engine$fn, engine$gr, lower = lower, upper = upper,
                       control = list(rel.tol = 1e-12, x.tol = 1e-12, sing.tol = 1e-12,
                                      eval.max = 1000L, iter.max = 500L))

  profile_tau <- function(log_kappa) {
    objective <- function(log_tau) engine$fn(c(log_tau, log_kappa))
    score <- function(log_tau) engine$gr(c(log_tau, log_kappa))[1L]
    if (score(lower[1L]) < 0 && score(upper[1L]) > 0) {
      log_tau <- stats::uniroot(score, interval = c(lower[1L], upper[1L]), tol = 1e-10)$root
    } else {
      # Keep the endpoint when its likelihood is better than an interior fit.
      stationary <- stats::optimize(objective, interval = c(lower[1L], upper[1L]), tol = 1e-10)
      candidates <- c(lower[1L], stationary$minimum, upper[1L])
      log_tau <- candidates[which.min(vapply(candidates, objective, 0.0))]
    }
    c(log_tau = log_tau, log_kappa = log_kappa, nll = objective(log_tau))
  }

  # A second, reduced-dimension optimization checks the joint fit. It also
  # gives a valid optimum at a search bound if the profile reaches one.
  profile_nll <- function(log_kappa) unname(profile_tau(log_kappa)[["nll"]])
  profiled <- stats::optimize(profile_nll, interval = c(lower[2L], upper[2L]), tol = 1e-10)
  sources <- c(lower[2L], fit$par[2L], profiled$minimum, upper[2L])
  best <- profile_tau(sources[which.min(vapply(sources, profile_nll, 0.0))])
  eta <- polish_spde_kappa(engine, unname(best[1:2]), lower, upper)$par
  nll <- engine$fn(eta)
  hessian <- engine$he(eta)
  minimum_eigenvalue <- min(eigen(hessian, symmetric = TRUE, only.values = TRUE)$values)
  score <- engine$gr(eta)
  at_lower <- eta - lower < 1e-7
  at_upper <- upper - eta < 1e-7
  free <- !(at_lower | at_upper)
  projected_score <- spde_kappa_project_score(score, eta, lower, upper)$score
  stopifnot(all(is.finite(c(eta, score, nll, hessian))), max(abs(projected_score)) < 1e-4,
            abs(fit$objective - nll) < 1e-7, nll <= engine$fn(engine$par))
  covariance <- if (all(free) && minimum_eigenvalue > 0) chol2inv(chol(hessian)) else matrix(NA_real_, 2L, 2L)
  log_se <- sqrt(diag(covariance))
  correlation <- covariance[1L, 2L] / prod(log_se)

  level <- 0.95
  cutoff <- stats::qchisq(level, df = 1) / 2
  excess <- function(log_kappa) profile_nll(log_kappa) - nll - cutoff
  bounds <- c(lower[2L], upper[2L])
  clipped <- vapply(bounds, excess, 0.0) <= 0
  interval <- vapply(seq_along(bounds), function(i) {
    if (clipped[i]) return(bounds[i])
    stats::uniroot(excess, interval = sort(c(bounds[i], eta[2L])), tol = 1e-8)$root
  }, 0.0)
  grid <- sort(unique(c(seq(bounds[1L], bounds[2L], length.out = 81L), eta[2L], log(case$kappa), interval)))
  profile <- as.data.frame(t(vapply(grid, profile_tau, numeric(3L))))
  stopifnot(min(profile$nll) >= nll - 1e-7)
  profile$effects <- length(case$y)
  profile$kappa <- exp(profile$log_kappa)
  profile$tau <- exp(profile$log_tau)
  profile$delta_nll <- profile$nll - nll
  fixed <- profile_tau(log(case$kappa))

  summary <- data.frame(effects = length(case$y), tau = exp(eta[1L]), kappa = exp(eta[2L]), nll,
                        log_tau_se = log_se[1L], log_kappa_se = log_se[2L], correlation,
                        kappa_profile_lower = exp(interval[1L]), kappa_profile_upper = exp(interval[2L]),
                        profile_lower_at_bound = clipped[1L], profile_upper_at_bound = clipped[2L],
                        profile_level = level, profile_nll_cutoff = cutoff,
                        fixed_kappa = case$kappa, fixed_kappa_tau = exp(fixed[["log_tau"]]),
                        fixed_kappa_nll = fixed[["nll"]], max_abs_gradient = max(abs(score)),
                        max_projected_gradient = max(abs(projected_score)), minimum_eigenvalue,
                        inner_max_abs_gradient = max(abs(engine$inner_score(eta, engine$mode(eta)))),
                        min_inner_eigenvalue = engine$inner_min_eigenvalue(eta),
                        optimizer_code = fit$convergence,
                        optimizer_message = fit$message)
  list(par = eta, hessian = hessian, covariance = covariance, fit = summary, profile = profile)
}

if (sys.nframe() == 0L) {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  crate <- dirname(normalizePath(script, mustWork = TRUE))
  source(file.path(crate, "benchmark_spde.R"))
  args <- commandArgs(trailingOnly = TRUE)
  stopifnot(length(args) <= 1L)
  side <- if (length(args)) as.integer(args[1L]) else 200L
  stopifnot(!is.na(side), side >= 2L)
  fit <- spde_kappa_uncertainty(simulate_spde(side))
  for (table in c("fit", "profile")) {
    file <- file.path(crate, "results", paste0("spde_", side^2, "_kappa_reference_", table, ".csv"))
    utils::write.csv(fit[[table]], file, row.names = FALSE)
  }
  print(fit$fit, row.names = FALSE, digits = 9L)
  cat("PASS: joint scale fit and bound-aware kappa profile checked against the Gaussian reference.\n")
}
