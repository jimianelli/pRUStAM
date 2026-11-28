# Build the variable-kappa template separately from the fixed-kappa benchmark.
compile_spde_kappa_tmb <- function(crate, scratch) {
  stopifnot(as.character(utils::packageVersion("TMB")) == "1.9.21")
  stem <- "spde_gaussian_kappa_tmb"
  source <- paste0(stem, ".cpp")
  stopifnot(file.copy(file.path(crate, source), file.path(scratch, source), overwrite = TRUE))
  previous <- setwd(scratch)
  on.exit(setwd(previous))
  status <- TMB::compile(source, flags = "-O3", framework = "TMBad", openmp = FALSE)
  stopifnot(status == 0L)
  dll <- dyn.load(normalizePath(TMB::dynlib(stem), mustWork = TRUE))
  stopifnot(identical(dll[["name"]], stem))
  invisible(dll)
}

# b is the Dirichlet negative Laplacian and b_eigenvalues are its eigenvalues.
open_spde_kappa_tmb <- function(b, b_eigenvalues, h, y, sigma,
                                start = log(c(1.2, 3)), u_start = numeric(length(y)),
                                family = c("gaussian", "poisson"), log_exposure = log(400)) {
  family <- match.arg(family)
  n <- length(y)
  stopifnot(n > 0L, identical(dim(b), rep.int(n, 2L)),
            inherits(b, "sparseMatrix"), Matrix::isSymmetric(b),
            length(b_eigenvalues) == n, all(is.finite(b_eigenvalues)), all(b_eigenvalues > 0),
            length(h) == 1L, is.finite(h), h > 0,
            length(sigma) == 1L, is.finite(sigma), sigma > 0,
            length(log_exposure) == 1L, is.finite(log_exposure),
            length(start) == 2L, length(u_start) == n, all(is.finite(c(y, start, u_start))))
  if (family == "poisson") stopifnot(all(y >= 0), all(y == floor(y)))
  initial_parameters <- list(log_tau = as.double(start[1L]),
                             log_kappa = as.double(start[2L]), u = as.double(u_start))
  native <- TMB::MakeADFun(
    data = list(B = methods::as(b, "generalMatrix"), B_eigenvalues = as.double(b_eigenvalues),
                h = as.double(h), y = as.double(y), sigma = as.double(sigma),
                poisson = as.integer(family == "poisson"), log_exposure = as.double(log_exposure)),
    parameters = initial_parameters,
    random = "u", random.start = expression(last.par[random]),
    inner.control = list(trace = 0L, maxit = 100L, tol = 1e-10),
    DLL = "spde_gaussian_kappa_tmb", silent = TRUE
  )
  random <- native$env$random
  initial <- native$env$last.par
  stopifnot(length(random) == n, identical(names(native$par), c("log_tau", "log_kappa")),
            identical(as.double(native$par), as.double(start)),
            identical(as.double(initial[random]), as.double(u_start)))
  mode <- function(x) {
    stopifnot(is.finite(native$fn(x)))
    full <- native$env$last.par
    stopifnot(identical(as.double(full[-random]), as.double(x)))
    as.double(full[random])
  }
  list(par = native$par, fn = native$fn, gr = native$gr, mode = mode,
       reset = function() invisible(native$env$last.par <- initial), native = native)
}

# The named rows expose the fixed log-scale SE and the ADREPORT delta-method SE.
# Leave hessian NULL for TMB's own observed marginal Hessian via optimHess().
spde_kappa_sdreport <- function(engine, fitted, hessian = NULL) {
  stopifnot(length(fitted) == 2L, all(is.finite(fitted)),
            identical(names(engine$par), c("log_tau", "log_kappa")))
  fitted <- setNames(as.double(fitted), names(engine$par))
  report <- TMB::sdreport(engine$native, par.fixed = fitted, hessian.fixed = hessian)
  fixed <- summary(report, "fixed")[c("log_tau", "log_kappa"), , drop = FALSE]
  kappa <- summary(report, "report")["kappa", , drop = FALSE]
  list(fixed = fixed, kappa = kappa, fixed_covariance = report$cov.fixed,
       pd_hessian = isTRUE(report$pdHess), max_abs_gradient = max(abs(report$gradient.fixed)))
}
