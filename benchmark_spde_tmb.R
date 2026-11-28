# Compile the sparse TMB benchmark in scratch, outside the timing window.
compile_spde_tmb <- function(crate, scratch) {
  stopifnot(as.character(utils::packageVersion("TMB")) == "1.9.21")
  stem <- "spde_gaussian_tmb"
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

open_spde_tmb <- function(Q0, y, sigma, start, u_start = numeric(length(y))) {
  n <- length(y)
  stopifnot(n > 0L, identical(dim(Q0), rep.int(n, 2L)),
            inherits(Q0, "sparseMatrix"), Matrix::isSymmetric(Q0),
            length(u_start) == n, length(sigma) == 1L, sigma > 0,
            length(start) == 1L, all(is.finite(c(y, sigma, start, u_start))))
  native <- TMB::MakeADFun(
    data = list(Q0 = methods::as(Q0, "generalMatrix"), y = as.double(y), sigma = sigma),
    parameters = list(log_tau = as.double(start), u = as.double(u_start)),
    random = "u", random.start = expression(last.par[random]),
    inner.control = list(trace = 0L, maxit = 100L, tol = 1e-10),
    DLL = "spde_gaussian_tmb", silent = TRUE
  )
  random <- native$env$random
  initial <- native$env$last.par
  stopifnot(length(random) == n, identical(as.double(native$par), as.double(start)),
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
