#!/usr/bin/env Rscript
# Export the pinned Rceattle Model 26.0 hindcast fixture for Rust. The
# default output is private, under local-fixtures/ next to this script.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 3L) {
  stop("Usage: Rscript --vanilla export_model26.R [assessment_root] [output.tsv] [perturb_scale]")
}
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
script_dir <- dirname(normalizePath(script, mustWork = TRUE))
root <- if (length(args) >= 1L) args[[1L]] else Sys.getenv(
  "EBS_MODEL26_ROOT", path.expand("~/_mymods/pollock/ebswp_rceattle")
)
root <- normalizePath(root, mustWork = TRUE)
output <- if (length(args) >= 2L) args[[2L]] else file.path(script_dir, "local-fixtures", "base.tsv")
scale <- if (length(args) >= 3L) suppressWarnings(as.double(args[[3L]])) else 0
stopifnot(grepl("[.]tsv$", output), is.finite(scale), abs(scale) <= 0.1)

lib <- file.path(root, ".r-lib-rceattle-5.64.0-clean")
.libPaths(c(lib, file.path(root, ".r-lib-rceattle-builddeps-20261023"),
            path.expand("~/Library/R/4.6/library"), .libPaths()))
suppressPackageStartupMessages(library(Rceattle))
stopifnot(as.character(packageVersion("Rceattle")) == "5.64.0.9001",
          as.character(packageVersion("TMB")) == "1.9.21")
fit_file <- file.path(root, "results", "catch-csv-20261104", "rceattle", "26_0", "fit.rds")
expected_hash <- "ac11f9a03fd84cb6225188b1c595e016104ccdc4bb642e350e42047efa4dae2e"
stopifnot(digest::digest(file = fit_file, algo = "sha256") == expected_hash)
fit <- readRDS(fit_file)
data <- fit$obj$env$data
stopifnot(data$styr == 1964L, data$endyr == 2026L, data$nages == 15L,
          data$random_rec == 0L, data$random_q == 0L, data$random_sel == 0L,
          is.null(fit$obj$env$random), fit$obj$env$DLL == "ceattle")
obj <- TMB::MakeADFun(data = data, parameters = fit$estimated_params,
                      map = fit$map$mapFactor, random = NULL, DLL = "ceattle", silent = TRUE)
x <- fit$opt$par
stopifnot(length(x) == 1266L, identical(names(obj$par), names(x)),
          max(abs(obj$par - x)) < 1e-10)
saved_nll <- obj$fn(x)
saved_gradient <- as.numeric(obj$gr(x))
stopifnot(abs(saved_nll - 751.9895784077122) < 1e-8,
          max(abs(saved_gradient)) < 1e-4, isTRUE(fit$sdrep$pdHess))

# Recover the precise free-vector expansion, including shared selectivity
# cells and TMB's unmapped constants. Tags are exact doubles.
tag_base <- 1e6
tags <- obj$env$parList(tag_base + seq_along(x))
map <- lapply(tags, function(a) {
  raw <- as.numeric(a) - tag_base
  valid <- is.finite(raw) & raw >= 1 & raw <= length(x) & raw == trunc(raw)
  a[] <- ifelse(valid, raw, 0)
  a
})
stopifnot(identical(sort(unique(as.integer(unlist(map))))[-1L], seq_along(x)))
expand <- function(values, vector) {
  Map(function(block, index) {
    use <- which(index > 0L)
    block[use] <- vector[index[use]]
    block
  }, values, map)
}
same_parameters <- function(a, b) {
  identical(names(a), names(b)) &&
    all(mapply(function(x, y) identical(dim(x), dim(y)) &&
      identical(as.double(x), as.double(y)), a, b))
}
stopifnot(same_parameters(expand(fit$estimated_params, x), obj$env$parList(x)))
flatten_bound <- function(blocks) {
  answer <- rep(NA_real_, length(x))
  for (nm in names(map)) {
    index <- as.integer(map[[nm]])
    use <- index > 0L
    if (!any(use)) next
    values <- as.double(blocks[[nm]])
    stopifnot(length(values) == length(index), all(!is.na(values[use])))
    answer[index[use]] <- values[use]
    stopifnot(all(answer[index[use]] == values[use]))
  }
  stopifnot(all(!is.na(answer)))
  answer
}
lower <- flatten_bound(fit$bounds$lower)
upper <- flatten_bound(fit$bounds$upper)
# A deterministic, smooth direction perturbs every fitted block without a
# dependency on an R RNG version. Scale zero is the original fitted point.
if (scale != 0) x <- x + scale * sin(seq_along(x))
stopifnot(all(x > lower & x < upper))
params <- obj$env$parList(x)
stopifnot(same_parameters(expand(fit$estimated_params, x), params))
nll <- obj$fn(x)
gradient <- as.numeric(obj$gr(x))
report <- obj$report(x)
stopifnot(is.finite(nll), all(is.finite(gradient)))

archive <- function(output) {
  dir.create(dirname(output), showWarnings = FALSE, recursive = TRUE)
  tmp <- tempfile(".model26-", tmpdir = dirname(output), fileext = ".tsv")
  con <- file(tmp, open = "wt")
  on.exit({ if (!is.null(con)) close(con); unlink(tmp) }, add = TRUE)
  write_field <- function(key, x) {
    shape <- dim(x)
    if (is.null(shape)) shape <- length(x)
    values <- as.double(x)
    values[is.na(values)] <- NaN
    writeLines(paste(key, paste(shape, collapse = ","),
                     paste(sprintf("%.17g", values), collapse = " "), sep = "\t"), con)
  }
  write_group <- function(prefix, group) {
    for (key in names(group)) {
      x <- group[[key]]
      if (is.numeric(x) || is.logical(x)) write_field(paste0(prefix, ".", key), x)
    }
  }
  write_group("data", data)
  # This fixed BTS correlation block is the active entry of a list of
  # per-fleet covariance matrices in the native TMB data.
  stopifnot(identical(dim(data$index_cov_mat[[3L]]), c(44L, 44L)))
  write_field("data.index_cov_mat_bts", data$index_cov_mat[[3L]])
  write_group("param", params)
  write_group("map", map)
  write_group("report", report)
  write_group("fit", list(par = x, gradient = gradient, nll = nll, perturb_scale = scale,
                          lower = lower, upper = upper))
  close(con)
  con <- NULL
  stopifnot(file.rename(tmp, output))
}
archive(output)
cat(sprintf("%s: NLL %.17g; max |gradient| %.8g; %d parameters; source SHA256 %s\n",
            normalizePath(output), nll, max(abs(gradient)), length(x), expected_hash))
