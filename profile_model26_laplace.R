#!/usr/bin/env Rscript
# Profile a same-start Rust Laplace fit built with --features laplace-profile.
# Set EBS_LAPLACE_PROFILE_DISABLE_REUSE=1 to disable previous-factor steps.
# Set EBS_LAPLACE_PROFILE_SCALAR_TRACE=1 to process one trace direction at a time.
# Rscript --vanilla profile_model26_laplace.R [label] [profile-enabled Rust library]

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  stopifnot(length(args) <= 2L)
  label <- if (length(args)) args[[1L]] else "current"
  stopifnot(grepl("^[[:alnum:]_-]+$", label))
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  crate <- dirname(normalizePath(script, mustWork = TRUE))
  source(file.path(crate, "benchmark_model26_conditional.R"), local = TRUE)
  source(file.path(crate, "benchmark_model26_laplace.R"), local = TRUE)
  if (length(args) == 2L) Sys.setenv(EBS_MODEL26_BENCHMARK_LIBRARY = args[[2L]])
  setup <- load_conditional_benchmark(crate)
  d <- setup$data
  whole <- setup$space
  fixed <- seq_len(d$ny + length(d$indices) + 1L)
  space <- lapply(whole, "[", fixed)
  engine <- setup$helpers$open_rust_laplace(setup$library, d, whole$start)
  engine$he <- function(x) marginal_hessian(engine$gr, x)

  dll <- dyn.load(setup$library)
  address <- getNativeSymbolInfo("rust_ebs26_laplace_profile", PACKAGE = dll)$address
  trace_address <- tryCatch(getNativeSymbolInfo("rust_ebs26_laplace_trace_profile", PACKAGE = dll)$address,
                            error = function(e) NULL)
  stages <- c("tape_value", "tape_gradient", "hessian_setup", "hessian_columns",
              "cholesky", "newton_direction", "logdet_gradient", "reused_step")
  trace_stages <- c("prepare", "forward", "reverse")
  drain <- function(symbol, names) {
    profile <- matrix(.C(symbol, out = double(2L * length(names)))$out,
                      ncol = 2L, byrow = TRUE)
    data.frame(stage = names, seconds = profile[, 1L], calls = profile[, 2L])
  }
  invisible(drain(address, stages))
  if (!is.null(trace_address)) invisible(drain(trace_address, trace_stages))
  phases <- list()
  trace_phases <- list()
  on_stage <- function(phase, elapsed) {
    stage <- drain(address, stages)
    other <- elapsed - sum(stage$seconds)
    stopifnot(other >= 0)
    phases[[phase]] <<- data.frame(label, phase, elapsed_seconds = elapsed,
                                   rbind(stage, data.frame(stage = "other", seconds = other, calls = NA)))
    if (!is.null(trace_address)) {
      trace <- drain(trace_address, trace_stages)
      calls <- stage$calls[stage$stage == "logdet_gradient"]
      seconds <- stage$seconds[stage$stage == "logdet_gradient"]
      stopifnot(trace$calls[trace$stage == "prepare"] == calls, sum(trace$seconds) <= seconds)
      trace_phases[[phase]] <<- data.frame(label, phase, logdet_calls = calls, logdet_seconds = seconds, trace)
    }
  }
  control <- list(rel.tol = 1e-12, x.tol = 1e-12, sing.tol = 1e-12,
                  eval.max = 5000L, iter.max = 4000L)
  fit <- fit_conditional(engine, space, control, polish_tolerance = 1e-6, on_stage = on_stage)
  inner <- engine$inner(fit$par)
  stopifnot(abs(fit$stats$final_nll - 3936.60544435) < 1e-7,
            inner[["max_abs_gradient"]] < 1e-7, inner[["min_cholesky_diagonal"]] > 0)

  data <- do.call(rbind, phases)
  data$phase_fraction <- data$seconds / data$elapsed_seconds
  print(data, row.names = FALSE, digits = 6L)
  print(fit$stats, row.names = FALSE, digits = 6L)
  print(inner, digits = 6L)
  write.csv(data, file.path(setup$results, paste0("model26_laplace_profile_", label, ".csv")),
            row.names = FALSE)
  if (length(trace_phases)) {
    trace <- do.call(rbind, trace_phases)
    print(trace, row.names = FALSE, digits = 6L)
    write.csv(trace, file.path(setup$results, paste0("model26_laplace_trace_profile_", label, ".csv")),
              row.names = FALSE)
  }
}

if (sys.nframe() == 0L) main()
