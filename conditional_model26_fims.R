# Expose the original FIMS conditional likelihood in common Model 26.0 units.
# Source benchmark_model26_fims.R before constructing the object.
initialize_conditional_fims <- function(d, set_real, set_variables, integrate_recruitment = FALSE) {
  native <- initialize_fims(d, set_real, set_variables, integrate_recruitment)
  native_names <- names(FIMS::get_parameter_names(as.list(FIMS::get_fixed())))
  slots <- c(which(grepl("[.]log_Fmort[.]", native_names)),
             which(grepl("[.]log_q[.]", native_names)),
             which(grepl("[.]log_rzero[.]", native_names)),
             which(grepl("[.]log_devs[.]", native_names)))
  stopifnot(identical(sort(slots), seq_along(native$par)))
  native_order <- order(slots)

  # FIMS divides each selectivity curve by its fleet's maximum so it can
  # store probabilities on the logit scale. Add log(scale) to F and q on
  # entry to FIMS. The translation leaves gradient and Hessian values intact.
  log_scale <- function(selectivity) log(max(selectivity) * (1 + 1e-10))
  index_scale <- vapply(d$indices, function(index) log_scale(index$selectivity), 0.0)
  shift <- c(rep(log_scale(d$fishery_selectivity), d$ny), index_scale,
             rep(0, length(native$par) - d$ny - length(d$indices)))
  to_native <- function(p) (p + shift)[native_order]

  par <- c(d$fishery_log_f, vapply(d$indices, function(index) index$log_q, 0.0),
           d$mean_log_recruitment)
  lower <- c(d$f_lower, rep(-Inf, length(d$indices) + 1L))
  upper <- c(d$f_upper, rep(Inf, length(d$indices) + 1L))
  if (!integrate_recruitment) {
    par <- c(par, d$log_recruitment_devs)
    lower <- c(lower, d$dev_lower)
    upper <- c(upper, d$dev_upper)
  }
  stopifnot(length(par) == if (integrate_recruitment) 69L else 131L,
            length(native$par) == length(par),
            isTRUE(all.equal(unname(native$par), to_native(par), tolerance = 1e-12)),
            identical(native$lower, to_native(lower)),
            identical(native$upper, to_native(upper)))

  answer <- list(par = par, lower = lower, upper = upper,
                 fn = function(p) native$fn(to_native(p)),
                 gr = function(p) as.double(native$gr(to_native(p)))[slots])
  if (!integrate_recruitment) {
    answer$he <- function(p) native$he(to_native(p))[slots, slots, drop = FALSE]
    answer$report <- function(p) native$report(to_native(p))
    return(answer)
  }

  re_slots <- native$env$random
  fixed_slots <- setdiff(seq_len(length(par) + length(re_slots)), re_slots)
  initial <- native$env$last.par
  stopifnot(length(re_slots) == 62L,
            identical(as.double(initial[fixed_slots]), as.double(native$par)),
            identical(as.double(initial[re_slots]), as.double(d$log_recruitment_devs)))
  answer$reset <- function() invisible(native$env$last.par <- initial)
  conditional_full <- function(p) {
    stopifnot(is.finite(answer$fn(p)))
    full <- native$env$last.par
    stopifnot(max(abs(full[fixed_slots] - to_native(p))) < 1e-12)
    full
  }
  answer$mode <- function(p) as.double(conditional_full(p)[re_slots])
  answer$report <- function(p) native$report(conditional_full(p))
  answer$inner <- function(p) {
    full <- conditional_full(p)
    hessian <- as.matrix(native$env$spHess(full, random = TRUE))
    gradient <- as.double(native$env$f(full, order = 1))[re_slots]
    list(mode = as.double(full[re_slots]),
         joint_nll = native$env$f(full, order = 0),
         gradient = max(abs(gradient)),
         min_pivot = min(diag(chol(hessian))), hessian = hessian)
  }

  # The same FIMS likelihood can also be evaluated jointly by exposing the
  # native deviation vector to TMB as ordinary parameters.
  answer$joint <- function() {
    joint <- TMB::MakeADFun(list(), native$env$parameters, DLL = "FIMS", silent = TRUE)
    joint_slots <- c(fixed_slots[slots], re_slots)
    joint_order <- order(joint_slots)
    joint_shift <- c(shift, rep(0, length(re_slots)))
    to_joint <- function(p) (p + joint_shift)[joint_order]
    stopifnot(identical(as.double(joint$par), as.double(initial)))
    list(fn = function(p) joint$fn(to_joint(p)),
         gr = function(p) as.double(joint$gr(to_joint(p)))[joint_slots],
         he = function(p) joint$he(to_joint(p))[joint_slots, joint_slots, drop = FALSE],
         report = function(p) joint$report(to_joint(p)))
  }
  answer
}

initialize_laplace_fims <- function(d, set_real, set_variables) {
  initialize_conditional_fims(d, set_real, set_variables, integrate_recruitment = TRUE)
}
