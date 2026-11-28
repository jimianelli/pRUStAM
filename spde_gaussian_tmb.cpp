#include <TMB.hpp>

template<class Type>
Type objective_function<Type>::operator() () {
  DATA_SPARSE_MATRIX(Q0);
  DATA_VECTOR(y);
  DATA_SCALAR(sigma);
  PARAMETER(log_tau);
  PARAMETER_VECTOR(u);

  // Scaling a normalized GMRF by 1/tau gives precision tau^2 Q0.
  using namespace density;
  const Type spatial_scale = exp(-log_tau);
  Type nll = SCALE(GMRF(Q0), spatial_scale)(u);
  for (int i = 0; i < y.size(); ++i)
    nll -= dnorm(y(i), u(i), sigma, true);

  return nll;
}
