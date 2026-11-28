#include <TMB.hpp>

template<class Type>
Type objective_function<Type>::operator() () {
  DATA_SPARSE_MATRIX(B);
  DATA_VECTOR(B_eigenvalues);
  DATA_SCALAR(h);
  DATA_VECTOR(y);
  DATA_SCALAR(sigma);
  DATA_INTEGER(poisson);
  DATA_SCALAR(log_exposure);
  PARAMETER(log_tau);
  PARAMETER(log_kappa);
  PARAMETER_VECTOR(u);

  const Type kappa = exp(log_kappa);
  const Type kappa_squared = kappa * kappa;
  const Type innovation_sd = exp(-log_tau) / h;
  vector<Type> Bu = B * u;

  // A = B + kappa^2 I. Under the prior, A*u has independent Gaussian
  // innovations. The change of variables contributes -log(det(A)) to NLL.
  Type nll = -Type(u.size()) * dnorm(Type(0), Type(0), innovation_sd, true);
  for (int i = 0; i < u.size(); ++i) {
    const Type innovation = (Bu(i) + kappa_squared * u(i)) / innovation_sd;
    nll += Type(0.5) * innovation * innovation - log(B_eigenvalues(i) + kappa_squared);
    if (poisson) {
      nll -= dpois(y(i), exp(log_exposure + u(i)), true);
    } else {
      nll -= dnorm(y(i), u(i), sigma, true);
    }
  }
  ADREPORT(kappa);
  return nll;
}
