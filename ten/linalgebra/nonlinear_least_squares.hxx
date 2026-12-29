#ifndef TEN_LINALGEBRA_NONLINEAR_LEAST_SQUARES_HXX
#define TEN_LINALGEBRA_NONLINEAR_LEAST_SQUARES_HXX

#include <ten/linalgebra/least_squares.hxx>

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

namespace ten::linalg {
// Non linear least square methods
enum class nls_method {
  gauss_newton = 1,
  levenberg_marquardt = 2,
  mardquardt = 2,
  qr = 3,
  svd = 4,
  newton = 5
};

// Non linear least square options
template <class T> struct nls_options {
  nls_method method = nls_method::levenberg_marquardt;
  size_t n = 0;
  std::optional<ten::tensor<T>> beta0 = std::nullopt, H = std::nullopt,
                                W = std::nullopt;
  size_t itermax = 200;
  T eps = static_cast<T>(1e-8), initial_damping = static_cast<T>(1e-3);
  bool verbose = false;
};

// Non linear least squares
template <class F, Tensor X, Tensor Y, class Jacobian>
auto nls(F &&f, const X &x, const Y &y, Jacobian &&jac,
         nls_options<typename X::value_type> opt) {
  using T = typename X::value_type;
  const size_t m = y.size(), n = opt.n;
  if (x.rank() != 1 || y.rank() != 1 || n == 0 ||
      opt.method == nls_method::newton)
    return ten::tensor<T>::make_default();
  ten::tensor<T> beta({n});
  if (opt.beta0) {
    if (opt.beta0->rank() != 1 || opt.beta0->size() != n)
      return ten::tensor<T>::make_default();
    for (size_t j = 0; j < n; ++j)
      beta[j] = (*opt.beta0)[j];
  } else {
    for (size_t j = 0; j < n; ++j)
      beta[j] = T{};
  }
  auto residual = [&](const ten::tensor<T> &p, ten::tensor<T> &r) {
    auto fx = f(x, p);
    if (fx.rank() != 1 || fx.size() != m)
      return false;
    r = ten::tensor<T>({m});
    for (size_t i = 0; i < m; ++i)
      r[i] = y[i] - fx[i];
    return true;
  };
  auto nrm = [](const ten::tensor<T> &v) {
    T s{};
    for (size_t i = 0; i < v.size(); ++i)
      s += v[i] * v[i];
    return std::sqrt(s);
  };
  ten::tensor<T> r;
  if (!residual(beta, r))
    return ten::tensor<T>::make_default();
  T cost = nrm(r), lambda = std::max(opt.initial_damping, T{1e-12});
  const bool lm = opt.method == nls_method::levenberg_marquardt ||
                  opt.method == nls_method::mardquardt;
  const auto method =
      opt.method == nls_method::svd ? ls_method::svd : ls_method::qr;
  for (size_t it = 0; it < opt.itermax; ++it) {
    auto j = jac(x, beta);
    if (j.rank() != 2 || j.dim(0) != m || j.dim(1) != n)
      return ten::tensor<T>::make_default();
    const size_t rows = m + (lm ? n : 0);
    ten::tensor<T> aug({rows, n}), rhs({rows});
    for (size_t i = 0; i < m; ++i) {
      rhs[i] = r[i];
      for (size_t k = 0; k < n; ++k)
        aug(i, k) = j(i, k);
    }
    if (lm)
      for (size_t k = 0; k < n; ++k) {
        T cn{};
        for (size_t i = 0; i < m; ++i)
          cn += j(i, k) * j(i, k);
        aug(m + k, k) = std::sqrt(lambda * std::max(cn, T{1}));
      }
    auto step = least_squares(aug, rhs, method);
    if (!step.success())
      return ten::tensor<T>::make_default();
    const T sn = nrm(step.x);
    ten::tensor<T> candidate({n});
    for (size_t k = 0; k < n; ++k)
      candidate[k] = beta[k] + step.x[k];
    ten::tensor<T> trial;
    if (!residual(candidate, trial))
      return ten::tensor<T>::make_default();
    const T next = nrm(trial);
    if (!lm || next < cost) {
      const T old = cost;
      beta = std::move(candidate);
      r = std::move(trial);
      cost = next;
      if (lm)
        lambda = std::max(lambda * T{0.3}, T{1e-15});
      if (sn <= opt.eps * (T{1} + nrm(beta)) ||
          std::abs(old - cost) <= opt.eps * (T{1} + old))
        break;
    } else {
      lambda = std::min(lambda * T{10}, T{1e15});
      if (lambda >= T{1e15})
        break;
    }
  }
  return beta;
}

} // namespace ten::linalg
#endif
