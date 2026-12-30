#ifndef TEN_LEARNING_LINEAR_MODEL_HXX
#define TEN_LEARNING_LINEAR_MODEL_HXX

#include <ten/linalg>
#include <ten/tensor>

#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace ten::details {

/// Construct the design matrix for linear regression.
///
/// For a vector x of shape (n):
///   intercept enabled:  X has shape (n, 2)
///   intercept disabled: X has shape (n, 1)
///
/// For a matrix x of shape (n, k):
///   intercept enabled:  X has shape (n, k + 1)
///   intercept disabled: X has shape (n, k)
///
/// The first column contains ones when an intercept is requested
///
/// Invalid input ranks produce a default tensor
template <typename T>
[[nodiscard]] ::ten::tensor<T> design_matrix(const ::ten::tensor<T> &x,
                                             bool fit_intercept = true) {
  if (x.rank() != 1 && x.rank() != 2)
    return ::ten::tensor<T>::make_default();

  const std::size_t n = x.dim(0);
  const std::size_t k = x.rank() == 1 ? 1 : x.dim(1);

  if (n == 0 || k == 0)
    return ::ten::tensor<T>::make_default();

  const std::size_t offset = fit_intercept ? 1 : 0;
  ::ten::tensor<T> X({n, k + offset});

  for (std::size_t i = 0; i < n; ++i) {
    if (fit_intercept)
      X(i, 0) = T{1};

    for (std::size_t j = 0; j < k; ++j) {
      X(i, j + offset) = x.rank() == 1 ? x[i] : x(i, j);
    }
  }

  return X;
}

} // namespace ten::details

namespace ten::ml {

/// Linear regression solver
enum class lm_method { qr = 1, lu = 2, svd = 3, gd = 4 };

// Gradient descent variant
enum class gd_variant { fixed_step, backtracking };

// Gradient descent options
struct gradient_descent_options {
  gd_variant variant = gd_variant::backtracking;

  std::size_t max_iterations = 50000;
  double tolerance = 1e-5;

  // Fixed-step learning rate
  double step_size = 0.1;

  // Initial learning rate for backtracking
  double initial_step = 1.0;

  double backtracking_factor = 0.5;
  double armijo_constant = 1e-4;
  std::size_t max_line_search_iterations = 50;
};

/// Linear regression model
template <typename T = float> class linear_model {
private:
  lm_method _method = lm_method::qr;

  bool _fit_intercept = true;
  bool _is_fitted = false;

  std::size_t _n_features = 0;

  tensor<T> _beta = tensor<T>::make_default();
  tensor<T> _yhat = tensor<T>::make_default();

  lapack_int _rank = 0;
  lapack_int _info = -1;

  gradient_descent_options _gd_options{};

  std::size_t _gd_iterations = 0;
  double _gd_error = std::numeric_limits<double>::infinity();

  [[nodiscard]] linalg::ls_method solver() const noexcept {
    switch (_method) {
    case lm_method::qr:
      return linalg::ls_method::qr;

    case lm_method::lu:
      return linalg::ls_method::lu;

    case lm_method::svd:
      return linalg::ls_method::svd;

    case lm_method::gd:
      break;
    }

    return linalg::ls_method::qr;
  }

  [[nodiscard]] std::size_t feature_count(const tensor<T> &x) const noexcept {
    if (x.rank() == 1)
      return 1;

    if (x.rank() == 2)
      return x.dim(1);

    return 0;
  }

  [[nodiscard]] bool gradient_descent(const tensor<T> &X, const tensor<T> &y) {

    const std::size_t m = X.dim(0);
    const std::size_t n = X.dim(1);

    _gd_iterations = 0;
    _gd_error = std::numeric_limits<double>::infinity();

    if (m == 0 || n == 0 || y.size() != m)
      return false;

    const auto &opt = _gd_options;

    if (opt.max_iterations == 0 || !std::isfinite(opt.tolerance) ||
        opt.tolerance <= 0.0)
      return false;

    if (opt.variant == gd_variant::fixed_step) {
      if (!std::isfinite(opt.step_size) || opt.step_size <= 0.0)
        return false;
    } else {
      if (!std::isfinite(opt.initial_step) || opt.initial_step <= 0.0 ||
          !std::isfinite(opt.backtracking_factor) ||
          opt.backtracking_factor <= 0.0 || opt.backtracking_factor >= 1.0 ||
          !std::isfinite(opt.armijo_constant) || opt.armijo_constant <= 0.0 ||
          opt.armijo_constant >= 1.0 || opt.max_line_search_iterations == 0)
        return false;
    }

    const double inv_m = 1.0 / static_cast<double>(m);

    _beta = tensor<T>({n});

    tensor<double> residual({m});
    tensor<double> gradient({n});
    tensor<T> candidate({n});

    // J(beta) = ||X beta - y||^2 / (2m)
    auto objective = [&](const tensor<T> &beta) -> double {
      double loss = 0.0;
      for (std::size_t i = 0; i < m; ++i) {
        double r = -static_cast<double>(y[i]);
        for (std::size_t j = 0; j < n; ++j)
          r += static_cast<double>(X(i, j)) * static_cast<double>(beta[j]);
        loss += r * r;
      }
      return 0.5 * inv_m * loss;
    };

    double loss = objective(_beta);

    if (!std::isfinite(loss))
      return false;

    for (std::size_t iteration = 0; iteration <= opt.max_iterations;
         ++iteration) {

      // Compute residual: r = X beta - y
      for (std::size_t i = 0; i < m; ++i) {
        double r = -static_cast<double>(y[i]);
        for (std::size_t j = 0; j < n; ++j)
          r += static_cast<double>(X(i, j)) * static_cast<double>(_beta[j]);
        residual[i] = r;
      }

      // Compute gradient: g = X^T r / m
      double gradient_norm_squared = 0.0;
      double beta_norm_squared = 0.0;

      for (std::size_t j = 0; j < n; ++j) {
        double g = 0.0;
        for (std::size_t i = 0; i < m; ++i)
          g += static_cast<double>(X(i, j)) * residual[i];
        g *= inv_m;
        if (!std::isfinite(g))
          return false;
        gradient[j] = g;
        gradient_norm_squared += g * g;
        const double b = static_cast<double>(_beta[j]);
        beta_norm_squared += b * b;
      }

      const double gradient_norm = std::sqrt(gradient_norm_squared);
      const double beta_norm = std::sqrt(beta_norm_squared);
      _gd_error = gradient_norm;
      _gd_iterations = iteration;
      if (!std::isfinite(gradient_norm))
        return false;
      // Relative convergence criterion
      if (gradient_norm <= opt.tolerance * (1.0 + beta_norm))
        return true;

      // Do not perform more than max_iterations updates
      if (iteration == opt.max_iterations)
        return false;

      if (opt.variant == gd_variant::fixed_step) {

        // Variant 1: fixed learning rate
        const double step = opt.step_size;

        for (std::size_t j = 0; j < n; ++j) {
          const double value =
              static_cast<double>(_beta[j]) - step * gradient[j];

          if (!std::isfinite(value))
            return false;

          candidate[j] = static_cast<T>(value);
        }

        for (std::size_t j = 0; j < n; ++j)
          _beta[j] = candidate[j];
        loss = objective(_beta);

        if (!std::isfinite(loss))
          return false;

      } else {

        // Variant 2: backtracking with Armijo condition
        double step = opt.initial_step;
        bool accepted = false;

        for (std::size_t trial = 0; trial < opt.max_line_search_iterations;
             ++trial) {

          for (std::size_t j = 0; j < n; ++j) {
            candidate[j] = static_cast<T>(static_cast<double>(_beta[j]) -
                                          step * gradient[j]);
          }

          const double candidate_loss = objective(candidate);

          if (std::isfinite(candidate_loss) &&
              candidate_loss <=
                  loss - opt.armijo_constant * step * gradient_norm_squared) {

            for (std::size_t j = 0; j < n; ++j)
              _beta[j] = candidate[j];

            loss = candidate_loss;
            accepted = true;
            break;
          }
          step *= opt.backtracking_factor;
        }
        if (!accepted)
          return false;
      }
    }

    return false;
  }

public:
  explicit linear_model(lm_method method = lm_method::qr,
                        bool fit_intercept = true,
                        gradient_descent_options gd_options = {})
      : _method(method), _fit_intercept(fit_intercept),
        _gd_options(gd_options) {}

  /// Fit the model
  ///
  /// Returns true on success and false on invalid input or
  /// solver failure
  [[maybe_unused]] bool fit(tensor<T> &x, const tensor<T> &y,
                            bool fitted = true) {

    // Reset the previous model state.
    _is_fitted = false;
    _n_features = 0;
    _rank = 0;
    _info = -1;
    _gd_iterations = 0;
    _gd_error = std::numeric_limits<double>::infinity();

    _beta = tensor<T>::make_default();
    _yhat = tensor<T>::make_default();

    if (y.rank() != 1 || y.size() == 0)
      return false;
    const std::size_t k = feature_count(x);
    if (k == 0)
      return false;
    if (x.dim(0) != y.size())
      return false;

    tensor<T> X = ::ten::details::design_matrix(x, _fit_intercept);
    if (X.rank() != 2 || X.dim(0) != y.size())
      return false;

    // Gradient descent
    if (_method == lm_method::gd) {
      if (!gradient_descent(X, y)) {
        _info = -3;
        return false;
      }
      _rank = 0;
      _info = 0;

    } else {
      // QR, LU and SVD
      auto result = linalg::least_squares(X, y, solver());
      _info = result.info;
      _rank = result.rank;
      if (!result.success())
        return false;
      _beta = std::move(result.x);
    }

    _n_features = k;
    _is_fitted = true;

    if (fitted)
      _yhat = X * _beta;

    return true;
  }

  /// Predict output values
  [[nodiscard]] tensor<T> predict(const tensor<T> &x) {

    if (!_is_fitted)
      return tensor<T>::make_default();

    if (feature_count(x) != _n_features)
      return tensor<T>::make_default();

    tensor<T> X = ::ten::details::design_matrix(x, _fit_intercept);

    if (X.rank() != 2)
      return tensor<T>::make_default();

    return X * _beta;
  }

  /// Regression coefficients
  [[nodiscard]] tensor<T> coef() const { return _beta; }

  /// Training predictions
  [[nodiscard]] tensor<T> fitted() const { return _yhat; }

  /// Whether the model has been successfully fitted
  [[nodiscard]] bool is_fitted() const noexcept { return _is_fitted; }

  /// Returns whether an intercept is included
  [[nodiscard]] bool fit_intercept() const noexcept { return _fit_intercept; }

  /// Number of input features
  [[nodiscard]] std::size_t n_features() const noexcept { return _n_features; }

  /// Numerical rank reported by the least-squares solver
  [[nodiscard]] lapack_int rank() const noexcept { return _rank; }

  /// LAPACK status
  ///
  /// -1: no successful fit / invalid input
  /// -2: requested gradient descent is not implemented
  ///  0: successful solver execution
  /// Other values: LAPACK solver status
  [[nodiscard]] lapack_int info() const noexcept { return _info; }

  /// Selected solver
  [[nodiscard]] lm_method method() const noexcept { return _method; }

  [[nodiscard]] std::size_t iterations() const noexcept {
    return _gd_iterations;
  }

  [[nodiscard]] double gradient_error() const noexcept { return _gd_error; }

  [[nodiscard]] const gradient_descent_options &
  gradient_options() const noexcept {
    return _gd_options;
  }
};

} // namespace ten::ml

#endif
