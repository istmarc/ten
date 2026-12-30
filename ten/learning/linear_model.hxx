#ifndef TEN_LEARNING_LINEAR_MODEL_HXX
#define TEN_LEARNING_LINEAR_MODEL_HXX

#include <ten/linalg>
#include <ten/tensor>

#include <cstddef>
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

public:
  explicit linear_model(lm_method method = lm_method::qr,
                        bool fit_intercept = true)
      : _method(method), _fit_intercept(fit_intercept) {}

  /// Fit the model
  ///
  /// Returns true on success and false on invalid input or
  /// solver failure
  [[nodiscard]] bool fit(const tensor<T> &x, const tensor<T> &y,
                         bool fitted = true) {

    // Reset the previous model state.
    _is_fitted = false;
    _n_features = 0;
    _rank = 0;
    _info = -1;

    _beta = tensor<T>::make_default();
    _yhat = tensor<T>::make_default();

    if (y.rank() != 1 || y.size() == 0)
      return false;

    const std::size_t k = feature_count(x);

    if (k == 0)
      return false;

    if (x.dim(0) != y.size())
      return false;

    // Gradient descent is not implemented yet
    if (_method == lm_method::gd) {
      _info = -2;
      return false;
    }

    tensor<T> X = ::ten::details::design_matrix(x, _fit_intercept);

    if (X.rank() != 2 || X.dim(0) != y.size())
      return false;

    // Solve the least-squares problem
    auto result = linalg::least_squares(X, y, solver());

    _info = result.info;
    _rank = result.rank;

    if (!result.success())
      return false;

    _beta = std::move(result.x);
    _n_features = k;
    _is_fitted = true;

    if (fitted)
      _yhat = X * _beta;

    return true;
  }

  /// Predict output values
  [[nodiscard]] tensor<T> predict(const tensor<T> &x) const {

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
};

} // namespace ten::ml

#endif
