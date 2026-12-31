
#ifndef TEN_LEARNING_POLYREG
#define TEN_LEARNING_POLYREG

#include <ten/linalg>
#include <ten/tensor>

#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace ten::details {

template <typename T>
[[nodiscard]] ::ten::tensor<T>
polymatrix(const ::ten::tensor<T> &x, std::size_t degree, double center = 0.0,
           double scale = 1.0) {

  if (x.rank() != 1 || x.size() == 0 ||
      degree == std::numeric_limits<std::size_t>::max())
    return ::ten::tensor<T>::make_default();

  const std::size_t m = x.size();
  ::ten::tensor<T> X({m, degree + 1});

  for (std::size_t i = 0; i < m; ++i) {
    const double z = (static_cast<double>(x[i]) - center) / scale;

    X(i, 0) = T{1};

    for (std::size_t j = 1; j <= degree; ++j)
      X(i, j) = static_cast<T>(static_cast<double>(X(i, j - 1)) * z);
  }

  return X;
}

} // namespace ten::details

namespace ten::ml {

/// Polynomial regression
///
/// The model fits:
///   y = beta[0] + beta[1] z + ... + beta[d] z^d
/// where z = (x - center) / scale.
template <typename T = float> class polyreg {
private:
  std::size_t _degree = 1;

  tensor<T> _beta = tensor<T>::make_default();
  tensor<T> _yhat = tensor<T>::make_default();

  bool _is_fitted = false;

  double _center = 0.0;
  double _scale = 1.0;

  lapack_int _rank = 0;
  lapack_int _info = -1;

  [[nodiscard]] tensor<T> design_matrix(const tensor<T> &x) const {
    return ten::details::polymatrix(x, _degree, _center, _scale);
  }

public:
  explicit polyreg(std::size_t degree) : _degree(degree) {}

  /// Fit the polynomial regression model
  /// Returns false for invalid input, rank-deficient systems,
  /// or least-squares solver failures
  [[nodiscard]] bool fit(const tensor<T> &x, const tensor<T> &y,
                         bool fitted = true) {

    _is_fitted = false;
    _beta = tensor<T>::make_default();
    _yhat = tensor<T>::make_default();

    _center = 0.0;
    _scale = 1.0;
    _rank = 0;
    _info = -1;

    if (x.rank() != 1 || y.rank() != 1 || x.size() == 0 || x.size() != y.size())
      return false;

    if (_degree == std::numeric_limits<std::size_t>::max())
      return false;

    const std::size_t m = x.size();
    const std::size_t n = _degree + 1;

    if (m < n)
      return false;

    double xmin = std::numeric_limits<double>::infinity();
    double xmax = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < m; ++i) {
      const double xi = static_cast<double>(x[i]);
      const double yi = static_cast<double>(y[i]);
      if (!std::isfinite(xi) || !std::isfinite(yi))
        return false;
      xmin = std::min(xmin, xi);
      xmax = std::max(xmax, xi);
    }

    // Center and scale x to improve the conditioning
    // of the Vandermonde matrix
    _center = 0.5 * xmin + 0.5 * xmax;
    _scale = 0.0;

    for (std::size_t i = 0; i < m; ++i) {
      const double distance = std::abs(static_cast<double>(x[i]) - _center);
      _scale = std::max(_scale, distance);
    }

    if (!std::isfinite(_center) || !std::isfinite(_scale))
      return false;

    if (_scale == 0.0)
      _scale = 1.0;

    tensor<T> X = design_matrix(x);

    if (X.rank() != 2 || X.dim(0) != m || X.dim(1) != n)
      return false;

    // Solve the least-squares problem
    auto result = linalg::least_squares(X, y, linalg::ls_method::qr);

    _info = result.info;
    _rank = result.rank;

    if (!result.success() || static_cast<std::size_t>(_rank) != n)
      return false;

    _beta = std::move(result.x);
    _is_fitted = true;

    if (fitted)
      _yhat = X * _beta;

    return true;
  }

  /// Predict values for new observations
  [[nodiscard]] tensor<T> predict(const tensor<T> &x) {

    if (!_is_fitted || x.rank() != 1 || x.size() == 0)
      return tensor<T>::make_default();

    tensor<T> X = design_matrix(x);

    if (X.rank() != 2)
      return tensor<T>::make_default();

    return X * _beta;
  }

  /// Coefficients in the scaled polynomial basis
  [[nodiscard]] tensor<T> scaled_coef() const { return _beta; }

  /// Coefficients in the ordinary monomial basis:
  /// c[0] + c[1]x + ... + c[d]x^d
  [[nodiscard]] tensor<T> coef() const {
    if (!_is_fitted)
      return tensor<T>::make_default();

    const std::size_t n = _degree + 1;
    tensor<T> coefficients({n});

    for (std::size_t k = 0; k < n; ++k)
      coefficients[k] = T{};

    // Expand beta[j] * ((x - center) / scale)^j
    for (std::size_t j = 0; j < n; ++j) {
      const double beta = static_cast<double>(_beta[j]);
      const double scale_power = std::pow(_scale, static_cast<double>(j));
      if (!std::isfinite(scale_power) || scale_power == 0.0)
        return tensor<T>::make_default();
      double binomial = 1.0;
      for (std::size_t k = 0; k <= j; ++k) {
        const double center_power =
            std::pow(-_center, static_cast<double>(j - k));
        const double contribution =
            beta * binomial * center_power / scale_power;
        if (!std::isfinite(contribution))
          return tensor<T>::make_default();
        coefficients[k] += static_cast<T>(contribution);
        if (k < j)
          binomial *= static_cast<double>(j - k) / static_cast<double>(k + 1);
      }
    }

    return coefficients;
  }

  /// Fitted values
  [[nodiscard]] tensor<T> fitted() const { return _yhat; }

  [[nodiscard]] bool is_fitted() const noexcept { return _is_fitted; }

  [[nodiscard]] std::size_t degree() const noexcept { return _degree; }

  [[nodiscard]] double center() const noexcept { return _center; }

  [[nodiscard]] double scale() const noexcept { return _scale; }

  [[nodiscard]] lapack_int rank() const noexcept { return _rank; }

  [[nodiscard]] lapack_int info() const noexcept { return _info; }
};

} // namespace ten::ml

#endif
