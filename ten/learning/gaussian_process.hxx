#ifndef TEN_LEARNING_GAUSSIAN_PROCESS_HXX
#define TEN_LEARNING_GAUSSIAN_PROCESS_HXX

#include <ten/learning/gaussian_process/detail.hxx>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace ten::ml {

using gp_kernel = gp_detail::kernel_type;

struct gaussian_process_options {
  gp_detail::kernel_options kernel{};

  double noise_variance = 1e-6;
  double jitter = 1e-10;
};

struct gp_iterative_options {
  std::size_t max_iterations = 1000;
  double tolerance = 1e-7;
  std::size_t block_size = 128;
};

struct gp_inducing_options {
  std::size_t inducing_points = 64;
  double minimum_residual = 1e-10;
};

namespace gp_detail {

template <typename T>
[[nodiscard]] bool
valid_options(const gaussian_process_options &options) noexcept {
  return valid_kernel<T>(options.kernel) &&
         std::isfinite(options.noise_variance) &&
         options.noise_variance > 0.0 && std::isfinite(options.jitter) &&
         options.jitter >= 0.0;
}

template <typename T> [[nodiscard]] matrix<T> make_column(const vector<T> &y) {
  if (y.rank() != 1)
    return matrix<T>::make_default();

  matrix<T> result({y.size(), 1});

  for (std::size_t i = 0; i < y.size(); ++i)
    result(i, 0) = y[i];

  return result;
}

template <typename T> [[nodiscard]] vector<T> make_vector(const matrix<T> &x) {
  if (x.rank() != 2 || x.dim(1) != 1)
    return vector<T>::make_default();

  vector<T> result({x.dim(0)});

  for (std::size_t i = 0; i < x.dim(0); ++i)
    result[i] = x(i, 0);

  return result;
}

template <typename T>
[[nodiscard]] bool solve_cholesky_vector(const matrix<T> &l,
                                         const vector<T> &rhs,
                                         vector<T> &result) {

  if (!valid_vector(rhs, l.dim(0)))
    return false;

  auto b = make_column(rhs);

  if (!solve_cholesky(l, b))
    return false;

  result = make_vector(b);
  return result.rank() == 1;
}

template <typename T>
[[nodiscard]] T squared_norm_column(const matrix<T> &x,
                                    std::size_t column) noexcept {
  T result{};

  for (std::size_t i = 0; i < x.dim(0); ++i)
    result += x(i, column) * x(i, column);

  return result;
}

} // namespace gp_detail

/// Exact Gaussian-process regression
template <typename T = double> class gaussian_process_regressor {
private:
  gaussian_process_options _options{};

  bool _is_fitted = false;
  std::size_t _n_features = 0;

  ten::tensor<T> _x = tensor<T>::make_default();
  ten::tensor<T> _l = tensor<T>::make_default();
  ten::tensor<T> _alpha = tensor<T>::make_default();

public:
  explicit gaussian_process_regressor(gaussian_process_options options = {})
      : _options(std::move(options)) {}

  [[nodiscard]] bool fit(const ten::tensor<T> &x, const ten::tensor<T> &y) {

    _is_fitted = false;

    if (!gp_detail::valid_matrix(x) || !gp_detail::valid_vector(y, x.dim(0)) ||
        !gp_detail::valid_options<T>(_options))
      return false;

    auto k = gp_detail::kernel_matrix(x, _options.kernel);

    if (k.rank() != 2)
      return false;

    const T diagonal =
        static_cast<T>(_options.noise_variance + _options.jitter);

    if (!gp_detail::add_diagonal(k, diagonal))
      return false;

    if (!gp_detail::cholesky_lower(k))
      return false;

    auto alpha = gp_detail::make_column(y);

    if (!gp_detail::solve_cholesky(k, alpha))
      return false;

    _x = gp_detail::copy_matrix(x);
    _l = std::move(k);
    _alpha = gp_detail::make_vector(alpha);
    _n_features = x.dim(1);
    _is_fitted = _alpha.rank() == 1;

    return _is_fitted;
  }

  /// Predict posterior mean.
  [[nodiscard]] ten::tensor<T> predict(const ten::tensor<T> &x) const {

    if (!_is_fitted || !gp_detail::valid_matrix(x) || x.dim(1) != _n_features)
      return ten::tensor<T>::make_default();

    auto cross = gp_detail::kernel_matrix(_x, x, _options.kernel);

    if (cross.rank() != 2)
      return ten::tensor<T>::make_default();

    ten::tensor<T> result({x.dim(0)});

    ten::kernels::blas::gemv(
        ten::kernels::blas::transop::trans, static_cast<int>(_x.dim(0)),
        static_cast<int>(x.dim(0)), T{1}, cross.data(),
        static_cast<int>(_x.dim(0)), _alpha.data(), 1, T{}, result.data(), 1);

    return result;
  }

  /// Predict latent-function posterior variance.
  [[nodiscard]] ten::tensor<T> predict_variance(const ten::tensor<T> &x) const {

    if (!_is_fitted || !gp_detail::valid_matrix(x) || x.dim(1) != _n_features)
      return ten::tensor<T>::make_default();

    auto cross = gp_detail::kernel_matrix(_x, x, _options.kernel);

    if (cross.rank() != 2)
      return ten::tensor<T>::make_default();

    // Solve L V = K(X_train, X_test).
    if (!gp_detail::solve_lower(_l, cross))
      return ten::tensor<T>::make_default();

    ten::tensor<T> result({x.dim(0)});

    const T prior_variance = static_cast<T>(_options.kernel.signal_variance);

    for (std::size_t j = 0; j < x.dim(0); ++j) {
      T reduction{};

      for (std::size_t i = 0; i < _x.dim(0); ++i)
        reduction += cross(i, j) * cross(i, j);

      result[j] = std::max(T{}, prior_variance - reduction);
    }

    return result;
  }

  [[nodiscard]] ten::tensor<T> fitted() const {
    if (!_is_fitted)
      return ten::tensor<T>::make_default();

    return predict(_x);
  }

  [[nodiscard]] bool is_fitted() const noexcept { return _is_fitted; }

  [[nodiscard]] const gaussian_process_options &options() const noexcept {
    return _options;
  }

  [[nodiscard]] const ten::tensor<T> &training_inputs() const noexcept {
    return _x;
  }

  [[nodiscard]] const ten::tensor<T> &cholesky_factor() const noexcept {
    return _l;
  }

  [[nodiscard]] const ten::tensor<T> &coefficients() const noexcept {
    return _alpha;
  }
};

// Inducing-point selection
namespace gp_detail {
/// Deterministic farthest-point selection.
///
/// The first point is the first training point. Each following point is
/// selected to maximize its distance from the already selected set.
template <typename T>
[[nodiscard]] matrix<T> select_inducing_points(const matrix<T> &x,
                                               std::size_t count) {

  if (!valid_matrix(x) || count == 0)
    return matrix<T>::make_default();

  const std::size_t n = x.dim(0);
  const std::size_t d = x.dim(1);
  count = std::min(count, n);

  matrix<T> z({count, d});

  std::vector<T> min_distance(n, std::numeric_limits<T>::max());

  std::vector<bool> selected(n, false);

  std::size_t current = 0;

  for (std::size_t k = 0; k < count; ++k) {
    selected[current] = true;

    for (std::size_t j = 0; j < d; ++j)
      z(k, j) = x(current, j);

    for (std::size_t i = 0; i < n; ++i) {
      T distance{};

      for (std::size_t j = 0; j < d; ++j) {
        const T delta = x(i, j) - x(current, j);
        distance += delta * delta;
      }

      min_distance[i] = std::min(min_distance[i], distance);
    }

    T best = T{-1};

    for (std::size_t i = 0; i < n; ++i) {
      if (!selected[i] && min_distance[i] > best) {
        best = min_distance[i];
        current = i;
      }
    }
  }

  return z;
}

} // namespace gp_detail

/// Shared sparse GP implementation
template <typename T = double> class sparse_gaussian_process_regressor {
protected:
  gaussian_process_options _options{};
  gp_inducing_options _inducing_options{};

  bool _is_fitted = false;

  std::size_t _n_features = 0;

  ten::tensor<T> _z = ten::tensor<T>::make_default();
  ten::tensor<T> _kmm_lower = ten::tensor<T>::make_default();
  ten::tensor<T> _a_lower = ten::tensor<T>::make_default();
  ten::tensor<T> _beta = ten::tensor<T>::make_default();
  ten::tensor<T> _training_x = ten::tensor<T>::make_default();
  T _trace_residual = T{};

  // FITC diagonal correction. For VFE this is the constant noise variance.
  ten::tensor<T> _lambda = ten::tensor<T>::make_default();

  [[nodiscard]] bool fit_sparse(const ten::tensor<T> &x,
                                const ten::tensor<T> &y, bool fitc) {

    _is_fitted = false;

    if (!gp_detail::valid_matrix(x) || !gp_detail::valid_vector(y, x.dim(0)) ||
        !gp_detail::valid_options<T>(_options) ||
        _inducing_options.inducing_points == 0 ||
        !std::isfinite(_inducing_options.minimum_residual) ||
        _inducing_options.minimum_residual <= 0.0)
      return false;

    _training_x = gp_detail::copy_matrix(x);
    const std::size_t n = x.dim(0);
    _z =
        gp_detail::select_inducing_points(x, _inducing_options.inducing_points);
    if (!gp_detail::valid_matrix(_z))
      return false;

    const std::size_t m = _z.dim(0);
    auto kmm = gp_detail::kernel_matrix(_z, _options.kernel);
    auto knm = gp_detail::kernel_matrix(x, _z, _options.kernel);
    if (kmm.rank() != 2 || knm.rank() != 2)
      return false;

    const T jitter = static_cast<T>(_options.jitter);
    if (!gp_detail::add_diagonal(kmm, jitter))
      return false;
    _kmm_lower = gp_detail::copy_matrix(kmm);
    if (!gp_detail::cholesky_lower(_kmm_lower))
      return false;

    // V = L_mm^-1 K_mn.
    auto kmn = gp_detail::transpose_copy(knm);

    if (!gp_detail::solve_lower(_kmm_lower, kmn))
      return false;

    // q_nn diagonal = diag(K_nm K_mm^-1 K_mn) = column norms of V.
    std::vector<T> q_diagonal(n, T{});

    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t i = 0; i < m; ++i) {
        q_diagonal[j] += kmn(i, j) * kmn(i, j);
      }
    }

    _trace_residual = T{};
    for (std::size_t i = 0; i < n; ++i) {
      _trace_residual += std::max(
          T{}, static_cast<T>(_options.kernel.signal_variance) - q_diagonal[i]);
    }

    _lambda = ten::tensor<T>({n});

    const T noise = static_cast<T>(_options.noise_variance);
    const T min_residual = static_cast<T>(_inducing_options.minimum_residual);

    for (std::size_t i = 0; i < n; ++i) {
      if (fitc) {
        const T residual = std::max(
            min_residual,
            static_cast<T>(_options.kernel.signal_variance) - q_diagonal[i]);

        _lambda[i] = noise + residual;
      } else {
        _lambda[i] = noise;
      }
    }

    // A = K_mm + K_mn Lambda^-1 K_nm.
    //
    // Scale each row of K_nm by 1/lambda_i, then use GEMM.
    auto weighted_knm = gp_detail::copy_matrix(knm);

    for (std::size_t j = 0; j < m; ++j)
      for (std::size_t i = 0; i < n; ++i)
        weighted_knm(i, j) /= _lambda[i];

    ten::tensor<T> a = gp_detail::copy_matrix(kmm);

    ten::kernels::blas::gemm(
        ten::kernels::blas::transop::trans, ten::kernels::blas::transop::no,
        static_cast<int>(m), static_cast<int>(m), static_cast<int>(n), T{1},
        knm.data(), static_cast<int>(n), weighted_knm.data(),
        static_cast<int>(n), T{1}, a.data(), static_cast<int>(m));

    _a_lower = std::move(a);

    if (!gp_detail::cholesky_lower(_a_lower))
      return false;

    // rhs = K_mn Lambda^-1 y.
    ten::tensor<T> weighted_y({n, 1});

    for (std::size_t i = 0; i < n; ++i)
      weighted_y(i, 0) = y[i] / _lambda[i];

    ten::tensor<T> rhs({m, 1});

    ten::kernels::blas::gemm(
        ten::kernels::blas::transop::trans, ten::kernels::blas::transop::no,
        static_cast<int>(m), 1, static_cast<int>(n), T{1}, knm.data(),
        static_cast<int>(n), weighted_y.data(), static_cast<int>(n), T{},
        rhs.data(), static_cast<int>(m));

    if (!gp_detail::solve_cholesky(_a_lower, rhs))
      return false;

    _beta = gp_detail::make_vector(rhs);
    _n_features = x.dim(1);
    _is_fitted = _beta.rank() == 1;

    return _is_fitted;
  }

public:
  explicit sparse_gaussian_process_regressor(
      gaussian_process_options options = {},
      gp_inducing_options inducing_options = {})
      : _options(std::move(options)),
        _inducing_options(std::move(inducing_options)) {}

  [[nodiscard]] ten::tensor<T> predict(const ten::tensor<T> &x) const {

    if (!_is_fitted || !gp_detail::valid_matrix(x) || x.dim(1) != _n_features)
      return ten::tensor<T>::make_default();

    auto ksm = gp_detail::kernel_matrix(x, _z, _options.kernel);

    if (ksm.rank() != 2)
      return ten::tensor<T>::make_default();

    ten::tensor<T> result({x.dim(0)});

    ten::kernels::blas::gemv(
        ten::kernels::blas::transop::no, static_cast<int>(x.dim(0)),
        static_cast<int>(_z.dim(0)), T{1}, ksm.data(),
        static_cast<int>(x.dim(0)), _beta.data(), 1, T{}, result.data(), 1);

    return result;
  }

  [[nodiscard]] ten::tensor<T> predict_variance(const ten::tensor<T> &x) const {

    if (!_is_fitted || !gp_detail::valid_matrix(x) || x.dim(1) != _n_features)
      return ten::tensor<T>::make_default();

    auto ksm = gp_detail::kernel_matrix(x, _z, _options.kernel);

    if (ksm.rank() != 2)
      return ten::tensor<T>::make_default();

    // For each test point:
    // k(x*,x*) - k_*m K_mm^-1 k_m*
    //          + k_*m A^-1 k_m*.
    auto rhs = gp_detail::transpose_copy(ksm);

    auto q_rhs = gp_detail::copy_matrix(rhs);

    if (!gp_detail::solve_lower(_kmm_lower, q_rhs))
      return ten::tensor<T>::make_default();

    auto a_rhs = gp_detail::copy_matrix(rhs);

    if (!gp_detail::solve_cholesky(_a_lower, a_rhs))
      return ten::tensor<T>::make_default();

    ten::tensor<T> result({x.dim(0)});

    const T prior = static_cast<T>(_options.kernel.signal_variance);

    for (std::size_t j = 0; j < x.dim(0); ++j) {
      T q{};
      T correction{};

      for (std::size_t i = 0; i < _z.dim(0); ++i) {
        q += q_rhs(i, j) * q_rhs(i, j);
        correction += rhs(i, j) * a_rhs(i, j);
      }

      result[j] = std::max(T{}, prior - q + correction);
    }

    return result;
  }

  [[nodiscard]] bool is_fitted() const noexcept { return _is_fitted; }

  [[nodiscard]] const ten::tensor<T> &inducing_points() const noexcept {
    return _z;
  }
};

/// FITC regression
template <typename T = double>
class gaussian_process_fitc : public sparse_gaussian_process_regressor<T> {
  using base = sparse_gaussian_process_regressor<T>;

public:
  using base::base;

  [[nodiscard]] bool fit(const ten::tensor<T> &x, const ten::tensor<T> &y) {
    return this->fit_sparse(x, y, true);
  }
};

/// Collapsed variational GP regression (Titsias VFE)
template <typename T = double>
class gaussian_process_variational
    : public sparse_gaussian_process_regressor<T> {

  using base = sparse_gaussian_process_regressor<T>;

  T _elbo = std::numeric_limits<T>::quiet_NaN();

public:
  using base::base;

  [[nodiscard]] bool fit(const ten::tensor<T> &x, const ten::tensor<T> &y) {

    _elbo = std::numeric_limits<T>::quiet_NaN();

    if (!this->fit_sparse(x, y, false))
      return false;

    const T noise = static_cast<T>(this->_options.noise_variance);

    const std::size_t n = x.dim(0);
    const std::size_t m = this->_z.dim(0);

    T logdet_a{};
    T logdet_m{};
    T y_squared{};

    for (std::size_t i = 0; i < m; ++i) {
      logdet_a += T{2} * std::log(this->_a_lower(i, i));
      logdet_m += T{2} * std::log(this->_kmm_lower(i, i));
    }

    for (std::size_t i = 0; i < n; ++i)
      y_squared += y[i] * y[i];

    // rhs = K_mn y / noise.
    auto knm = gp_detail::kernel_matrix(x, this->_z, this->_options.kernel);

    if (knm.rank() != 2)
      return false;

    ten::tensor<T> rhs({m, 1});

    ten::kernels::blas::gemv(ten::kernels::blas::transop::trans,
                             static_cast<int>(n), static_cast<int>(m),
                             T{1} / noise, knm.data(), static_cast<int>(n),
                             y.data(), 1, T{}, rhs.data(), 1);

    T beta_rhs{};

    for (std::size_t i = 0; i < m; ++i)
      beta_rhs += this->_beta[i] * rhs(i, 0);

    const T log_two_pi = static_cast<T>(1.83787706640934548356);

    const T quadratic = y_squared / noise - beta_rhs;

    const T log_determinant =
        static_cast<T>(n) * std::log(noise) + logdet_a - logdet_m;

    const T trace_term = this->_trace_residual / noise;

    _elbo = T{-0.5} * (static_cast<T>(n) * log_two_pi + log_determinant +
                       quadratic + trace_term);

    return std::isfinite(_elbo);
  }

  [[nodiscard]] T elbo() const noexcept { return _elbo; }
};

/// Matrix-free preconditioned conjugate-gradient regression
template <typename T = double> class gaussian_process_iterative_regressor {
private:
  gaussian_process_options _options{};
  gp_iterative_options _iterative{};

  bool _is_fitted = false;
  std::size_t _n_features = 0;

  ten::tensor<T> _x = ten::tensor<T>::make_default();
  ten::tensor<T> _alpha = ten::tensor<T>::make_default();
  ten::tensor<T> _diagonal = ten::tensor<T>::make_default();

  std::size_t _iterations = 0;
  T _residual_norm = std::numeric_limits<T>::infinity();

  [[nodiscard]] ten::tensor<T> kernel_product(const ten::tensor<T> &v) const {

    const std::size_t n = _x.dim(0);
    const std::size_t d = _x.dim(1);

    ten::tensor<T> result({n});

    // Matrix-free blocked K*v:
    // only a block_size x n covariance tile is materialized.
    const std::size_t block = std::max<std::size_t>(1, _iterative.block_size);

    ten::tensor<T> x_block({block, d});

    for (std::size_t first = 0; first < n; first += block) {
      const std::size_t rows = std::min(block, n - first);

      ten::tensor<T> xb({rows, d});

      for (std::size_t j = 0; j < d; ++j)
        for (std::size_t i = 0; i < rows; ++i)
          xb(i, j) = _x(first + i, j);

      auto k = gp_detail::kernel_matrix(xb, _x, _options.kernel);

      if (k.rank() != 2)
        return ten::tensor<T>::make_default();

      ten::kernels::blas::gemv(ten::kernels::blas::transop::no,
                               static_cast<int>(rows), static_cast<int>(n),
                               T{1}, k.data(), static_cast<int>(rows), v.data(),
                               1, T{}, result.data() + first, 1);
    }

    for (std::size_t i = 0; i < n; ++i)
      result[i] += static_cast<T>(_options.noise_variance) * v[i];

    return result;
  }

public:
  explicit gaussian_process_iterative_regressor(
      gaussian_process_options options = {},
      gp_iterative_options iterative_options = {})
      : _options(std::move(options)), _iterative(std::move(iterative_options)) {
  }

  [[nodiscard]] bool fit(const ten::tensor<T> &x, const ten::tensor<T> &y) {

    _is_fitted = false;
    _iterations = 0;
    _residual_norm = std::numeric_limits<T>::infinity();

    if (!gp_detail::valid_matrix(x) || !gp_detail::valid_vector(y, x.dim(0)) ||
        !gp_detail::valid_options<T>(_options) ||
        _iterative.max_iterations == 0 ||
        !std::isfinite(_iterative.tolerance) || _iterative.tolerance <= 0.0 ||
        _iterative.block_size == 0)
      return false;

    _x = gp_detail::copy_matrix(x);
    _n_features = x.dim(1);

    const std::size_t n = x.dim(0);

    // Jacobi preconditioner. For stationary kernels, K_ii is
    // signal_variance, so the diagonal is constant.
    _diagonal = ten::tensor<T>({n});

    const T diagonal = static_cast<T>(_options.kernel.signal_variance +
                                      _options.noise_variance);

    for (std::size_t i = 0; i < n; ++i)
      _diagonal[i] = T{1} / diagonal;

    ten::tensor<T> alpha({n});
    ten::tensor<T> r({n});
    ten::tensor<T> z({n});
    ten::tensor<T> p({n});

    for (std::size_t i = 0; i < n; ++i) {
      r[i] = y[i];
      z[i] = _diagonal[i] * r[i];
      p[i] = z[i];
    }

    T rz = gp_detail::dot(r, z);
    const T rhs_norm = std::max(T{1}, std::sqrt(gp_detail::dot(y, y)));

    for (std::size_t iteration = 0; iteration < _iterative.max_iterations;
         ++iteration) {

      auto ap = kernel_product(p);

      if (ap.rank() != 1)
        return false;

      const T denominator = gp_detail::dot(p, ap);

      if (!(denominator > T{}) || !std::isfinite(denominator))
        return false;

      const T step = rz / denominator;

      for (std::size_t i = 0; i < n; ++i) {
        alpha[i] += step * p[i];
        r[i] -= step * ap[i];
      }

      _residual_norm = std::sqrt(gp_detail::dot(r, r));
      _iterations = iteration + 1;

      if (_residual_norm <= static_cast<T>(_iterative.tolerance) * rhs_norm) {
        _alpha = std::move(alpha);
        _is_fitted = true;
        return true;
      }

      for (std::size_t i = 0; i < n; ++i)
        z[i] = _diagonal[i] * r[i];

      const T next_rz = gp_detail::dot(r, z);

      if (!std::isfinite(next_rz))
        return false;

      const T beta = next_rz / rz;

      for (std::size_t i = 0; i < n; ++i)
        p[i] = z[i] + beta * p[i];

      rz = next_rz;
    }

    return false;
  }

  [[nodiscard]] ten::tensor<T> predict(const ten::tensor<T> &x) const {

    if (!_is_fitted || !gp_detail::valid_matrix(x) || x.dim(1) != _n_features)
      return ten::tensor<T>::make_default();

    auto cross = gp_detail::kernel_matrix(x, _x, _options.kernel);

    if (cross.rank() != 2)
      return ten::tensor<T>::make_default();

    ten::tensor<T> result({x.dim(0)});

    ten::kernels::blas::gemv(
        ten::kernels::blas::transop::no, static_cast<int>(x.dim(0)),
        static_cast<int>(_x.dim(0)), T{1}, cross.data(),
        static_cast<int>(x.dim(0)), _alpha.data(), 1, T{}, result.data(), 1);

    return result;
  }

  [[nodiscard]] bool is_fitted() const noexcept { return _is_fitted; }

  [[nodiscard]] std::size_t iterations() const noexcept { return _iterations; }

  [[nodiscard]] T residual_norm() const noexcept { return _residual_norm; }
};

/// Gaussian-process classification: binary Laplace approximation
template <typename T = double> class gaussian_process_classifier {
private:
  gaussian_process_options _options{};

  bool _is_fitted = false;
  std::size_t _n_features = 0;

  ten::tensor<T> _x = ten::tensor<T>::make_default();
  ten::tensor<T> _k = ten::tensor<T>::make_default();
  ten::tensor<T> _a = ten::tensor<T>::make_default();
  ten::tensor<T> _sqrt_w = ten::tensor<T>::make_default();
  ten::tensor<T> _coefficients = ten::tensor<T>::make_default();

  std::vector<T> _classes;

  std::vector<std::unique_ptr<gaussian_process_classifier<T>>> _ovr_models;

  std::size_t _max_iterations = 50;
  T _tolerance = static_cast<T>(1e-6);

  [[nodiscard]] bool fit_binary(const ten::tensor<T> &x,
                                const ten::tensor<T> &y) {

    const std::size_t n = x.dim(0);

    _k = gp_detail::kernel_matrix(x, _options.kernel);

    if (_k.rank() != 2)
      return false;

    ten::tensor<T> f({n});
    ten::tensor<T> p({n});
    ten::tensor<T> w({n});
    ten::tensor<T> b({n});
    ten::tensor<T> sqrt_w({n});

    // The initial latent function must be zero.
    for (std::size_t i = 0; i < n; ++i)
      f[i] = T{};

    for (std::size_t iteration = 0; iteration < _max_iterations; ++iteration) {

      for (std::size_t i = 0; i < n; ++i) {
        p[i] = gp_detail::logistic(f[i]);
        w[i] = std::max(T{1e-12}, p[i] * (T{1} - p[i]));
        sqrt_w[i] = std::sqrt(w[i]);
        b[i] = w[i] * f[i] + (y[i] - p[i]);
      }

      // B = I + sqrt(W) K sqrt(W).
      _a = gp_detail::copy_matrix(_k);

      for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < n; ++i)
          _a(i, j) *= sqrt_w[i] * sqrt_w[j];

      if (!gp_detail::add_diagonal(_a, T{1}) || !gp_detail::cholesky_lower(_a))
        return false;

      // kb = K b.
      ten::tensor<T> kb({n});

      ten::kernels::blas::gemv(ten::kernels::blas::transop::no,
                               static_cast<int>(n), static_cast<int>(n), T{1},
                               _k.data(), static_cast<int>(n), b.data(), 1, T{},
                               kb.data(), 1);

      // Solve B rhs = sqrt(W) K b.
      ten::tensor<T> rhs({n, 1});

      for (std::size_t i = 0; i < n; ++i)
        rhs(i, 0) = sqrt_w[i] * kb[i];

      if (!gp_detail::solve_cholesky(_a, rhs))
        return false;

      // alpha = b - sqrt(W) B^-1 sqrt(W) K b.
      ten::tensor<T> alpha({n});

      for (std::size_t i = 0; i < n; ++i)
        alpha[i] = b[i] - sqrt_w[i] * rhs(i, 0);

      // Update the latent function.
      ten::tensor<T> next_f({n});

      ten::kernels::blas::gemv(ten::kernels::blas::transop::no,
                               static_cast<int>(n), static_cast<int>(n), T{1},
                               _k.data(), static_cast<int>(n), alpha.data(), 1,
                               T{}, next_f.data(), 1);

      T change{};

      for (std::size_t i = 0; i < n; ++i)
        change = std::max(change, std::abs(next_f[i] - f[i]));

      f = std::move(next_f);

      if (change <= _tolerance)
        break;
    }

    // Recompute the final state using the final latent function.
    // This keeps _a, _sqrt_w and _coefficients mutually consistent.
    for (std::size_t i = 0; i < n; ++i) {
      p[i] = gp_detail::logistic(f[i]);
      w[i] = std::max(T{1e-12}, p[i] * (T{1} - p[i]));
      sqrt_w[i] = std::sqrt(w[i]);
      b[i] = w[i] * f[i] + (y[i] - p[i]);
    }

    _a = gp_detail::copy_matrix(_k);

    for (std::size_t j = 0; j < n; ++j)
      for (std::size_t i = 0; i < n; ++i)
        _a(i, j) *= sqrt_w[i] * sqrt_w[j];

    if (!gp_detail::add_diagonal(_a, T{1}) || !gp_detail::cholesky_lower(_a))
      return false;

    ten::tensor<T> kb({n});

    ten::kernels::blas::gemv(ten::kernels::blas::transop::no,
                             static_cast<int>(n), static_cast<int>(n), T{1},
                             _k.data(), static_cast<int>(n), b.data(), 1, T{},
                             kb.data(), 1);

    ten::tensor<T> rhs({n, 1});

    for (std::size_t i = 0; i < n; ++i)
      rhs(i, 0) = sqrt_w[i] * kb[i];

    if (!gp_detail::solve_cholesky(_a, rhs))
      return false;

    ten::tensor<T> alpha({n});

    for (std::size_t i = 0; i < n; ++i)
      alpha[i] = b[i] - sqrt_w[i] * rhs(i, 0);

    _sqrt_w = std::move(sqrt_w);
    _coefficients = std::move(alpha);

    return true;
  }

  [[nodiscard]] ten::tensor<T>
  predict_binary_probability(const ten::tensor<T> &x) const {

    auto cross = gp_detail::kernel_matrix(_x, x, _options.kernel);

    if (cross.rank() != 2)
      return ten::tensor<T>::make_default();

    const std::size_t n = _x.dim(0);
    const std::size_t m = x.dim(0);

    ten::tensor<T> means({m});

    ten::kernels::blas::gemv(ten::kernels::blas::transop::trans,
                             static_cast<int>(n), static_cast<int>(m), T{1},
                             cross.data(), static_cast<int>(n),
                             _coefficients.data(), 1, T{}, means.data(), 1);

    // Predictive variance:
    // k(x*,x*) - (sqrt(W) k_*)^T B^-1 (sqrt(W) k_*).
    ten::tensor<T> weighted = gp_detail::copy_matrix(cross);

    for (std::size_t j = 0; j < m; ++j)
      for (std::size_t i = 0; i < n; ++i)
        weighted(i, j) *= _sqrt_w[i];

    if (!gp_detail::solve_lower(_a, weighted))
      return ten::tensor<T>::make_default();

    ten::tensor<T> probabilities({m});

    const T prior = static_cast<T>(_options.kernel.signal_variance);

    for (std::size_t j = 0; j < m; ++j) {
      T reduction{};

      for (std::size_t i = 0; i < n; ++i)
        reduction += weighted(i, j) * weighted(i, j);

      const T variance = std::max(T{}, prior - reduction);

      // Logistic-Gaussian approximation.
      const T scale =
          T{1} / std::sqrt(T{1} + static_cast<T>(3.14159265358979323846 / 8.0) *
                                      variance);

      probabilities[j] = gp_detail::logistic(means[j] * scale);
    }

    return probabilities;
  }

public:
  explicit gaussian_process_classifier(gaussian_process_options options = {})
      : _options(std::move(options)) {}

  [[nodiscard]] bool fit(const ten::tensor<T> &x, const ten::tensor<T> &y) {

    _is_fitted = false;
    _classes.clear();
    _ovr_models.clear();

    if (!gp_detail::valid_matrix(x) || !gp_detail::valid_vector(y, x.dim(0)) ||
        !gp_detail::valid_options<T>(_options))
      return false;

    for (std::size_t i = 0; i < y.size(); ++i) {
      if (std::find(_classes.begin(), _classes.end(), y[i]) == _classes.end())
        _classes.push_back(y[i]);
    }

    if (_classes.size() < 2)
      return false;

    _x = gp_detail::copy_matrix(x);
    _n_features = x.dim(1);

    // Binary classification uses one latent GP.
    // Multiclass classification uses one-vs-rest GPs.
    //
    // The shared training covariance is reused for every class.
    if (_classes.size() == 2) {
      ten::tensor<T> binary_y({y.size()});

      for (std::size_t i = 0; i < y.size(); ++i)
        binary_y[i] = y[i] == _classes[1] ? T{1} : T{0};

      _is_fitted = fit_binary(_x, binary_y);
      return _is_fitted;
    }

    _ovr_models.reserve(_classes.size());

    for (const T label : _classes) {
      ten::tensor<T> binary_y({y.size()});

      for (std::size_t i = 0; i < y.size(); ++i)
        binary_y[i] = y[i] == label ? T{1} : T{0};

      auto model = std::make_unique<gaussian_process_classifier<T>>(_options);

      // Bypass recursive class discovery. The binary targets already
      // have the intended meaning: 1 = this class, 0 = all other classes.
      model->_x = gp_detail::copy_matrix(x);
      model->_n_features = x.dim(1);
      model->_classes = {T{0}, T{1}};

      if (!model->fit_binary(model->_x, binary_y)) {
        _ovr_models.clear();
        return false;
      }

      model->_is_fitted = true;
      _ovr_models.push_back(std::move(model));
    }

    _is_fitted = _ovr_models.size() == _classes.size();
    return _is_fitted;
  }

  [[nodiscard]] ten::tensor<T> predict_proba(const ten::tensor<T> &x) const {

    if (!_is_fitted || !gp_detail::valid_matrix(x) || x.dim(1) != _n_features)
      return ten::tensor<T>::make_default();

    if (_classes.size() == 2) {
      auto positive = predict_binary_probability(x);

      if (positive.rank() != 1)
        return ten::tensor<T>::make_default();

      ten::tensor<T> result({x.dim(0), 2});

      for (std::size_t i = 0; i < x.dim(0); ++i) {
        result(i, 0) = T{1} - positive[i];
        result(i, 1) = positive[i];
      }

      return result;
    }

    ten::tensor<T> result({x.dim(0), _classes.size()});

    for (std::size_t c = 0; c < _ovr_models.size(); ++c) {
      auto probabilities = _ovr_models[c]->predict_binary_probability(x);

      if (probabilities.rank() != 1)
        return ten::tensor<T>::make_default();

      for (std::size_t i = 0; i < x.dim(0); ++i)
        result(i, c) = probabilities[i];
    }

    // Normalize independent one-vs-rest probabilities.
    for (std::size_t i = 0; i < x.dim(0); ++i) {
      T sum{};

      for (std::size_t c = 0; c < _classes.size(); ++c)
        sum += result(i, c);

      if (!(sum > T{}))
        return ten::tensor<T>::make_default();

      for (std::size_t c = 0; c < _classes.size(); ++c)
        result(i, c) /= sum;
    }

    return result;
  }

  [[nodiscard]] ten::tensor<T> predict(const ten::tensor<T> &x) const {
    auto probabilities = predict_proba(x);

    if (probabilities.rank() != 2)
      return ten::tensor<T>::make_default();

    ten::tensor<T> result({x.dim(0)});
    for (std::size_t i = 0; i < x.dim(0); ++i) {
      std::size_t best = 0;
      for (std::size_t c = 1; c < _classes.size(); ++c) {
        if (probabilities(i, c) > probabilities(i, best))
          best = c;
      }
      result[i] = _classes[best];
    }
    return result;
  }

  [[nodiscard]] bool is_fitted() const noexcept { return _is_fitted; }

  [[nodiscard]] const std::vector<T> &classes() const noexcept {
    return _classes;
  }
};

} // namespace ten::ml

#endif
