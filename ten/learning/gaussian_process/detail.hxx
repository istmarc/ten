#ifndef TEN_LEARNING_GAUSSIAN_PROCESS_DETAIL_HXX
#define TEN_LEARNING_GAUSSIAN_PROCESS_DETAIL_HXX

#include <ten/linalg>
#include <ten/tensor>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace ten::ml::gp_detail {

enum class kernel_type { rbf, matern32, matern52, rational_quadratic };

struct kernel_options {
  kernel_type type = kernel_type::rbf;
  double length_scale = 1.0;
  double signal_variance = 1.0;
  double rational_quadratic_alpha = 1.0;
};

template <typename T> using matrix = ten::tensor<T>;

template <typename T> using vector = ten::tensor<T>;

template <typename T>
[[nodiscard]] bool valid_matrix(const matrix<T> &x) noexcept {
  return x.rank() == 2 && x.dim(0) > 0 && x.dim(1) > 0;
}

template <typename T>
[[nodiscard]] bool valid_vector(const vector<T> &x, std::size_t n) noexcept {
  return x.rank() == 1 && x.size() == n;
}

template <typename T>
[[nodiscard]] bool valid_kernel(const kernel_options &options) noexcept {
  return std::isfinite(options.length_scale) && options.length_scale > 0.0 &&
         std::isfinite(options.signal_variance) &&
         options.signal_variance > 0.0 &&
         std::isfinite(options.rational_quadratic_alpha) &&
         options.rational_quadratic_alpha > 0.0;
}

template <typename T>
[[nodiscard]] T
kernel_from_squared_distance(T squared_distance,
                             const kernel_options &options) noexcept {

  const T length = static_cast<T>(options.length_scale);
  const T variance = static_cast<T>(options.signal_variance);

  const T r2 = std::max(T{}, squared_distance) / (length * length);
  const T r = std::sqrt(r2);

  switch (options.type) {
  case kernel_type::rbf:
    return variance * std::exp(T{-0.5} * r2);

  case kernel_type::matern32: {
    const T q = std::sqrt(T{3}) * r;
    return variance * (T{1} + q) * std::exp(-q);
  }

  case kernel_type::matern52: {
    const T q = std::sqrt(T{5}) * r;
    return variance * (T{1} + q + q * q / T{3}) * std::exp(-q);
  }

  case kernel_type::rational_quadratic: {
    const T alpha = static_cast<T>(options.rational_quadratic_alpha);
    return variance * std::pow(T{1} + r2 / (T{2} * alpha), -alpha);
  }
  }

  return T{};
}

/// Compute K(X, Z) using a BLAS Gram matrix.
///
/// X: (n, d)
/// Z: (m, d)
/// Result: (n, m)
///
/// The expensive dot products are performed by GEMM. The remaining
/// elementwise distance and kernel transformations are linear in n*m.
template <typename T>
[[nodiscard]] matrix<T> kernel_matrix(const matrix<T> &x, const matrix<T> &z,
                                      const kernel_options &options) {

  if (!valid_matrix(x) || !valid_matrix(z) || x.dim(1) != z.dim(1) ||
      !valid_kernel<T>(options))
    return matrix<T>::make_default();

  const std::size_t n = x.dim(0);
  const std::size_t m = z.dim(0);
  const std::size_t d = x.dim(1);

  matrix<T> result({n, m});

  // K = X * Z^T
  ten::kernels::blas::gemm(
      ten::kernels::blas::transop::no, ten::kernels::blas::transop::trans,
      static_cast<int>(n), static_cast<int>(m), static_cast<int>(d), T{1},
      x.data(), static_cast<int>(n), z.data(), static_cast<int>(m), T{},
      result.data(), static_cast<int>(n));

  std::vector<T> x_norm(n, T{});
  std::vector<T> z_norm(m, T{});

  for (std::size_t j = 0; j < d; ++j) {
    for (std::size_t i = 0; i < n; ++i)
      x_norm[i] += x(i, j) * x(i, j);

    for (std::size_t i = 0; i < m; ++i)
      z_norm[i] += z(i, j) * z(i, j);
  }

  for (std::size_t j = 0; j < m; ++j) {
    for (std::size_t i = 0; i < n; ++i) {
      const T distance =
          std::max(T{}, x_norm[i] + z_norm[j] - T{2} * result(i, j));

      result(i, j) = kernel_from_squared_distance(distance, options);
    }
  }

  return result;
}

template <typename T>
[[nodiscard]] matrix<T> kernel_matrix(const matrix<T> &x,
                                      const kernel_options &options) {
  return kernel_matrix(x, x, options);
}

/// Add a scalar to the diagonal of a square matrix.
template <typename T>
[[nodiscard]] bool add_diagonal(matrix<T> &a, T value) noexcept {
  if (a.rank() != 2 || a.dim(0) != a.dim(1))
    return false;

  for (std::size_t i = 0; i < a.dim(0); ++i)
    a(i, i) += value;

  return true;
}

/// Lower Cholesky factorization in-place.
///
/// On success, A contains L such that A_original = L * L^T.
template <typename T>
[[nodiscard]] bool cholesky_lower(matrix<T> &a,
                                  ten::lapack_int *info = nullptr) {

  if (a.rank() != 2 || a.dim(0) == 0 || a.dim(0) != a.dim(1))
    return false;

  const auto n = static_cast<ten::lapack_int>(a.dim(0));

  const auto status = ten::kernels::lapack::potrf<T>(
      ten::storage_order::col_major, 'L', n, a.data(), n);

  if (info)
    *info = status;

  return status == 0;
}

/// Solve L X = B, where L is lower triangular.
template <typename T>
[[nodiscard]] bool solve_lower(const matrix<T> &l, matrix<T> &b) {

  if (l.rank() != 2 || l.dim(0) == 0 || l.dim(0) != l.dim(1) || b.rank() != 2 ||
      b.dim(0) != l.dim(0))
    return false;

  const auto n = static_cast<ten::lapack_int>(l.dim(0));
  const auto nrhs = static_cast<ten::lapack_int>(b.dim(1));

  return ten::kernels::lapack::trtrs<T>(ten::storage_order::col_major, 'L', 'N',
                                        'N', n, nrhs, l.data(), n, b.data(),
                                        n) == 0;
}

/// Solve L^T X = B, where L is lower triangular.
template <typename T>
[[nodiscard]] bool solve_lower_transpose(const matrix<T> &l, matrix<T> &b) {

  if (l.rank() != 2 || l.dim(0) == 0 || l.dim(0) != l.dim(1) || b.rank() != 2 ||
      b.dim(0) != l.dim(0))
    return false;

  const auto n = static_cast<ten::lapack_int>(l.dim(0));
  const auto nrhs = static_cast<ten::lapack_int>(b.dim(1));

  return ten::kernels::lapack::trtrs<T>(ten::storage_order::col_major, 'L', 'T',
                                        'N', n, nrhs, l.data(), n, b.data(),
                                        n) == 0;
}

/// Solve (L L^T) X = B.
template <typename T>
[[nodiscard]] bool solve_cholesky(const matrix<T> &l, matrix<T> &b) {
  return solve_lower(l, b) && solve_lower_transpose(l, b);
}

template <typename T>
[[nodiscard]] matrix<T> copy_matrix(const matrix<T> &source) {
  if (source.rank() != 2)
    return matrix<T>::make_default();

  matrix<T> result({source.dim(0), source.dim(1)});

  for (std::size_t j = 0; j < source.dim(1); ++j)
    for (std::size_t i = 0; i < source.dim(0); ++i)
      result(i, j) = source(i, j);

  return result;
}

template <typename T>
[[nodiscard]] matrix<T> transpose_copy(const matrix<T> &source) {
  if (source.rank() != 2)
    return matrix<T>::make_default();

  matrix<T> result({source.dim(1), source.dim(0)});

  for (std::size_t j = 0; j < source.dim(1); ++j)
    for (std::size_t i = 0; i < source.dim(0); ++i)
      result(j, i) = source(i, j);

  return result;
}

template <typename T>
[[nodiscard]] T dot(const vector<T> &a, const vector<T> &b) noexcept {
  if (a.rank() != 1 || b.rank() != 1 || a.size() != b.size())
    return T{};

  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    return ten::kernels::blas::dot(static_cast<int>(a.size()), a.data(), 1,
                                   b.data(), 1);
  } else {
    T result{};
    for (std::size_t i = 0; i < a.size(); ++i)
      result += a[i] * b[i];
    return result;
  }
}

template <typename T> [[nodiscard]] T logistic(T x) noexcept {
  if (x >= T{})
    return T{1} / (T{1} + std::exp(-x));

  const T e = std::exp(x);
  return e / (T{1} + e);
}

} // namespace ten::ml::gp_detail

#endif
