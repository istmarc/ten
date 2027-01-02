#ifndef TEN_LINALGEBRA_LINEARALGEBRA
#define TEN_LINALGEBRA_LINEARALGEBRA

#include <ten/kernels/blas_api.hxx>
#include <ten/kernels/lapack_api.hxx>
#include <ten/linalgebra/factorization.hxx>
#include <ten/types.hxx>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>

namespace ten::linalg {
// Vector norm types
enum class vector_norm { l2, l1, linf, lp };
// Matrix norm types
enum class matrix_norm { frobenius = 1, l1 = 2, linf = 3 };

// Vector norm
template <Tensor V> auto norm(const V &v, vector_norm kind = vector_norm::l2) {
  using T = typename V::value_type;
  using R = decltype(std::abs(T{}));
  if (kind == vector_norm::l1) {
    R s{};
    for (size_t i = 0; i < v.size(); ++i)
      s += std::abs(v[i]);
    return s;
  }
  if (kind == vector_norm::linf) {
    R s{};
    for (size_t i = 0; i < v.size(); ++i)
      s = std::max(s, static_cast<R>(std::abs(v[i])));
    return s;
  }
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
    return static_cast<R>(
        kernels::blas::nrm2(static_cast<int32_t>(v.size()), v.data(), 1));
  else {
    R scale{}, ssq{1};
    for (size_t i = 0; i < v.size(); ++i) {
      R a = std::abs(v[i]);
      if (a == R{})
        continue;
      if (scale < a) {
        R q = scale / a;
        ssq = R{1} + ssq * q * q;
        scale = a;
      } else {
        R q = a / scale;
        ssq += q * q;
      }
    }
    return scale == R{} ? R{} : scale * std::sqrt(ssq);
  }
}

// PNorm
template <Tensor V> auto pnorm(const V &v, size_t p = 2) {
  using R = decltype(std::abs(typename V::value_type{}));
  if (!p)
    return std::numeric_limits<R>::quiet_NaN();
  R s{};
  for (size_t i = 0; i < v.size(); ++i)
    s += std::pow(std::abs(v[i]), static_cast<R>(p));
  return std::pow(s, R{1} / static_cast<R>(p));
}

// Norm
template <Tensor M>
auto mnorm(const M &m, matrix_norm kind = matrix_norm::frobenius) {
  using T = typename M::value_type;
  using R = decltype(std::abs(T{}));
  const size_t rows = m.dim(0), cols = m.dim(1);
  if (kind == matrix_norm::frobenius) {
    R scale{}, ssq{1};
    for (size_t i = 0; i < m.size(); ++i) {
      R a = std::abs(m[i]);
      if (a == R{})
        continue;
      if (scale < a) {
        R q = scale / a;
        ssq = R{1} + ssq * q * q;
        scale = a;
      } else {
        R q = a / scale;
        ssq += q * q;
      }
    }
    return scale == R{} ? R{} : scale * std::sqrt(ssq);
  }
  R best{};
  if (kind == matrix_norm::l1) {
    for (size_t j = 0; j < cols; ++j) {
      R s{};
      for (size_t i = 0; i < rows; ++i)
        s += std::abs(m(i, j));
      best = std::max(best, s);
    }
  } else {
    for (size_t i = 0; i < rows; ++i) {
      R s{};
      for (size_t j = 0; j < cols; ++j)
        s += std::abs(m(i, j));
      best = std::max(best, s);
    }
  }
  return best;
}

// Dot product
template <Tensor V> auto dot(const V &a, const V &b) {
  using T = typename V::value_type;
  if (a.size() != b.size())
    return T{};
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
    return kernels::blas::dot(static_cast<int>(a.size()), a.data(), 1, b.data(),
                              1);
  else if constexpr (ten::is_complex<T>::value)
    return kernels::blas::dotc(static_cast<int32_t>(a.size()), a.data(), 1,
                               b.data(), 1);
  else {
    T s{};
    for (size_t i = 0; i < a.size(); ++i)
      s += a[i] * b[i];
    return s;
  }
}

// Outer product
template <Tensor A, Tensor B> auto outer(const A &a, const B &b) {
  using T = std::common_type_t<typename A::value_type, typename B::value_type>;
  const size_t m = a.size(), n = b.size();
  auto c = ten::zeros<T>({m, n});
  if constexpr (std::is_same_v<typename A::value_type, T> &&
              std::is_same_v<typename B::value_type, T> &&
              (std::is_same_v<T, float> || std::is_same_v<T, double>)) {
    kernels::blas::ger(static_cast<int32_t>(m), static_cast<int32_t>(n), T{1},
                     a.data(), 1, b.data(), 1, c.data(),
                     static_cast<int32_t>(m));
  } else {
    for (size_t i = 0; i < m; ++i)
      for (size_t j = 0; j < n; ++j)
        c(i, j) = static_cast<T>(a[i]) * static_cast<T>(b[j]);
  }
  return c;
}

// Inverse
template <Tensor M> auto inv(const M &a) {
  using T = typename M::value_type;
  if (a.rank() != 2 || a.dim(0) != a.dim(1) || !a.dim(0))
    return ten::tensor<T>::make_default();
  const size_t n = a.dim(0);
  ten::tensor<T> x({n, n});
  ten::tensor<lapack_int> p({n});
  for (size_t j = 0; j < n; ++j)
    for (size_t i = 0; i < n; ++i)
      x(i, j) = a(i, j);
  auto info = kernels::lapack::getrf<T>(storage_order::col_major, n, n,
                                        x.data(), n, p.data());
  if (info)
    return ten::tensor<T>::make_default();
  info = kernels::lapack::getri<T>(storage_order::col_major, n, x.data(), n,
                                   p.data());
  return info == 0 ? x : ten::tensor<T>::make_default();
}

// Determinant
template <Tensor M> auto det(const M &a) {
  using T = typename M::value_type;
  if (a.rank() != 2 || a.dim(0) != a.dim(1))
    return T{};
  const size_t n = a.dim(0);
  if (!n)
    return T{1};
  ten::tensor<T> x({n, n});
  ten::tensor<lapack_int> p({n});
  for (size_t j = 0; j < n; ++j)
    for (size_t i = 0; i < n; ++i)
      x(i, j) = a(i, j);
  if (kernels::lapack::getrf<T>(storage_order::col_major, n, n, x.data(), n,
                                p.data()) != 0)
    return T{};
  T d{1};
  for (size_t i = 0; i < n; ++i) {
    d *= x(i, i);
    if (p[i] != static_cast<lapack_int>(i + 1))
      d = -d;
  }
  return d;
}
} // namespace ten::linalg

#endif
