#ifndef TEN_BLAS_HXX
#define TEN_BLAS_HXX

#include <type_traits>
#include <utility>

#include <ten/kernels/blas_api.hxx>
#include <ten/tensor.hxx>
#include <ten/types.hxx>

namespace ten {

// BLAS Level 1

/// Sum of the absolute values of the elements of a vector.
template <Expr X> [[nodiscard]] auto asum(X &&x) {
  using expr_type = std::remove_cvref_t<X>;

  if constexpr (::ten::is_tensor_v<expr_type> ||
                ::ten::is_column_v<expr_type> || ::ten::is_row_v<expr_type>) {
    return ::ten::kernels::asum(std::forward<X>(x));
  } else {
    auto evaluated = x.eval();
    return ::ten::kernels::asum(evaluated);
  }
}

/// y <- alpha * x + y
template <typename T, Expr X, class Y>
  requires(::ten::is_tensor_v<std::remove_cvref_t<Y>> ||
           ::ten::is_column_v<std::remove_cvref_t<Y>> ||
           ::ten::is_row_v<std::remove_cvref_t<Y>>)
void axpy(const T alpha, X &&x, Y &y) {
  using x_type = std::remove_cvref_t<X>;

  if constexpr (::ten::is_tensor_v<x_type> || ::ten::is_column_v<x_type> ||
                ::ten::is_row_v<x_type>) {
    ::ten::kernels::axpy(alpha, std::forward<X>(x), y);
  } else {
    auto evaluated = x.eval();
    ::ten::kernels::axpy(alpha, evaluated, y);
  }
}

/// Copy a vector into another vector.
template <class X, class Y>
  requires((::ten::is_tensor_v<std::remove_cvref_t<X>> ||
            ::ten::is_column_v<std::remove_cvref_t<X>> ||
            ::ten::is_row_v<std::remove_cvref_t<X>>) &&
           (::ten::is_tensor_v<std::remove_cvref_t<Y>> ||
            ::ten::is_column_v<std::remove_cvref_t<Y>> ||
            ::ten::is_row_v<std::remove_cvref_t<Y>>))
void copy(const X &x, Y &y) {
  ::ten::kernels::copy(x, y);
}

/// Dot product of two vectors.
template <class X, class Y>
  requires((::ten::is_tensor_v<std::remove_cvref_t<X>> ||
            ::ten::is_column_v<std::remove_cvref_t<X>> ||
            ::ten::is_row_v<std::remove_cvref_t<X>>) &&
           (::ten::is_tensor_v<std::remove_cvref_t<Y>> ||
            ::ten::is_column_v<std::remove_cvref_t<Y>> ||
            ::ten::is_row_v<std::remove_cvref_t<Y>>))
[[nodiscard]] auto dot(const X &x, const Y &y) {
  return ::ten::kernels::dot(x, y);
}

/// Conjugated dot product of two complex vectors.
template <class X, class Y>
  requires((::ten::is_tensor_v<std::remove_cvref_t<X>> ||
            ::ten::is_column_v<std::remove_cvref_t<X>> ||
            ::ten::is_row_v<std::remove_cvref_t<X>>) &&
           (::ten::is_tensor_v<std::remove_cvref_t<Y>> ||
            ::ten::is_column_v<std::remove_cvref_t<Y>> ||
            ::ten::is_row_v<std::remove_cvref_t<Y>>))
[[nodiscard]] auto dotc(const X &x, const Y &y) {
  using x_type = std::remove_cvref_t<X>;
  using y_type = std::remove_cvref_t<Y>;

  using x_value_type = typename x_type::value_type;
  using y_value_type = typename y_type::value_type;

  static_assert(::ten::is_complex<x_value_type>::value,
                "dotc requires complex-valued vectors.");
  static_assert(::ten::is_complex<y_value_type>::value,
                "dotc requires complex-valued vectors.");
  static_assert(std::is_same_v<x_value_type, y_value_type>,
                "dotc requires vectors with the same value type.");

  return ::ten::kernels::dotc(x, y);
}

/// Index of the element with the largest absolute value.
template <class X>
  requires(::ten::is_tensor_v<std::remove_cvref_t<X>> ||
           ::ten::is_column_v<std::remove_cvref_t<X>> ||
           ::ten::is_row_v<std::remove_cvref_t<X>>)
[[nodiscard]] auto iamax(const X &x) {
  return ::ten::kernels::iamax(x);
}

/// Euclidean norm of a vector.
template <class X>
  requires(::ten::is_tensor_v<std::remove_cvref_t<X>> ||
           ::ten::is_column_v<std::remove_cvref_t<X>> ||
           ::ten::is_row_v<std::remove_cvref_t<X>>)
[[nodiscard]] auto nrm2(const X &x) {
  return ::ten::kernels::nrm2(x);
}

/// Scale a vector: x <- alpha * x.
template <typename T, class X>
  requires(::ten::is_tensor_v<std::remove_cvref_t<X>> ||
           ::ten::is_column_v<std::remove_cvref_t<X>> ||
           ::ten::is_row_v<std::remove_cvref_t<X>>)
void scal(const T alpha, X &x) {
  ::ten::kernels::scal(alpha, x);
}

/// Swap the contents of two vectors.
template <class X, class Y>
  requires((::ten::is_tensor_v<std::remove_cvref_t<X>> ||
            ::ten::is_column_v<std::remove_cvref_t<X>> ||
            ::ten::is_row_v<std::remove_cvref_t<X>>) &&
           (::ten::is_tensor_v<std::remove_cvref_t<Y>> ||
            ::ten::is_column_v<std::remove_cvref_t<Y>> ||
            ::ten::is_row_v<std::remove_cvref_t<Y>>))
void swap(X &x, Y &y) {
  if (x.size() != y.size()) {
    return;
  }

  for (std::size_t i = 0; i < x.size(); ++i) {
    using std::swap;
    swap(x[i], y[i]);
  }
}

// BLAS Level 2

/// General matrix-vector multiplication:
/// y <- alpha * A * x + beta * y.
template <typename T, class A, class X, class Y>
  requires(::ten::is_tensor_v<std::remove_cvref_t<A>> &&
           (::ten::is_tensor_v<std::remove_cvref_t<X>> ||
            ::ten::is_column_v<std::remove_cvref_t<X>> ||
            ::ten::is_row_v<std::remove_cvref_t<X>>) &&
           (::ten::is_tensor_v<std::remove_cvref_t<Y>> ||
            ::ten::is_column_v<std::remove_cvref_t<Y>> ||
            ::ten::is_row_v<std::remove_cvref_t<Y>>))
void gemv(const T alpha, const A &a, const X &x, const T beta, Y &y) {
  ::ten::kernels::gemv(alpha, a, x, beta, y);
}

/// Rank-one matrix update:
/// A <- A + alpha * x * y^T.
template <typename T, class X, class Y, class A>
  requires(::ten::is_tensor_v<std::remove_cvref_t<A>> &&
           (::ten::is_tensor_v<std::remove_cvref_t<X>> ||
            ::ten::is_column_v<std::remove_cvref_t<X>> ||
            ::ten::is_row_v<std::remove_cvref_t<X>>) &&
           (::ten::is_tensor_v<std::remove_cvref_t<Y>> ||
            ::ten::is_column_v<std::remove_cvref_t<Y>> ||
            ::ten::is_row_v<std::remove_cvref_t<Y>>))
void ger(const T alpha, const X &x, const Y &y, A &a) {
  ::ten::kernels::ger(alpha, x, y, a);
}

/// Symmetric matrix-vector multiplication:
/// y <- alpha * A * x + beta * y.
template <typename T, class A, class X, class Y>
  requires(::ten::is_tensor_v<std::remove_cvref_t<A>> &&
           (::ten::is_tensor_v<std::remove_cvref_t<X>> ||
            ::ten::is_column_v<std::remove_cvref_t<X>> ||
            ::ten::is_row_v<std::remove_cvref_t<X>>) &&
           (::ten::is_tensor_v<std::remove_cvref_t<Y>> ||
            ::ten::is_column_v<std::remove_cvref_t<Y>> ||
            ::ten::is_row_v<std::remove_cvref_t<Y>>))
void symv(const T alpha, const A &a, const X &x, const T beta, Y &y) {
  ::ten::kernels::blas::symv(alpha, a, x, beta, y);
}

// BLAS Level 3

/// General matrix multiplication:
/// C <- alpha * A * B + beta * C.
///
/// A and B may be tensors or lazy expressions.
template <class T, Expr A, Expr B, Tensor C>
  requires std::is_same_v<T, typename std::remove_cvref_t<C>::value_type>
void gemm(const T alpha, A &&a, B &&b, const T beta, C &c) {
  using a_type = std::remove_cvref_t<A>;
  using b_type = std::remove_cvref_t<B>;
  constexpr bool a_is_tensor = ::ten::is_tensor_v<a_type>;
  constexpr bool b_is_tensor = ::ten::is_tensor_v<b_type>;

  if constexpr (a_is_tensor && b_is_tensor) {
    ::ten::kernels::mul_add<T>(alpha, std::forward<A>(a), std::forward<B>(b),
                               beta, c);
  } else if constexpr (a_is_tensor && !b_is_tensor) {
    auto evaluated_b = b.eval();
    ::ten::kernels::mul_add<T>(alpha, std::forward<A>(a), evaluated_b, beta, c);
  } else if constexpr (!a_is_tensor && b_is_tensor) {
    auto evaluated_a = a.eval();
    ::ten::kernels::mul_add<T>(alpha, evaluated_a, std::forward<B>(b), beta, c);
  } else {
    auto evaluated_a = a.eval();
    auto evaluated_b = b.eval();
    ::ten::kernels::mul_add<T>(alpha, evaluated_a, evaluated_b, beta, c);
  }
}

} // namespace ten

#endif
