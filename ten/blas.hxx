#ifndef TEN_BLAS_HXX
#define TEN_BLAS_HXX

#include <ten/types.hxx>
#include <ten/tensor.hxx>
#include <ten/kernels/blas_api.hxx>

namespace ten{
// Blas level 1 functions

/// asum
/// Sum of the absolute values of the elements of a vector
template <Expr X> static auto asum(X &&x) -> decltype(auto) {
  using expr_type = std::remove_cvref_t<X>;
  if constexpr (::ten::is_tensor_v<expr_type> ||
                ::ten::is_column_v<expr_type> || ::ten::is_row_v<expr_type>) {
    return ::ten::kernels::asum(std::forward<X>(x));
  } else {
    auto value = x.eval();
    using tensor_type = decltype(value);
    return ::ten::kernels::asum(std::forward<tensor_type>(value));
  }
}

/// axpy
/// y <- a*x + y
template <typename T, Expr X, class Y>
  requires(::ten::is_vector_v<Y> || ::ten::is_column_v<Y> || ::ten::is_row_v<Y>)
static void axpy(const T a, X &&x, Y &y) {
  using x_expr_type = std::remove_cvref_t<X>;

  if constexpr (::ten::is_vector_v<x_expr_type> ||
                ::ten::is_column_v<x_expr_type> ||
                ::ten::is_row_v<x_expr_type>) {
    ::ten::kernels::axpy(a, std::forward<X>(x), y);
  }
  if constexpr (!::ten::is_vector_v<x_expr_type> &&
                !::ten::is_column_v<x_expr_type> &&
                !::ten::is_row_v<x_expr_type>) {
    auto xtensor = x.eval();
    using tensor_type = decltype(xtensor);
    ::ten::kernels::axpy(a, std::forward<tensor_type>(xtensor), y);
  }
}

/// copy
/// Copy a vector to another vector
template <class X, class Y>
  requires(
      (::ten::is_vector_v<X> || ::ten::is_column_v<X> || ::ten::is_row_v<X>) &&
      (::ten::is_vector_v<Y> || ::ten::is_column_v<Y> || ::ten::is_row_v<Y>))
static void copy(const X &x, Y &y) {
  ::ten::kernels::copy(x, y);
}

/// dot
/// Dot product of two vectors
template <class X, class Y>
  requires(
      (::ten::is_vector_v<X> || ::ten::is_column_v<X> || ::ten::is_row_v<X>) &&
      (::ten::is_vector_v<Y> || ::ten::is_column_v<Y> || ::ten::is_row_v<Y>))
static auto dot(const X &x, const Y &y) -> decltype(auto) {
  return ::ten::kernels::dot(x, y);
}

/// dotc
/// Dot product of a conjugated vector with another vector
template <class X, class Y>
  requires(
      (::ten::is_vector_v<X> || ::ten::is_column_v<X> || ::ten::is_row_v<X>) &&
      (::ten::is_vector_v<Y> || ::ten::is_column_v<Y> || ::ten::is_row_v<Y>))
static auto dotc(const X &x, const Y &y) -> decltype(auto) {
  using x_value_type = typename X::value_type;
  static_assert(::ten::is_complex<x_value_type>::value);
  using y_value_type = typename Y::value_type;
  static_assert(::ten::is_complex<y_value_type>::value);

  return ::ten::kernels::dotc(x, y);
}

/// iamax
/// Position of the element with maximum absolute value
template <class X>
  requires(::ten::is_vector_v<X> || ::ten::is_column_v<X> || ::ten::is_row_v<X>)
static auto iamax(const X &x) -> decltype(auto) {
  return ::ten::kernels::iamax(x);
}

/// nrm2
/// Euclidian norm of a vector
template <class X>
  requires(::ten::is_vector_v<X> || ::ten::is_column_v<X> || ::ten::is_row_v<X>)
static auto nrm2(const X &x) -> decltype(auto) {
  return ::ten::kernels::nrm2(x);
}

/// scal
/// Compute the scaled vector alpha*x and reset the result to x
template <typename T, class X>
  requires(::ten::is_vector_v<X> || ::ten::is_column_v<X> || ::ten::is_row_v<X>)
static void scal(const T alpha, X &x) {
  ::ten::kernels::scal(alpha, x);
}

/// swap
/// Swap the contents of two vectors
template <class X, class Y>
  requires(
      (::ten::is_vector_v<X> || ::ten::is_column_v<X> || ::ten::is_row_v<X>) &&
      (::ten::is_vector_v<Y> || ::ten::is_column_v<Y> || ::ten::is_row_v<Y>))
static void swap(X &x, Y &y) {
  // FIXME This requires BLAS
  // ::ten::kernels::swap(x, y);
}

// Blas level 2 functions

/// gemv
/// Generalized matrix vector multiplication
template <typename T, class A, class B, class C>
  requires(
      ::ten::is_matrix_v<A> &&
      (::ten::is_vector_v<B> || ::ten::is_column_v<B> || ::ten::is_row_v<B>) &&
      (::ten::is_vector_v<C> || ::ten::is_column_v<C> || ::ten::is_row_v<C>))
static void gemv(const T alpha, const A &a, const B &b, const T beta, C &c) {
  ::ten::kernels::gemv(alpha, a, b, beta, c);
}

/// ger
/// Rank one update a <- a + alpha * x outer y
template <typename T, class X, class Y, class A>
  requires(
      ::ten::is_matrix_v<A> &&
      (::ten::is_vector_v<X> || ::ten::is_column_v<X> || ::ten::is_row_v<X>) &&
      (::ten::is_vector_v<Y> || ::ten::is_column_v<Y> || ::ten::is_row_v<Y>))
static void ger(const T alpha, const X &x, const Y &y, A &a) {
  ::ten::kernels::ger(alpha, x, y, a);
}

/// TODO symv
/// Symmetric matrix vector multiplication
/// y <- alpha * A * x + beta * y
template<typename T, class A, class X, class Y>
requires(::ten::is_matrix_v<A> && (::ten::is_vector_v<X> ||
::ten::is_column_v<X> || ::ten::is_row_v<X>)
   && (::ten::is_vector_v<Y> || ::ten::is_column_v<Y> || ::ten::is_row_v<Y>))
static void symv(const T alpha, const A& a, const X& x, const T beta, Y& y) {
   ::ten::kernels::symv(alpha, a, x, beta, y);
}

// BLAS Level 3 functions

/// gemm
/// C <- alpha * X * Y + beta * C
template <class T, Expr X, Expr Y, Tensor C>
  requires(std::is_same_v<T, typename C::value_type>)
static void gemm(const T alpha, X &&x, Y &&y, const T beta, C &c) {
  using x_expr_type = std::remove_cvref_t<X>;
  using y_expr_type = std::remove_cvref_t<Y>;

  if constexpr (::ten::is_tensor<x_expr_type>::value &&
                ::ten::is_tensor<y_expr_type>::value) {
    ::ten::kernels::mul_add<T>(alpha, std::forward<X>(x), std::forward<Y>(y),
                               beta, c);
  }

  if constexpr (::ten::is_tensor<x_expr_type>::value &&
                !::ten::is_tensor<y_expr_type>::value) {
    auto ytensor = y.eval();
    using YTensor = decltype(ytensor);
    ::ten::kernels::mul_add<T>(alpha, std::forward<X>(x),
                               std::forward<YTensor>(ytensor), beta, c);
  }

  if constexpr (!::ten::is_tensor<x_expr_type>::value &&
                ::ten::is_tensor<y_expr_type>::value) {
    auto xtensor = x.eval();
    using XTensor = decltype(xtensor);
    ::ten::kernels::mul_add<T>(alpha, std::forward<XTensor>(xtensor),
                               std::forward<Y>(y), beta, c);
  }

  if constexpr (!::ten::is_tensor<x_expr_type>::value &&
                !::ten::is_tensor<y_expr_type>::value) {
    auto xtensor = x.eval();
    using XTensor = decltype(xtensor);
    auto ytensor = y.eval();
    using YTensor = decltype(ytensor);
    ::ten::kernels::mul_add<T>(alpha, std::forward<XTensor>(x),
                               std::forward<YTensor>(y), beta, c);
  }
}

}
#endif
