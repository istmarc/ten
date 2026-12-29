#ifndef TEN_TESTS_TESTS_HXX
#define TEN_TESTS_TESTS_HXX

#include <ten/tensor.hxx>
#include <ten/stensor.hxx>

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>

namespace ten::tests {

namespace detail {

template <class T>
inline constexpr bool is_approximate_value_v =
    std::is_floating_point_v<T> || ::ten::is_complex<T>::value;

} // namespace detail

// Compare the value types of two TEN tensors
template <::ten::Tensor A, ::ten::Tensor B>
testing::AssertionResult same_value_type(const A &, const B &) {
  using lhs_type = typename A::value_type;
  using rhs_type = typename B::value_type;

  if constexpr (!std::is_same_v<lhs_type, rhs_type>) {
    return testing::AssertionFailure()
           << "Different value types: " << ::ten::to_string<lhs_type>()
           << " and " << ::ten::to_string<rhs_type>();
  }

  return testing::AssertionSuccess();
}

// Compare the shapes of two TEN tensors
template <::ten::Tensor A, ::ten::Tensor B>
testing::AssertionResult same_shape(const A &a, const B &b) {
  if (a.rank() != b.rank()) {
    return testing::AssertionFailure()
           << "Different ranks: " << a.rank() << " and " << b.rank();
  }

  if (a.size() != b.size()) {
    return testing::AssertionFailure()
           << "Different element counts: " << a.size() << " and " << b.size();
  }

  for (::ten::size_type i = 0; i < a.rank(); ++i) {
    if (a.dim(i) != b.dim(i)) {
      return testing::AssertionFailure()
             << "Different dimensions at axis " << i << ": " << a.dim(i)
             << " and " << b.dim(i);
    }
  }

  return testing::AssertionSuccess();
}

// Compare floating-point and complex tensor values with an absolute tolerance
template <::ten::Tensor A, ::ten::Tensor B>
  requires(detail::is_approximate_value_v<typename A::value_type> &&
           detail::is_approximate_value_v<typename B::value_type>)
testing::AssertionResult same_values(const A &a, const B &b,
                                     double tol = 1e-3) {
  if (!(tol >= 0.0) || !std::isfinite(tol)) {
    return testing::AssertionFailure()
           << "Tolerance must be finite and non-negative; got " << tol;
  }

  using common_type =
      std::common_type_t<typename A::value_type, typename B::value_type>;

  for (::ten::size_type i = 0; i < a.size(); ++i) {
    const common_type lhs = static_cast<common_type>(a[i]);
    const common_type rhs = static_cast<common_type>(b[i]);

    if (lhs == rhs) {
      continue;
    }

    const double difference = static_cast<double>(std::abs(lhs - rhs));

    if (!(difference <= tol)) {
      return testing::AssertionFailure()
             << "Different values at linear index " << i << ": " << a[i]
             << " and " << b[i] << " (absolute difference " << difference
             << ", tolerance " << tol << ')';
    }
  }

  return testing::AssertionSuccess();
}

// Compare integral and other non-approximate tensor values exactly
template <::ten::Tensor A, ::ten::Tensor B>
  requires(!detail::is_approximate_value_v<typename A::value_type> ||
           !detail::is_approximate_value_v<typename B::value_type>)
testing::AssertionResult same_values(const A &a, const B &b, double = 0.0) {
  for (::ten::size_type i = 0; i < a.size(); ++i) {
    if (!(a[i] == b[i])) {
      return testing::AssertionFailure()
             << "Different values at linear index " << i << ": " << a[i]
             << " and " << b[i];
    }
  }

  return testing::AssertionSuccess();
}

// Compare two TEN tensors: value type, shape, then values
template <::ten::Tensor A, ::ten::Tensor B>
testing::AssertionResult equal(const A &a, const B &b, double tol = 1e-3) {
  const auto type_result = same_value_type(a, b);
  if (!type_result) {
    return type_result;
  }

  const auto shape_result = same_shape(a, b);
  if (!shape_result) {
    return shape_result;
  }

  return same_values(a, b, tol);
}

// Compare values of two static tensors with identical dimensions
template <typename T, typename U, std::size_t... Dims>
testing::AssertionResult same_values(const ::ten::stensor<T, Dims...> &a,
                                     const ::ten::stensor<U, Dims...> &b,
                                     double tol = 1e-3) {

  if constexpr (detail::is_approximate_value_v<T> ||
                detail::is_approximate_value_v<U>) {

    if (!(tol >= 0.0) || !std::isfinite(tol)) {
      return testing::AssertionFailure()
             << "Tolerance must be finite and non-negative, got " << tol;
    }

    using common_type = std::common_type_t<T, U>;

    for (std::size_t i = 0; i < a.size(); ++i) {
      const common_type lhs = static_cast<common_type>(a[i]);
      const common_type rhs = static_cast<common_type>(b[i]);

      if (lhs == rhs)
        continue;

      const double difference = static_cast<double>(std::abs(lhs - rhs));

      if (!(difference <= tol)) {
        return testing::AssertionFailure()
               << "Different values at linear index " << i << ": " << a[i]
               << " and " << b[i] << " (absolute difference " << difference
               << ", tolerance " << tol << ')';
      }
    }

  } else {

    for (std::size_t i = 0; i < a.size(); ++i) {
      if (!(a[i] == b[i])) {
        return testing::AssertionFailure()
               << "Different values at linear index " << i << ": " << a[i]
               << " and " << b[i];
      }
    }
  }

  return testing::AssertionSuccess();
}

} // namespace ten::tests

#endif
