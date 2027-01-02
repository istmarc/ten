#ifndef TEN_FUNCTIONS_FUNCTIONAL_HXX
#define TEN_FUNCTIONS_FUNCTIONAL_HXX

#include <ten/kernels/binary_ops.hxx>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <type_traits>
#include <utility>

#include <ten/kernels/host>
#include <ten/types.hxx>
#include <ten/utils.hxx>

#include <ten/functions/broadcast.hxx>

namespace ten {
enum class binary_operation;
}

namespace ten::details {

// -----------------------------------------------------------------------------
// Arithmetic type promotion
// -----------------------------------------------------------------------------

template <class T, class U,
          bool IsComplex = ten::is_complex<std::remove_cvref_t<T>>::value ||
                           ten::is_complex<std::remove_cvref_t<U>>::value>
struct promoted_value_type {
  using type = decltype(std::declval<std::remove_cvref_t<T>>() +
                        std::declval<std::remove_cvref_t<U>>());
};

// Complex arithmetic promotion
template <class T, class U> struct promoted_value_type<T, U, true> {
private:
  template <class V> struct component {
    using type = std::remove_cvref_t<V>;
  };

  template <class V> struct component<std::complex<V>> {
    using type = V;
  };

  using left_type = typename component<std::remove_cvref_t<T>>::type;

  using right_type = typename component<std::remove_cvref_t<U>>::type;

public:
  using type = std::complex<std::common_type_t<left_type, right_type>>;
};

template <class T, class U>
using promoted_value_type_t = typename promoted_value_type<T, U>::type;

// -----------------------------------------------------------------------------
// Common result types
// -----------------------------------------------------------------------------

template <class, class> struct common_type;

// Tensor, Tensor
template <Tensor X, Tensor Y> struct common_type<X, Y> {
  using value_type =
      promoted_value_type_t<typename X::value_type, typename Y::value_type>;

  using type = tensor<value_type>;
};

// Scalar, Tensor
template <Scalar X, Tensor Y> struct common_type<X, Y> {
  using value_type =
      promoted_value_type_t<typename X::value_type, typename Y::value_type>;

  using type = tensor<value_type>;
};

// Tensor, Scalar
template <Tensor X, Scalar Y> struct common_type<X, Y> {
  using value_type =
      promoted_value_type_t<typename X::value_type, typename Y::value_type>;

  using type = tensor<value_type>;
};

template <class X, class Y>
using common_type_t = typename common_type<X, Y>::type;

// -----------------------------------------------------------------------------
// Multiplication result types
// -----------------------------------------------------------------------------

template <class, class> struct mul_result;

template <class X, class Y>
using mul_result_t = typename mul_result<X, Y>::type;

// Scalar * Scalar
template <Scalar X, Scalar Y> struct mul_result<X, Y> {
  using value_type =
      promoted_value_type_t<typename X::value_type, typename Y::value_type>;

  using type = ten::scalar<value_type>;
};

// Tensor * Tensor
template <Tensor X, Tensor Y> struct mul_result<X, Y> {
  using value_type =
      promoted_value_type_t<typename X::value_type, typename Y::value_type>;

  using type = tensor<value_type>;
};

// Scalar * Tensor
template <Scalar X, Tensor Y> struct mul_result<X, Y> {
  using type = Y;
};

// Tensor * Scalar
template <Tensor X, Scalar Y> struct mul_result<X, Y> {
  using type = X;
};

// Scalar * Unary expression
template <Scalar X, UnaryExpr Y> struct mul_result<X, Y> {
  using type = typename std::remove_cvref_t<Y>::output_type;
};

// Scalar * Binary expression
template <Scalar X, BinaryExpr Y> struct mul_result<X, Y> {
  using type = typename std::remove_cvref_t<Y>::output_type;
};

// Unary expression * Scalar
template <UnaryExpr X, Scalar Y> struct mul_result<X, Y> {
  using type = typename std::remove_cvref_t<X>::output_type;
};

// Binary expression * Scalar
template <BinaryExpr X, Scalar Y> struct mul_result<X, Y> {
  using type = typename std::remove_cvref_t<X>::output_type;
};

// Unary expression * Tensor
template <UnaryExpr X, Tensor Y> struct mul_result<X, Y> {
  using evaluated_type = typename std::remove_cvref_t<X>::output_type;

  using type = mul_result_t<evaluated_type, Y>;
};

// Binary expression * Tensor
template <BinaryExpr X, Tensor Y> struct mul_result<X, Y> {
  using evaluated_type = typename std::remove_cvref_t<X>::output_type;

  using type = mul_result_t<evaluated_type, Y>;
};

// Tensor * Unary expression
template <Tensor X, UnaryExpr Y> struct mul_result<X, Y> {
  using evaluated_type = typename std::remove_cvref_t<Y>::output_type;

  using type = mul_result_t<evaluated_type, X>;
};

// Tensor * Binary expression
template <Tensor X, BinaryExpr Y> struct mul_result<X, Y> {
  using evaluated_type = typename std::remove_cvref_t<Y>::output_type;

  using type = mul_result_t<evaluated_type, X>;
};

// -----------------------------------------------------------------------------
// Gradient helpers
// -----------------------------------------------------------------------------

template <class T>
inline constexpr bool is_differentiable_value_v =
    ten::is_scalar_v<std::remove_cvref_t<T>> ||
    ten::is_tensor_v<std::remove_cvref_t<T>>;

// Number of elements in a scalar or tensor
template <class T>
[[nodiscard]] inline std::size_t gradient_size(const T &value) noexcept {
  using value_type = std::remove_cvref_t<T>;

  if constexpr (ten::is_scalar_v<value_type>) {
    return 1;
  } else {
    return value.size();
  }
}

// Read an element from a scalar or tensor
template <class T>
[[nodiscard]] inline decltype(auto) gradient_element(const T &value,
                                                     std::size_t index) {
  using value_type = std::remove_cvref_t<T>;

  if constexpr (ten::is_scalar_v<value_type>) {
    (void)index;
    return value.value();
  } else {
    return value[index];
  }
}

// Add a contribution to a scalar or tensor gradient
template <class Gradient, class Value>
inline void add_gradient(Gradient &gradient, std::size_t index,
                         const Value &contribution) {
  using gradient_type = std::remove_cvref_t<Gradient>;

  if constexpr (ten::is_scalar_v<gradient_type>) {
    (void)index;
    gradient.value() += contribution;
  } else {
    gradient[index] += contribution;
  }
}

// Add an elementwise contribution, supporting scalar broadcasting
template <class Gradient, class Source, class Derivative>
inline void add_elementwise_gradient(Gradient &gradient, const Source &source,
                                     Derivative &&derivative) {
  using gradient_type = std::remove_cvref_t<Gradient>;
  using source_type = std::remove_cvref_t<Source>;

  if constexpr (ten::is_scalar_v<gradient_type>) {
    gradient.value() += derivative(source.value(), std::size_t{0});
  } else {
    const std::size_t count = gradient.size();

    if constexpr (ten::is_scalar_v<source_type>) {
      const auto source_value = source.value();

      for (std::size_t i = 0; i < count; ++i) {
        gradient[i] += derivative(source_value, i);
      }
    } else {
      for (std::size_t i = 0; i < count; ++i) {
        gradient[i] += derivative(source[i], i);
      }
    }
  }
}

// Accumulate tensor contributions into a scalar gradient.
// This is required for scalar-tensor broadcast operations.
template <class ScalarGradient, class TensorValue, class Derivative>
inline void reduce_gradient_to_scalar(ScalarGradient &gradient,
                                      const TensorValue &value,
                                      Derivative &&derivative) {
  using gradient_type = std::remove_cvref_t<ScalarGradient>;

  static_assert(ten::is_scalar_v<gradient_type>);

  for (std::size_t i = 0; i < value.size(); ++i) {
    gradient.value() += derivative(value[i], i);
  }
}
} // namespace ten::details

namespace ten::functional {

struct func {
  virtual ~func() = default;
};

// Square root
template <class X, class Y>
  requires(((ten::is_tensor_v<X> || ten::is_column_v<X> || ten::is_row_v<X>) &&
            ten::is_tensor_v<Y>) ||
           (ten::is_scalar_v<X> && ten::is_scalar_v<Y>))
struct sqrt : func {
  using value_type = typename X::value_type;
  using output_value_type = typename Y::value_type;
  using output_type = Y;

  static constexpr std::string name() { return "sqrt"; }

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) {
    if constexpr (ten::is_scalar_v<X>) {
      if (!y)
        y = std::make_shared<Y>(x->requires_grad());

      y->value() = std::sqrt(x->value());
    } else {
      if (!y) {
        y = std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
      }

      for (std::size_t i = 0; i < x->size(); ++i) {
        (*y)[i] = std::sqrt(static_cast<output_value_type>((*x)[i]));
      }
    }
  }

  // d(sqrt(x)) = 1 / (2 * sqrt(x))
  void grad(const X &x, const Y &y, const Y &output_gradient,
            X &input_gradient) const {
    const std::size_t count = ten::details::gradient_size(x);

    for (std::size_t i = 0; i < count; ++i) {
      const auto derivative =
          output_value_type{1} /
          (output_value_type{2} * ten::details::gradient_element(y, i));

      ten::details::add_gradient(
          input_gradient, i,
          ten::details::gradient_element(output_gradient, i) * derivative);
    }
  }
};

// Square
template <class X, class Y>
  requires(((ten::is_tensor_v<X> || ten::is_column_v<X> || ten::is_row_v<X>) &&
            ten::is_tensor_v<Y>) ||
           (ten::is_scalar_v<X> && ten::is_scalar_v<Y>))
struct sqr : func {
  using value_type = typename X::value_type;
  using output_value_type = typename Y::value_type;
  using output_type = Y;

  static constexpr std::string name() { return "sqr"; }

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) {
    if constexpr (ten::is_scalar_v<X>) {
      if (!y)
        y = std::make_shared<Y>(x->requires_grad());

      y->value() = x->value() * x->value();
    } else {
      if (!y) {
        y = std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
      }

      auto xarr = *x;
      auto yarr = *y;

      ten::kernels::binary_ops<ten::binary_operation::mul>(xarr, xarr, yarr);
    }
  }

  // d(x*x) = 2*x
  void grad(const X &x, const Y &, const Y &output_gradient,
            X &input_gradient) const {
    const std::size_t count = ten::details::gradient_size(x);

    for (std::size_t i = 0; i < count; ++i) {
      const auto derivative =
          output_value_type{2} * ten::details::gradient_element(x, i);

      ten::details::add_gradient(
          input_gradient, i,
          ten::details::gradient_element(output_gradient, i) * derivative);
    }
  }
};

// Absolute value
template <class X, class Y>
  requires(((ten::is_tensor_v<X> || ten::is_column_v<X> || ten::is_row_v<X>) &&
            ten::is_tensor_v<Y>) ||
           (ten::is_scalar_v<X> && ten::is_scalar_v<Y>))
struct abs : func {
  using value_type = typename X::value_type;
  using output_value_type = typename Y::value_type;
  using output_type = Y;

  static constexpr std::string name() { return "abs"; }

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) {
    if constexpr (ten::is_scalar_v<X>) {
      if (!y)
        y = std::make_shared<Y>(x->requires_grad());

      y->value() = std::abs(x->value());
    } else {
      if (!y) {
        y = std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
      }

      for (std::size_t i = 0; i < x->size(); ++i) {
        (*y)[i] = std::abs((*x)[i]);
      }
    }
  }

  // Real-valued subgradient:
  //   +1 if x > 0
  //   -1 if x < 0
  //    0 if x = 0
  //
  // For complex inputs, use x / |x| away from zero.
  void grad(const X &x, const Y &, const Y &output_gradient,
            X &input_gradient) const {
    const std::size_t count = ten::details::gradient_size(x);

    for (std::size_t i = 0; i < count; ++i) {
      const auto &input = ten::details::gradient_element(x, i);

      output_value_type derivative{};

      if constexpr (ten::is_complex<value_type>::value) {
        const auto magnitude = std::abs(input);

        if (magnitude != decltype(magnitude){}) {
          derivative = input / magnitude;
        }
      } else {
        if (input > value_type{})
          derivative = output_value_type{1};
        else if (input < value_type{})
          derivative = output_value_type{-1};
      }

      ten::details::add_gradient(
          input_gradient, i,
          ten::details::gradient_element(output_gradient, i) * derivative);
    }
  }
};

// Power
template <class X, class Y>
  requires(((ten::is_tensor_v<X> || ten::is_column_v<X> || ten::is_row_v<X>) &&
            ten::is_tensor_v<Y>) ||
           (ten::is_scalar_v<X> && ten::is_scalar_v<Y>))
struct pow : func {
  using value_type = typename X::value_type;
  using output_value_type = typename Y::value_type;
  using output_type = Y;

private:
  value_type _n;

public:
  static constexpr std::string name() { return "pow"; }

  explicit pow(value_type n) : _n(n) {}

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) const {
    if constexpr (ten::is_scalar_v<X>) {
      if (!y)
        y = std::make_shared<Y>(x->requires_grad());

      y->value() = std::pow(x->value(), _n);
    } else {
      if (!y) {
        y = std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
      }

      for (std::size_t i = 0; i < x->size(); ++i) {
        (*y)[i] = std::pow((*x)[i], _n);
      }
    }
  }

  // d(x^n) = n*x^(n-1)
  void grad(const X &x, const Y &, const Y &output_gradient,
            X &input_gradient) const {
    const std::size_t count = ten::details::gradient_size(x);

    for (std::size_t i = 0; i < count; ++i) {
      const auto &input = ten::details::gradient_element(x, i);

      const auto derivative = static_cast<output_value_type>(_n) *
                              std::pow(input, _n - value_type{1});

      ten::details::add_gradient(
          input_gradient, i,
          ten::details::gradient_element(output_gradient, i) * derivative);
    }
  }
};

/// Minimum
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_scalar<Y>::value)
struct min : func {
  static constexpr std::string name() { return std::string("min"); }

  using output_type = Y;

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) {
    if (!y) {
      y = std::make_shared<Y>(x->requires_grad());
    }
    using type = typename X::value_type;
    type res = (*x.get())[0];
    for (size_t i = 1; i < x->size(); i++) {
      res = std::min((*x.get())[i], res);
    }
    y->value() = res;
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    if (x.size() == 0)
      return;

    std::size_t index = 0;
    for (std::size_t i = 1; i < x.size(); ++i) {
      if (x[i] < x[index]) {
        index = i;
      }
    }

    input_gradient[index] += output_gradient.value();
  }
};

/// Maximum
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_scalar<Y>::value)
struct max : func {
  static constexpr std::string name() { return std::string("max"); }

  using output_type = Y;

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) {
    if (!y) {
      y = std::make_shared<Y>(x->requires_grad());
    }
    using type = typename Y::value_type;
    type res = (*x.get())[0];
    for (size_t i = 1; i < x->size(); i++) {
      res = std::max(static_cast<type>((*x.get())[i]), res);
    }
    y->value() = res;
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    if (x.size() == 0)
      return;

    std::size_t index = 0;
    for (std::size_t i = 1; i < x.size(); ++i) {
      if (x[i] > x[index]) {
        index = i;
      }
    }

    input_gradient[index] += output_gradient.value();
  }
};

/// Mean
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_scalar<Y>::value)
struct mean : func {
  static constexpr std::string name() { return std::string("mean"); }

  using output_type = Y;

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) {
    if (!y) {
      y = std::make_shared<Y>(x->requires_grad());
    }
    using type = typename Y::value_type;
    type res = type(0);
    for (size_t i = 0; i < x->size(); i++) {
      res += static_cast<type>((*x.get())[i]);
    }
    y->value() = res / x->size();
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    using value_type = typename Input::value_type;
    const value_type contribution =
        static_cast<value_type>(output_gradient.value()) /
        static_cast<value_type>(x.size());

    for (std::size_t i = 0; i < x.size(); ++i) {
      input_gradient[i] += contribution;
    }
  }
};

namespace details {

/// Mean
template <typename T> T mean(const ten::tensor<T> &x) {
  T m = x[0];
  for (std::size_t i = 1; i < x.size(); i++) {
    m += x[i];
  }
  return m / x.size();
}

/// Sum along an arbitrary axis.
template <class X, class Y> bool sum_axis(const X &x, Y &y, std::size_t axis) {
  const std::size_t rank = x.rank();

  if (rank == 0 || axis >= rank) {
    std::cerr << "sum_axis: invalid axis.\n";
    return false;
  }

  const std::size_t axis_size = x.dim(axis);

  std::size_t outer = 1;
  std::size_t inner = 1;

  if (x.storage_order() == ten::storage_order::row_major) {
    for (std::size_t i = 0; i < axis; ++i)
      outer *= x.dim(i);
    for (std::size_t i = axis + 1; i < rank; ++i)
      inner *= x.dim(i);
  } else {
    for (std::size_t i = 0; i < axis; ++i)
      inner *= x.dim(i);
    for (std::size_t i = axis + 1; i < rank; ++i)
      outer *= x.dim(i);
  }

  const std::size_t output_size = outer * inner;

  if (y.size() != output_size) {
    std::cerr << "sum_axis: incompatible output size.\n";
    return false;
  }
  for (std::size_t i = 0; i < y.size(); ++i)
    y[i] = typename Y::value_type{};
  if (axis_size == 0)
    return true;

  if (x.storage_order() == ten::storage_order::row_major) {
    for (std::size_t o = 0; o < outer; ++o) {
      for (std::size_t i = 0; i < inner; ++i) {
        const std::size_t output_index = o * inner + i;
        for (std::size_t a = 0; a < axis_size; ++a) {
          const std::size_t input_index = (o * axis_size + a) * inner + i;
          y[output_index] += x[input_index];
        }
      }
    }
  } else {
    for (std::size_t o = 0; o < outer; ++o) {
      for (std::size_t i = 0; i < inner; ++i) {
        const std::size_t output_index = i + inner * o;
        for (std::size_t a = 0; a < axis_size; ++a) {
          const std::size_t input_index = i + inner * (a + axis_size * o);
          y[output_index] += x[input_index];
        }
      }
    }
  }

  return true;
}
} // namespace details

/// Sum along an arbitrary axis.
template <class X, class Y>
  requires(
      (::ten::is_tensor_v<X> || ::ten::is_column_v<X> || ::ten::is_row_v<X>) &&
      ::ten::is_tensor_v<Y>)
struct sum_axis : func {
private:
  std::size_t _axis;

public:
  using value_type = typename X::value_type;
  using output_type = Y;

  static constexpr std::string name() { return std::string("sum_axis"); }

  explicit sum_axis(std::size_t axis) : _axis(axis) {}

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) {
    if (x->rank() == 0 || _axis >= x->rank()) {
      std::cerr << "sum_axis: invalid axis.\n";
      return;
    }

    std::size_t output_size = 1;

    for (std::size_t i = 0; i < x->rank(); ++i) {
      if (i != _axis)
        output_size *= x->dim(i);
    }

    const std::vector<std::size_t> shape = {output_size};

    if (!y) {
      y = std::make_shared<Y>(shape, ten::storage_format::dense,
                              x->requires_grad(), x->storage_order());
    }

    details::sum_axis(*x, *y, _axis);
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {

    const std::size_t rank = x.rank();

    if (rank == 0 || _axis >= rank)
      return;

    const std::size_t axis_size = x.dim(_axis);

    std::size_t outer = 1;
    std::size_t inner = 1;

    if (x.storage_order() == ten::storage_order::row_major) {
      for (std::size_t i = 0; i < _axis; ++i)
        outer *= x.dim(i);
      for (std::size_t i = _axis + 1; i < rank; ++i)
        inner *= x.dim(i);
    } else {
      for (std::size_t i = 0; i < _axis; ++i)
        inner *= x.dim(i);
      for (std::size_t i = _axis + 1; i < rank; ++i)
        outer *= x.dim(i);
    }

    if (x.storage_order() == ten::storage_order::row_major) {
      for (std::size_t o = 0; o < outer; ++o) {
        for (std::size_t a = 0; a < axis_size; ++a) {
          for (std::size_t i = 0; i < inner; ++i) {
            const std::size_t input_index = (o * axis_size + a) * inner + i;
            const std::size_t output_index = o * inner + i;
            input_gradient[input_index] += output_gradient[output_index];
          }
        }
      }
    } else {
      for (std::size_t o = 0; o < outer; ++o) {
        for (std::size_t a = 0; a < axis_size; ++a) {
          for (std::size_t i = 0; i < inner; ++i) {
            const std::size_t input_index = i + inner * (a + axis_size * o);
            const std::size_t output_index = i + inner * o;
            input_gradient[input_index] += output_gradient[output_index];
          }
        }
      }
    }
  }
};

/// Mean along an arbitrary axis.
template <class X, class Y>
  requires(
      (::ten::is_tensor_v<X> || ::ten::is_column_v<X> || ::ten::is_row_v<X>) &&
      ::ten::is_tensor_v<Y>)
struct mean_axis : func {
private:
  std::size_t _axis;

public:
  using value_type = typename X::value_type;
  using output_type = Y;

  static constexpr std::string name() { return std::string("mean_axis"); }

  explicit mean_axis(std::size_t axis) : _axis(axis) {}

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) {
    if (x->rank() == 0 || _axis >= x->rank()) {
      std::cerr << "mean_axis: invalid axis.\n";
      return;
    }

    const std::size_t axis_size = x->dim(_axis);
    std::size_t output_size = 1;
    for (std::size_t i = 0; i < x->rank(); ++i) {
      if (i != _axis)
        output_size *= x->dim(i);
    }
    const std::vector<std::size_t> shape = {output_size};

    if (!y) {
      y = std::make_shared<Y>(shape, ten::storage_format::dense,
                              x->requires_grad(), x->storage_order());
    }

    if (!details::sum_axis(*x, *y, _axis))
      return;

    if (axis_size == 0) {
      std::cerr << "mean_axis: cannot average an empty axis.\n";
      return;
    }
    using output_value_type = typename Y::value_type;
    for (std::size_t i = 0; i < y->size(); ++i)
      (*y)[i] /= static_cast<output_value_type>(axis_size);
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    const std::size_t rank = x.rank();
    if (rank == 0 || _axis >= rank)
      return;
    const std::size_t axis_size = x.dim(_axis);
    if (axis_size == 0)
      return;
    std::size_t outer = 1;
    std::size_t inner = 1;
    if (x.storage_order() == ten::storage_order::row_major) {
      for (std::size_t i = 0; i < _axis; ++i)
        outer *= x.dim(i);
      for (std::size_t i = _axis + 1; i < rank; ++i)
        inner *= x.dim(i);
    } else {
      for (std::size_t i = 0; i < _axis; ++i)
        inner *= x.dim(i);
      for (std::size_t i = _axis + 1; i < rank; ++i)
        outer *= x.dim(i);
    }

    using gradient_value_type = typename InputGradient::value_type;

    const gradient_value_type divisor =
        static_cast<gradient_value_type>(axis_size);

    if (x.storage_order() == ten::storage_order::row_major) {
      for (std::size_t o = 0; o < outer; ++o) {
        for (std::size_t a = 0; a < axis_size; ++a) {
          for (std::size_t i = 0; i < inner; ++i) {
            const std::size_t input_index = (o * axis_size + a) * inner + i;
            const std::size_t output_index = o * inner + i;
            input_gradient[input_index] +=
                output_gradient[output_index] / divisor;
          }
        }
      }
    } else {
      for (std::size_t o = 0; o < outer; ++o) {
        for (std::size_t a = 0; a < axis_size; ++a) {
          for (std::size_t i = 0; i < inner; ++i) {
            const std::size_t input_index = i + inner * (a + axis_size * o);
            const std::size_t output_index = i + inner * o;
            input_gradient[input_index] +=
                output_gradient[output_index] / divisor;
          }
        }
      }
    }
  }
};

/// Sum
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_scalar<Y>::value)
struct sum : func {
  static constexpr std::string name() { return std::string("sum"); }

  using output_type = Y;

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) {
    if (!y) {
      y = std::make_shared<Y>(x->requires_grad());
    }
    using type = typename Y::value_type;
    type res = type(0);
    for (size_t i = 0; i < x->size(); i++) {
      res += static_cast<type>((*x.get())[i]);
    }
    y->value() = res;
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    for (std::size_t i = 0; i < x.size(); ++i) {
      input_gradient[i] += output_gradient.value();
    }
  }
};

/// Cumulative sum
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_tensor<Y>::value)
struct cum_sum : func {
  static constexpr std::string name() { return std::string("cum_sum"); }

  using output_type = Y;

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) {
    if (!y) {
      y = std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                              x->storage_order());
    }
    using type = typename Y::value_type;
    auto yarr = *(y.get());
    auto xarr = *(x.get());
    yarr[0] = static_cast<type>(xarr[0]);
    for (size_t i = 1; i < x->size(); i++) {
      yarr[i] = static_cast<type>(xarr[i]) + yarr[i - 1];
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    using value_type = typename Input::value_type;

    value_type accumulated{};

    for (std::size_t i = x.size(); i > 0; --i) {
      accumulated += output_gradient[i - 1];
      input_gradient[i - 1] += accumulated;
    }
  }
};

/// Prod
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_scalar<Y>::value)
struct prod : func {
  static constexpr std::string name() { return std::string("prod"); }

  using output_type = Y;

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) {
    if (!y) {
      y = std::make_shared<Y>(x->requires_grad());
    }
    using type = typename Y::value_type;
    type res = type(1);
    for (size_t i = 0; i < x->size(); i++) {
      res *= static_cast<type>((*x.get())[i]);
    }
    y->value() = res;
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    using value_type = typename Input::value_type;

    const std::size_t n = x.size();
    tensor<value_type> prefix({n + 1});
    prefix.fill(value_type{1});
    tensor<value_type> suffix({n + 1});
    suffix.fill(value_type{1});

    for (std::size_t i = 0; i < n; ++i) {
      prefix[i + 1] = prefix[i] * x[i];
    }
    for (std::size_t i = n; i > 0; --i) {
      suffix[i - 1] = x[i - 1] * suffix[i];
    }
    const auto seed = output_gradient.value();
    for (std::size_t i = 0; i < n; ++i) {
      input_gradient[i] += seed * prefix[i] * suffix[i + 1];
    }
  }
};

/// Std
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_scalar<Y>::value)
struct stddev : func {
private:
  bool _biased;

public:
  static constexpr ::std::string name() { return ::std::string("stddev"); }

  using output_type = Y;

  stddev(bool biased) : _biased(biased) {}

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    if (!y) {
      y = ::std::make_shared<Y>(x->requires_grad());
    }
    using T = typename Y::value_type;
    T m = details::mean(*x.get());
    y->value() = T(0);
    for (size_t i = 0; i < x->size(); i++) {
      T diff = (*x.get())[i] - m;
      y->value() += diff * diff;
    }
    if (_biased) {
      y->value() = ::std::sqrt(y->value() / x->size());
    } else {
      y->value() = ::std::sqrt(y->value() / (x->size() - 1));
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &y,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    using value_type = typename Input::value_type;

    const std::size_t n = x.size();
    if (n == 0 || (!_biased && n <= 1)) {
      return;
    }
    const value_type standard_deviation = y.value();
    if (standard_deviation == value_type{}) {
      return;
    }
    value_type mean{};
    for (std::size_t i = 0; i < n; ++i) {
      mean += x[i];
    }
    mean /= static_cast<value_type>(n);
    const auto divisor = static_cast<value_type>(_biased ? n : n - 1);
    const auto seed = output_gradient.value();
    for (std::size_t i = 0; i < n; ++i) {
      input_gradient[i] +=
          seed * (x[i] - mean) / (divisor * standard_deviation);
    }
  }
};

/// Variance
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_scalar<Y>::value)
struct var : func {
private:
  bool _biased;

public:
  static constexpr ::std::string name() { return ::std::string("var"); }

  using output_type = Y;

  var(bool biased) : _biased(biased) {}

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    if (!y) {
      y = ::std::make_shared<Y>(x->requires_grad());
    }
    using T = typename Y::value_type;
    T m = details::mean(*x.get());
    y->value() = T(0);
    for (size_t i = 0; i < x->size(); i++) {
      T diff = (*x.get())[i] - m;
      y->value() += diff * diff;
    }
    if (_biased) {
      y->value() = y->value() / x->size();
    } else {
      y->value() = y->value() / (x->size() - 1);
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    using value_type = typename Input::value_type;
    const std::size_t n = x.size();
    if (n == 0 || (!_biased && n <= 1)) {
      return;
    }
    value_type mean{};
    for (std::size_t i = 0; i < n; ++i) {
      mean += x[i];
    }
    mean /= static_cast<value_type>(n);
    const auto divisor = static_cast<value_type>(_biased ? n : n - 1);
    const auto seed = output_gradient.value();
    for (std::size_t i = 0; i < n; ++i) {
      input_gradient[i] += seed * value_type{2} * (x[i] - mean) / divisor;
    }
  }
};

/// Argmin
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_scalar<Y>::value)
struct argmin : func {
  static constexpr ::std::string name() { return ::std::string("argmin"); }

  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    if (!y) {
      y = ::std::make_shared<Y>(x->requires_grad());
    }
    using type = typename Y::value_type;
    ::std::size_t arg = 0;
    type min = (*x.get())[0];
    for (::std::size_t i = 1; i < x->size(); i++) {
      if ((*x.get())[i] < min) {
        min = (*x.get())[i];
        arg = i;
      }
    }
    y->value() = arg;
  }
};

/// Argmax
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_scalar<Y>::value)
struct argmax : func {
  static constexpr ::std::string name() { return ::std::string("argmax"); }

  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    if (!y) {
      y = ::std::make_shared<Y>(x->requires_grad());
    }
    using type = typename Y::value_type;
    ::std::size_t arg = 0;
    type max = (*x.get())[0];
    for (::std::size_t i = 1; i < x->size(); i++) {
      if ((*x.get())[i] > max) {
        max = (*x.get())[i];
        arg = i;
      }
    }
    y->value() = arg;
  }
};

/// Sine
template <class X, class Y>
  requires(((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
             ::ten::is_row<X>::value) &&
            ::ten::is_tensor<Y>::value) ||
           (::ten::is_scalar_v<X> && ::ten::is_scalar_v<Y>))
struct sin : func {
  static constexpr ::std::string name() { return ::std::string("sin"); }

  using output_type = Y;
  using value_type = X::value_type;
  using output_value_type = Y::value_type;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    using type = typename Y::value_type;
    if constexpr (::ten::is_scalar_v<Y>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->requires_grad());
      }
      y->value() = ::std::sin(x->value());
    }
    if constexpr (::ten::is_tensor_v<Y>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                  x->storage_order());
      }
      for (size_t i = 0; i < x->size(); i++) {
        (*y.get())[i] = ::std::sin(static_cast<type>((*x.get())[i]));
      }
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    if constexpr (ten::is_scalar_v<Input>) {
      input_gradient.value() += std::cos(x.value()) * output_gradient.value();
    } else {
      for (std::size_t i = 0; i < x.size(); ++i) {
        input_gradient[i] += std::cos(x[i]) * output_gradient[i];
      }
    }
  }
};

/// asin
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_tensor<Y>::value)
struct asin : func {
  static constexpr ::std::string name() { return ::std::string("asin"); }

  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    if (!y) {
      y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
    }
    using type = typename Y::value_type;
    for (size_t i = 0; i < x->size(); i++) {
      (*y.get())[i] = ::std::asin(static_cast<type>((*x.get())[i]));
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto derivative = 1 / std::sqrt(1 - x[i] * x[i]);
      input_gradient[i] += derivative * output_gradient[i];
    }
  }
};

/// Sinh
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_tensor<Y>::value)
struct sinh : func {
  static constexpr ::std::string name() { return ::std::string("sinh"); }

  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    if (!y) {
      y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
    }
    using type = typename Y::value_type;
    for (size_t i = 0; i < x->size(); i++) {
      (*y.get())[i] = ::std::sinh(static_cast<type>((*x.get())[i]));
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    for (std::size_t i = 0; i < x.size(); ++i) {
      input_gradient[i] += std::cosh(x[i]) * output_gradient[i];
    }
  }
};

/// Cosine
template <class X, class Y>
  requires(((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
             ::ten::is_row<X>::value) &&
            ::ten::is_tensor<Y>::value) ||
           (::ten::is_scalar_v<X> && ::ten::is_scalar_v<Y>))
struct cos : func {
  static constexpr ::std::string name() { return ::std::string("cos"); }

  using value_type = X::value_type;
  using output_value_type = Y::value_type;
  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    if constexpr (::ten::is_scalar_v<Y>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->requires_grad());
      }
      y->value() = ::std::cos(x->value());
    }
    if constexpr (::ten::is_tensor_v<Y>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                  x->storage_order());
      }
      for (size_t i = 0; i < x->size(); i++) {
        (*y.get())[i] =
            ::std::cos(static_cast<output_value_type>((*x.get())[i]));
      }
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    if constexpr (ten::is_scalar_v<Input>) {
      input_gradient.value() -= std::sin(x.value()) * output_gradient.value();
    } else {
      for (std::size_t i = 0; i < x.size(); ++i) {
        input_gradient[i] -= std::sin(x[i]) * output_gradient[i];
      }
    }
  }
};

/// acos
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_tensor<Y>::value)
struct acos : func {
  static constexpr ::std::string name() { return ::std::string("acos"); }

  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    if (!y) {
      y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
    }
    using type = typename Y::value_type;
    for (size_t i = 0; i < x->size(); i++) {
      (*y.get())[i] = ::std::acos(static_cast<type>((*x.get())[i]));
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto derivative = -1 / std::sqrt(1 - x[i] * x[i]);
      input_gradient[i] += derivative * output_gradient[i];
    }
  }
};

/// cosh
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_tensor<Y>::value)
struct cosh : func {
  static constexpr ::std::string name() { return ::std::string("cosh"); }

  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    if (!y) {
      y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
    }
    using type = typename Y::value_type;
    for (size_t i = 0; i < x->size(); i++) {
      (*y.get())[i] = ::std::cosh(static_cast<type>((*x.get())[i]));
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    for (std::size_t i = 0; i < x.size(); ++i) {
      input_gradient[i] += std::sinh(x[i]) * output_gradient[i];
    }
  }
};

/// Tangent
template <class X, class Y>
  requires(((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
             ::ten::is_row<X>::value) &&
            ::ten::is_tensor<Y>::value) ||
           (::ten::is_scalar_v<X> && ::ten::is_scalar_v<Y>))
struct tan : func {
  static constexpr ::std::string name() { return ::std::string("tan"); }

  using value_type = X::value_type;
  using output_value_type = Y::value_type;
  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    if constexpr (::ten::is_scalar_v<Y>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->requires_grad());
      }
      y->value() = ::std::tan(x->value());
    }
    if constexpr (::ten::is_tensor_v<Y>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                  x->storage_order());
      }
      for (size_t i = 0; i < x->size(); i++) {
        (*y.get())[i] =
            ::std::tan(static_cast<output_value_type>((*x.get())[i]));
      }
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    if constexpr (ten::is_scalar_v<Input>) {
      const auto t = std::tan(x.value());
      input_gradient.value() += (1 + t * t) * output_gradient.value();
    } else {
      for (std::size_t i = 0; i < x.size(); ++i) {
        const auto t = std::tan(x[i]);
        input_gradient[i] += (1 + t * t) * output_gradient[i];
      }
    }
  }
};

template <class X, class Y>
  requires(((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
             ::ten::is_row<X>::value) &&
            ::ten::is_tensor<Y>::value) ||
           (::ten::is_scalar_v<X> && ::ten::is_scalar_v<Y>))
struct atan : func {
  static constexpr ::std::string name() { return ::std::string("atan"); }

  using value_type = X::value_type;
  using output_value_type = Y::value_type;
  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    using type = typename Y::value_type;
    if constexpr (::ten::is_scalar_v<X>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->requires_grad());
      }
      y->value() = ::std::atan(static_cast<type>(x->value()));
    }
    if constexpr (::ten::is_tensor_v<Y>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                  x->storage_order());
      }
      for (size_t i = 0; i < x->size(); i++) {
        (*y.get())[i] = ::std::atan(static_cast<type>((*x.get())[i]));
      }
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    if constexpr (ten::is_scalar_v<Input>) {
      const auto derivative = 1 / (1 + x.value() * x.value());
      input_gradient.value() += derivative * output_gradient.value();
    } else {
      for (std::size_t i = 0; i < x.size(); ++i) {
        const auto derivative = 1 / (1 + x[i] * x[i]);
        input_gradient[i] += derivative * output_gradient[i];
      }
    }
  }
};

template <class X, class Y>
  requires(((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
             ::ten::is_row<X>::value) &&
            ::ten::is_tensor<Y>::value) ||
           (::ten::is_scalar_v<X> && ::ten::is_scalar_v<Y>))
struct tanh : func {
  static constexpr ::std::string name() { return ::std::string("tanh"); }

  using value_type = X::value_type;
  using output_value_type = Y::value_type;
  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    using type = typename Y::value_type;
    if constexpr (::ten::is_scalar_v<X>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->requires_grad());
      }
      y->value() = ::std::tanh(x->value());
    }
    if constexpr (::ten::is_tensor_v<Y>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                  x->storage_order());
      }
      for (size_t i = 0; i < x->size(); i++) {
        (*y.get())[i] = ::std::tanh(static_cast<type>((*x.get())[i]));
      }
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    if constexpr (ten::is_scalar_v<Input>) {
      const auto t = std::tanh(x.value());
      input_gradient.value() += (1 - t * t) * output_gradient.value();
    } else {
      for (std::size_t i = 0; i < x.size(); ++i) {
        const auto t = std::tanh(x[i]);
        input_gradient[i] += (1 - t * t) * output_gradient[i];
      }
    }
  }
};

/// Exponential
template <class X, class Y>
  requires(((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
             ::ten::is_row<X>::value) &&
            ::ten::is_tensor<Y>::value) ||
           (::ten::is_scalar_v<X> && ::ten::is_scalar_v<Y>))
struct exp : func {
  static constexpr ::std::string name() { return ::std::string("exp"); }

  using value_type = X::value_type;
  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    using type = typename Y::value_type;
    if constexpr (::ten::is_scalar_v<X>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->requires_grad());
      }
      y->value() = ::std::exp(x->value());
    }
    if constexpr (::ten::is_tensor_v<Y>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                  x->storage_order());
      }
      for (size_t i = 0; i < x->size(); i++) {
        (*y.get())[i] = ::std::exp(static_cast<type>((*x.get())[i]));
      }
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &y,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    if constexpr (ten::is_scalar_v<Input>) {
      input_gradient.value() += output_gradient.value() * y.value();
    } else {
      for (std::size_t i = 0; i < x.size(); ++i) {
        input_gradient[i] += output_gradient[i] * y[i];
      }
    }
  }
};

/// Natural logarithm
template <class X, class Y>
  requires(((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
             ::ten::is_row<X>::value) &&
            ::ten::is_tensor<Y>::value) ||
           (::ten::is_scalar_v<X> && ::ten::is_scalar_v<Y>))
struct log : func {
  static constexpr ::std::string name() { return ::std::string("log"); }

  using value_type = X::value_type;
  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    using type = typename Y::value_type;
    if constexpr (::ten::is_scalar_v<X>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->requires_grad());
      }
      y->value() = ::std::log(x->value());
    }
    if constexpr (::ten::is_tensor_v<Y>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                  x->storage_order());
      }
      for (size_t i = 0; i < x->size(); i++) {
        (*y.get())[i] = ::std::log(static_cast<type>((*x.get())[i]));
      }
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    if constexpr (ten::is_scalar_v<Input>) {
      input_gradient.value() += output_gradient.value() / x.value();
    } else {
      for (std::size_t i = 0; i < x.size(); ++i) {
        input_gradient[i] += output_gradient[i] / x[i];
      }
    }
  }
};

/// Logarithm
template <class X, class Y>
  requires(((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
             ::ten::is_row<X>::value) &&
            ::ten::is_tensor<Y>::value) ||
           (::ten::is_scalar_v<X> && ::ten::is_scalar_v<Y>))
struct log10 : func {
  static constexpr ::std::string name() { return ::std::string("log10"); }
  using value_type = X::value_type;
  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    using type = typename Y::value_type;
    if constexpr (::ten::is_scalar_v<X>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->requires_grad());
      }
      y->value() = ::std::log10(x->value());
    }
    if constexpr (::ten::is_tensor_v<Y>) {
      if (!y) {
        y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                  x->storage_order());
      }
      for (size_t i = 0; i < x->size(); i++) {
        (*y.get())[i] = ::std::log10(static_cast<type>((*x.get())[i]));
      }
    }
  }

  template <class Input, class Output, class OutputGradient,
            class InputGradient>
  void grad(const Input &x, const Output &,
            const OutputGradient &output_gradient,
            InputGradient &input_gradient) const {
    constexpr auto ln10 =
        static_cast<typename Input::value_type>(2.302585092994045684);

    if constexpr (ten::is_scalar_v<Input>) {
      input_gradient.value() += output_gradient.value() / (x.value() * ln10);
    } else {
      for (std::size_t i = 0; i < x.size(); ++i) {
        input_gradient[i] += output_gradient[i] / (x[i] * ln10);
      }
    }
  }
};

/// Floor
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_tensor<Y>::value)
struct floor : func {
  static constexpr ::std::string name() { return ::std::string("floor"); }

  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    if (!y) {
      y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
    }
    using type = typename Y::value_type;
    for (size_t i = 0; i < x->size(); i++) {
      (*y.get())[i] = ::std::floor(static_cast<type>((*x.get())[i]));
    }
  }
};

/// Ceil
template <class X, class Y>
  requires(
      (::ten::is_tensor_v<X> || ::ten::is_column_v<X> || ::ten::is_row_v<X>) &&
      ::ten::is_tensor_v<Y>)
struct ceil : func {
  static constexpr ::std::string name() { return ::std::string("ceil"); }

  using output_type = Y;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    if (!y) {
      y = ::std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
    }
    using type = typename Y::value_type;
    for (size_t i = 0; i < x->size(); i++) {
      (*y.get())[i] = ::std::ceil(static_cast<type>((*x.get())[i]));
    }
  }
};

////////////////////////////////////////////////////////////////////////////////
// Binary functions (Add, Sub, Mul and Div)

/// Elementwise binary operations with NumPy-style broadcasting.
template <::ten::binary_operation Kind> struct binary_func {

  template <class X, class Y, class Z> struct func : ::ten::functional::func {

    using output_type = Z;
    using value_type = typename Z::value_type;

    static constexpr ::std::string name() {
      if constexpr (Kind == ::ten::binary_operation::add)
        return "add";
      else if constexpr (Kind == ::ten::binary_operation::sub)
        return "sub";
      else if constexpr (Kind == ::ten::binary_operation::mul)
        return "mul";
      else
        return "div";
    }

    void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y,
              std::shared_ptr<Z> &z) {
      if (!x->is_dense() || !y->is_dense()) {
        ::std::cerr << "binary_func: tensor storage must be dense.\n";
        return;
      }

      if (x->storage_order() != y->storage_order()) {
        ::std::cerr << "binary_func: different storage orders.\n";
        return;
      }

      const auto shape =
          ::ten::details::broadcast_shape(x->shape(), y->shape());

      if (!shape) {
        ::std::cerr << "binary_func: incompatible tensor shapes.\n";
        return;
      }

      auto broadcasted_x = ::ten::broadcast_to(*x, *shape);
      auto broadcasted_y = ::ten::broadcast_to(*y, *shape);

      if (!broadcasted_x || !broadcasted_y)
        return;

      if (!z) {
        z = ::std::make_shared<Z>(*shape, ::ten::storage_format::dense,
                                  x->requires_grad() || y->requires_grad(),
                                  x->storage_order());
      }

      ::ten::kernels::binary_ops<Kind>(*broadcasted_x, *broadcasted_y, *z);
    }

    // Gradient with respect to the left operand
    template <class Left, class Right, class Output, class OutputGradient,
              class InputGradient>
    void grad_left(const Left &left, const Right &right, const Output &output,
                   const OutputGradient &output_gradient,
                   InputGradient &left_gradient) const {

      const auto broadcasted_right = ::ten::broadcast_to(right, output.shape());

      if (!broadcasted_right)
        return;

      ::ten::tensor<value_type> contribution(output.shape(), false,
                                             output.storage_order());

      for (std::size_t i = 0; i < output.size(); ++i) {
        const value_type gradient = static_cast<value_type>(output_gradient[i]);

        if constexpr (Kind == ::ten::binary_operation::add ||
                      Kind == ::ten::binary_operation::sub) {
          contribution[i] = gradient;

        } else if constexpr (Kind == ::ten::binary_operation::mul) {
          contribution[i] =
              gradient * static_cast<value_type>((*broadcasted_right)[i]);

        } else if constexpr (Kind == ::ten::binary_operation::div) {
          contribution[i] =
              gradient / static_cast<value_type>((*broadcasted_right)[i]);
        }
      }

      const auto reduced =
          ::ten::details::sum_to_shape(contribution, left.shape());

      if (!reduced)
        return;

      for (std::size_t i = 0; i < left_gradient.size(); ++i)
        left_gradient[i] += (*reduced)[i];
    }

    // Gradient with respect to the right operand
    template <class Left, class Right, class Output, class OutputGradient,
              class InputGradient>
    void grad_right(const Left &left, const Right &right, const Output &output,
                    const OutputGradient &output_gradient,
                    InputGradient &right_gradient) const {

      const auto broadcasted_left = ::ten::broadcast_to(left, output.shape());

      const auto broadcasted_right = ::ten::broadcast_to(right, output.shape());

      if (!broadcasted_left || !broadcasted_right)
        return;

      ::ten::tensor<value_type> contribution(output.shape(), false,
                                             output.storage_order());

      for (std::size_t i = 0; i < output.size(); ++i) {
        const value_type gradient = static_cast<value_type>(output_gradient[i]);

        const value_type left_value =
            static_cast<value_type>((*broadcasted_left)[i]);

        const value_type right_value =
            static_cast<value_type>((*broadcasted_right)[i]);

        if constexpr (Kind == ::ten::binary_operation::add) {
          contribution[i] = gradient;

        } else if constexpr (Kind == ::ten::binary_operation::sub) {
          contribution[i] = -gradient;

        } else if constexpr (Kind == ::ten::binary_operation::mul) {
          contribution[i] = gradient * left_value;

        } else if constexpr (Kind == ::ten::binary_operation::div) {
          contribution[i] =
              -gradient * left_value / (right_value * right_value);
        }
      }

      const auto reduced =
          ::ten::details::sum_to_shape(contribution, right.shape());

      if (!reduced)
        return;

      for (std::size_t i = 0; i < right_gradient.size(); ++i)
        right_gradient[i] += (*reduced)[i];
    }
  };
};

/// Binary function with scalar
template <::ten::binary_operation Kind> struct scalar_left_binary_func {

  template <Scalar X, class Y, class Z> struct func : ::ten::functional::func {
    static constexpr ::std::string name() {
      if constexpr (Kind == ::ten::binary_operation::add) {
        return ::std::string("add");
      }
      if constexpr (Kind == ::ten::binary_operation::sub) {
        return ::std::string("sub");
      }
      if constexpr (Kind == ::ten::binary_operation::mul) {
        return ::std::string("mul");
      }
      if constexpr (Kind == ::ten::binary_operation::div) {
        return ::std::string("div");
      }
    }

    using output_type = Z;

    void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y,
              ::std::shared_ptr<Z> &z) {
      if (!z) {
        z = ::std::make_shared<Z>(y->shape(), y->format(),
                                  x->requires_grad() || y->requires_grad(),
                                  y->storage_order());
      }
      Z xarr(y->shape(), ten::storage_format::dense, false, y->storage_order());
      for (size_t i = 0; i < y->size(); i++) {
        xarr[i] = static_cast<typename Z::value_type>(x->value());
      }
      ::ten::kernels::binary_ops<Kind>(xarr, *y.get(), *z.get());
    }

    template <class Left, class Right, class Output, class OutputGradient,
              class InputGradient>
    void grad_left(const Left &left, const Right &right, const Output &,
                   const OutputGradient &output_gradient,
                   InputGradient &left_gradient) const {
      using value_type = typename Left::value_type;

      value_type contribution{};

      for (std::size_t i = 0; i < right.size(); ++i) {
        if constexpr (Kind == ten::binary_operation::add ||
                      Kind == ten::binary_operation::sub) {
          contribution += output_gradient[i];
        } else if constexpr (Kind == ten::binary_operation::mul) {
          contribution += output_gradient[i] * right[i];
        } else if constexpr (Kind == ten::binary_operation::div) {
          contribution += output_gradient[i] / right[i];
        }
      }

      left_gradient.value() += contribution;
    }

    template <class Left, class Right, class Output, class OutputGradient,
              class InputGradient>
    void grad_right(const Left &left, const Right &right, const Output &,
                    const OutputGradient &output_gradient,
                    InputGradient &right_gradient) const {
      for (std::size_t i = 0; i < right.size(); ++i) {
        if constexpr (Kind == ten::binary_operation::add) {
          right_gradient[i] += output_gradient[i];
        } else if constexpr (Kind == ten::binary_operation::sub) {
          right_gradient[i] -= output_gradient[i];
        } else if constexpr (Kind == ten::binary_operation::mul) {
          right_gradient[i] += output_gradient[i] * left.value();
        } else if constexpr (Kind == ten::binary_operation::div) {
          right_gradient[i] -=
              output_gradient[i] * left.value() / (right[i] * right[i]);
        }
      }
    }
  };
};

/// Binary function with scalar right type
template <::ten::binary_operation Kind> struct scalar_right_binary_func {

  template <class X, Scalar Y, class Z> struct func : ::ten::functional::func {
    static constexpr ::std::string name() {
      if constexpr (Kind == ::ten::binary_operation::add) {
        return ::std::string("add");
      }
      if constexpr (Kind == ::ten::binary_operation::sub) {
        return ::std::string("sub");
      }
      if constexpr (Kind == ::ten::binary_operation::mul) {
        return ::std::string("mul");
      }
      if constexpr (Kind == ::ten::binary_operation::div) {
        return ::std::string("div");
      }
    }

    using output_type = Z;

    void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y,
              ::std::shared_ptr<Z> &z) {
      if (!z) {
        z = ::std::make_shared<Z>(x->shape(), x->format(),
                                  x->requires_grad() || y->requires_grad(),
                                  x->storage_order());
      }
      Z yarr(x->shape(), ten::storage_format::dense, false, x->storage_order());
      for (size_t i = 0; i < x->size(); i++) {
        yarr[i] = static_cast<typename Z::value_type>(y->value());
      }
      ::ten::kernels::binary_ops<Kind>(*x.get(), yarr, *z.get());
    }

    template <class Left, class Right, class Output, class OutputGradient,
              class InputGradient>
    void grad_left(const Left &left, const Right &right, const Output &,
                   const OutputGradient &output_gradient,
                   InputGradient &left_gradient) const {
      for (std::size_t i = 0; i < left.size(); ++i) {
        if constexpr (Kind == ten::binary_operation::add ||
                      Kind == ten::binary_operation::sub) {
          left_gradient[i] += output_gradient[i];
        } else if constexpr (Kind == ten::binary_operation::mul) {
          left_gradient[i] += output_gradient[i] * right.value();
        } else if constexpr (Kind == ten::binary_operation::div) {
          left_gradient[i] += output_gradient[i] / right.value();
        }
      }
    }

    template <class Left, class Right, class Output, class OutputGradient,
              class InputGradient>
    void grad_right(const Left &left, const Right &right, const Output &,
                    const OutputGradient &output_gradient,
                    InputGradient &right_gradient) const {
      using value_type = typename Right::value_type;

      value_type contribution{};

      for (std::size_t i = 0; i < left.size(); ++i) {
        if constexpr (Kind == ten::binary_operation::add) {
          contribution += output_gradient[i];
        } else if constexpr (Kind == ten::binary_operation::sub) {
          contribution -= output_gradient[i];
        } else if constexpr (Kind == ten::binary_operation::mul) {
          contribution += output_gradient[i] * left[i];
        } else if constexpr (Kind == ten::binary_operation::div) {
          contribution -=
              output_gradient[i] * left[i] / (right.value() * right.value());
        }
      }

      right_gradient.value() += contribution;
    }
  };
};

/// Multiply
template <class A, class B, class C> struct mul : func {};

/// tensor * tensor
///
/// - Elementwise vector * vector
/// - Matrix * vector
/// - Matrix * matrix
/// - Elementwise tensor * tensor
template <Tensor X, Tensor Y, Tensor Z>
struct mul<X, Y, Z> : ::ten::functional::func {
  static constexpr ::std::string name() { return ::std::string("mul"); }

  using output_type = Z;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y,
            ::std::shared_ptr<Z> &z) {
    const ::std::size_t xrank = x->rank();
    const ::std::size_t yrank = y->rank();
    if (xrank == 1 && yrank == 1) {
      // Elementwise vector - vector multiplication
      if (x->size() != y->size()) {
        ::std::cerr << "ten::functional::mul, different vector shapes\n";
      } else if (!x->is_dense() || !y->is_dense()) {
        ::std::cerr << "ten::functional::mul, storage format must be dense.\n";
      } else if (x->storage_order() != y->storage_order()) {
        ::std::cerr << "ten::functional::mul, different storage order.\n";
      } else {
        if (!z) {
          z = ::std::make_shared<Z>(x->shape(), ten::storage_format::dense,
                                    x->requires_grad() || y->requires_grad(),
                                    x->storage_order());
        }
        ::ten::kernels::binary_ops<::ten::binary_operation::mul>(
            *x.get(), *y.get(), *z.get());
      }
    } else if (xrank == 2 && yrank == 2) {
      // Matrix - matrix multiplication
      std::size_t xdim = x->is_transposed() ? x->dim(0) : x->dim(1);
      std::size_t ydim = y->is_transposed() ? y->dim(1) : y->dim(0);
      if (xdim != ydim) {
        ::std::cerr
            << "ten::functional::mul - incompatibles input matrices shapes.\n";
      } else if (!x->is_dense() || !y->is_dense()) {
        ::std::cerr << "ten::functional::mul, storage format must be dense.\n";
      } else if (x->storage_order() != y->storage_order()) {
        ::std::cerr << "ten::functional::mul, different storage order.\n";
      } else {
        if (!z) {
          std::size_t zdim0 = x->is_transposed() ? x->dim(1) : x->dim(0);
          std::size_t zdim1 = y->is_transposed() ? y->dim(0) : y->dim(1);
          ::std::initializer_list<size_type> &&dims = {zdim0, zdim1};
          z = ::std::make_shared<Z>(
              ::std::move(dims), ten::storage_format::dense,
              x->requires_grad() || y->requires_grad(), x->storage_order());
        }
        if constexpr (ten::is_float<typename X::value_type>::value ||
                      ten::is_double<typename X::value_type>::value) {
          kernels::mul(*x.get(), *y.get(), *z.get());
        }
      }
    } else if (xrank == 2 && yrank == 1) {
      // Matrix - vector multiplication
      std::size_t xdim = x->is_transposed() ? x->dim(0) : x->dim(1);
      std::size_t otherdim = x->is_transposed() ? x->dim(1) : x->dim(0);
      if (xdim != y->size()) {
        ::std::cerr << "ten::functional::mul matrix vector incompatible input "
                       "shapes\n";
      } else if (!x->is_dense() || !y->is_dense()) {
        ::std::cerr << "ten::functional::mul, storage format must be dense.\n";
      } else if (x->storage_order() != y->storage_order()) {
        ::std::cerr << "ten::functional::mul, different storage order.\n";
      } else {
        if (!z) {
          ::std::initializer_list<size_type> &&dims = {otherdim};
          z = ::std::make_shared<Z>(
              ::std::move(dims), ten::storage_format::dense,
              x->requires_grad() || y->requires_grad(), x->storage_order());
        }
        if constexpr (ten::is_float<typename X::value_type>::value ||
                      ten::is_double<typename X::value_type>::value) {
          kernels::mul(*x.get(), *y.get(), *z.get());
        }
      }
    } else if (xrank == yrank) {
      if (!ten::details::same_shape(x->shape(), y->shape())) {
        ::std::cerr << "ten::functional::mul elementwise tensor multiplication "
                       "expects same tensor shape.\n";
      } else if (!x->is_dense() || !y->is_dense()) {
        ::std::cerr << "ten::functional::mul, storage format must be dense.\n";

      } else if (x->storage_order() != y->storage_order()) {
        ::std::cerr << "ten::functional::mul, different storage order.\n";
      } else {
        if (!z) {
          z = ::std::make_shared<Z>(x->shape(), ten::storage_format::dense,
                                    x->requires_grad() || y->requires_grad(),
                                    x->storage_order());
        }
        kernels::binary_ops<ten::binary_operation::mul>(*x.get(), *y.get(),
                                                        *z.get());
      }
    } else {
      ::std::cerr << "ten::functional::mul, multiplication not supported.\n";
    }
  }

  template <class OutputGradient, class InputGradient>
  void grad_left(const X &x, const Y &y, const Z &,
                 const OutputGradient &output_gradient,
                 InputGradient &input_gradient) const {
    using value_type = typename X::value_type;

    const std::size_t xrank = x.rank();
    const std::size_t yrank = y.rank();

    // Vector * vector: elementwise multiplication.
    if (xrank == 1 && yrank == 1) {
      for (std::size_t i = 0; i < x.size(); ++i) {
        input_gradient[i] += output_gradient[i] * y[i];
      }
      return;
    }

    // Matrix * vector: dA = dy * x^T.
    if (xrank == 2 && yrank == 1) {
      const std::size_t m = x.dim(0);
      const std::size_t n = x.dim(1);

      const bool transposed = x.is_transposed();

      if (transposed) {
        // Physical gradient = x * dy^T.
        ten::kernels::blas::ger(
            static_cast<int>(m), static_cast<int>(n), value_type{1}, y.data(),
            1, output_gradient.data(), 1, input_gradient.data(),
            static_cast<int>(input_gradient.dim(0)));
      } else {
        // Physical gradient = dy * x^T.
        ten::kernels::blas::ger(static_cast<int>(m), static_cast<int>(n),
                                value_type{1}, output_gradient.data(), 1,
                                y.data(), 1, input_gradient.data(),
                                static_cast<int>(input_gradient.dim(0)));
      }
      return;
    }

    // Matrix * matrix: dA = dC * B^T.
    if (xrank == 2 && yrank == 2) {
      const bool tx = x.is_transposed();
      const bool ty = y.is_transposed();
      const bool tg = output_gradient.is_transposed();

      using transop = ten::kernels::blas::transop;

      const transop trans_g = tg ? transop::trans : transop::no;

      const transop trans_y = ty ? transop::no : transop::trans;

      const std::size_t m = tx ? x.dim(1) : x.dim(0);
      const std::size_t k = tx ? x.dim(0) : x.dim(1);
      const std::size_t n = ty ? y.dim(0) : y.dim(1);

      if (!tx) {
        // Physical dA = dC * B^T.
        ten::kernels::blas::gemm(
            trans_g, trans_y, static_cast<int>(m), static_cast<int>(k),
            static_cast<int>(n), value_type{1}, output_gradient.data(),
            static_cast<int>(output_gradient.dim(0)), y.data(),
            static_cast<int>(y.dim(0)), value_type{1}, input_gradient.data(),
            static_cast<int>(input_gradient.dim(0)));
      } else {
        // Physical dA = B * dC^T.
        const transop trans_b = ty ? transop::trans : transop::no;

        const transop trans_gt = tg ? transop::no : transop::trans;

        ten::kernels::blas::gemm(
            trans_b, trans_gt, static_cast<int>(k), static_cast<int>(m),
            static_cast<int>(n), value_type{1}, y.data(),
            static_cast<int>(y.dim(0)), output_gradient.data(),
            static_cast<int>(output_gradient.dim(0)), value_type{1},
            input_gradient.data(), static_cast<int>(input_gradient.dim(0)));
      }
      return;
    }

    // Other same-rank tensor multiplication: elementwise.
    if (xrank == yrank && x.size() == y.size()) {
      for (std::size_t i = 0; i < x.size(); ++i) {
        input_gradient[i] += output_gradient[i] * y[i];
      }
    }
  }

  template <class OutputGradient, class InputGradient>
  void grad_right(const X &x, const Y &y, const Z &,
                  const OutputGradient &output_gradient,
                  InputGradient &input_gradient) const {
    using value_type = typename X::value_type;

    const std::size_t xrank = x.rank();
    const std::size_t yrank = y.rank();

    // Vector * vector: elementwise multiplication.
    if (xrank == 1 && yrank == 1) {
      for (std::size_t i = 0; i < y.size(); ++i) {
        input_gradient[i] += output_gradient[i] * x[i];
      }
      return;
    }

    // Matrix * vector: dx = A^T * dy.
    if (xrank == 2 && yrank == 1) {
      using transop = ten::kernels::blas::transop;

      const transop trans_a = x.is_transposed() ? transop::no : transop::trans;

      ten::kernels::blas::gemv(
          trans_a, static_cast<int>(x.dim(0)), static_cast<int>(x.dim(1)),
          value_type{1}, x.data(), static_cast<int>(x.dim(0)),
          output_gradient.data(), 1, value_type{1}, input_gradient.data(), 1);
      return;
    }

    // Matrix * matrix: dB = A^T * dC.
    if (xrank == 2 && yrank == 2) {
      using transop = ten::kernels::blas::transop;

      const bool tx = x.is_transposed();
      const bool ty = y.is_transposed();
      const bool tg = output_gradient.is_transposed();

      const std::size_t m = tx ? x.dim(1) : x.dim(0);
      const std::size_t k = tx ? x.dim(0) : x.dim(1);
      const std::size_t n = ty ? y.dim(0) : y.dim(1);

      if (!ty) {
        // Physical dB = A^T * dC.
        const transop trans_a = tx ? transop::no : transop::trans;

        const transop trans_g = tg ? transop::trans : transop::no;

        ten::kernels::blas::gemm(
            trans_a, trans_g, static_cast<int>(k), static_cast<int>(n),
            static_cast<int>(m), value_type{1}, x.data(),
            static_cast<int>(x.dim(0)), output_gradient.data(),
            static_cast<int>(output_gradient.dim(0)), value_type{1},
            input_gradient.data(), static_cast<int>(input_gradient.dim(0)));
      } else {
        // Physical dB = dC^T * A.
        const transop trans_gt = tg ? transop::no : transop::trans;

        const transop trans_a = tx ? transop::trans : transop::no;

        ten::kernels::blas::gemm(
            trans_gt, trans_a, static_cast<int>(n), static_cast<int>(k),
            static_cast<int>(m), value_type{1}, output_gradient.data(),
            static_cast<int>(output_gradient.dim(0)), x.data(),
            static_cast<int>(x.dim(0)), value_type{1}, input_gradient.data(),
            static_cast<int>(input_gradient.dim(0)));
      }
      return;
    }

    // Other same-rank tensor multiplication: elementwise.
    if (xrank == yrank && x.size() == y.size()) {
      for (std::size_t i = 0; i < y.size(); ++i) {
        input_gradient[i] += output_gradient[i] * x[i];
      }
    }
  }
};

// scalar * tensor
template <Scalar X, Tensor Y, Tensor Z> struct mul<X, Y, Z> : func {

  static constexpr ::std::string name() { return ::std::string("mul"); }

  using output_type = Z;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y,
            ::std::shared_ptr<Z> &z) {
    if (!y->is_dense()) {
      ::std::cerr << "mul, storage format must be dense.\n";
    } else {
      if (!z) {
        z = ::std::make_shared<Z>(y->shape(), ten::storage_format::dense,
                                  y->requires_grad(), y->storage_order());
      }
      Z xarr(y->shape(), ten::storage_format::dense, false, y->storage_order());
      for (size_t i = 0; i < xarr.size(); i++) {
        xarr[i] = static_cast<typename Z::value_type>(x->value());
      }
      ten::kernels::binary_ops<ten::binary_operation::mul>(xarr, *y.get(),
                                                           *z.get());
    }
  }
};

// tensor * scalar
template <Tensor X, Scalar Y, Tensor Z> struct mul<X, Y, Z> : func {

  static constexpr ::std::string name() { return ::std::string("mul"); }

  using output_type = Z;

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y,
            ::std::shared_ptr<Z> &z) {
    if (!x->is_dense()) {
      ::std::cerr << "mul, storage format must be dense.\n";
    } else {
      if (!z) {
        z = ::std::make_shared<Z>(x->shape(), ten::storage_format::dense,
                                  x->requires_grad(), x->storage_order());
      }
      Z yarr(x->shape(), ten::storage_format::dense, false, x->storage_order());
      for (size_t i = 0; i < yarr.size(); i++) {
        yarr[i] = static_cast<typename Z::value_type>(y->value());
      }
      ten::kernels::binary_ops<ten::binary_operation::mul>(yarr, *y.get(),
                                                           *z.get());
    }
  }
};

////////////////////////////////////////////////////////////////////////////////
// Reshape and flatten

/// Reshape
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_tensor<Y>::value)
struct reshape : ::ten::functional::func {
  static constexpr ::std::string name() { return ::std::string("reshape"); }

public:
  using output_type = Y;

private:
  ::std::vector<::std::size_t> _shape;

public:
  reshape(const ::std::vector<::std::size_t> &s) : _shape(s) {}
  reshape(::std::vector<::std::size_t> &&s) : _shape(::std::move(s)) {}

  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    y = ::std::make_shared<Y>(x->node(), _shape, ten::storage_format::dense,
                              x->requires_grad(), x->storage_order());
  }
};

/// Flatten
template <class X, class Y>
  requires((::ten::is_tensor<X>::value || ::ten::is_column<X>::value ||
            ::ten::is_row<X>::value) &&
           ::ten::is_tensor<Y>::value)
struct flatten : ::ten::functional::func {
  static constexpr ::std::string name() { return ::std::string("flatten"); }

public:
  using output_type = Y;

public:
  void call(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
    ::std::vector<::std::size_t> shape = {x->size()};
    y = ::std::make_shared<Y>(x->node(), shape, ten::storage_format::dense,
                              x->requires_grad(), x->storage_order());
  }
};

////////////////////////////////////////////////////////////////////////////////
// Transpose a matrix

/*
// Dynamic transpose
template <class Shape> struct dynamic_transpose {

   template <class X, class Y> struct func : ::ten::functional::func<true> {
      static_assert(Shape::is_dynamic(), "Shape must be dynamic");
      // FIXME Currently defined only for matrices
      static_assert(Shape::rank() == 2, "Shape rank must be 2.");

      static constexpr ::std::string name() { return ::std::string("transpose");
}

      using output_type = Y;

      void operator()(::std::shared_ptr<X> &x, ::std::shared_ptr<Y> &y) {
         if (!y) {
            typename Y::shape_type yshape(
                {x->shape().dim(1), x->shape().dim(0)});
            y = ::std::make_shared<Y>(yshape);
         }
         size_type m = x->shape().dim(0);
         size_type n = x->shape().dim(1);
         for (size_type i = 0; i < n; i++) {
            for (size_type j = 0; j < m; j++) {
               (*y.get())(i, j) = (*x.get())(j, i);
            }
         }
      }
   };
};*/

////////////////////////////////////////////////////////////////////////////////
// Neural networks activation functions

// ReLU: f(x) = max(0, x)
template <class X, class Y>
  requires((ten::Tensor<X> && ten::Tensor<Y>) ||
           (ten::Scalar<X> && ten::Scalar<Y>))
struct relu : func {
  using output_type = Y;
  using value_type = typename X::value_type;

  static constexpr std::string name() { return "relu"; }

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) const {
    if constexpr (ten::Scalar<X>) {
      if (!y)
        y = std::make_shared<Y>(x->requires_grad());
      y->value() = std::max(value_type{}, x->value());
    } else {
      if (!y)
        y = std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
      for (std::size_t i = 0; i < x->size(); ++i)
        (*y)[i] = std::max(value_type{}, (*x)[i]);
    }
  }

  void grad(const X &x, const Y &, const Y &output_gradient,
            X &input_gradient) const {
    const std::size_t n = ten::details::gradient_size(x);
    for (std::size_t i = 0; i < n; ++i) {
      const auto v = ten::details::gradient_element(x, i);
      const auto derivative = v > value_type{} ? value_type{1} : value_type{};
      ten::details::add_gradient(
          input_gradient, i,
          ten::details::gradient_element(output_gradient, i) * derivative);
    }
  }
};

// Leaky ReLU: f(x) = max(alpha*x, x)
template <class X, class Y>
  requires((ten::Tensor<X> && ten::Tensor<Y>) ||
           (ten::Scalar<X> && ten::Scalar<Y>))
struct leaky_relu : func {
  using output_type = Y;
  using value_type = typename X::value_type;

private:
  value_type _alpha;

public:
  static constexpr std::string name() { return "leaky_relu"; }

  explicit leaky_relu(value_type alpha = value_type{0.01}) : _alpha(alpha) {}

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) const {
    if constexpr (ten::Scalar<X>) {
      if (!y)
        y = std::make_shared<Y>(x->requires_grad());
      const auto v = x->value();
      y->value() = v > value_type{} ? v : _alpha * v;
    } else {
      if (!y)
        y = std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
      for (std::size_t i = 0; i < x->size(); ++i) {
        const auto v = (*x)[i];
        (*y)[i] = v > value_type{} ? v : _alpha * v;
      }
    }
  }

  void grad(const X &x, const Y &, const Y &output_gradient,
            X &input_gradient) const {
    const std::size_t n = ten::details::gradient_size(x);
    for (std::size_t i = 0; i < n; ++i) {
      const auto v = ten::details::gradient_element(x, i);
      const auto derivative = v > value_type{} ? value_type{1} : _alpha;
      ten::details::add_gradient(
          input_gradient, i,
          ten::details::gradient_element(output_gradient, i) * derivative);
    }
  }
};

// Sigmoid: f(x) = 1 / (1 + exp(-x))
template <class X, class Y>
  requires((ten::Tensor<X> && ten::Tensor<Y>) ||
           (ten::Scalar<X> && ten::Scalar<Y>))
struct sigmoid : func {
  using output_type = Y;
  using value_type = typename Y::value_type;

  static constexpr std::string name() { return "sigmoid"; }

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) const {
    auto evaluate = [](auto v) {
      // Numerically stable sigmoid.
      if (v >= value_type{})
        return value_type{1} / (value_type{1} + std::exp(-v));

      const auto e = std::exp(v);
      return e / (value_type{1} + e);
    };
    if constexpr (ten::Scalar<X>) {
      if (!y)
        y = std::make_shared<Y>(x->requires_grad());
      y->value() = evaluate(x->value());
    } else {
      if (!y)
        y = std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
      for (std::size_t i = 0; i < x->size(); ++i)
        (*y)[i] = evaluate((*x)[i]);
    }
  }

  void grad(const X &, const Y &y, const Y &output_gradient,
            X &input_gradient) const {
    const std::size_t n = ten::details::gradient_size(y);
    for (std::size_t i = 0; i < n; ++i) {
      const auto v = ten::details::gradient_element(y, i);
      const auto derivative = v * (value_type{1} - v);
      ten::details::add_gradient(
          input_gradient, i,
          ten::details::gradient_element(output_gradient, i) * derivative);
    }
  }
};

// Softplus: f(x) = log(1 + exp(x))
template <class X, class Y>
  requires((ten::Tensor<X> && ten::Tensor<Y>) ||
           (ten::Scalar<X> && ten::Scalar<Y>))
struct softplus : func {
  using output_type = Y;
  using value_type = typename X::value_type;

  static constexpr std::string name() { return "softplus"; }

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) const {
    auto evaluate = [](auto v) {
      return std::max(v, value_type{}) + std::log1p(std::exp(-std::abs(v)));
    };

    if constexpr (ten::Scalar<X>) {
      if (!y)
        y = std::make_shared<Y>(x->requires_grad());
      y->value() = evaluate(x->value());
    } else {
      if (!y)
        y = std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
      for (std::size_t i = 0; i < x->size(); ++i)
        (*y)[i] = evaluate((*x)[i]);
    }
  }

  void grad(const X &x, const Y &, const Y &output_gradient,
            X &input_gradient) const {
    const std::size_t n = ten::details::gradient_size(x);
    for (std::size_t i = 0; i < n; ++i) {
      const auto v = ten::details::gradient_element(x, i);
      const auto derivative = value_type{1} / (value_type{1} + std::exp(-v));
      ten::details::add_gradient(
          input_gradient, i,
          ten::details::gradient_element(output_gradient, i) * derivative);
    }
  }
};

// GELU: f(x) = x * Phi(x)
template <class X, class Y>
  requires((ten::Tensor<X> && ten::Tensor<Y>) ||
           (ten::Scalar<X> && ten::Scalar<Y>))
struct gelu : func {
  using output_type = Y;
  using value_type = typename X::value_type;

  static constexpr std::string name() { return "gelu"; }

  static constexpr double inv_sqrt_two = 0.70710678118654752440;

  static constexpr double inv_sqrt_two_pi = 0.39894228040143267794;

  static value_type evaluate(value_type x) {
    return value_type{0.5} * x *
           (value_type{1} +
            std::erf(x * static_cast<value_type>(inv_sqrt_two)));
  }

  static value_type derivative(value_type x) {
    const auto cdf =
        value_type{0.5} *
        (value_type{1} + std::erf(x * static_cast<value_type>(inv_sqrt_two)));
    const auto pdf = static_cast<value_type>(inv_sqrt_two_pi) *
                     std::exp(value_type{-0.5} * x * x);
    return cdf + x * pdf;
  }

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) const {
    if constexpr (ten::Scalar<X>) {
      if (!y)
        y = std::make_shared<Y>(x->requires_grad());
      y->value() = evaluate(x->value());
    } else {
      if (!y)
        y = std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                                x->storage_order());
      for (std::size_t i = 0; i < x->size(); ++i)
        (*y)[i] = evaluate((*x)[i]);
    }
  }

  void grad(const X &x, const Y &, const Y &output_gradient,
            X &input_gradient) const {
    const std::size_t n = ten::details::gradient_size(x);
    for (std::size_t i = 0; i < n; ++i) {
      const auto v = ten::details::gradient_element(x, i);
      ten::details::add_gradient(
          input_gradient, i,
          ten::details::gradient_element(output_gradient, i) * derivative(v));
    }
  }
};

// Softmax: f(x_i) = exp(x_i) / sum_j exp(x_j)
template <class X, class Y>
  requires(ten::Tensor<X> && ten::Tensor<Y>)
struct softmax : func {
  using output_type = Y;
  using value_type = typename X::value_type;

  static constexpr std::string name() { return "softmax"; }

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y) const {
    if (!y)
      y = std::make_shared<Y>(x->shape(), x->format(), x->requires_grad(),
                              x->storage_order());
    const auto max_value = *std::max_element(x->begin(), x->end());
    value_type sum{};
    for (std::size_t i = 0; i < x->size(); ++i) {
      (*y)[i] = std::exp((*x)[i] - max_value);
      sum += (*y)[i];
    }
    for (std::size_t i = 0; i < y->size(); ++i)
      (*y)[i] /= sum;
  }

  // Vector-Jacobian product:
  // dx_i = y_i * (g_i - sum_j(g_j * y_j))
  void grad(const X &, const Y &y, const Y &output_gradient,
            X &input_gradient) const {
    value_type dot{};
    for (std::size_t i = 0; i < y.size(); ++i)
      dot += output_gradient[i] * y[i];
    for (std::size_t i = 0; i < y.size(); ++i)
      input_gradient[i] += y[i] * (output_gradient[i] - dot);
  }
};

////////////////////////////////////////////////////////////////////////////////
// Neural network loss functions

namespace loss_details {
template <class Z> auto seed(const Z &output_gradient) {
  return output_gradient.value();
}

template <class T> T epsilon() { return std::numeric_limits<T>::epsilon(); }

} // namespace loss_details

// Mean squared error:
// L = (1/N) * sum_i (prediction_i - target_i)^2
template <ten::Tensor X, ten::Tensor Y, ten::Scalar Z> struct mse : func {
  using output_type = Z;
  using value_type = typename X::value_type;

  static constexpr std::string name() { return "mse"; }

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y,
            std::shared_ptr<Z> &z) const {
    if (!z)
      z = std::make_shared<Z>(x->requires_grad() || y->requires_grad());
    value_type result{};
    if (x->size() == 0) {
      z->value() = result;
      return;
    }
    for (std::size_t i = 0; i < x->size(); ++i) {
      const auto difference = (*x)[i] - (*y)[i];
      result += difference * difference;
    }
    z->value() = result / static_cast<value_type>(x->size());
  }

  void grad_left(const X &x, const Y &y, const Z &, const Z &output_gradient,
                 X &input_gradient) const {
    const auto scale = value_type{2} * loss_details::seed(output_gradient) /
                       static_cast<value_type>(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
      input_gradient[i] += scale * (x[i] - y[i]);
  }

  void grad_right(const X &x, const Y &y, const Z &, const Z &output_gradient,
                  Y &input_gradient) const {
    const auto scale = value_type{-2} * loss_details::seed(output_gradient) /
                       static_cast<value_type>(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
      input_gradient[i] += scale * (x[i] - y[i]);
  }
};

// Mean absolute error:
// L = (1/N) * sum_i |prediction_i - target_i|
template <ten::Tensor X, ten::Tensor Y, ten::Scalar Z> struct mae : func {
  using output_type = Z;
  using value_type = typename X::value_type;

  static constexpr std::string name() { return "mae"; }

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y,
            std::shared_ptr<Z> &z) const {
    if (!z)
      z = std::make_shared<Z>(x->requires_grad() || y->requires_grad());
    value_type result{};
    if (x->size() == 0) {
      z->value() = result;
      return;
    }
    for (std::size_t i = 0; i < x->size(); ++i)
      result += std::abs((*x)[i] - (*y)[i]);
    z->value() = result / static_cast<value_type>(x->size());
  }

  void grad_left(const X &x, const Y &y, const Z &, const Z &output_gradient,
                 X &input_gradient) const {
    if (x.size() == 0)
      return;
    const auto scale =
        loss_details::seed(output_gradient) / static_cast<value_type>(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto difference = x[i] - y[i];
      const auto derivative = difference > value_type{}   ? value_type{1}
                              : difference < value_type{} ? value_type{-1}
                                                          : value_type{};
      input_gradient[i] += scale * derivative;
    }
  }

  void grad_right(const X &x, const Y &y, const Z &, const Z &output_gradient,
                  Y &input_gradient) const {
    if (x.size() == 0)
      return;
    const auto scale =
        loss_details::seed(output_gradient) / static_cast<value_type>(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto difference = x[i] - y[i];
      const auto derivative = difference > value_type{}   ? value_type{-1}
                              : difference < value_type{} ? value_type{1}
                                                          : value_type{};
      input_gradient[i] += scale * derivative;
    }
  }
};

// Binary cross-entropy:
// L = -(1/N) * sum_i [t_i log(p_i) + (1-t_i) log(1-p_i)]
template <ten::Tensor X, ten::Tensor Y, ten::Scalar Z>
struct binary_cross_entropy : func {
  using output_type = Z;
  using value_type = typename X::value_type;

  static constexpr std::string name() { return "binary_cross_entropy"; }

  static value_type clamp_probability(value_type p) {
    const auto eps = loss_details::epsilon<value_type>();
    return std::clamp(p, eps, value_type{1} - eps);
  }

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y,
            std::shared_ptr<Z> &z) const {
    if (!z)
      z = std::make_shared<Z>(x->requires_grad() || y->requires_grad());
    if (x->size() == 0) {
      z->value() = value_type{};
      return;
    }
    value_type result{};
    for (std::size_t i = 0; i < x->size(); ++i) {
      const auto p = clamp_probability((*x)[i]);
      const auto t = static_cast<value_type>((*y)[i]);
      result -=
          t * std::log(p) + (value_type{1} - t) * std::log(value_type{1} - p);
    }
    z->value() = result / static_cast<value_type>(x->size());
  }

  void grad_left(const X &x, const Y &y, const Z &, const Z &output_gradient,
                 X &input_gradient) const {
    if (x.size() == 0)
      return;
    const auto scale =
        loss_details::seed(output_gradient) / static_cast<value_type>(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto p = clamp_probability(x[i]);
      const auto t = static_cast<value_type>(y[i]);
      input_gradient[i] +=
          scale * ((value_type{1} - t) / (value_type{1} - p) - t / p);
    }
  }

  void grad_right(const X &x, const Y &y, const Z &, const Z &output_gradient,
                  Y &input_gradient) const {
    if (x.size() == 0)
      return;
    const auto scale =
        loss_details::seed(output_gradient) / static_cast<value_type>(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto p = clamp_probability(x[i]);
      input_gradient[i] += scale * (std::log(value_type{1} - p) - std::log(p));
    }
  }
};

// Categorical cross-entropy:
// L = -sum_i target_i * log(prediction_i)
template <ten::Tensor X, ten::Tensor Y, ten::Scalar Z>
struct categorical_cross_entropy : func {
  using output_type = Z;
  using value_type = typename X::value_type;

  static constexpr std::string name() { return "categorical_cross_entropy"; }

  static value_type clamp_probability(value_type p) {
    return std::clamp(p, loss_details::epsilon<value_type>(), value_type{1});
  }

  void call(std::shared_ptr<X> &x, std::shared_ptr<Y> &y,
            std::shared_ptr<Z> &z) const {
    if (!z)
      z = std::make_shared<Z>(x->requires_grad() || y->requires_grad());
    value_type result{};
    for (std::size_t i = 0; i < x->size(); ++i) {
      const auto p = clamp_probability((*x)[i]);
      result -= static_cast<value_type>((*y)[i]) * std::log(p);
    }
    z->value() = result;
  }

  void grad_left(const X &x, const Y &y, const Z &, const Z &output_gradient,
                 X &input_gradient) const {
    const auto scale = loss_details::seed(output_gradient);
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto p = clamp_probability(x[i]);
      input_gradient[i] += -scale * static_cast<value_type>(y[i]) / p;
    }
  }

  void grad_right(const X &x, const Y &, const Z &, const Z &output_gradient,
                  Y &input_gradient) const {
    const auto scale = loss_details::seed(output_gradient);
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto p = clamp_probability(x[i]);
      input_gradient[i] += -scale * std::log(p);
    }
  }
};
} // namespace ten::functional

#endif
