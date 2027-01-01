#ifndef TEN_AUTOGRAD_HXX
#define TEN_AUTOGRAD_HXX

#include <cassert>
#include <cstddef>
#include <type_traits>

#include <ten/expr.hxx>
#include <ten/types.hxx>

namespace ten::autograd::details {
// Type helpers
template <class T>
inline constexpr bool is_expression_v =
    ten::is_unary_expr_v<std::remove_cvref_t<T>> ||
    ten::is_binary_expr_v<std::remove_cvref_t<T>>;

template <class T> [[nodiscard]] decltype(auto) value_of(T &value) {
  if constexpr (is_expression_v<T>) {
    return value.value();
  } else {
    return (value);
  }
}

template <class Expression> void backward_expression(Expression &expression);

// Gradient accumulation
template <class Gradient, class Seed>
void accumulate(Gradient &gradient, const Seed &seed) {
  using gradient_type = std::remove_cvref_t<Gradient>;

  if constexpr (ten::is_scalar_v<gradient_type>) {
    gradient.value() += seed.value();
  } else if constexpr (ten::is_tensor_v<gradient_type>) {
    assert(gradient.size() == seed.size());
    for (std::size_t i = 0; i < gradient.size(); ++i)
      gradient[i] += seed[i];
  }
}

// Gradient initialization
template <class Gradient> void accumulate_ones(Gradient &gradient) {
  using gradient_type = std::remove_cvref_t<Gradient>;

  if constexpr (ten::is_scalar_v<gradient_type>) {
    using value_type = typename gradient_type::value_type;
    gradient.value() += value_type{1};
  } else if constexpr (ten::is_tensor_v<gradient_type>) {
    using value_type = typename gradient_type::value_type;
    for (std::size_t i = 0; i < gradient.size(); ++i)
      gradient[i] += value_type{1};
  }
}

// Gradient clearing
template <class Value> void clear_gradient(Value &value) {
  using value_type = std::remove_cvref_t<Value>;

  if (!value.requires_grad())
    return;

  auto gradient = value.grad();

  if constexpr (ten::is_scalar_v<value_type>) {
    gradient.value() = typename value_type::value_type{};
  } else if constexpr (ten::is_tensor_v<value_type>) {
    using scalar_type = typename value_type::value_type;

    for (std::size_t i = 0; i < gradient.size(); ++i)
      gradient[i] = scalar_type{};
  }
}

// Recursive gradient clearing
template <class Expression>
void clear_expression_gradient(Expression &expression) {
  if (!expression.requires_grad())
    return;

  clear_gradient(expression.value());

  if constexpr (ten::is_unary_expr_v<Expression>) {
    auto &input = expression.input();
    if constexpr (is_expression_v<decltype(input)>) {
      clear_expression_gradient(input);
    } else {
      clear_gradient(input);
    }
  } else if constexpr (ten::is_binary_expr_v<Expression>) {
    auto &left = expression.left();
    auto &right = expression.right();
    if constexpr (is_expression_v<decltype(left)>) {
      clear_expression_gradient(left);
    } else {
      clear_gradient(left);
    }
    if constexpr (is_expression_v<decltype(right)>) {
      clear_expression_gradient(right);
    } else {
      clear_gradient(right);
    }
  }
}

// Unary backward propagation
template <class Expression> void backward_unary(Expression &expression) {
  auto &input = expression.input();
  if (!input.requires_grad())
    return;
  auto output_gradient = expression.grad();
  auto input_gradient = input.grad();
  auto &input_value = value_of(input);
  auto &output_value = expression.value();
  // Implemented by the unary functional objects in functional.hxx.
  expression.func().grad(input_value, output_value, output_gradient,
                         input_gradient);
  if constexpr (is_expression_v<decltype(input)>) {
    backward_expression(input);
  }
}

// Binary backward propagation
template <class Expression> void backward_binary(Expression &expression) {
  auto &left = expression.left();
  auto &right = expression.right();

  auto output_gradient = expression.grad();

  auto &left_value = value_of(left);
  auto &right_value = value_of(right);
  auto &output_value = expression.value();

  if (left.requires_grad()) {
    auto left_gradient = left.grad();
    // Implemented by binary functional objects in functional.hxx.
    expression.func().grad_left(left_value, right_value, output_value,
                                output_gradient, left_gradient);
    if constexpr (is_expression_v<decltype(left)>)
      backward_expression(left);
  }

  if (right.requires_grad()) {
    auto right_gradient = right.grad();
    expression.func().grad_right(left_value, right_value, output_value,
                                 output_gradient, right_gradient);
    if constexpr (is_expression_v<decltype(right)>)
      backward_expression(right);
  }
}

// Recursive backward propagation
template <class Expression> void backward_expression(Expression &expression) {
  if (!expression.requires_grad())
    return;

  if (!expression.evaluated())
    expression.eval();

  if constexpr (ten::is_unary_expr_v<Expression>) {
    backward_unary(expression);
  } else if constexpr (ten::is_binary_expr_v<Expression>) {
    backward_binary(expression);
  }
}

} // namespace ten::autograd::details

namespace ten {
/// Compute gradients using a unit seed for every output element.
///
/// For a scalar expression, this computes the derivative of the scalar output.
/// For a tensor expression, this computes the gradient of the sum of its
/// output elements.
template <class Expression>
  requires(ten::is_unary_expr_v<std::remove_cvref_t<Expression>> ||
           ten::is_binary_expr_v<std::remove_cvref_t<Expression>>)
void backward(Expression &expression) {
  if (!expression.evaluated())
    expression.eval();

  if (!expression.requires_grad())
    return;

  auto output_gradient = expression.grad();

  autograd::details::accumulate_ones(output_gradient);
  autograd::details::backward_expression(expression);
}

/// Compute gradients using a user-provided output seed.
///
/// The seed must have the same scalar/tensor structure and dimensions as
/// the expression output.
template <class Expression, class Gradient>
  requires(ten::is_unary_expr_v<std::remove_cvref_t<Expression>> ||
           ten::is_binary_expr_v<std::remove_cvref_t<Expression>>)
void backward(Expression &expression, const Gradient &seed) {
  if (!expression.evaluated())
    expression.eval();

  if (!expression.requires_grad())
    return;

  auto output_gradient = expression.grad();

  autograd::details::accumulate(output_gradient, seed);
  autograd::details::backward_expression(expression);
}

/// Clear the gradient of a scalar or tensor.
template <class Value>
  requires(ten::is_scalar_v<std::remove_cvref_t<Value>> ||
           ten::is_tensor_v<std::remove_cvref_t<Value>>)
void zero_grad(Value &value) {
  autograd::details::clear_gradient(value);
}

/// Clear the gradients of all values in an expression graph.
template <class Expression>
  requires(ten::is_unary_expr_v<std::remove_cvref_t<Expression>> ||
           ten::is_binary_expr_v<std::remove_cvref_t<Expression>>)
void zero_grad(Expression &expression) {
  if (!expression.evaluated())
    expression.eval();

  autograd::details::clear_expression_gradient(expression);
}

} // namespace ten

#endif
