#ifndef TEN_ACTIVATION_HXX
#define TEN_ACTIVATION_HXX

#include <type_traits>
#include <utility>

#include <ten/tensor.hxx>

namespace ten {

/// ReLU activation.
template <Expr ExprType> auto relu(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename details::input_type<expr_type>::type;
  using output_type = typename details::output_type<expr_type>::type;
  using func_type = functional::relu<input_type, output_type>;

  auto *func = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(func));
}

/// Leaky ReLU activation.
template <Expr ExprType>
auto leaky_relu(
    ExprType &&expr,
    typename std::remove_cvref_t<ExprType>::value_type alpha = 0.01) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename details::input_type<expr_type>::type;
  using output_type = typename details::output_type<expr_type>::type;
  using func_type = functional::leaky_relu<input_type, output_type>;

  auto *func = new func_type(alpha);
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(func));
}

/// Sigmoid activation.
template <Expr ExprType> auto sigmoid(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename details::input_type<expr_type>::type;
  using output_type = typename details::output_type<expr_type>::type;
  using func_type = functional::sigmoid<input_type, output_type>;

  auto *func = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(func));
}

/// Softplus activation.
template <Expr ExprType> auto softplus(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename details::input_type<expr_type>::type;
  using output_type = typename details::output_type<expr_type>::type;
  using func_type = functional::softplus<input_type, output_type>;

  auto *func = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(func));
}

/// GELU activation.
template <Expr ExprType> auto gelu(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename details::input_type<expr_type>::type;
  using output_type = typename details::output_type<expr_type>::type;
  using func_type = functional::gelu<input_type, output_type>;

  auto *func = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(func));
}

/// Softmax activation.
template <Expr ExprType> auto softmax(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename details::input_type<expr_type>::type;
  using output_type = typename details::output_type<expr_type>::type;
  using func_type = functional::softmax<input_type, output_type>;

  auto *func = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(func));
}

} // namespace ten

#endif
