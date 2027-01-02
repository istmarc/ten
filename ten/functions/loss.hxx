#ifndef TEN_LOSS_HXX
#define TEN_LOSS_HXX

#include <type_traits>
#include <utility>

#include <ten/tensor.hxx>

namespace ten {

namespace details {

template <class LeftExpr, class RightExpr> struct loss_expression_types {
  using left_type = typename output_type<std::remove_cvref_t<LeftExpr>>::type;
  using right_type = typename output_type<std::remove_cvref_t<RightExpr>>::type;
  using value_type = typename left_type::value_type;
  static_assert(std::is_same_v<value_type, typename right_type::value_type>,
                "Loss operands must have the same value_type.");
  using output_type = ten::scalar<value_type>;
};

} // namespace details

/// Mean squared error.
template <Expr LeftExpr, Expr RightExpr>
auto mse(LeftExpr &&prediction, RightExpr &&target) {
  using types = details::loss_expression_types<LeftExpr, RightExpr>;
  using left_type = typename types::left_type;
  using right_type = typename types::right_type;
  using output_type = typename types::output_type;
  using func_type = functional::mse<left_type, right_type, output_type>;
  auto *func = new func_type();
  return binary_expr<std::remove_cvref_t<LeftExpr>,
                     std::remove_cvref_t<RightExpr>, output_type, func_type>(
      prediction, target, std::move(func));
}

/// Mean absolute error.
template <Expr LeftExpr, Expr RightExpr>
auto mae(LeftExpr &&prediction, RightExpr &&target) {
  using types = details::loss_expression_types<LeftExpr, RightExpr>;
  using left_type = typename types::left_type;
  using right_type = typename types::right_type;
  using output_type = typename types::output_type;
  using func_type = functional::mae<left_type, right_type, output_type>;
  auto *func = new func_type();
  return binary_expr<std::remove_cvref_t<LeftExpr>,
                     std::remove_cvref_t<RightExpr>, output_type, func_type>(
      prediction, target, std::move(func));
}

/// Binary cross-entropy.
template <Expr LeftExpr, Expr RightExpr>
auto binary_cross_entropy(LeftExpr &&prediction, RightExpr &&target) {
  using types = details::loss_expression_types<LeftExpr, RightExpr>;
  using left_type = typename types::left_type;
  using right_type = typename types::right_type;
  using output_type = typename types::output_type;
  using func_type =
      functional::binary_cross_entropy<left_type, right_type, output_type>;
  auto *func = new func_type();
  return binary_expr<std::remove_cvref_t<LeftExpr>,
                     std::remove_cvref_t<RightExpr>, output_type, func_type>(
      prediction, target, std::move(func));
}

/// Categorical cross-entropy.
template <Expr LeftExpr, Expr RightExpr>
auto categorical_cross_entropy(LeftExpr &&prediction, RightExpr &&target) {
  using types = details::loss_expression_types<LeftExpr, RightExpr>;
  using left_type = typename types::left_type;
  using right_type = typename types::right_type;
  using output_type = typename types::output_type;
  using func_type =
      functional::categorical_cross_entropy<left_type, right_type, output_type>;
  auto *func = new func_type();
  return binary_expr<std::remove_cvref_t<LeftExpr>,
                     std::remove_cvref_t<RightExpr>, output_type, func_type>(
      prediction, target, std::move(func));
}

} // namespace ten

#endif
