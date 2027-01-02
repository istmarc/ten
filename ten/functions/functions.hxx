#ifndef TEN_FUNCTIONS_FUNCTIONS_HXX
#define TEN_FUNCTIONS_FUNCTIONS_HXX

#include <ten/types.hxx>
#include <ten/functions/functional.hxx>

namespace ten {
////////////////////////////////////////////////////////////////////////////////
/// Functions

/// \fn min
/// Returns the maximum of an expression
template <Expr ExprType> auto min(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using value_type = typename expr_type::value_type;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = ten::scalar<value_type>;
  using func_type = ten::functional::min<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn max
/// Return the maximum of an tensor or an expression
template <Expr ExprType> auto max(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using value_type = typename expr_type::value_type;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = ten::scalar<value_type>;
  using func_type = ten::functional::max<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn mean
/// Return the mean of a tensor or an expression
template <Expr ExprType> auto mean(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using value_type = typename expr_type::value_type;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = ten::scalar<value_type>;
  using func_type = ten::functional::mean<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn mean
/// Return the mean of a tensor or an expression along an axis
template <Expr ExprType> auto mean(ExprType &&expr, std::size_t axis) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using value_type = typename expr_type::value_type;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::mean_axis<input_type, output_type>;
  func_type *f = new func_type(axis);
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn sum
/// Return the sum of a tensor or an expression
template <Expr ExprType> auto sum(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using value_type = typename expr_type::value_type;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = ten::scalar<value_type>;
  using func_type = ten::functional::sum<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn sum
/// Return the sum of a tensor or an expression along an axis
template <Expr ExprType> auto sum(ExprType &&expr, std::size_t axis) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using value_type = typename expr_type::value_type;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::sum_axis<input_type, output_type>;
  func_type *f = new func_type(axis);
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn cum_sum
/// Return the cumulative sum of a tensor or an expression
template <Expr ExprType> auto cum_sum(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename details::output_type<expr_type>::type;
  using func_type = ten::functional::cum_sum<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn prod
/// Return the maximum of an tensor or an expression
template <Expr ExprType> auto prod(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using value_type = typename expr_type::value_type;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = ten::scalar<value_type>;
  using func_type = ten::functional::prod<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn std
/// Return the standard deviation of a tensor or an expression
template <Expr ExprType> auto stddev(ExprType &&expr, bool biased = false) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using value_type = typename expr_type::value_type;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = ten::scalar<value_type>;
  using func_type = ten::functional::stddev<input_type, output_type>;
  func_type *f = new func_type(biased);
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn var
/// Return the variance of a tensor or an expression
template <Expr ExprType> auto var(ExprType &&expr, bool biased = false) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using value_type = typename expr_type::value_type;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = ten::scalar<value_type>;
  using func_type = ten::functional::var<input_type, output_type>;
  func_type *f = new func_type(biased);
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn abs
/// Returns the absolute value of a scalar, a tensor or an expression
template <Expr ExprType> auto abs(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::abs<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn sqrt
/// Returns the square root of a scalar, a tensor or an expression
template <Expr ExprType> auto sqrt(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ::ten::functional::sqrt<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn sqr
/// Returns the square of an expression
template <Expr ExprType> auto sqr(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ::ten::functional::sqr<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn sin
/// Returns the sine of a scalar, a tensor or an expression
template <Expr ExprType> auto sin(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::sin<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn sinh
/// Hyperbolic sine
template <Expr ExprType> auto sinh(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::sinh<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn asin
/// Arc sine
template <Expr ExprType> auto asin(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::asin<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn cos
/// Returns the cosine of a scalar, a tensor or an expression
template <Expr ExprType> auto cos(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::cos<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn acos
template <Expr ExprType> auto acos(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::acos<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn cosh
template <Expr ExprType> auto cosh(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::cosh<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn tan
/// Returns the tangent of a scalar, a tensor or an expression
template <Expr ExprType> auto tan(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::tan<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn atan
template <Expr ExprType> auto atan(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::atan<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn tanh
template <Expr ExprType> auto tanh(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::tanh<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn exp
/// Returns the exponential of a scalar, a tensor or an expression
template <Expr ExprType> auto exp(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::exp<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn log
/// Returns the natural logarithm of a tensor or an expression
template <Expr ExprType> auto log(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::log<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn log10
template <Expr ExprType> auto log10(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::log10<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn floor
template <Expr ExprType> auto floor(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::floor<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn ceil
template <Expr ExprType> auto ceil(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::ceil<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn argmin
template <Expr ExprType> auto argmin(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = ten::scalar<std::size_t>;
  using func_type = ten::functional::argmin<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

/// \fn argmax
template <Expr ExprType> auto argmax(ExprType &&expr) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = ten::scalar<std::size_t>;
  using func_type = ten::functional::argmax<input_type, output_type>;
  func_type *f = new func_type();
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}

////////////////////////////////////////////////////////////////////////////////
// TODO Parameteric functions

/// \fn pow
/// Power
template <Expr ExprType, class T = float> auto pow(ExprType &&expr, T n) {
  using expr_type = std::remove_cvref_t<ExprType>;
  using input_type = typename ::ten::details::input_type<expr_type>::type;
  using output_type = typename ::ten::details::output_type<expr_type>::type;
  using func_type = ten::functional::pow<input_type, output_type>;
  func_type *f = new func_type(n);
  return unary_expr<expr_type, output_type, func_type>(expr, std::move(f));
}
} // namespace ten

#endif
