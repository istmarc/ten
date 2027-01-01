/// \file ten/maths/root.hxx
/// \brief Numerical root-finding algorithms.
#ifndef TEN_MATHS_ROOT_HXX
#define TEN_MATHS_ROOT_HXX

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numeric>
#include <type_traits>

namespace ten::maths {

/// Status returned by a root-finding algorithm.
enum class root_status {
  converged,
  invalid_input,
  no_bracket,
  zero_derivative,
  non_finite_value,
  max_iterations
};

/// Options shared by root-finding algorithms.
template <std::floating_point T = double> struct root_options {
  static constexpr T default_tolerance =
      std::max(T{1e-12}, T{8} * std::numeric_limits<T>::epsilon());
  /// Absolute tolerance on the root interval.
  T abs_x_tol = default_tolerance;

  /// Relative tolerance on the root interval.
  T rel_x_tol = default_tolerance;

  /// Absolute tolerance on the function value.
  T f_tol = default_tolerance;

  /// Maximum number of iterations.
  std::size_t max_iterations = 1000;
};

/// Result of a root-finding algorithm.
template <std::floating_point T = double> struct root_result {
  T root = std::numeric_limits<T>::quiet_NaN();
  T f_value = std::numeric_limits<T>::quiet_NaN();

  std::size_t iterations = 0;

  root_status status = root_status::invalid_input;

  /// Whether the algorithm successfully converged.
  [[nodiscard]] constexpr bool converged() const noexcept {
    return status == root_status::converged;
  }

  /// Absolute residual.
  [[nodiscard]] T residual() const noexcept { return std::abs(f_value); }
};

namespace detail {

template <std::floating_point T>
[[nodiscard]] constexpr bool
valid_options(const root_options<T> &options) noexcept {
  return std::isfinite(options.abs_x_tol) && std::isfinite(options.rel_x_tol) &&
         std::isfinite(options.f_tol) && options.abs_x_tol >= T(0) &&
         options.rel_x_tol >= T(0) && options.f_tol >= T(0) &&
         options.max_iterations > 0;
}

template <std::floating_point T>
[[nodiscard]] constexpr bool
interval_converged(T a, T b, const root_options<T> &options) noexcept {
  const T scale = std::max(std::abs(a), std::abs(b));
  return std::abs(b - a) <= options.abs_x_tol + options.rel_x_tol * scale;
}

template <std::floating_point T>
[[nodiscard]] constexpr bool opposite_signs(T a, T b) noexcept {
  return (a < T(0) && b > T(0)) || (a > T(0) && b < T(0));
}

template <std::floating_point T>
[[nodiscard]] constexpr root_result<T>
make_result(T x, T fx, std::size_t iterations, root_status status) noexcept {
  return {x, fx, iterations, status};
}

template <std::floating_point T, class F>
[[nodiscard]] bool evaluate(F &f, T x, T &value) {
  value = static_cast<T>(f(x));
  return std::isfinite(value);
}

template <std::floating_point T>
[[nodiscard]] constexpr bool valid_interval(T a, T b) noexcept {
  return std::isfinite(a) && std::isfinite(b) && a < b;
}

} // namespace detail

/// Bisection method.
///
/// Requires a continuous function and opposite signs at the interval
/// endpoints, unless an endpoint is already a root.
template <std::floating_point T, class F>
  requires std::invocable<F &, T> &&
           std::convertible_to<std::invoke_result_t<F &, T>, T>
[[nodiscard]] root_result<T> bisect(F &&function, T a, T b,
                                    root_options<T> options = {}) {

  auto &f = function;
  if (!detail::valid_options(options) || !detail::valid_interval(a, b)) {
    return detail::make_result(T(0), T(0), 0, root_status::invalid_input);
  }

  T fa{}, fb{};

  if (!detail::evaluate(f, a, fa) || !detail::evaluate(f, b, fb)) {
    return detail::make_result(T(0), T(0), 0, root_status::non_finite_value);
  }
  if (std::abs(fa) <= options.f_tol) {
    return detail::make_result(a, fa, 0, root_status::converged);
  }
  if (std::abs(fb) <= options.f_tol) {
    return detail::make_result(b, fb, 0, root_status::converged);
  }
  if (!detail::opposite_signs(fa, fb)) {
    return detail::make_result(std::midpoint(a, b),
                               std::numeric_limits<T>::quiet_NaN(), 0,
                               root_status::no_bracket);
  }

  T midpoint = std::midpoint(a, b);
  T fm{};

  for (std::size_t iteration = 1; iteration <= options.max_iterations;
       ++iteration) {
    midpoint = std::midpoint(a, b);
    if (!detail::evaluate(f, midpoint, fm)) {
      return detail::make_result(midpoint, fm, iteration,
                                 root_status::non_finite_value);
    }
    if (std::abs(fm) <= options.f_tol ||
        detail::interval_converged(a, b, options)) {
      return detail::make_result(midpoint, fm, iteration,
                                 root_status::converged);
    }
    if (detail::opposite_signs(fa, fm)) {
      b = midpoint;
      fb = fm;
    } else {
      a = midpoint;
      fa = fm;
    }
  }
  midpoint = std::midpoint(a, b);
  if (!detail::evaluate(f, midpoint, fm)) {
    return detail::make_result(midpoint, fm, options.max_iterations,
                               root_status::non_finite_value);
  }
  return detail::make_result(midpoint, fm, options.max_iterations,
                             root_status::max_iterations);
}

/// Regula falsi (false-position) method.
template <std::floating_point T, class F>
  requires std::invocable<F &, T> &&
           std::convertible_to<std::invoke_result_t<F &, T>, T>
[[nodiscard]] root_result<T> false_position(F &&function, T a, T b,
                                            root_options<T> options = {}) {

  auto &f = function;

  if (!detail::valid_options(options) || !detail::valid_interval(a, b)) {
    return detail::make_result(T(0), T(0), 0, root_status::invalid_input);
  }

  T fa{}, fb{};

  if (!detail::evaluate(f, a, fa) || !detail::evaluate(f, b, fb)) {
    return detail::make_result(T(0), T(0), 0, root_status::non_finite_value);
  }
  if (std::abs(fa) <= options.f_tol) {
    return detail::make_result(a, fa, 0, root_status::converged);
  }
  if (std::abs(fb) <= options.f_tol) {
    return detail::make_result(b, fb, 0, root_status::converged);
  }
  if (!detail::opposite_signs(fa, fb)) {
    return detail::make_result(std::midpoint(a, b),
                               std::numeric_limits<T>::quiet_NaN(), 0,
                               root_status::no_bracket);
  }

  T x = std::midpoint(a, b);
  T fx{};

  for (std::size_t iteration = 1; iteration <= options.max_iterations;
       ++iteration) {
    const T denominator = fa - fb;
    if (denominator == T(0)) {
      return detail::make_result(x, fx, iteration,
                                 root_status::zero_derivative);
    }
    const T t = fa / denominator;
    if (!std::isfinite(t)) {
      return detail::make_result(x, fx, iteration,
                                 root_status::non_finite_value);
    }
    x = std::lerp(a, b, t);
    if (!detail::evaluate(f, x, fx)) {
      return detail::make_result(x, fx, iteration,
                                 root_status::non_finite_value);
    }
    if (std::abs(fx) <= options.f_tol ||
        detail::interval_converged(a, b, options)) {
      return detail::make_result(x, fx, iteration, root_status::converged);
    }
    if (detail::opposite_signs(fa, fx)) {
      b = x;
      fb = fx;
    } else {
      a = x;
      fa = fx;
    }
  }

  return detail::make_result(x, fx, options.max_iterations,
                             root_status::max_iterations);
}

/// Secant method.
template <std::floating_point T, class F>
  requires std::invocable<F &, T> &&
           std::convertible_to<std::invoke_result_t<F &, T>, T>
[[nodiscard]] root_result<T> secant(F &&function, T x0, T x1,
                                    root_options<T> options = {}) {

  auto &f = function;

  if (!detail::valid_options(options) || !std::isfinite(x0) ||
      !std::isfinite(x1) || x0 == x1) {
    return detail::make_result(T(0), T(0), 0, root_status::invalid_input);
  }

  T f0{}, f1{};

  if (!detail::evaluate(f, x0, f0) || !detail::evaluate(f, x1, f1)) {
    return detail::make_result(x1, f1, 0, root_status::non_finite_value);
  }

  if (std::abs(f0) <= options.f_tol) {
    return detail::make_result(x0, f0, 0, root_status::converged);
  }

  if (std::abs(f1) <= options.f_tol) {
    return detail::make_result(x1, f1, 0, root_status::converged);
  }

  for (std::size_t iteration = 1; iteration <= options.max_iterations;
       ++iteration) {

    const T denominator = f1 - f0;

    if (denominator == T(0)) {
      return detail::make_result(x1, f1, iteration,
                                 root_status::zero_derivative);
    }

    const T x2 = x1 - f1 * ((x1 - x0) / denominator);

    if (!std::isfinite(x2)) {
      return detail::make_result(x1, f1, iteration,
                                 root_status::non_finite_value);
    }

    T f2{};

    if (!detail::evaluate(f, x2, f2)) {
      return detail::make_result(x2, f2, iteration,
                                 root_status::non_finite_value);
    }

    if (std::abs(f2) <= options.f_tol ||
        std::abs(x2 - x1) <=
            options.abs_x_tol + options.rel_x_tol * std::abs(x2)) {
      return detail::make_result(x2, f2, iteration, root_status::converged);
    }

    x0 = x1;
    f0 = f1;
    x1 = x2;
    f1 = f2;
  }

  return detail::make_result(x1, f1, options.max_iterations,
                             root_status::max_iterations);
}

/// Newton-Raphson method.
template <std::floating_point T, class F, class DF>
  requires std::invocable<F &, T> && std::invocable<DF &, T> &&
           std::convertible_to<std::invoke_result_t<F &, T>, T> &&
           std::convertible_to<std::invoke_result_t<DF &, T>, T>
[[nodiscard]] root_result<T> newton(F &&function, DF &&derivative, T x,
                                    root_options<T> options = {}) {

  auto &f = function;
  auto &df = derivative;

  if (!detail::valid_options(options) || !std::isfinite(x)) {
    return detail::make_result(x, T(0), 0, root_status::invalid_input);
  }

  T fx{};

  if (!detail::evaluate(f, x, fx)) {
    return detail::make_result(x, fx, 0, root_status::non_finite_value);
  }
  if (std::abs(fx) <= options.f_tol) {
    return detail::make_result(x, fx, 0, root_status::converged);
  }
  for (std::size_t iteration = 1; iteration <= options.max_iterations;
       ++iteration) {

    T dfx{};

    if (!detail::evaluate(df, x, dfx)) {
      return detail::make_result(x, fx, iteration,
                                 root_status::non_finite_value);
    }

    if (dfx == T(0)) {
      return detail::make_result(x, fx, iteration,
                                 root_status::zero_derivative);
    }

    const T next = x - fx / dfx;

    if (!std::isfinite(next)) {
      return detail::make_result(x, fx, iteration,
                                 root_status::non_finite_value);
    }

    T fnext{};

    if (!detail::evaluate(f, next, fnext)) {
      return detail::make_result(next, fnext, iteration,
                                 root_status::non_finite_value);
    }

    if (std::abs(fnext) <= options.f_tol ||
        std::abs(next - x) <=
            options.abs_x_tol + options.rel_x_tol * std::abs(next)) {
      return detail::make_result(next, fnext, iteration,
                                 root_status::converged);
    }

    x = next;
    fx = fnext;
  }

  return detail::make_result(x, fx, options.max_iterations,
                             root_status::max_iterations);
}

/// Safeguarded Newton method
///
/// Newton steps are used when they remain inside the bracketing interval.
/// Otherwise, the algorithm falls back to bisection.
template <std::floating_point T, class F, class DF>
  requires std::invocable<F &, T> && std::invocable<DF &, T> &&
           std::convertible_to<std::invoke_result_t<F &, T>, T> &&
           std::convertible_to<std::invoke_result_t<DF &, T>, T>
[[nodiscard]] root_result<T> safeguarded_newton(F &&function, DF &&derivative,
                                                T a, T b,
                                                root_options<T> options = {}) {

  auto &f = function;
  auto &df = derivative;

  if (!detail::valid_options(options) || !detail::valid_interval(a, b)) {
    return detail::make_result(T(0), T(0), 0, root_status::invalid_input);
  }

  T fa{}, fb{};

  if (!detail::evaluate(f, a, fa) || !detail::evaluate(f, b, fb)) {
    return detail::make_result(T(0), T(0), 0, root_status::non_finite_value);
  }

  if (std::abs(fa) <= options.f_tol) {
    return detail::make_result(a, fa, 0, root_status::converged);
  }

  if (std::abs(fb) <= options.f_tol) {
    return detail::make_result(b, fb, 0, root_status::converged);
  }

  if (!detail::opposite_signs(fa, fb)) {
    return detail::make_result(std::midpoint(a, b),
                               std::numeric_limits<T>::quiet_NaN(), 0,
                               root_status::no_bracket);
  }

  T x = std::midpoint(a, b);
  T fx{};

  if (!detail::evaluate(f, x, fx)) {
    return detail::make_result(x, fx, 0, root_status::non_finite_value);
  }

  for (std::size_t iteration = 1; iteration <= options.max_iterations;
       ++iteration) {

    T dfx{};

    if (!detail::evaluate(df, x, dfx)) {
      return detail::make_result(x, fx, iteration,
                                 root_status::non_finite_value);
    }

    T candidate = std::midpoint(a, b);

    if (dfx != T(0)) {
      const T newton_candidate = x - fx / dfx;
      if (std::isfinite(newton_candidate) && newton_candidate > a &&
          newton_candidate < b) {
        candidate = newton_candidate;
      }
    }

    T fc{};

    if (!detail::evaluate(f, candidate, fc)) {
      return detail::make_result(candidate, fc, iteration,
                                 root_status::non_finite_value);
    }

    if (std::abs(fc) <= options.f_tol ||
        detail::interval_converged(a, b, options)) {
      return detail::make_result(candidate, fc, iteration,
                                 root_status::converged);
    }

    if (detail::opposite_signs(fa, fc)) {
      b = candidate;
      fb = fc;
    } else {
      a = candidate;
      fa = fc;
    }
    x = candidate;
    fx = fc;
  }

  return detail::make_result(x, fx, options.max_iterations,
                             root_status::max_iterations);
}

} // namespace ten::maths

#endif
