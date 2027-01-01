#ifndef TEN_TESTS_MATH_ROOT_HXX
#define TEN_TESTS_MATH_ROOT_HXX

#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include <ten/maths/root.hxx>

namespace {

constexpr double root_tolerance = 1e-8;

auto quadratic = [](double x) { return x * x - 2.0; };

auto quadratic_derivative = [](double x) { return 2.0 * x; };

auto cubic = [](double x) { return x * x * x - x - 2.0; };

auto cubic_derivative = [](double x) { return 3.0 * x * x - 1.0; };

auto cosine_equation = [](double x) { return std::cos(x) - x; };

} // namespace

// Bisection
TEST(Root, BisectionConverges) {
  const auto result = ten::maths::bisect(quadratic, 1.0, 2.0);

  ASSERT_TRUE(result.converged());
  EXPECT_NEAR(result.root, std::sqrt(2.0), root_tolerance);
  EXPECT_NEAR(result.f_value, 0.0, root_tolerance);
  EXPECT_GT(result.iterations, 0);
}

TEST(Root, BisectionEndpointRoot) {
  const auto result = ten::maths::bisect(quadratic, 0.0, std::sqrt(2.0));

  EXPECT_TRUE(result.converged());
  EXPECT_NEAR(result.root, std::sqrt(2.0), root_tolerance);
  EXPECT_EQ(result.iterations, 0);
}

TEST(Root, BisectionNoBracket) {
  const auto result = ten::maths::bisect(quadratic, 2.0, 3.0);

  EXPECT_EQ(result.status, ten::maths::root_status::no_bracket);
  EXPECT_FALSE(result.converged());
}

TEST(Root, BisectionInvalidInterval) {
  const auto result = ten::maths::bisect(quadratic, 2.0, 1.0);

  EXPECT_EQ(result.status, ten::maths::root_status::invalid_input);
}

TEST(Root, BisectionNonFiniteFunctionValue) {
  auto f = [](double x) {
    return x == 0.0 ? std::numeric_limits<double>::quiet_NaN() : x;
  };

  const auto result = ten::maths::bisect(f, -1.0, 1.0);

  EXPECT_EQ(result.status, ten::maths::root_status::non_finite_value);
}

TEST(Root, BisectionMaximumIterations) {
  ten::maths::root_options<double> options;
  options.max_iterations = 1;
  options.abs_x_tol = 0.0;
  options.rel_x_tol = 0.0;
  options.f_tol = 0.0;

  const auto result = ten::maths::bisect(quadratic, 1.0, 2.0, options);

  EXPECT_EQ(result.status, ten::maths::root_status::max_iterations);
}

// Regula falsi
TEST(Root, FalsePositionConverges) {
  const auto result = ten::maths::false_position(cubic, 1.0, 2.0);

  ASSERT_TRUE(result.converged());
  EXPECT_NEAR(result.root, 1.5213797068, root_tolerance);
  EXPECT_NEAR(result.f_value, 0.0, root_tolerance);
}

TEST(Root, FalsePositionEndpointRoot) {
  auto f = [](double x) { return x * (x - 2.0); };

  const auto result = ten::maths::false_position(f, 0.0, 3.0);

  EXPECT_TRUE(result.converged());
  EXPECT_DOUBLE_EQ(result.root, 0.0);
  EXPECT_EQ(result.iterations, 0);
}

TEST(Root, FalsePositionNoBracket) {
  const auto result = ten::maths::false_position(quadratic, 2.0, 3.0);

  EXPECT_EQ(result.status, ten::maths::root_status::no_bracket);
}

TEST(Root, FalsePositionInvalidOptions) {
  ten::maths::root_options<double> options;
  options.max_iterations = 0;

  const auto result = ten::maths::false_position(cubic, 1.0, 2.0, options);

  EXPECT_EQ(result.status, ten::maths::root_status::invalid_input);
}

// Secant
TEST(Root, SecantConverges) {
  const auto result = ten::maths::secant(cosine_equation, 0.0, 1.0);

  ASSERT_TRUE(result.converged());
  EXPECT_NEAR(result.root, 0.7390851332, root_tolerance);
  EXPECT_NEAR(result.f_value, 0.0, root_tolerance);
}

TEST(Root, SecantQuadratic) {
  const auto result = ten::maths::secant(quadratic, 1.0, 2.0);

  ASSERT_TRUE(result.converged());
  EXPECT_NEAR(result.root, std::sqrt(2.0), root_tolerance);
}

TEST(Root, SecantZeroDenominator) {
  auto f = [](double) { return 1.0; };

  const auto result = ten::maths::secant(f, 1.0, 2.0);

  EXPECT_EQ(result.status, ten::maths::root_status::zero_derivative);
}

TEST(Root, SecantInvalidInitialPoints) {
  const auto result = ten::maths::secant(quadratic, 1.0, 1.0);

  EXPECT_EQ(result.status, ten::maths::root_status::invalid_input);
}

TEST(Root, SecantNonFiniteFunctionValue) {
  auto f = [](double x) {
    return x > 1.5 ? std::numeric_limits<double>::infinity() : x - 1.0;
  };

  const auto result = ten::maths::secant(f, 1.0, 2.0);

  EXPECT_EQ(result.status, ten::maths::root_status::non_finite_value);
}

// Newton-Raphson
TEST(Root, NewtonConverges) {
  const auto result = ten::maths::newton(quadratic, quadratic_derivative, 1.0);

  ASSERT_TRUE(result.converged());
  EXPECT_NEAR(result.root, std::sqrt(2.0), root_tolerance);
  EXPECT_NEAR(result.f_value, 0.0, root_tolerance);
}

TEST(Root, NewtonCubic) {
  const auto result = ten::maths::newton(cubic, cubic_derivative, 1.5);

  ASSERT_TRUE(result.converged());
  EXPECT_NEAR(result.root, 1.5213797068, root_tolerance);
}

TEST(Root, NewtonZeroDerivative) {
  auto f = [](double x) { return x * x + 1.0; };

  auto df = [](double x) { return 2.0 * x; };

  const auto result = ten::maths::newton(f, df, 0.0);

  EXPECT_EQ(result.status, ten::maths::root_status::zero_derivative);
}

TEST(Root, NewtonInvalidInitialPoint) {
  const auto result = ten::maths::newton(
      quadratic, quadratic_derivative, std::numeric_limits<double>::infinity());

  EXPECT_EQ(result.status, ten::maths::root_status::invalid_input);
}

TEST(Root, NewtonNonFiniteDerivative) {
  auto df = [](double) { return std::numeric_limits<double>::quiet_NaN(); };

  const auto result = ten::maths::newton(quadratic, df, 1.0);

  EXPECT_EQ(result.status, ten::maths::root_status::non_finite_value);
}

// Safeguarded Newton
TEST(Root, SafeguardedNewtonConverges) {
  const auto result =
      ten::maths::safeguarded_newton(cubic, cubic_derivative, 1.0, 2.0);

  ASSERT_TRUE(result.converged());
  EXPECT_NEAR(result.root, 1.5213797068, root_tolerance);
  EXPECT_NEAR(result.f_value, 0.0, root_tolerance);
}

TEST(Root, SafeguardedNewtonQuadratic) {
  const auto result =
      ten::maths::safeguarded_newton(quadratic, quadratic_derivative, 1.0, 2.0);

  ASSERT_TRUE(result.converged());
  EXPECT_NEAR(result.root, std::sqrt(2.0), root_tolerance);
}

TEST(Root, SafeguardedNewtonNoBracket) {
  const auto result =
      ten::maths::safeguarded_newton(quadratic, quadratic_derivative, 2.0, 3.0);

  EXPECT_EQ(result.status, ten::maths::root_status::no_bracket);
}

TEST(Root, SafeguardedNewtonZeroDerivativeFallsBack) {
  auto f = [](double x) { return x * x * x + 1.0; };

  auto df = [](double x) { return 3.0 * x * x; };

  const auto result = ten::maths::safeguarded_newton(f, df, -2.0, 0.0);

  ASSERT_TRUE(result.converged());
  EXPECT_NEAR(result.root, -1.0, root_tolerance);
}

TEST(Root, SafeguardedNewtonInvalidInterval) {
  const auto result =
      ten::maths::safeguarded_newton(cubic, cubic_derivative, 2.0, 1.0);

  EXPECT_EQ(result.status, ten::maths::root_status::invalid_input);
}

// Result and precision
TEST(Root, ResultResidual) {
  const ten::maths::root_result<double> result{
      2.0, -0.25, 5, ten::maths::root_status::converged};

  EXPECT_DOUBLE_EQ(result.residual(), 0.25);
  EXPECT_TRUE(result.converged());
}

TEST(Root, FloatPrecision) {
  auto f = [](float x) { return x * x - 2.0f; };

  const auto result = ten::maths::bisect<float>(f, 1.0f, 2.0f);

  ASSERT_TRUE(result.converged());
  EXPECT_NEAR(result.root, std::sqrt(2.0f), 1e-5f);
}

#endif
