#ifndef TEN_TESTS_UNARY_EXPR_HXX
#define TEN_TESTS_UNARY_EXPR_HXX

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>

#include <ten/tensor.hxx>
#include <ten/tests.hxx>

namespace {

ten::tensor<double> make_unary_input() {
  ten::tensor<double> x({4}, {1.0, 4.0, 9.0, 16.0});
  return x;
}

} // namespace

TEST(UnaryExpr, SquareRoot) {
  auto x = make_unary_input();

  auto expr = ten::sqrt(x);

  EXPECT_FALSE(expr.evaluated());

  auto result = expr.eval();

  EXPECT_TRUE(expr.evaluated());

  ten::tensor<double> expected({4}, {1.0, 2.0, 3.0, 4.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(UnaryExpr, Square) {
  auto x = make_unary_input();

  auto result = ten::sqr(x).eval();

  ten::tensor<double> expected({4}, {1.0, 16.0, 81.0, 256.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(UnaryExpr, AbsoluteValue) {
  ten::tensor<double> x({4}, {-1.0, -2.0, 3.0, -4.0});

  auto result = ten::abs(x).eval();

  ten::tensor<double> expected({4}, {1.0, 2.0, 3.0, 4.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(UnaryExpr, Power) {
  auto x = make_unary_input();

  auto result = ten::pow(x, 2.0).eval();

  ten::tensor<double> expected({4}, {1.0, 16.0, 81.0, 256.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(UnaryExpr, Exponential) {
  ten::tensor<double> x({3}, {0.0, 1.0, 2.0});

  auto result = ten::exp(x).eval();

  for (std::size_t i = 0; i < x.size(); ++i)
    EXPECT_NEAR(result[i], std::exp(x[i]), 1e-12);
}

TEST(UnaryExpr, Sine) {
  ten::tensor<double> x({3}, {0.0, 0.5, 1.0});

  auto result = ten::sin(x).eval();

  for (std::size_t i = 0; i < x.size(); ++i)
    EXPECT_NEAR(result[i], std::sin(x[i]), 1e-12);
}

TEST(UnaryExpr, Logarithm) {
  ten::tensor<double> x({3}, {1.0, 2.0, 10.0});

  auto result = ten::log(x).eval();

  for (std::size_t i = 0; i < x.size(); ++i)
    EXPECT_NEAR(result[i], std::log(x[i]), 1e-12);
}

TEST(UnaryExpr, NestedExpressions) {
  auto x = make_unary_input();

  auto expr = ten::sqrt(ten::sqr(x));

  auto result = expr.eval();

  EXPECT_TRUE(ten::tests::equal(result, x));
}

TEST(UnaryExpr, SumReduction) {
  auto x = make_unary_input();

  auto expr = ten::sum(x);
  auto result = expr.eval();

  EXPECT_DOUBLE_EQ(result.value(), 30.0);
}

TEST(UnaryExpr, MeanReduction) {
  auto x = make_unary_input();

  auto expr = ten::mean(x);
  auto result = expr.eval();

  EXPECT_DOUBLE_EQ(result.value(), 7.5);
}

TEST(UnaryExpr, MinimumReduction) {
  auto x = make_unary_input();

  auto expr = ten::min(x);
  auto result = expr.eval();

  EXPECT_DOUBLE_EQ(result.value(), 1.0);
}

TEST(UnaryExpr, MaximumReduction) {
  auto x = make_unary_input();

  auto expr = ten::max(x);
  auto result = expr.eval();

  EXPECT_DOUBLE_EQ(result.value(), 16.0);
}

TEST(UnaryExpr, EvaluationIsCached) {
  auto x = make_unary_input();

  auto expr = ten::sqr(x);

  EXPECT_FALSE(expr.evaluated());

  auto first = expr.eval();

  EXPECT_TRUE(expr.evaluated());

  auto second = expr.eval();

  EXPECT_TRUE(ten::tests::equal(first, second));
}

#endif
