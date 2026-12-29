#ifndef TEN_TESTS_BINARY_EXPR_HXX
#define TEN_TESTS_BINARY_EXPR_HXX

#include <gtest/gtest.h>

#include <cstddef>

#include <ten/tensor.hxx>
#include <ten/tests.hxx>

namespace {

ten::tensor<double> make_binary_left() {
  ten::tensor<double> x({4}, {2.0, 4.0, 6.0, 8.0});
  return x;
}

ten::tensor<double> make_binary_right() {
  ten::tensor<double> x({4}, {1.0, 2.0, 3.0, 4.0});
  return x;
}

} // namespace

TEST(BinaryExpr, Addition) {
  auto a = make_binary_left();
  auto b = make_binary_right();

  auto expr = a + b;

  EXPECT_FALSE(expr.evaluated());

  auto result = expr.eval();

  EXPECT_TRUE(expr.evaluated());

  ten::tensor<double> expected({4}, {3.0, 6.0, 9.0, 12.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(BinaryExpr, Subtraction) {
  auto a = make_binary_left();
  auto b = make_binary_right();

  auto result = (a - b).eval();

  ten::tensor<double> expected({4}, {1.0, 2.0, 3.0, 4.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(BinaryExpr, ElementwiseMultiplication) {
  auto a = make_binary_left();
  auto b = make_binary_right();

  auto result = (a * b).eval();

  ten::tensor<double> expected({4}, {2.0, 8.0, 18.0, 32.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(BinaryExpr, ElementwiseDivision) {
  auto a = make_binary_left();
  auto b = make_binary_right();

  auto result = (a / b).eval();

  ten::tensor<double> expected({4}, {2.0, 2.0, 2.0, 2.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(BinaryExpr, TensorPlusScalar) {
  auto a = make_binary_left();

  auto result = (a + 3.0).eval();

  ten::tensor<double> expected({4}, {5.0, 7.0, 9.0, 11.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(BinaryExpr, ScalarPlusTensor) {
  auto a = make_binary_left();

  auto result = (10.0 + a).eval();

  ten::tensor<double> expected({4}, {12.0, 14.0, 16.0, 18.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(BinaryExpr, TensorMinusScalar) {
  auto a = make_binary_left();

  auto result = (a - 2.0).eval();

  ten::tensor<double> expected({4}, {0.0, 2.0, 4.0, 6.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(BinaryExpr, ScalarMinusTensor) {
  auto a = make_binary_left();

  auto result = (10.0 - a).eval();

  ten::tensor<double> expected({4}, {8.0, 6.0, 4.0, 2.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(BinaryExpr, TensorTimesScalar) {
  auto a = make_binary_left();

  auto result = (a * 2.0).eval();

  ten::tensor<double> expected({4}, {4.0, 8.0, 12.0, 16.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(BinaryExpr, ScalarTimesTensor) {
  auto a = make_binary_left();

  auto result = (2.0 * a).eval();

  ten::tensor<double> expected({4}, {4.0, 8.0, 12.0, 16.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(BinaryExpr, TensorDividedByScalar) {
  auto a = make_binary_left();

  auto result = (a / 2.0).eval();

  ten::tensor<double> expected({4}, {1.0, 2.0, 3.0, 4.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(BinaryExpr, ScalarDividedByTensor) {
  auto a = make_binary_left();

  auto result = (16.0 / a).eval();

  ten::tensor<double> expected({4}, {8.0, 4.0, 16.0 / 6.0, 2.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

TEST(BinaryExpr, NestedExpressions) {
  auto a = make_binary_left();
  auto b = make_binary_right();

  auto expr = (a + b) * 2.0 - b;

  auto result = expr.eval();

  ten::tensor<double> expected({4}, {5.0, 10.0, 15.0, 20.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}

// FIXME Mixed values
/*
TEST(BinaryExpr, MixedValueTypes) {
  ten::tensor<float> a({3});
  ten::tensor<double> b({3});

  for (std::size_t i = 0; i < 3; ++i) {
    a[i] = static_cast<float>(i + 1);
    b[i] = static_cast<double>(i + 2);
  }

  auto result = (a + b).eval();

  static_assert(std::is_same_v<typename decltype(result)::value_type, double>);

  ten::tensor<double> expected({3}, {3.0, 5.0, 7.0});

  EXPECT_TRUE(ten::tests::equal(result, expected));
}*/

TEST(BinaryExpr, EvaluationIsCached) {
  auto a = make_binary_left();
  auto b = make_binary_right();

  auto expr = a + b;

  EXPECT_FALSE(expr.evaluated());

  auto first = expr.eval();

  EXPECT_TRUE(expr.evaluated());

  auto second = expr.eval();

  EXPECT_TRUE(ten::tests::equal(first, second));
}

#endif
