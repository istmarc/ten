#ifndef TEN_TESTS_GRADIENT_GRADIENT_HXX
#define TEN_TESTS_GRADIENT_GRADIENT_HXX

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <initializer_list>

#include <ten/autograd.hxx>
#include <ten/tensor.hxx>

namespace ten::tests::gradient {

template <class Tensor>
void expect_tensor_gradient(const Tensor &input,
                            std::initializer_list<double> expected,
                            double tolerance = 1e-10) {
  const auto gradient = input.grad();

  ASSERT_EQ(gradient.size(), expected.size());

  std::size_t i = 0;
  for (const double value : expected) {
    EXPECT_NEAR(gradient[i], value, tolerance) << "gradient index " << i;
    ++i;
  }
}

template <class Scalar>
void expect_scalar_gradient(const Scalar &input, double expected,
                            double tolerance = 1e-10) {
  const auto gradient = input.grad();
  EXPECT_NEAR(gradient.value(), expected, tolerance);
}

} // namespace ten::tests::gradient

using ten::tests::gradient::expect_scalar_gradient;
using ten::tests::gradient::expect_tensor_gradient;

// Unary elementwise operations
TEST(Gradient, SquareRoot) {
  ten::tensor<double> x({3}, {1.0, 4.0, 9.0}, true);

  auto expression = ten::sqrt(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {0.5, 0.25, 1.0 / 6.0});
}

TEST(Gradient, Square) {
  ten::tensor<double> x({3}, {1.0, 2.0, 3.0}, true);

  auto expression = ten::sqr(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {2.0, 4.0, 6.0});
}

TEST(Gradient, AbsoluteValue) {
  ten::tensor<double> x({4}, {-2.0, -1.0, 0.0, 3.0}, true);

  auto expression = ten::abs(x);
  ten::backward(expression);

  // The selected subgradient at zero is zero.
  expect_tensor_gradient(x, {-1.0, -1.0, 0.0, 1.0});
}

TEST(Gradient, Power) {
  ten::tensor<double> x({3}, {1.0, 2.0, 3.0}, true);

  auto expression = ten::pow(x, 3.0);
  ten::backward(expression);

  expect_tensor_gradient(x, {3.0, 12.0, 27.0});
}

TEST(Gradient, Sine) {
  ten::tensor<double> x({3}, {0.0, 0.5, 1.0}, true);

  auto expression = ten::sin(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {1.0, std::cos(0.5), std::cos(1.0)});
}

TEST(Gradient, ArcSine) {
  ten::tensor<double> x({3}, {-0.5, 0.0, 0.5}, true);

  auto expression = ten::asin(x);
  ten::backward(expression);

  const double derivative = 1.0 / std::sqrt(0.75);
  expect_tensor_gradient(x, {derivative, 1.0, derivative});
}

TEST(Gradient, HyperbolicSine) {
  ten::tensor<double> x({3}, {-1.0, 0.0, 1.0}, true);

  auto expression = ten::sinh(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {std::cosh(1.0), 1.0, std::cosh(1.0)});
}

TEST(Gradient, Cosine) {
  ten::tensor<double> x({3}, {0.0, 0.5, 1.0}, true);

  auto expression = ten::cos(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {0.0, -std::sin(0.5), -std::sin(1.0)});
}

TEST(Gradient, ArcCosine) {
  ten::tensor<double> x({3}, {-0.5, 0.0, 0.5}, true);

  auto expression = ten::acos(x);
  ten::backward(expression);

  const double derivative = -1.0 / std::sqrt(0.75);
  expect_tensor_gradient(x, {derivative, -1.0, derivative});
}

TEST(Gradient, HyperbolicCosine) {
  ten::tensor<double> x({3}, {-1.0, 0.0, 1.0}, true);

  auto expression = ten::cosh(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {-std::sinh(1.0), 0.0, std::sinh(1.0)});
}

TEST(Gradient, Tangent) {
  ten::tensor<double> x({3}, {0.0, 0.25, 0.5}, true);

  auto expression = ten::tan(x);
  ten::backward(expression);

  auto derivative = [](double value) {
    const double t = std::tan(value);
    return 1.0 + t * t;
  };

  expect_tensor_gradient(x,
                         {derivative(0.0), derivative(0.25), derivative(0.5)});
}

TEST(Gradient, ArcTangent) {
  ten::tensor<double> x({3}, {-1.0, 0.0, 1.0}, true);

  auto expression = ten::atan(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {0.5, 1.0, 0.5});
}

TEST(Gradient, HyperbolicTangent) {
  ten::tensor<double> x({3}, {-1.0, 0.0, 1.0}, true);

  auto expression = ten::tanh(x);
  ten::backward(expression);

  const double derivative = 1.0 - std::tanh(1.0) * std::tanh(1.0);

  expect_tensor_gradient(x, {derivative, 1.0, derivative});
}

TEST(Gradient, Exponential) {
  ten::tensor<double> x({3}, {0.0, 1.0, 2.0}, true);

  auto expression = ten::exp(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {1.0, std::exp(1.0), std::exp(2.0)});
}

TEST(Gradient, Logarithm) {
  ten::tensor<double> x({3}, {1.0, 2.0, 4.0}, true);

  auto expression = ten::log(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {1.0, 0.5, 0.25});
}

TEST(Gradient, LogarithmBase10) {
  ten::tensor<double> x({3}, {1.0, 10.0, 100.0}, true);

  auto expression = ten::log10(x);
  ten::backward(expression);

  const double inverse_ln10 = 1.0 / std::log(10.0);

  expect_tensor_gradient(
      x, {inverse_ln10, inverse_ln10 / 10.0, inverse_ln10 / 100.0});
}

// Scalar unary operations
TEST(Gradient, ScalarUnaryOperations) {
  {
    ten::scalar<double> x(4.0, true);
    auto expression = ten::sqrt(x);
    ten::backward(expression);
    expect_scalar_gradient(x, 0.25);
  }

  {
    ten::scalar<double> x(3.0, true);
    auto expression = ten::sqr(x);
    ten::backward(expression);
    expect_scalar_gradient(x, 6.0);
  }

  {
    ten::scalar<double> x(-2.0, true);
    auto expression = ten::abs(x);
    ten::backward(expression);
    expect_scalar_gradient(x, -1.0);
  }

  {
    ten::scalar<double> x(2.0, true);
    auto expression = ten::pow(x, 3.0);
    ten::backward(expression);
    expect_scalar_gradient(x, 12.0);
  }

  {
    ten::scalar<double> x(0.5, true);
    auto expression = ten::sin(x);
    ten::backward(expression);
    expect_scalar_gradient(x, std::cos(0.5));
  }

  {
    ten::scalar<double> x(0.5, true);
    auto expression = ten::cos(x);
    ten::backward(expression);
    expect_scalar_gradient(x, -std::sin(0.5));
  }

  {
    ten::scalar<double> x(0.5, true);
    auto expression = ten::tan(x);
    ten::backward(expression);
    const double t = std::tan(0.5);
    expect_scalar_gradient(x, 1.0 + t * t);
  }

  {
    ten::scalar<double> x(2.0, true);
    auto expression = ten::atan(x);
    ten::backward(expression);
    expect_scalar_gradient(x, 0.2);
  }

  {
    ten::scalar<double> x(0.5, true);
    auto expression = ten::tanh(x);
    ten::backward(expression);
    const double t = std::tanh(0.5);
    expect_scalar_gradient(x, 1.0 - t * t);
  }

  {
    ten::scalar<double> x(1.0, true);
    auto expression = ten::exp(x);
    ten::backward(expression);
    expect_scalar_gradient(x, std::exp(1.0));
  }

  {
    ten::scalar<double> x(2.0, true);
    auto expression = ten::log(x);
    ten::backward(expression);
    expect_scalar_gradient(x, 0.5);
  }

  {
    ten::scalar<double> x(10.0, true);
    auto expression = ten::log10(x);
    ten::backward(expression);
    expect_scalar_gradient(x, 1.0 / (10.0 * std::log(10.0)));
  }
}

// Scalar reductions
TEST(Gradient, Sum) {
  ten::tensor<double> x({4}, {1.0, 2.0, 3.0, 4.0}, true);

  auto expression = ten::sum(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {1.0, 1.0, 1.0, 1.0});
}

TEST(Gradient, Mean) {
  ten::tensor<double> x({4}, {1.0, 2.0, 3.0, 4.0}, true);

  auto expression = ten::mean(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {0.25, 0.25, 0.25, 0.25});
}

TEST(Gradient, Minimum) {
  ten::tensor<double> x({4}, {3.0, 1.0, 4.0, 2.0}, true);

  auto expression = ten::min(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {0.0, 1.0, 0.0, 0.0});
}

TEST(Gradient, Maximum) {
  ten::tensor<double> x({4}, {3.0, 1.0, 4.0, 2.0}, true);

  auto expression = ten::max(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {0.0, 0.0, 1.0, 0.0});
}

TEST(Gradient, Product) {
  ten::tensor<double> x({3}, {2.0, 3.0, 4.0}, true);

  auto expression = ten::prod(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {12.0, 8.0, 6.0});
}

TEST(Gradient, ProductWithZero) {
  ten::tensor<double> x({3}, {2.0, 0.0, 3.0}, true);

  auto expression = ten::prod(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {0.0, 6.0, 0.0});
}

TEST(Gradient, CumulativeSum) {
  ten::tensor<double> x({4}, {1.0, 2.0, 3.0, 4.0}, true);

  auto expression = ten::cum_sum(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {4.0, 3.0, 2.0, 1.0});
}

TEST(Gradient, Variance) {
  ten::tensor<double> x({3}, {1.0, 2.0, 4.0}, true);

  auto expression = ten::var(x);
  ten::backward(expression);

  // Sample variance: divisor = n - 1.
  expect_tensor_gradient(x, {-4.0 / 3.0, -1.0 / 3.0, 5.0 / 3.0});
}

TEST(Gradient, StandardDeviation) {
  ten::tensor<double> x({3}, {1.0, 2.0, 4.0}, true);

  auto expression = ten::stddev(x);
  ten::backward(expression);

  const double standard_deviation = std::sqrt(7.0 / 3.0);

  expect_tensor_gradient(x, {-2.0 / (3.0 * standard_deviation),
                             -1.0 / (6.0 * standard_deviation),
                             5.0 / (6.0 * standard_deviation)});
}

// Axis reductions
TEST(Gradient, SumAxisColumnMajor) {
  ten::tensor<double> x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, true);

  auto expression = ten::sum(x, 1);
  ten::tensor<double> seed({2}, {10.0, 20.0});

  ten::backward(expression, seed);

  expect_tensor_gradient(x, {10.0, 20.0, 10.0, 20.0, 10.0, 20.0});
}

TEST(Gradient, MeanAxisColumnMajor) {
  ten::tensor<double> x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, true);

  auto expression = ten::mean(x, 1);
  ten::tensor<double> seed({2}, {10.0, 20.0});

  ten::backward(expression, seed);

  expect_tensor_gradient(x, {10.0 / 3.0, 20.0 / 3.0, 10.0 / 3.0, 20.0 / 3.0,
                             10.0 / 3.0, 20.0 / 3.0});
}

TEST(Gradient, SumAxisRowMajor) {
  ten::tensor<double> x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, true,
                        ten::storage_order::row_major);

  auto expression = ten::sum(x, 1);
  ten::tensor<double> seed({2}, {10.0, 20.0});

  ten::backward(expression, seed);

  expect_tensor_gradient(x, {10.0, 10.0, 10.0, 20.0, 20.0, 20.0});
}

TEST(Gradient, MeanAxisRowMajor) {
  ten::tensor<double> x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, true,
                        ten::storage_order::row_major);

  auto expression = ten::mean(x, 1);
  ten::tensor<double> seed({2}, {10.0, 20.0});

  ten::backward(expression, seed);

  expect_tensor_gradient(x, {10.0 / 3.0, 10.0 / 3.0, 10.0 / 3.0, 20.0 / 3.0,
                             20.0 / 3.0, 20.0 / 3.0});
}

// Tensor-tensor binary operations
TEST(Gradient, TensorAddition) {
  ten::tensor<double> x({3}, {2.0, 4.0, 8.0}, true);
  ten::tensor<double> y({3}, {1.0, 2.0, 4.0}, true);

  auto expression = x + y;
  ten::backward(expression);

  expect_tensor_gradient(x, {1.0, 1.0, 1.0});
  expect_tensor_gradient(y, {1.0, 1.0, 1.0});
}

TEST(Gradient, TensorSubtraction) {
  ten::tensor<double> x({3}, {2.0, 4.0, 8.0}, true);
  ten::tensor<double> y({3}, {1.0, 2.0, 4.0}, true);

  auto expression = x - y;
  ten::backward(expression);

  expect_tensor_gradient(x, {1.0, 1.0, 1.0});
  expect_tensor_gradient(y, {-1.0, -1.0, -1.0});
}

TEST(Gradient, TensorDivision) {
  ten::tensor<double> x({3}, {2.0, 4.0, 8.0}, true);
  ten::tensor<double> y({3}, {1.0, 2.0, 4.0}, true);

  auto expression = x / y;
  ten::backward(expression);

  expect_tensor_gradient(x, {1.0, 0.5, 0.25});
  expect_tensor_gradient(y, {-2.0, -1.0, -0.5});
}

TEST(Gradient, ElementwiseTensorMultiplication) {
  ten::tensor<double> x({3}, {1.0, 2.0, 3.0}, true);
  ten::tensor<double> y({3}, {4.0, 5.0, 6.0}, true);

  auto expression = x * y;
  ten::backward(expression);

  expect_tensor_gradient(x, {4.0, 5.0, 6.0});
  expect_tensor_gradient(y, {1.0, 2.0, 3.0});
}

// Matrix multiplication
TEST(Gradient, MatrixVectorMultiplication) {
  // Column-major logical matrix:
  // [ 1  3  5 ]
  // [ 2  4  6 ]
  ten::tensor<double> matrix({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, true);
  ten::tensor<double> vector({3}, {1.0, 2.0, 3.0}, true);

  auto expression = matrix * vector;
  ten::backward(expression);

  expect_tensor_gradient(matrix, {1.0, 1.0, 2.0, 2.0, 3.0, 3.0});
  expect_tensor_gradient(vector, {3.0, 7.0, 11.0});
}

TEST(Gradient, MatrixMatrixMultiplication) {
  // A = [ 1  3 ]    B = [ 5  7 ]
  //     [ 2  4 ]        [ 6  8 ]
  ten::tensor<double> a({2, 2}, {1.0, 2.0, 3.0, 4.0}, true);
  ten::tensor<double> b({2, 2}, {5.0, 6.0, 7.0, 8.0}, true);

  auto expression = a * b;
  ten::backward(expression);

  expect_tensor_gradient(a, {12.0, 12.0, 14.0, 14.0});
  expect_tensor_gradient(b, {3.0, 7.0, 3.0, 7.0});
}

// Scalar-left binary operations
TEST(Gradient, ScalarLeftAddition) {
  ten::scalar<double> s(2.0, true);
  ten::tensor<double> x({3}, {1.0, 2.0, 4.0}, true);

  auto expression = s + x;
  ten::backward(expression);

  expect_scalar_gradient(s, 3.0);
  expect_tensor_gradient(x, {1.0, 1.0, 1.0});
}

TEST(Gradient, ScalarLeftSubtraction) {
  ten::scalar<double> s(2.0, true);
  ten::tensor<double> x({3}, {1.0, 2.0, 4.0}, true);

  auto expression = s - x;
  ten::backward(expression);

  expect_scalar_gradient(s, 3.0);
  expect_tensor_gradient(x, {-1.0, -1.0, -1.0});
}

TEST(Gradient, ScalarLeftDivision) {
  ten::scalar<double> s(2.0, true);
  ten::tensor<double> x({3}, {1.0, 2.0, 4.0}, true);

  auto expression = s / x;
  ten::backward(expression);

  expect_scalar_gradient(s, 1.75);
  expect_tensor_gradient(x, {-2.0, -0.5, -0.125});
}

// Scalar-right binary operations
TEST(Gradient, ScalarRightAddition) {
  ten::tensor<double> x({3}, {1.0, 2.0, 4.0}, true);
  ten::scalar<double> s(2.0, true);

  auto expression = x + s;
  ten::backward(expression);

  expect_tensor_gradient(x, {1.0, 1.0, 1.0});
  expect_scalar_gradient(s, 3.0);
}

TEST(Gradient, ScalarRightSubtraction) {
  ten::tensor<double> x({3}, {1.0, 2.0, 4.0}, true);
  ten::scalar<double> s(2.0, true);

  auto expression = x - s;
  ten::backward(expression);

  expect_tensor_gradient(x, {1.0, 1.0, 1.0});
  expect_scalar_gradient(s, -3.0);
}

TEST(Gradient, ScalarRightDivision) {
  ten::tensor<double> x({3}, {1.0, 2.0, 4.0}, true);
  ten::scalar<double> s(2.0, true);

  auto expression = x / s;
  ten::backward(expression);

  expect_tensor_gradient(x, {0.5, 0.5, 0.5});
  expect_scalar_gradient(s, -1.75);
}

// Composed expressions
TEST(Gradient, NestedUnaryExpression) {
  ten::tensor<double> x({3}, {1.0, 2.0, 3.0}, true);

  // f(x) = sum(log(x^2 + 1))
  auto expression = ten::sum(ten::log(ten::sqr(x) + 1.0));
  ten::backward(expression);

  expect_tensor_gradient(x, {1.0, 0.8, 0.6});
}

TEST(Gradient, NestedUnaryAndBinaryExpression) {
  ten::tensor<double> x({3}, {0.2, 0.4, 0.6}, true);

  // f(x) = sum((sin(x) + cos(x)) * x)
  auto expression = ten::sum((ten::sin(x) + ten::cos(x)) * x);
  ten::backward(expression);

  auto derivative = [](double value) {
    return std::sin(value) + std::cos(value) +
           value * (std::cos(value) - std::sin(value));
  };

  expect_tensor_gradient(x,
                         {derivative(0.2), derivative(0.4), derivative(0.6)});
}

TEST(Gradient, NestedExpressionWithScalarParameter) {
  ten::scalar<double> s(1.5, true);
  ten::tensor<double> x({3}, {0.2, 0.4, 0.6}, true);

  // f(s, x) = sum(s + sin(x))
  auto expression = ten::sum(s + ten::sin(x));
  ten::backward(expression);

  expect_scalar_gradient(s, 3.0);
  expect_tensor_gradient(x, {std::cos(0.2), std::cos(0.4), std::cos(0.6)});
}

#endif
