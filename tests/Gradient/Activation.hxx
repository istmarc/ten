#ifndef TEN_TESTS_GRADIENT_ACTIVATION_HXX
#define TEN_TESTS_GRADIENT_ACTIVATION_HXX

#include <gtest/gtest.h>

#include <cmath>

#include "Gradient.hxx"

#include <ten/functions/activation.hxx>

// ReLU
TEST(GradientActivation, ReLU) {
  ten::tensor<double> x({4}, {-2.0, -1.0, 0.0, 3.0}, true);

  auto expression = ten::relu(x);
  ten::backward(expression);

  expect_tensor_gradient(x, {0.0, 0.0, 0.0, 1.0});
}

// Leaky ReLU
TEST(GradientActivation, LeakyReLU) {
  constexpr double alpha = 0.1;
  ten::tensor<double> x({4}, {-2.0, -1.0, 0.0, 3.0}, true);

  auto expression = ten::leaky_relu(x, alpha);
  ten::backward(expression);

  expect_tensor_gradient(x, {alpha, alpha, alpha, 1.0});
}

// Sigmoid
TEST(GradientActivation, Sigmoid) {
  ten::tensor<double> x({3}, {-1.0, 0.0, 1.0}, true);

  auto expression = ten::sigmoid(x);
  ten::backward(expression);

  auto derivative = [](double value) {
    const double s = 1.0 / (1.0 + std::exp(-value));
    return s * (1.0 - s);
  };

  expect_tensor_gradient(x,
                         {derivative(-1.0), derivative(0.0), derivative(1.0)});
}

// Softplus
TEST(GradientActivation, Softplus) {
  ten::tensor<double> x({3}, {-1.0, 0.0, 1.0}, true);

  auto expression = ten::softplus(x);
  ten::backward(expression);

  auto derivative = [](double value) { return 1.0 / (1.0 + std::exp(-value)); };

  expect_tensor_gradient(x,
                         {derivative(-1.0), derivative(0.0), derivative(1.0)});
}

// GELU
TEST(GradientActivation, GELU) {
  ten::tensor<double> x({3}, {-1.0, 0.0, 1.0}, true);

  auto expression = ten::gelu(x);
  ten::backward(expression);

  constexpr double inv_sqrt_two = 0.70710678118654752440;
  constexpr double inv_sqrt_two_pi = 0.39894228040143267794;

  auto derivative = [](double value) {
    const double cdf = 0.5 * (1.0 + std::erf(value * inv_sqrt_two));
    const double pdf = inv_sqrt_two_pi * std::exp(-0.5 * value * value);
    return cdf + value * pdf;
  };

  expect_tensor_gradient(x,
                         {derivative(-1.0), derivative(0.0), derivative(1.0)});
}

// Softmax
TEST(GradientActivation, Softmax) {
  ten::tensor<double> x({3}, {1.0, 2.0, 3.0}, true);

  auto expression = ten::softmax(x);

  // A non-unit seed is necessary to test the softmax Jacobian-vector product.
  ten::tensor<double> seed({3}, {1.0, 0.0, -1.0});
  ten::backward(expression, seed);

  const double e1 = std::exp(-2.0);
  const double e2 = std::exp(-1.0);
  const double e3 = 1.0;
  const double denominator = e1 + e2 + e3;

  const double p0 = e1 / denominator;
  const double p1 = e2 / denominator;
  const double p2 = e3 / denominator;

  const double dot = p0 - p2;

  expect_tensor_gradient(
      x, {p0 * (1.0 - dot), p1 * (0.0 - dot), p2 * (-1.0 - dot)});
}

// Scalar activation functions
TEST(GradientActivation, ScalarActivations) {
  {
    ten::scalar<double> x(-2.0, true);
    auto expression = ten::relu(x);
    ten::backward(expression);
    expect_scalar_gradient(x, 0.0);
  }

  {
    ten::scalar<double> x(-2.0, true);
    auto expression = ten::leaky_relu(x, 0.1);
    ten::backward(expression);
    expect_scalar_gradient(x, 0.1);
  }

  {
    ten::scalar<double> x(0.5, true);
    auto expression = ten::sigmoid(x);
    ten::backward(expression);

    const double s = 1.0 / (1.0 + std::exp(-0.5));
    expect_scalar_gradient(x, s * (1.0 - s));
  }

  {
    ten::scalar<double> x(0.5, true);
    auto expression = ten::softplus(x);
    ten::backward(expression);
    expect_scalar_gradient(x, 1.0 / (1.0 + std::exp(-0.5)));
  }

  {
    ten::scalar<double> x(0.5, true);
    auto expression = ten::gelu(x);
    ten::backward(expression);

    constexpr double inv_sqrt_two = 0.70710678118654752440;
    constexpr double inv_sqrt_two_pi = 0.39894228040143267794;

    const double cdf = 0.5 * (1.0 + std::erf(0.5 * inv_sqrt_two));
    const double pdf = inv_sqrt_two_pi * std::exp(-0.5 * 0.5 * 0.5);

    expect_scalar_gradient(x, cdf + 0.5 * pdf);
  }
}

#endif
