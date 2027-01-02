#ifndef TEN_TESTS_GRADIENT_LOSS_HXX
#define TEN_TESTS_GRADIENT_LOSS_HXX

#include <gtest/gtest.h>

#include <cmath>

#include "Gradient.hxx"

#include <ten/functions/loss.hxx>

// Mean squared error
TEST(GradientLoss, MeanSquaredError) {
  ten::tensor<double> prediction({3}, {1.0, 2.0, 4.0}, true);
  ten::tensor<double> target({3}, {2.0, 0.0, 1.0}, true);

  auto expression = ten::mse(prediction, target);
  ten::backward(expression);

  expect_tensor_gradient(prediction, {-2.0 / 3.0, 4.0 / 3.0, 2.0});
  expect_tensor_gradient(target, {2.0 / 3.0, -4.0 / 3.0, -2.0});
}

// Mean absolute error
TEST(GradientLoss, MeanAbsoluteError) {
  ten::tensor<double> prediction({3}, {1.0, 2.0, 4.0}, true);
  ten::tensor<double> target({3}, {2.0, 0.0, 1.0}, true);

  auto expression = ten::mae(prediction, target);
  ten::backward(expression);

  expect_tensor_gradient(prediction, {-1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0});
  expect_tensor_gradient(target, {1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0});
}

// Binary cross-entropy
TEST(GradientLoss, BinaryCrossEntropy) {
  ten::tensor<double> prediction({2}, {0.2, 0.7}, true);
  ten::tensor<double> target({2}, {0.0, 1.0}, true);

  auto expression = ten::binary_cross_entropy(prediction, target);
  ten::backward(expression);

  expect_tensor_gradient(prediction, {0.625, -1.0 / (2.0 * 0.7)});

  expect_tensor_gradient(
      target, {std::log(0.8 / 0.2) / 2.0, std::log(0.3 / 0.7) / 2.0});
}

// Categorical cross-entropy
TEST(GradientLoss, CategoricalCrossEntropy) {
  ten::tensor<double> prediction({3}, {0.2, 0.5, 0.3}, true);
  ten::tensor<double> target({3}, {0.0, 1.0, 0.0}, true);

  auto expression = ten::categorical_cross_entropy(prediction, target);
  ten::backward(expression);

  expect_tensor_gradient(prediction, {0.0, -2.0, 0.0});

  expect_tensor_gradient(target,
                         {-std::log(0.2), -std::log(0.5), -std::log(0.3)});
}

// Loss gradients with a non-unit output seed
TEST(GradientLoss, MeanSquaredErrorWithSeed) {
  ten::tensor<double> prediction({2}, {2.0, 4.0}, true);
  ten::tensor<double> target({2}, {1.0, 2.0}, true);

  auto expression = ten::mse(prediction, target);
  ten::scalar<double> seed(3.0);

  ten::backward(expression, seed);

  expect_tensor_gradient(prediction, {3.0, 6.0});
  expect_tensor_gradient(target, {-3.0, -6.0});
}

#endif
