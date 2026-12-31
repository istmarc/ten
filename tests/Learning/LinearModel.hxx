#ifndef TEN_TESTS_LEARNING_LINEAR_MODEL_HXX
#define TEN_TESTS_LEARNING_LINEAR_MODEL_HXX

#include <gtest/gtest.h>

#include <cmath>

#include <ten/learning/linear_model.hxx>
#include <ten/tensor>

namespace ten::tests::learning {

template <typename T>
void check_linear_regression(ten::ml::lm_method method,
                             double tolerance = 1e-6) {
  // y = 1 + 2*x
  ten::tensor<T> x({4}, {T(0), T(1), T(2), T(3)});
  ten::tensor<T> y({4}, {T(1), T(3), T(5), T(7)});

  ten::ml::linear_model<T> model(method);
  bool fitres = model.fit(x, y);

  ASSERT_TRUE(fitres);
  ASSERT_TRUE(model.is_fitted());
  EXPECT_EQ(model.info(), 0);

  const auto beta = model.coef();
  ASSERT_EQ(beta.rank(), 1);
  ASSERT_EQ(beta.size(), 2);

  EXPECT_NEAR(beta[0], T(1), tolerance);
  EXPECT_NEAR(beta[1], T(2), tolerance);

  const auto fitted = model.fitted();
  ASSERT_EQ(fitted.size(), y.size());

  for (std::size_t i = 0; i < y.size(); ++i)
    EXPECT_NEAR(fitted[i], y[i], tolerance);

  const auto predictions = model.predict(x);
  ASSERT_EQ(predictions.size(), y.size());

  for (std::size_t i = 0; i < y.size(); ++i)
    EXPECT_NEAR(predictions[i], y[i], tolerance);
}

} // namespace ten::tests::learning

// QR
TEST(LearningLinearModel, FitQR) {
  ten::tests::learning::check_linear_regression<double>(ten::ml::lm_method::qr);
}

TEST(LearningLinearModel, FitQRFloat) {
  ten::tests::learning::check_linear_regression<float>(ten::ml::lm_method::qr,
                                                       1e-4);
}

// LU
TEST(LearningLinearModel, FitLU) {
  // Two observations and two parameters (intercept + slope)
  // The resulting design matrix is square and nonsingular
  ten::tensor<double> x({2}, {0., 1.});
  ten::tensor<double> y({2}, {1., 3.});

  ten::ml::linear_model<double> model(ten::ml::lm_method::lu);
  model.fit(x, y);

  const auto beta = model.coef();

  ASSERT_EQ(beta.size(), 2);
  EXPECT_NEAR(beta[0], 1., 1e-10);
  EXPECT_NEAR(beta[1], 2., 1e-10);

  const auto predictions = model.predict(x);

  EXPECT_NEAR(predictions[0], 1., 1e-10);
  EXPECT_NEAR(predictions[1], 3., 1e-10);
}

// SVD
TEST(LearningLinearModel, FitSVD) {
  ten::tests::learning::check_linear_regression<double>(ten::ml::lm_method::svd,
                                                        1e-10);
}

TEST(LearningLinearModel, FitSVDWithFloat) {
  ten::tests::learning::check_linear_regression<float>(ten::ml::lm_method::svd,
                                                       1e-4);
}

// Gradient descent
TEST(LearningLinearModel, FitGradientDescent) {
  ten::tests::learning::check_linear_regression<double>(ten::ml::lm_method::gd,
                                                        1e-4);
}

TEST(LearningLinearModel, FitGradientDescentFloat) {
  ten::tests::learning::check_linear_regression<float>(ten::ml::lm_method::gd,
                                                       1e-3);
}

// Multiple features
TEST(LearningLinearModel, FitMultipleFeaturesQR) {
  // y = 1 + 2*x1 + 3*x2
  ten::tensor<double> x({5, 2}, {0, 1, 0, 1, 2, 0, 0, 1, 1, 1});

  ten::tensor<double> y({5}, {1., 3., 4., 6., 8.});

  ten::ml::linear_model<double> model(ten::ml::lm_method::qr);
  model.fit(x, y);

  const auto beta = model.coef();

  ASSERT_EQ(beta.size(), 3);
  EXPECT_NEAR(beta[0], 1., 1e-10);
  EXPECT_NEAR(beta[1], 2., 1e-10);
  EXPECT_NEAR(beta[2], 3., 1e-10);

  const auto predictions = model.predict(x);

  for (std::size_t i = 0; i < y.size(); ++i)
    EXPECT_NEAR(predictions[i], y[i], 1e-10);
}

// Fitted values and prediction consistency
TEST(LearningLinearModel, FittedAndPredictedValuesAgree) {
  ten::tensor<double> x({4}, {0., 1., 2., 3.});
  ten::tensor<double> y({4}, {1., 3., 5., 7.});

  ten::ml::linear_model<double> model(ten::ml::lm_method::qr);
  model.fit(x, y);

  const auto fitted = model.fitted();
  const auto predicted = model.predict(x);

  ASSERT_EQ(fitted.size(), predicted.size());

  for (std::size_t i = 0; i < fitted.size(); ++i)
    EXPECT_NEAR(fitted[i], predicted[i], 1e-12);
}

#endif
