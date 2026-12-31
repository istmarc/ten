#ifndef TEN_TESTS_LEARNING_POLYREG_HXX
#define TEN_TESTS_LEARNING_POLYREG_HXX

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>

#include <ten/learning/polyreg.hxx>
#include <ten/tensor>

namespace ten::tests::learning {

template <typename T>
void check_polynomial_fit(std::size_t degree, double tolerance) {
  constexpr std::size_t n = 8;

  ten::tensor<T> x({n});
  ten::tensor<T> y({n});

  // y = 1 + 2x + 3x^2
  for (std::size_t i = 0; i < n; ++i) {
    const T value = static_cast<T>(i) - T(3);
    x[i] = value;
    y[i] = T(1) + T(2) * value + T(3) * value * value;
  }

  ten::ml::polyreg<T> model(degree);

  ASSERT_TRUE(model.fit(x, y));
  ASSERT_TRUE(model.is_fitted());

  const auto predictions = model.predict(x);
  ASSERT_EQ(predictions.size(), n);

  for (std::size_t i = 0; i < n; ++i)
    EXPECT_NEAR(predictions[i], y[i], tolerance);
}

} // namespace ten::tests::learning

TEST(LearningPolyReg, FitLinearPolynomial) {
  ten::tensor<double> x({5}, {-2., -1., 0., 1., 2.});
  ten::tensor<double> y({5}, {-3., -1., 1., 3., 5.});

  ten::ml::polyreg<double> model(1);

  ASSERT_TRUE(model.fit(x, y));
  ASSERT_TRUE(model.is_fitted());

  const auto beta = model.coef();
  ASSERT_EQ(beta.size(), 2);

  EXPECT_NEAR(beta[0], 1., 1e-9);
  EXPECT_NEAR(beta[1], 2., 1e-9);
}

TEST(LearningPolyReg, FitQuadraticPolynomial) {
  ten::tests::learning::check_polynomial_fit<double>(2, 1e-8);
}

TEST(LearningPolyReg, FitCubicPolynomial) {
  ten::tensor<double> x({7}, {-3., -2., -1., 0., 1., 2., 3.});
  ten::tensor<double> y({7});

  // y = 2 - 3x + 4x^2 - 0.5x^3
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double v = x[i];
    y[i] = 2. - 3. * v + 4. * v * v - 0.5 * v * v * v;
  }

  ten::ml::polyreg<double> model(3);

  ASSERT_TRUE(model.fit(x, y));

  const auto beta = model.coef();
  ASSERT_EQ(beta.size(), 4);

  EXPECT_NEAR(beta[0], 2., 1e-7);
  EXPECT_NEAR(beta[1], -3., 1e-7);
  EXPECT_NEAR(beta[2], 4., 1e-7);
  EXPECT_NEAR(beta[3], -0.5, 1e-7);
}

TEST(LearningPolyReg, FitFloat) {
  ten::tests::learning::check_polynomial_fit<float>(2, 1e-4);
}

TEST(LearningPolyReg, FitHighDegreeOnScaledData) {
  constexpr std::size_t n = 12;

  ten::tensor<double> x({n});
  ten::tensor<double> y({n});

  // A degree-four polynomial on a translated and scaled domain
  for (std::size_t i = 0; i < n; ++i) {
    const double v = 100. + 2. * static_cast<double>(i);

    x[i] = v;
    y[i] =
        1. - 2. * v + 0.5 * v * v - 0.01 * v * v * v + 0.0001 * v * v * v * v;
  }

  ten::ml::polyreg<double> model(4);

  ASSERT_TRUE(model.fit(x, y));

  const auto predictions = model.predict(x);
  ASSERT_EQ(predictions.size(), n);

  for (std::size_t i = 0; i < n; ++i)
    EXPECT_NEAR(predictions[i], y[i], 1e-5);
}

TEST(LearningPolyReg, PredictNewObservations) {
  ten::tensor<double> x({5}, {-2., -1., 0., 1., 2.});
  ten::tensor<double> y({5});

  for (std::size_t i = 0; i < x.size(); ++i)
    y[i] = 1. + 2. * x[i] + 3. * x[i] * x[i];

  ten::ml::polyreg<double> model(2);

  ASSERT_TRUE(model.fit(x, y));

  ten::tensor<double> new_x({3}, {-3., 0.5, 3.});
  const auto predictions = model.predict(new_x);

  ASSERT_EQ(predictions.size(), 3);

  EXPECT_NEAR(predictions[0], 22., 1e-8);
  EXPECT_NEAR(predictions[1], 2.75, 1e-8);
  EXPECT_NEAR(predictions[2], 34., 1e-8);
}

TEST(LearningPolyReg, FittedAndPredictedAgree) {
  ten::tensor<double> x({5}, {-2., -1., 0., 1., 2.});
  ten::tensor<double> y({5});

  for (std::size_t i = 0; i < x.size(); ++i)
    y[i] = 1. + 2. * x[i] + 3. * x[i] * x[i];

  ten::ml::polyreg<double> model(2);

  ASSERT_TRUE(model.fit(x, y));

  const auto fitted = model.fitted();
  const auto predicted = model.predict(x);

  ASSERT_EQ(fitted.size(), predicted.size());

  for (std::size_t i = 0; i < fitted.size(); ++i)
    EXPECT_NEAR(fitted[i], predicted[i], 1e-10);
}

TEST(LearningPolyReg, RejectInvalidDimensions) {
  ten::tensor<double> x({4}, {0., 1., 2., 3.});
  ten::tensor<double> y({3}, {1., 3., 5.});

  ten::ml::polyreg<double> model(1);

  EXPECT_FALSE(model.fit(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(LearningPolyReg, RejectNonFiniteInput) {
  ten::tensor<double> x({4},
                        {0., 1., std::numeric_limits<double>::quiet_NaN(), 3.});
  ten::tensor<double> y({4}, {1., 3., 5., 7.});

  ten::ml::polyreg<double> model(1);

  EXPECT_FALSE(model.fit(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(LearningPolyReg, RejectInsufficientObservations) {
  ten::tensor<double> x({2}, {0., 1.});
  ten::tensor<double> y({2}, {1., 3.});

  // Three coefficients require at least three observations
  ten::ml::polyreg<double> model(2);

  EXPECT_FALSE(model.fit(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(LearningPolyReg, RejectEmptyInput) {
  ten::tensor<double> x({0});
  ten::tensor<double> y({0});

  ten::ml::polyreg<double> model(1);

  EXPECT_FALSE(model.fit(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(LearningPolyReg, PredictBeforeFit) {
  ten::tensor<double> x({3}, {0., 1., 2.});

  ten::ml::polyreg<double> model(2);

  EXPECT_FALSE(model.is_fitted());

  const auto predictions = model.predict(x);
  EXPECT_EQ(predictions.size(), 0);
}

TEST(LearningPolyReg, FitWithoutStoringPredictions) {
  ten::tensor<double> x({4}, {0., 1., 2., 3.});
  ten::tensor<double> y({4}, {1., 3., 5., 7.});

  ten::ml::polyreg<double> model(1);

  ASSERT_TRUE(model.fit(x, y, false));
  ASSERT_TRUE(model.is_fitted());

  EXPECT_EQ(model.fitted().size(), 0);

  const auto predictions = model.predict(x);
  ASSERT_EQ(predictions.size(), y.size());

  for (std::size_t i = 0; i < y.size(); ++i)
    EXPECT_NEAR(predictions[i], y[i], 1e-9);
}

TEST(LearningPolyReg, ExposesModelDiagnostics) {
  ten::tensor<double> x({5}, {-2., -1., 0., 1., 2.});
  ten::tensor<double> y({5}, {1., 3., 5., 7., 9.});

  ten::ml::polyreg<double> model(1);

  ASSERT_TRUE(model.fit(x, y));

  EXPECT_EQ(model.degree(), 1);
  EXPECT_TRUE(model.is_fitted());
  EXPECT_EQ(model.rank(), 2);
  EXPECT_EQ(model.info(), 0);
  EXPECT_GT(model.scale(), 0.);
  EXPECT_TRUE(std::isfinite(model.center()));
}

TEST(LearningPolyReg, ScaledCoefficientsAreAvailable) {
  ten::tensor<double> x({5}, {-2., -1., 0., 1., 2.});
  ten::tensor<double> y({5}, {1., 3., 5., 7., 9.});

  ten::ml::polyreg<double> model(1);

  ASSERT_TRUE(model.fit(x, y));

  const auto beta = model.scaled_coef();
  ASSERT_EQ(beta.size(), 2);

  EXPECT_TRUE(std::isfinite(beta[0]));
  EXPECT_TRUE(std::isfinite(beta[1]));
}

#endif
