#ifndef TEN_TESTS_LEARNING_GLM_HXX
#define TEN_TESTS_LEARNING_GLM_HXX

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>

#include <ten/learning/glm.hxx>
#include <ten/tensor>

using ten::ml::glm;
using ten::ml::glm_algorithm;
using ten::ml::glm_family;
using ten::ml::glm_link;
using ten::ml::glm_options;
using ten::ml::glm_penalty;

namespace ten::tests::learning::glm_tests {
inline double inverse_link(glm_link link, double eta) {
  switch (link) {
  case glm_link::identity:
    return eta;
  case glm_link::log:
    return std::exp(eta);
  case glm_link::inverse:
    return 1.0 / eta;
  case glm_link::sqrt:
    return eta * eta;
  case glm_link::logit:
    return 1.0 / (1.0 + std::exp(-eta));
  case glm_link::probit:
    return 0.5 * std::erfc(-eta / std::sqrt(2.0));
  case glm_link::cloglog:
    return -std::expm1(-std::exp(eta));
  case glm_link::inverse_square:
    return 1.0 / std::sqrt(eta);
  case glm_link::automatic:
    break;
  }
  return eta;
}

inline glm_link default_link(glm_family family) {
  switch (family) {
  case glm_family::gaussian:
    return glm_link::identity;
  case glm_family::binomial:
    return glm_link::logit;
  case glm_family::poisson:
  case glm_family::gamma:
  case glm_family::inverse_gaussian:
    return glm_link::log;
  }
  return glm_link::identity;
}

inline ten::tensor<double> make_features(std::size_t n = 20) {
  ten::tensor<double> x({n, 1});

  for (std::size_t i = 0; i < n; ++i)
    x(i, 0) = (static_cast<double>(i) - static_cast<double>(n - 1) / 2.0) / 5.0;

  return x;
}

inline ten::tensor<double> make_response(const ten::tensor<double> &x,
                                         glm_link link, double intercept = 0.8,
                                         double slope = 0.15) {
  ten::tensor<double> y({x.dim(0)});

  for (std::size_t i = 0; i < x.dim(0); ++i) {
    const double eta = intercept + slope * x(i, 0);
    y[i] = inverse_link(link, eta);
  }

  return y;
}

inline void expect_finite_predictions(const ten::tensor<double> &predictions) {
  ASSERT_EQ(predictions.rank(), 1);
  ASSERT_GT(predictions.size(), 0);

  for (std::size_t i = 0; i < predictions.size(); ++i)
    EXPECT_TRUE(std::isfinite(predictions[i]))
        << "Non-finite prediction at index " << i;
}

} // namespace ten::tests::learning::glm_tests

// Families: Gaussian, binomial, Poisson, Gamma and inverse Gaussian.
// Each test uses the family's default link
TEST(LearningGLM, GaussianFamily) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity);

  glm_options options;
  options.family = glm_family::gaussian;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  ASSERT_TRUE(model.is_fitted());
  EXPECT_EQ(model.family(), glm_family::gaussian);
  EXPECT_EQ(model.link(), glm_link::identity);
  EXPECT_LT(model.deviance(), 1e-8);

  expect_finite_predictions(model.predict(x));
}

TEST(LearningGLM, BinomialFamily) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::logit);

  glm_options options;
  options.family = glm_family::binomial;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  ASSERT_TRUE(model.is_fitted());
  EXPECT_EQ(model.family(), glm_family::binomial);
  EXPECT_EQ(model.link(), glm_link::logit);

  const auto predictions = model.predict(x);
  expect_finite_predictions(predictions);

  for (std::size_t i = 0; i < predictions.size(); ++i) {
    EXPECT_GE(predictions[i], 0.0);
    EXPECT_LE(predictions[i], 1.0);
  }
}

TEST(LearningGLM, PoissonFamily) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::log);

  glm_options options;
  options.family = glm_family::poisson;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  ASSERT_TRUE(model.is_fitted());
  EXPECT_EQ(model.family(), glm_family::poisson);
  EXPECT_EQ(model.link(), glm_link::log);

  const auto predictions = model.predict(x);
  expect_finite_predictions(predictions);

  for (std::size_t i = 0; i < predictions.size(); ++i)
    EXPECT_GT(predictions[i], 0.0);
}

TEST(LearningGLM, GammaFamily) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::log);

  glm_options options;
  options.family = glm_family::gamma;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  ASSERT_TRUE(model.is_fitted());
  EXPECT_EQ(model.family(), glm_family::gamma);
  EXPECT_EQ(model.link(), glm_link::log);

  const auto predictions = model.predict(x);
  expect_finite_predictions(predictions);

  for (std::size_t i = 0; i < predictions.size(); ++i)
    EXPECT_GT(predictions[i], 0.0);
}

TEST(LearningGLM, InverseGaussianFamily) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::log);

  glm_options options;
  options.family = glm_family::inverse_gaussian;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  ASSERT_TRUE(model.is_fitted());
  EXPECT_EQ(model.family(), glm_family::inverse_gaussian);
  EXPECT_EQ(model.link(), glm_link::log);

  const auto predictions = model.predict(x);
  expect_finite_predictions(predictions);

  for (std::size_t i = 0; i < predictions.size(); ++i)
    EXPECT_GT(predictions[i], 0.0);
}

// Link functions.
// The Gaussian family is used to exercise every supported link independently.
TEST(LearningGLM, IdentityLink) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity);

  glm_options options;
  options.family = glm_family::gaussian;
  options.link = glm_link::identity;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_EQ(model.link(), glm_link::identity);
  EXPECT_NEAR(model.predict(x)[0], y[0], 1e-5);
}

TEST(LearningGLM, LogLink) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::log);

  glm_options options;
  options.family = glm_family::gaussian;
  options.link = glm_link::log;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_EQ(model.link(), glm_link::log);
  expect_finite_predictions(model.predict(x));
}

TEST(LearningGLM, InverseLink) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::inverse);

  glm_options options;
  options.family = glm_family::gaussian;
  options.link = glm_link::inverse;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_EQ(model.link(), glm_link::inverse);
  expect_finite_predictions(model.predict(x));
}

TEST(LearningGLM, SquareRootLink) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::sqrt);

  glm_options options;
  options.family = glm_family::gaussian;
  options.link = glm_link::sqrt;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_EQ(model.link(), glm_link::sqrt);
  expect_finite_predictions(model.predict(x));
}

TEST(LearningGLM, LogitLink) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::logit);

  glm_options options;
  options.family = glm_family::gaussian;
  options.link = glm_link::logit;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_EQ(model.link(), glm_link::logit);
  expect_finite_predictions(model.predict(x));
}

TEST(LearningGLM, ProbitLink) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::probit);

  glm_options options;
  options.family = glm_family::gaussian;
  options.link = glm_link::probit;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_EQ(model.link(), glm_link::probit);
  expect_finite_predictions(model.predict(x));
}

TEST(LearningGLM, ComplementaryLogLogLink) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::cloglog);

  glm_options options;
  options.family = glm_family::gaussian;
  options.link = glm_link::cloglog;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_EQ(model.link(), glm_link::cloglog);
  expect_finite_predictions(model.predict(x));
}

TEST(LearningGLM, InverseSquareLink) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::inverse_square);

  glm_options options;
  options.family = glm_family::gaussian;
  options.link = glm_link::inverse_square;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_EQ(model.link(), glm_link::inverse_square);
  expect_finite_predictions(model.predict(x));
}

// Algorithms: IRLS, coordinate descent and L-BFGS
TEST(LearningGLM, IRLSAlgorithm) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity);

  glm_options options;
  options.family = glm_family::gaussian;
  options.algorithm = glm_algorithm::irls;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());
  EXPECT_GT(model.iterations(), 0);
}

TEST(LearningGLM, CoordinateDescentAlgorithm) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity);

  glm_options options;
  options.family = glm_family::gaussian;
  options.algorithm = glm_algorithm::coordinate_descent;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());
  EXPECT_GT(model.iterations(), 0);
}

TEST(LearningGLM, LBFGSAlgorithm) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity);

  glm_options options;
  options.family = glm_family::gaussian;
  options.algorithm = glm_algorithm::lbfgs;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());
  EXPECT_GT(model.iterations(), 0);
}

// Regularization: ridge, lasso and elastic net
TEST(LearningGLM, RidgeRegularizationIRLS) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity, 1.0, 3.0);

  glm_options ordinary_options;
  ordinary_options.family = glm_family::gaussian;

  glm<double> ordinary(ordinary_options);
  ASSERT_TRUE(ordinary.fit(x, y));

  glm_options ridge_options;
  ridge_options.family = glm_family::gaussian;
  ridge_options.penalty = glm_penalty::ridge;
  ridge_options.lambda = 0.5;

  glm<double> ridge(ridge_options);

  ASSERT_TRUE(ridge.fit(x, y));
  EXPECT_TRUE(ridge.is_fitted());
  EXPECT_LT(std::abs(ridge.coef()[1]), std::abs(ordinary.coef()[1]));
  EXPECT_TRUE(std::isfinite(ridge.objective_value()));
}

TEST(LearningGLM, RidgeRegularizationLBFGS) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity, 1.0, 3.0);

  glm_options options;
  options.family = glm_family::gaussian;
  options.algorithm = glm_algorithm::lbfgs;
  options.penalty = glm_penalty::ridge;
  options.lambda = 0.5;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());
  EXPECT_TRUE(std::isfinite(model.objective_value()));
}

TEST(LearningGLM, LassoRegularizationCoordinateDescent) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity, 1.0, 3.0);

  glm_options options;
  options.family = glm_family::gaussian;
  options.algorithm = glm_algorithm::coordinate_descent;
  options.penalty = glm_penalty::lasso;
  options.lambda = 0.5;
  options.alpha = 1.0;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());
  EXPECT_LT(std::abs(model.coef()[1]), 3.0);
  EXPECT_TRUE(std::isfinite(model.objective_value()));
}

TEST(LearningGLM, LassoRegularizationIRLS) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity, 1.0, 3.0);

  glm_options options;
  options.family = glm_family::gaussian;
  options.algorithm = glm_algorithm::irls;
  options.penalty = glm_penalty::lasso;
  options.lambda = 0.5;
  options.alpha = 1.0;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());
  EXPECT_LT(std::abs(model.coef()[1]), 3.0);
}

TEST(LearningGLM, ElasticNetRegularization) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity, 1.0, 3.0);

  glm_options options;
  options.family = glm_family::gaussian;
  options.algorithm = glm_algorithm::coordinate_descent;
  options.penalty = glm_penalty::elastic_net;
  options.lambda = 0.5;
  options.alpha = 0.5;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());
  EXPECT_LT(std::abs(model.coef()[1]), 3.0);
  EXPECT_TRUE(std::isfinite(model.objective_value()));
}

TEST(LearningGLM, InterceptIsNotPenalized) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity, 2.0, 3.0);

  glm_options options;
  options.family = glm_family::gaussian;
  options.penalty = glm_penalty::ridge;
  options.lambda = 10.0;

  glm<double> model(options);

  ASSERT_TRUE(model.fit(x, y));

  // The intercept should remain close to the data's central response.
  EXPECT_NEAR(model.coef()[0], 2.0, 1e-5);
}

// Validation and prediction
TEST(LearningGLM, RejectsInvalidResponseDimensions) {
  auto x = ten::tensor<double>({4, 1});
  auto y = ten::tensor<double>({3});

  glm<double> model;

  EXPECT_FALSE(model.fit(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(LearningGLM, RejectsInvalidBinomialResponses) {
  auto x = ten::tests::learning::glm_tests::make_features(4);
  ten::tensor<double> y({4}, {0.0, 0.2, 1.2, 1.0});

  glm_options options;
  options.family = glm_family::binomial;

  glm<double> model(options);

  EXPECT_FALSE(model.fit(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(LearningGLM, RejectsNonPositiveGammaResponses) {
  auto x = ten::tests::learning::glm_tests::make_features(4);
  ten::tensor<double> y({4}, {1.0, 2.0, 0.0, 3.0});

  glm_options options;
  options.family = glm_family::gamma;

  glm<double> model(options);

  EXPECT_FALSE(model.fit(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(LearningGLM, RejectsL1PenaltyWithLBFGS) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity);

  glm_options options;
  options.family = glm_family::gaussian;
  options.algorithm = glm_algorithm::lbfgs;
  options.penalty = glm_penalty::lasso;
  options.lambda = 0.1;

  glm<double> model(options);

  EXPECT_FALSE(model.fit(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(LearningGLM, PredictionRejectsWrongFeatureCount) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity);

  glm<double> model;
  ASSERT_TRUE(model.fit(x, y));

  ten::tensor<double> invalid_x({4, 2});

  const auto predictions = model.predict(invalid_x);
  EXPECT_EQ(predictions.size(), 0);
}

TEST(LearningGLM, LinearPredictorAndPredictionsHaveExpectedSizes) {
  using namespace ten::tests::learning::glm_tests;

  auto x = make_features();
  auto y = make_response(x, glm_link::identity);

  glm<double> model;
  ASSERT_TRUE(model.fit(x, y));

  const auto eta = model.linear_predictor(x);
  const auto predictions = model.predict(x);

  ASSERT_EQ(eta.size(), x.dim(0));
  ASSERT_EQ(predictions.size(), x.dim(0));

  for (std::size_t i = 0; i < eta.size(); ++i) {
    EXPECT_TRUE(std::isfinite(eta[i]));
    EXPECT_TRUE(std::isfinite(predictions[i]));
  }
}

#endif
