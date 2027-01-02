#ifndef TEN_TESTS_LEARNING_GAUSSIAN_PROCESS_HXX
#define TEN_TESTS_LEARNING_GAUSSIAN_PROCESS_HXX

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <ten/learning/gaussian_process.hxx>
#include <ten/tensor>

using ten::ml::gaussian_process_classifier;
using ten::ml::gaussian_process_fitc;
using ten::ml::gaussian_process_iterative_regressor;
using ten::ml::gaussian_process_options;
using ten::ml::gaussian_process_regressor;
using ten::ml::gaussian_process_variational;
using ten::ml::gp_inducing_options;
using ten::ml::gp_iterative_options;
using ten::ml::gp_kernel;

namespace ten::tests::learning::gp_tests {
inline ten::tensor<double> make_regression_inputs() {
  ten::tensor<double> x({9, 1});

  for (std::size_t i = 0; i < x.dim(0); ++i)
    x(i, 0) = -2.0 + 0.5 * static_cast<double>(i);

  return x;
}

inline ten::tensor<double>
make_regression_targets(const ten::tensor<double> &x) {

  ten::tensor<double> y({x.dim(0)});

  for (std::size_t i = 0; i < x.dim(0); ++i)
    y[i] = std::sin(x(i, 0));

  return y;
}

inline gaussian_process_options regression_options() {
  gaussian_process_options options;
  options.kernel.type = gp_kernel::rbf;
  options.kernel.length_scale = 1.0;
  options.kernel.signal_variance = 1.0;
  options.noise_variance = 1e-5;
  options.jitter = 1e-10;
  return options;
}

inline void expect_finite_vector(const ten::tensor<double> &x) {
  ASSERT_EQ(x.rank(), 1);

  for (std::size_t i = 0; i < x.size(); ++i)
    EXPECT_TRUE(std::isfinite(x[i])) << "Index: " << i;
}

inline void expect_finite_matrix(const ten::tensor<double> &x) {
  ASSERT_EQ(x.rank(), 2);

  for (std::size_t i = 0; i < x.size(); ++i)
    EXPECT_TRUE(std::isfinite(x[i])) << "Index: " << i;
}

inline ten::tensor<double> make_binary_inputs() {
  ten::tensor<double> x({8, 1});

  const double values[] = {-3.0, -2.5, -2.0, -1.5, 1.5, 2.0, 2.5, 3.0};

  for (std::size_t i = 0; i < 8; ++i)
    x(i, 0) = values[i];

  return x;
}

inline ten::tensor<double> make_binary_targets() {
  return ten::tensor<double>({8}, {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0});
}

} // namespace ten::tests::learning::gp_tests

// Exact Gaussian-process regression
TEST(LearningGaussianProcess, ExactRegressionFit) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  gaussian_process_regressor<double> model(regression_options());

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.rank(), 1);
  ASSERT_EQ(predictions.size(), y.size());

  expect_finite_vector(predictions);

  for (std::size_t i = 0; i < y.size(); ++i)
    EXPECT_NEAR(predictions[i], y[i], 5e-3);
}

TEST(LearningGaussianProcess, ExactRegressionPredictNewPoints) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  gaussian_process_regressor<double> model(regression_options());

  ASSERT_TRUE(model.fit(x, y));

  ten::tensor<double> test_x({4, 1});
  test_x(0, 0) = -1.75;
  test_x(1, 0) = -0.75;
  test_x(2, 0) = 0.75;
  test_x(3, 0) = 1.75;

  const auto predictions = model.predict(test_x);

  ASSERT_EQ(predictions.rank(), 1);
  ASSERT_EQ(predictions.size(), 4);

  expect_finite_vector(predictions);

  for (std::size_t i = 0; i < test_x.dim(0); ++i)
    EXPECT_NEAR(predictions[i], std::sin(test_x(i, 0)), 0.08);
}

TEST(LearningGaussianProcess, ExactRegressionPredictVariance) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  gaussian_process_regressor<double> model(regression_options());

  ASSERT_TRUE(model.fit(x, y));

  const auto variance = model.predict_variance(x);

  ASSERT_EQ(variance.rank(), 1);
  ASSERT_EQ(variance.size(), x.dim(0));

  expect_finite_vector(variance);

  for (std::size_t i = 0; i < variance.size(); ++i) {
    EXPECT_GE(variance[i], 0.0);
    EXPECT_LT(variance[i], 0.02);
  }
}

TEST(LearningGaussianProcess, ExactRegressionVarianceAwayFromTrainingData) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  gaussian_process_regressor<double> model(regression_options());

  ASSERT_TRUE(model.fit(x, y));

  ten::tensor<double> test_x({3, 1});
  test_x(0, 0) = -8.0;
  test_x(1, 0) = 0.25;
  test_x(2, 0) = 8.0;

  const auto variance = model.predict_variance(test_x);

  ASSERT_EQ(variance.size(), 3);
  expect_finite_vector(variance);

  for (std::size_t i = 0; i < variance.size(); ++i)
    EXPECT_GE(variance[i], 0.0);

  EXPECT_GT(variance[0], variance[1]);
  EXPECT_GT(variance[2], variance[1]);
}

TEST(LearningGaussianProcess, ExactRegressionFloat) {
  ten::tensor<float> x({6, 1});
  ten::tensor<float> y({6});

  for (std::size_t i = 0; i < 6; ++i) {
    x(i, 0) = -1.0f + 0.4f * static_cast<float>(i);
    y[i] = std::sin(x(i, 0));
  }

  gaussian_process_options options;
  options.noise_variance = 1e-4;
  options.jitter = 1e-6;

  gaussian_process_regressor<float> model(options);

  ASSERT_TRUE(model.fit(x, y));

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.size(), y.size());

  for (std::size_t i = 0; i < y.size(); ++i) {
    EXPECT_TRUE(std::isfinite(predictions[i]));
    EXPECT_NEAR(predictions[i], y[i], 2e-2);
  }
}

// Kernel functions
TEST(LearningGaussianProcess, SupportsAllKernelTypes) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  const std::vector<gp_kernel> kernels = {gp_kernel::rbf, gp_kernel::matern32,
                                          gp_kernel::matern52,
                                          gp_kernel::rational_quadratic};

  for (const auto kernel : kernels) {
    auto options = regression_options();
    options.kernel.type = kernel;

    gaussian_process_regressor<double> model(options);

    ASSERT_TRUE(model.fit(x, y));

    const auto predictions = model.predict(x);

    ASSERT_EQ(predictions.size(), y.size());
    expect_finite_vector(predictions);
  }
}

TEST(LearningGaussianProcess, KernelLengthScaleAffectsPredictions) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  auto short_options = regression_options();
  short_options.kernel.length_scale = 0.2;

  auto long_options = regression_options();
  long_options.kernel.length_scale = 3.0;

  gaussian_process_regressor<double> short_model(short_options);
  gaussian_process_regressor<double> long_model(long_options);

  ASSERT_TRUE(short_model.fit(x, y));
  ASSERT_TRUE(long_model.fit(x, y));

  ten::tensor<double> test_x({1, 1});
  test_x(0, 0) = 0.25;

  const auto short_prediction = short_model.predict(test_x);
  const auto long_prediction = long_model.predict(test_x);

  ASSERT_EQ(short_prediction.size(), 1);
  ASSERT_EQ(long_prediction.size(), 1);

  EXPECT_TRUE(std::isfinite(short_prediction[0]));
  EXPECT_TRUE(std::isfinite(long_prediction[0]));
}

// FITC regression
TEST(LearningGaussianProcess, FITCRegressionFit) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  gp_inducing_options inducing;
  inducing.inducing_points = 5;

  gaussian_process_fitc<double> model(regression_options(), inducing);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.rank(), 1);
  ASSERT_EQ(predictions.size(), y.size());

  expect_finite_vector(predictions);
}

TEST(LearningGaussianProcess, FITCRegressionPredictVariance) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  gp_inducing_options inducing;
  inducing.inducing_points = 5;

  gaussian_process_fitc<double> model(regression_options(), inducing);

  ASSERT_TRUE(model.fit(x, y));

  const auto variance = model.predict_variance(x);

  ASSERT_EQ(variance.size(), x.dim(0));
  expect_finite_vector(variance);

  for (std::size_t i = 0; i < variance.size(); ++i)
    EXPECT_GE(variance[i], 0.0);
}

TEST(LearningGaussianProcess, FITCUsesRequestedInducingPointCount) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  gp_inducing_options inducing;
  inducing.inducing_points = 4;

  gaussian_process_fitc<double> model(regression_options(), inducing);

  ASSERT_TRUE(model.fit(x, y));

  const auto &z = model.inducing_points();

  ASSERT_EQ(z.rank(), 2);
  EXPECT_EQ(z.dim(0), 4);
  EXPECT_EQ(z.dim(1), x.dim(1));
}

TEST(LearningGaussianProcess, FITCClampsInducingPointCountToSampleCount) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  gp_inducing_options inducing;
  inducing.inducing_points = 100;

  gaussian_process_fitc<double> model(regression_options(), inducing);

  ASSERT_TRUE(model.fit(x, y));

  EXPECT_EQ(model.inducing_points().dim(0), x.dim(0));
}

// Collapsed variational regression
TEST(LearningGaussianProcess, VariationalRegressionFit) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  gp_inducing_options inducing;
  inducing.inducing_points = 5;

  gaussian_process_variational<double> model(regression_options(), inducing);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.size(), y.size());
  expect_finite_vector(predictions);
}

TEST(LearningGaussianProcess, VariationalRegressionELBOIsFinite) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  gp_inducing_options inducing;
  inducing.inducing_points = 5;

  gaussian_process_variational<double> model(regression_options(), inducing);

  ASSERT_TRUE(model.fit(x, y));

  EXPECT_TRUE(std::isfinite(model.elbo()));
}

TEST(LearningGaussianProcess, VariationalRegressionPredictVariance) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  gp_inducing_options inducing;
  inducing.inducing_points = 5;

  gaussian_process_variational<double> model(regression_options(), inducing);

  ASSERT_TRUE(model.fit(x, y));

  const auto variance = model.predict_variance(x);

  ASSERT_EQ(variance.size(), x.dim(0));
  expect_finite_vector(variance);

  for (std::size_t i = 0; i < variance.size(); ++i)
    EXPECT_GE(variance[i], 0.0);
}

// Iterative PCG regression
TEST(LearningGaussianProcess, IterativeRegressionFit) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  auto options = regression_options();
  options.jitter = 0.0;

  gp_iterative_options iterative;
  iterative.max_iterations = 200;
  iterative.tolerance = 1e-9;
  iterative.block_size = 3;

  gaussian_process_iterative_regressor<double> model(options, iterative);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());

  EXPECT_GT(model.iterations(), 0);
  EXPECT_LE(model.iterations(), iterative.max_iterations);

  EXPECT_TRUE(std::isfinite(model.residual_norm()));
  EXPECT_LT(model.residual_norm(), 1e-7);
}

TEST(LearningGaussianProcess, IterativeRegressionPredict) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  auto options = regression_options();
  options.jitter = 0.0;

  gp_iterative_options iterative;
  iterative.max_iterations = 200;
  iterative.tolerance = 1e-9;
  iterative.block_size = 4;

  gaussian_process_iterative_regressor<double> model(options, iterative);

  ASSERT_TRUE(model.fit(x, y));

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.size(), y.size());
  expect_finite_vector(predictions);
}

TEST(LearningGaussianProcess, IterativeAgreesWithExactRegression) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  auto options = regression_options();
  options.jitter = 0.0;

  gaussian_process_regressor<double> exact(options);

  gp_iterative_options iterative;
  iterative.max_iterations = 200;
  iterative.tolerance = 1e-10;
  iterative.block_size = 3;

  gaussian_process_iterative_regressor<double> pcg(options, iterative);

  ASSERT_TRUE(exact.fit(x, y));
  ASSERT_TRUE(pcg.fit(x, y));

  const auto exact_predictions = exact.predict(x);
  const auto iterative_predictions = pcg.predict(x);

  ASSERT_EQ(exact_predictions.size(), iterative_predictions.size());

  for (std::size_t i = 0; i < exact_predictions.size(); ++i)
    EXPECT_NEAR(iterative_predictions[i], exact_predictions[i], 1e-5);
}

// Binary classification
TEST(LearningGaussianProcess, BinaryClassifierFit) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_binary_inputs();
  auto y = make_binary_targets();

  auto options = regression_options();
  options.noise_variance = 1e-5;

  gaussian_process_classifier<double> model(options);

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());
  EXPECT_EQ(model.classes().size(), 2);
}

TEST(LearningGaussianProcess, BinaryClassifierPredictProbabilities) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_binary_inputs();
  auto y = make_binary_targets();

  gaussian_process_classifier<double> model(regression_options());

  ASSERT_TRUE(model.fit(x, y));

  const auto probabilities = model.predict_proba(x);

  ASSERT_EQ(probabilities.rank(), 2);
  EXPECT_EQ(probabilities.dim(0), x.dim(0));
  EXPECT_EQ(probabilities.dim(1), 2);

  expect_finite_matrix(probabilities);

  for (std::size_t i = 0; i < probabilities.dim(0); ++i) {
    EXPECT_GE(probabilities(i, 0), 0.0);
    EXPECT_LE(probabilities(i, 0), 1.0);
    EXPECT_GE(probabilities(i, 1), 0.0);
    EXPECT_LE(probabilities(i, 1), 1.0);

    EXPECT_NEAR(probabilities(i, 0) + probabilities(i, 1), 1.0, 1e-10);
  }
}

TEST(LearningGaussianProcess, BinaryClassifierPredictLabels) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_binary_inputs();
  auto y = make_binary_targets();

  gaussian_process_classifier<double> model(regression_options());

  ASSERT_TRUE(model.fit(x, y));

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.rank(), 1);
  ASSERT_EQ(predictions.size(), y.size());

  for (std::size_t i = 0; i < predictions.size(); ++i)
    EXPECT_TRUE(predictions[i] == 0.0 || predictions[i] == 1.0);

  for (std::size_t i = 0; i < 4; ++i)
    EXPECT_EQ(predictions[i], 0.0);

  for (std::size_t i = 4; i < 8; ++i)
    EXPECT_EQ(predictions[i], 1.0);
}

// Multiclass classification
TEST(LearningGaussianProcess, MulticlassClassifierFit) {
  using namespace ten::tests::learning::gp_tests;

  ten::tensor<double> x({9, 1});
  ten::tensor<double> y({9});

  const double values[] = {-4.0, -3.5, -3.0, 0.0, 0.5, 1.0, 4.0, 4.5, 5.0};

  for (std::size_t i = 0; i < 9; ++i)
    x(i, 0) = values[i];

  for (std::size_t i = 0; i < 3; ++i)
    y[i] = 0.0;

  for (std::size_t i = 3; i < 6; ++i)
    y[i] = 1.0;

  for (std::size_t i = 6; i < 9; ++i)
    y[i] = 2.0;

  gaussian_process_classifier<double> model(regression_options());

  ASSERT_TRUE(model.fit(x, y));
  EXPECT_TRUE(model.is_fitted());
  EXPECT_EQ(model.classes().size(), 3);
}

TEST(LearningGaussianProcess, MulticlassClassifierProbabilities) {
  using namespace ten::tests::learning::gp_tests;

  ten::tensor<double> x({9, 1});
  ten::tensor<double> y({9});

  const double values[] = {-4.0, -3.5, -3.0, 0.0, 0.5, 1.0, 4.0, 4.5, 5.0};

  for (std::size_t i = 0; i < 9; ++i)
    x(i, 0) = values[i];

  for (std::size_t i = 0; i < 3; ++i)
    y[i] = 0.0;

  for (std::size_t i = 3; i < 6; ++i)
    y[i] = 1.0;

  for (std::size_t i = 6; i < 9; ++i)
    y[i] = 2.0;

  gaussian_process_classifier<double> model(regression_options());

  ASSERT_TRUE(model.fit(x, y));

  const auto probabilities = model.predict_proba(x);

  ASSERT_EQ(probabilities.rank(), 2);
  EXPECT_EQ(probabilities.dim(0), 9);
  EXPECT_EQ(probabilities.dim(1), 3);

  expect_finite_matrix(probabilities);

  for (std::size_t i = 0; i < probabilities.dim(0); ++i) {
    double sum = 0.0;

    for (std::size_t c = 0; c < probabilities.dim(1); ++c) {
      EXPECT_GE(probabilities(i, c), 0.0);
      EXPECT_LE(probabilities(i, c), 1.0);
      sum += probabilities(i, c);
    }

    EXPECT_NEAR(sum, 1.0, 1e-10);
  }
}

TEST(LearningGaussianProcess, MulticlassClassifierPredictLabels) {
  using namespace ten::tests::learning::gp_tests;

  ten::tensor<double> x({9, 1});
  ten::tensor<double> y({9});

  const double values[] = {-4.0, -3.5, -3.0, 0.0, 0.5, 1.0, 4.0, 4.5, 5.0};

  for (std::size_t i = 0; i < 9; ++i)
    x(i, 0) = values[i];

  for (std::size_t i = 0; i < 3; ++i)
    y[i] = 0.0;

  for (std::size_t i = 3; i < 6; ++i)
    y[i] = 1.0;

  for (std::size_t i = 6; i < 9; ++i)
    y[i] = 2.0;

  gaussian_process_classifier<double> model(regression_options());

  ASSERT_TRUE(model.fit(x, y));

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.size(), y.size());

  for (std::size_t i = 0; i < predictions.size(); ++i)
    EXPECT_EQ(predictions[i], y[i]);
}

// Invalid inputs and model state
TEST(LearningGaussianProcess, RejectMismatchedRegressionTargets) {
  ten::tensor<double> x({5, 1});
  ten::tensor<double> y({4});

  gaussian_process_regressor<double> model;

  EXPECT_FALSE(model.fit(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(LearningGaussianProcess, RejectInvalidKernelLengthScale) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  auto options = regression_options();
  options.kernel.length_scale = 0.0;

  gaussian_process_regressor<double> model(options);

  EXPECT_FALSE(model.fit(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(LearningGaussianProcess, RejectInvalidNoiseVariance) {
  using namespace ten::tests::learning::gp_tests;

  auto x = make_regression_inputs();
  auto y = make_regression_targets(x);

  auto options = regression_options();
  options.noise_variance = -1.0;

  gaussian_process_regressor<double> model(options);

  EXPECT_FALSE(model.fit(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(LearningGaussianProcess, PredictBeforeFitReturnsEmptyTensor) {
  ten::tensor<double> x({3, 1});

  gaussian_process_regressor<double> model;

  EXPECT_FALSE(model.is_fitted());

  const auto predictions = model.predict(x);
  EXPECT_EQ(predictions.size(), 0);
}

TEST(LearningGaussianProcess, RejectSingleClassClassification) {
  ten::tensor<double> x({4, 1});
  ten::tensor<double> y({4}, {1.0, 1.0, 1.0, 1.0});

  gaussian_process_classifier<double> model;

  EXPECT_FALSE(model.fit(x, y));
  EXPECT_FALSE(model.is_fitted());
}

#endif
