#ifndef TEN_TESTS_LEARNING_KDE_KDE_HXX
#define TEN_TESTS_LEARNING_KDE_KDE_HXX

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>

#include <ten/learning/kde.hxx>
#include <ten/tensor>

namespace ten::tests::learning {

inline auto make_kde_sample() -> ten::tensor<double> {
  return ten::tensor<double>(
      {10}, {-2.0, -1.5, -1.2, -0.5, -0.2, 0.1, 0.4, 0.8, 1.2, 1.8});
}

template <typename T> void check_kde_density(double tolerance) {
  ten::tensor<T> data(
      {8}, {T(-2), T(-1.5), T(-1), T(-0.5), T(0.5), T(1), T(1.5), T(2)});

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = T(0.5);
  options.grid_size = 256;

  ten::ml::kde<T> model(options);

  ASSERT_TRUE(model.fit(data));
  ASSERT_TRUE(model.is_fitted());

  const auto &grid = model.grid();
  const auto &density = model.density();

  ASSERT_EQ(grid.size(), options.grid_size);
  ASSERT_EQ(density.size(), options.grid_size);

  for (std::size_t i = 0; i < density.size(); ++i) {
    EXPECT_TRUE(std::isfinite(static_cast<double>(density[i])));
    EXPECT_GE(density[i], T(0));
  }

  const T spacing =
      (grid[grid.size() - 1] - grid[0]) / static_cast<T>(grid.size() - 1);

  T integral = T(0);

  for (std::size_t i = 1; i < density.size(); ++i) {
    integral += (density[i - 1] + density[i]) * spacing / T(2);
  }

  EXPECT_NEAR(static_cast<double>(integral), 1.0, tolerance);
}

} // namespace ten::tests::learning

TEST(KDE, FitWithFixedBandwidth) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.4;
  options.grid_size = 128;

  ten::ml::kde<double> model(options);

  EXPECT_FALSE(model.is_fitted());

  ASSERT_TRUE(model.fit(data));

  EXPECT_TRUE(model.is_fitted());
  EXPECT_GT(model.bandwidth(), 0.0);
  EXPECT_NEAR(model.bandwidth(), 0.4, 1e-12);
}

TEST(KDE, GridAndDensityHaveExpectedSize) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 256;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  const auto &grid = model.grid();
  const auto &density = model.density();

  EXPECT_EQ(grid.size(), 256);
  EXPECT_EQ(density.size(), 256);

  EXPECT_LT(grid[0], grid[grid.size() - 1]);

  for (std::size_t i = 1; i < grid.size(); ++i)
    EXPECT_GT(grid[i], grid[i - 1]);
}

TEST(KDE, DensityValuesAreFiniteAndNonNegative) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 128;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  for (const auto value : model.density()) {
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_GE(value, 0.0);
  }
}

TEST(KDE, DensityIsApproximatelyNormalized) {
  ten::tests::learning::check_kde_density<double>(2e-2);
}

TEST(KDE, FloatDensityIsApproximatelyNormalized) {
  ten::tests::learning::check_kde_density<float>(3e-2);
}

TEST(KDE, PredictReturnsFiniteNonNegativeValues) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 256;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  ten::tensor<double> queries({5}, {-2.0, -1.0, 0.0, 1.0, 2.0});

  const auto predictions = model.predict(queries);

  ASSERT_EQ(predictions.size(), queries.size());

  for (const auto value : predictions) {
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_GE(value, 0.0);
  }
}

TEST(KDE, PredictAtSampleLocations) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 512;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  const auto predictions = model.predict(data);

  ASSERT_EQ(predictions.size(), data.size());

  for (std::size_t i = 0; i < predictions.size(); ++i) {
    EXPECT_TRUE(std::isfinite(predictions[i]));
    EXPECT_GT(predictions[i], 0.0);
  }
}

TEST(KDE, GaussianKernel) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.kernel = ten::ml::kde_kernel::gaussian;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 128;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  EXPECT_TRUE(model.is_fitted());

  for (const auto value : model.density()) {
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_GE(value, 0.0);
  }
}

TEST(KDE, EpanechnikovKernel) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.kernel = ten::ml::kde_kernel::epanechnikov;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 128;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  for (const auto value : model.density()) {
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_GE(value, 0.0);
  }
}

TEST(KDE, UniformKernel) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.kernel = ten::ml::kde_kernel::uniform;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 128;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  for (const auto value : model.density()) {
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_GE(value, 0.0);
  }
}

TEST(KDE, TriangularKernel) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.kernel = ten::ml::kde_kernel::triangular;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 128;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  for (const auto value : model.density()) {
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_GE(value, 0.0);
  }
}

TEST(KDE, BiweightKernel) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.kernel = ten::ml::kde_kernel::biweight;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 128;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  for (const auto value : model.density()) {
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_GE(value, 0.0);
  }
}

TEST(KDE, TriweightKernel) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.kernel = ten::ml::kde_kernel::triweight;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 128;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  for (const auto value : model.density()) {
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_GE(value, 0.0);
  }
}

TEST(KDE, CosineKernel) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.kernel = ten::ml::kde_kernel::cosine;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 128;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  for (const auto value : model.density()) {
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_GE(value, 0.0);
  }
}

TEST(KDE, ScottBandwidthSelection) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::scott;
  options.grid_size = 128;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  EXPECT_TRUE(model.is_fitted());
  EXPECT_TRUE(std::isfinite(model.bandwidth()));
  EXPECT_GT(model.bandwidth(), 0.0);
}

TEST(KDE, SilvermanBandwidthSelection) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::silverman;
  options.grid_size = 128;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  EXPECT_TRUE(model.is_fitted());
  EXPECT_TRUE(std::isfinite(model.bandwidth()));
  EXPECT_GT(model.bandwidth(), 0.0);
}

TEST(KDE, LeastSquaresCrossValidation) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::least_squares_cv;
  options.grid_size = 128;
  options.cv_candidates = 5;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  EXPECT_TRUE(model.is_fitted());
  EXPECT_TRUE(std::isfinite(model.bandwidth()));
  EXPECT_GT(model.bandwidth(), 0.0);
}

TEST(KDE, LikelihoodCrossValidation) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::likelihood_cv;
  options.grid_size = 128;
  options.cv_candidates = 5;

  ten::ml::kde<double> model(options);

  ASSERT_TRUE(model.fit(data));

  EXPECT_TRUE(model.is_fitted());
  EXPECT_TRUE(std::isfinite(model.bandwidth()));
  EXPECT_GT(model.bandwidth(), 0.0);
}

TEST(KDE, RejectEmptyInput) {
  ten::tensor<double> data({0});

  ten::ml::kde<double> model;

  EXPECT_FALSE(model.fit(data));
  EXPECT_FALSE(model.is_fitted());
}

TEST(KDE, RejectNonFiniteInput) {
  ten::tensor<double> data(
      {5}, {0.0, 1.0, std::numeric_limits<double>::quiet_NaN(), 3.0, 4.0});

  ten::ml::kde<double> model;

  EXPECT_FALSE(model.fit(data));
  EXPECT_FALSE(model.is_fitted());
}

TEST(KDE, RejectInfiniteInput) {
  ten::tensor<double> data(
      {5}, {0.0, 1.0, std::numeric_limits<double>::infinity(), 3.0, 4.0});

  ten::ml::kde<double> model;

  EXPECT_FALSE(model.fit(data));
  EXPECT_FALSE(model.is_fitted());
}

TEST(KDE, RejectInvalidFixedBandwidth) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.0;

  ten::ml::kde<double> model(options);

  EXPECT_FALSE(model.fit(data));
  EXPECT_FALSE(model.is_fitted());
}

TEST(KDE, RejectInvalidGridSize) {
  const auto data = ten::tests::learning::make_kde_sample();

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 1;

  ten::ml::kde<double> model(options);

  EXPECT_FALSE(model.fit(data));
  EXPECT_FALSE(model.is_fitted());
}

TEST(KDE, PredictBeforeFitReturnsEmptyTensor) {
  ten::ml::kde<double> model;

  ten::tensor<double> queries({3}, {-1.0, 0.0, 1.0});

  EXPECT_FALSE(model.is_fitted());

  const auto predictions = model.predict(queries);

  EXPECT_EQ(predictions.size(), 0);
}

TEST(KDE, FitFloatData) {
  ten::tensor<float> data({8},
                          {-2.f, -1.5f, -1.f, -0.5f, 0.5f, 1.f, 1.5f, 2.f});

  ten::ml::kde_options options;
  options.bandwidth_method = ten::ml::kde_bandwidth_method::fixed;
  options.bandwidth = 0.5;
  options.grid_size = 128;

  ten::ml::kde<float> model(options);

  ASSERT_TRUE(model.fit(data));

  EXPECT_TRUE(model.is_fitted());
  EXPECT_GT(model.bandwidth(), 0.f);

  const auto predictions = model.predict(data);

  ASSERT_EQ(predictions.size(), data.size());

  for (const auto value : predictions) {
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_GE(value, 0.f);
  }
}

#endif
