#ifndef TEN_TESTS_DISTRIBUTIONS_DISTRIBUTIONS_HXX
#define TEN_TESTS_DISTRIBUTIONS_DISTRIBUTIONS_HXX

#include <gtest/gtest.h>

#include <ten/distributions.hxx>
#include <ten/tensor.hxx>

#include <cmath>
#include <cstddef>
#include <vector>

// Uniform distribution
TEST(UniformDistribution, DefaultParameters) {
  ten::uniform<double> dist;

  for (std::size_t i = 0; i < 100; ++i) {
    const double x = dist.sample();

    EXPECT_GE(x, 0.0);
    EXPECT_LT(x, 1.0);
    EXPECT_TRUE(std::isfinite(x));
  }
}

TEST(UniformDistribution, CustomBounds) {
  ten::uniform<double> dist(-2.0, 4.0);

  for (std::size_t i = 0; i < 1000; ++i) {
    const double x = dist.sample();

    EXPECT_GE(x, -2.0);
    EXPECT_LT(x, 4.0);
  }
}

TEST(UniformDistribution, TensorSampling) {
  ten::set_seed(1234);

  ten::uniform<double> dist(-1.0, 1.0);

  const std::vector<std::size_t> shape{20, 30};

  auto samples = dist.sample(shape, true, ten::storage_order::row_major);

  EXPECT_EQ(samples.shape(), shape);
  EXPECT_EQ(samples.rank(), 2);
  EXPECT_EQ(samples.size(), 600);
  EXPECT_EQ(samples.storage_order(), ten::storage_order::row_major);
  EXPECT_TRUE(samples.requires_grad());

  for (std::size_t i = 0; i < samples.size(); ++i) {
    EXPECT_GE(samples[i], -1.0);
    EXPECT_LT(samples[i], 1.0);
  }
}

TEST(UniformDistribution, Reproducibility) {
  ten::uniform<double> dist(-3.0, 5.0);

  ten::set_seed(42);

  double first[10];
  for (double &x : first)
    x = dist.sample();

  ten::set_seed(42);

  for (std::size_t i = 0; i < 10; ++i)
    EXPECT_DOUBLE_EQ(first[i], dist.sample());
}

TEST(UniformDistribution, SampleMean) {
  constexpr std::size_t count = 20000;

  ten::set_seed(12345);

  ten::uniform<double> dist(-2.0, 4.0);

  double sum = 0.0;

  for (std::size_t i = 0; i < count; ++i)
    sum += dist.sample();

  const double mean = sum / static_cast<double>(count);

  EXPECT_NEAR(mean, 1.0, 0.05);
}

// Normal distribution
TEST(NormalDistribution, DefaultParameters) {
  ten::normal<double> dist;

  EXPECT_DOUBLE_EQ(dist.mean(), 0.0);
  EXPECT_DOUBLE_EQ(dist.std(), 1.0);

  for (std::size_t i = 0; i < 100; ++i)
    EXPECT_TRUE(std::isfinite(dist.sample()));
}

TEST(NormalDistribution, CustomParameters) {
  ten::normal<double> dist(3.0, 2.0);

  EXPECT_DOUBLE_EQ(dist.mean(), 3.0);
  EXPECT_DOUBLE_EQ(dist.std(), 2.0);
}

TEST(NormalDistribution, TensorSampling) {
  ten::set_seed(1234);

  ten::normal<double> dist(2.0, 3.0);

  const std::vector<std::size_t> shape{10, 20};

  auto samples = dist.sample(shape, false, ten::storage_order::col_major);

  EXPECT_EQ(samples.shape(), shape);
  EXPECT_EQ(samples.rank(), 2);
  EXPECT_EQ(samples.size(), 200);
  EXPECT_EQ(samples.storage_order(), ten::storage_order::col_major);
  EXPECT_FALSE(samples.requires_grad());

  for (std::size_t i = 0; i < samples.size(); ++i)
    EXPECT_TRUE(std::isfinite(samples[i]));
}

TEST(NormalDistribution, StatisticalMoments) {
  constexpr std::size_t count = 20000;

  constexpr double expected_mean = 2.0;
  constexpr double expected_std = 3.0;

  ten::set_seed(9876);

  ten::normal<double> dist(expected_mean, expected_std);

  double sum = 0.0;
  double sum_squares = 0.0;

  for (std::size_t i = 0; i < count; ++i) {
    const double x = dist.sample();
    sum += x;
    sum_squares += x * x;
  }

  const double mean = sum / static_cast<double>(count);
  const double variance =
      sum_squares / static_cast<double>(count) - mean * mean;

  EXPECT_NEAR(mean, expected_mean, 0.08);
  EXPECT_NEAR(variance, expected_std * expected_std, 0.15);
}

TEST(NormalDistribution, Reproducibility) {
  ten::set_seed(42);

  ten::normal<double> first_dist(1.0, 2.0);

  double first[10];
  for (double &x : first)
    x = first_dist.sample();

  ten::set_seed(42);

  ten::normal<double> second_dist(1.0, 2.0);

  for (std::size_t i = 0; i < 10; ++i)
    EXPECT_DOUBLE_EQ(first[i], second_dist.sample());
}

// Gamma distribution
TEST(GammaDistribution, Parameters) {
  ten::gamma<double> dist(2.0, 3.0);

  EXPECT_DOUBLE_EQ(dist.alpha(), 2.0);
  EXPECT_DOUBLE_EQ(dist.beta(), 3.0);
}

TEST(GammaDistribution, ScalarSampling) {
  ten::set_seed(1234);

  ten::gamma<double> dist(2.0, 3.0);

  for (std::size_t i = 0; i < 1000; ++i) {
    const double x = dist.sample();

    EXPECT_GT(x, 0.0);
    EXPECT_TRUE(std::isfinite(x));
  }
}

TEST(GammaDistribution, TensorSampling) {
  ten::set_seed(1234);

  ten::gamma<double> dist(2.0, 3.0);

  const std::vector<std::size_t> shape{20, 30};

  auto samples = dist.sample(shape);

  EXPECT_EQ(samples.shape(), shape);
  EXPECT_EQ(samples.rank(), 2);
  EXPECT_EQ(samples.size(), 600);

  for (std::size_t i = 0; i < samples.size(); ++i) {
    EXPECT_GT(samples[i], 0.0);
    EXPECT_TRUE(std::isfinite(samples[i]));
  }
}

TEST(GammaDistribution, StatisticalMoments) {
  constexpr std::size_t count = 30000;

  // Gamma distribution with shape alpha=2 and scale beta=3
  // Expected mean     = alpha * beta       = 6
  // Expected variance = alpha * beta * beta = 18

  ten::set_seed(5678);

  ten::gamma<double> dist(2.0, 3.0);

  double sum = 0.0;
  double sum_squares = 0.0;

  for (std::size_t i = 0; i < count; ++i) {
    const double x = dist.sample();
    sum += x;
    sum_squares += x * x;
  }

  const double mean = sum / static_cast<double>(count);
  const double variance =
      sum_squares / static_cast<double>(count) - mean * mean;

  EXPECT_NEAR(mean, 6.0, 0.15);
  EXPECT_NEAR(variance, 18.0, 1.2);
}

TEST(GammaDistribution, Reproducibility) {
  ten::set_seed(42);

  ten::gamma<double> first_dist(2.0, 3.0);

  double first[10];
  for (double &x : first)
    x = first_dist.sample();

  ten::set_seed(42);

  ten::gamma<double> second_dist(2.0, 3.0);

  for (std::size_t i = 0; i < 10; ++i)
    EXPECT_DOUBLE_EQ(first[i], second_dist.sample());
}

#endif
