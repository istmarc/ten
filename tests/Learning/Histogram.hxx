#ifndef TEN_TESTS_LEARNING_HISTOGRAM_HXX
#define TEN_TESTS_LEARNING_HISTOGRAM_HXX

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>

#include <ten/learning/histogram.hxx>
#include <ten/tensor>

TEST(LearningHistogram, FixedNumberOfBins) {
  ten::tensor<double> data({9}, {0., 1., 2., 3., 4., 5., 6., 7., 8.});

  ten::ml::histogram_options options;
  options.nbins = 4;

  ten::ml::histogram<double> model(options);
  model.fit(data);

  const auto [hist, bins] = model.hist();

  ASSERT_EQ(hist.size(), 4);
  ASSERT_EQ(bins.size(), 5);

  EXPECT_DOUBLE_EQ(bins[0], 0.);
  EXPECT_DOUBLE_EQ(bins[4], 8.);

  double total = 0.;
  for (std::size_t i = 0; i < hist.size(); ++i)
    total += hist[i];

  EXPECT_DOUBLE_EQ(total, 9.);
}

TEST(LearningHistogram, AutomaticNumberOfBins) {
  ten::tensor<double> data({9}, {0., 1., 2., 3., 4., 5., 6., 7., 8.});

  ten::ml::histogram_options options;

  ten::ml::histogram<double> model(options);
  model.fit(data);

  const auto [hist, bins] = model.hist();

  // ceil(sqrt(9)) = 3
  EXPECT_EQ(hist.size(), 3);
  EXPECT_EQ(bins.size(), 4);

  double total = 0.;
  for (std::size_t i = 0; i < hist.size(); ++i)
    total += hist[i];

  EXPECT_DOUBLE_EQ(total, 9.);
}

TEST(LearningHistogram, StandardizedHistogram) {
  ten::tensor<double> data({6}, {0., 1., 2., 3., 4., 5.});

  ten::ml::histogram_options options;
  options.nbins = 3;
  options.standartize = true;

  ten::ml::histogram<double> model(options);
  model.fit(data);

  const auto [hist, bins] = model.hist();

  ASSERT_EQ(hist.size(), 3);

  double total = 0.;
  for (std::size_t i = 0; i < hist.size(); ++i) {
    EXPECT_GE(hist[i], 0.);
    total += hist[i];
  }

  EXPECT_NEAR(total, 1., 1e-12);
}

TEST(LearningHistogram, HistogramPreservesSampleCount) {
  ten::tensor<double> data({12},
                           {1., 1., 1., 2., 2., 2., 3., 3., 3., 4., 4., 4.});

  ten::ml::histogram_options options;
  options.nbins = 4;

  ten::ml::histogram<double> model(options);
  model.fit(data);

  const auto [hist, bins] = model.hist();

  double total = 0.;
  for (std::size_t i = 0; i < hist.size(); ++i)
    total += hist[i];

  EXPECT_DOUBLE_EQ(total, static_cast<double>(data.size()));
}

TEST(LearningHistogram, BinBoundaries) {
  ten::tensor<double> data({5}, {0., 1., 2., 3., 4.});

  ten::ml::histogram_options options;
  options.nbins = 2;

  ten::ml::histogram<double> model(options);
  model.fit(data);

  const auto [hist, bins] = model.hist();

  ASSERT_EQ(hist.size(), 2);
  ASSERT_EQ(bins.size(), 3);

  EXPECT_DOUBLE_EQ(bins[0], 0.);
  EXPECT_DOUBLE_EQ(bins[1], 2.);
  EXPECT_DOUBLE_EQ(bins[2], 4.);

  // The final bin includes the maximum value
  EXPECT_DOUBLE_EQ(hist[0], 2.);
  EXPECT_DOUBLE_EQ(hist[1], 3.);
}

TEST(LearningHistogram, ConstantData) {
  ten::tensor<double> data({6}, {5., 5., 5., 5., 5., 5.});

  ten::ml::histogram_options options;
  options.nbins = 3;

  ten::ml::histogram<double> model(options);
  model.fit(data);

  const auto [hist, bins] = model.hist();

  ASSERT_EQ(hist.size(), 3);
  ASSERT_EQ(bins.size(), 4);

  double total = 0.;
  for (std::size_t i = 0; i < hist.size(); ++i)
    total += hist[i];

  EXPECT_DOUBLE_EQ(total, 6.);
}

TEST(LearningHistogram, FloatHistogram) {
  ten::tensor<float> data({6}, {0.f, 1.f, 2.f, 3.f, 4.f, 5.f});

  ten::ml::histogram_options options;
  options.nbins = 3;

  ten::ml::histogram<float> model(options);
  model.fit(data);

  const auto [hist, bins] = model.hist();

  ASSERT_EQ(hist.size(), 3);
  ASSERT_EQ(bins.size(), 4);

  float total = 0.f;
  for (std::size_t i = 0; i < hist.size(); ++i)
    total += hist[i];

  EXPECT_FLOAT_EQ(total, 6.f);
}

TEST(LearningHistogram, DoubleHistogram) {
  ten::tensor<double> data({6}, {-3., -2., -1., 0., 1., 2.});

  ten::ml::histogram_options options;
  options.nbins = 3;

  ten::ml::histogram<double> model(options);
  model.fit(data);

  const auto [hist, bins] = model.hist();

  ASSERT_EQ(hist.size(), 3);
  ASSERT_EQ(bins.size(), 4);

  EXPECT_DOUBLE_EQ(bins[0], -3.);
  EXPECT_DOUBLE_EQ(bins[3], 2.);
}

TEST(LearningHistogram, StandardizedHistogramPreservesRelativeFrequencies) {
  ten::tensor<double> data({8}, {0., 0., 0., 1., 1., 2., 2., 2.});

  ten::ml::histogram_options raw_options;
  raw_options.nbins = 3;

  ten::ml::histogram_options normalized_options;
  normalized_options.nbins = 3;
  normalized_options.standartize = true;

  ten::ml::histogram<double> raw(raw_options);
  ten::ml::histogram<double> normalized(normalized_options);

  raw.fit(data);
  normalized.fit(data);

  const auto [raw_hist, raw_bins] = raw.hist();
  const auto [normalized_hist, normalized_bins] = normalized.hist();

  ASSERT_EQ(raw_hist.size(), normalized_hist.size());

  for (std::size_t i = 0; i < raw_hist.size(); ++i) {
    EXPECT_NEAR(normalized_hist[i],
                raw_hist[i] / static_cast<double>(data.size()), 1e-12);
  }
}

#endif
