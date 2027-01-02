#ifndef TEN_TESTS_TREES_RANDOM_FOREST_HXX
#define TEN_TESTS_TREES_RANDOM_FOREST_HXX

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>

#include <ten/learning/random_forest.hxx>
#include <ten/tensor.hxx>

namespace {

ten::tensor<double> random_forest_classification_data() {
  return ten::tensor<double>({9, 2},
                             {0., 0., 1., 0., 2., 1., 10., 10., 11., 10., 12.,
                              11., 20., 20., 21., 20., 22., 21.},
                             false, ten::storage_order::row_major);
}

ten::tensor<double> random_forest_classification_labels() {
  return ten::tensor<double>({9},
                             {-5., -5., -5., 10., 10., 10., 42., 42., 42.});
}

} // namespace

TEST(RandomForest, ClassificationBinary) {
  ten::tensor<double> x({6, 1}, {0., 1., 2., 7., 8., 9.});

  ten::tensor<double> y({6}, {0., 0., 0., 1., 1., 1.});

  ten::ml::random_forest_options options;
  options.n_estimators = 64;
  options.max_depth = 8;
  options.random_state = 123;

  ten::ml::random_forest<double> model(options);

  ASSERT_TRUE(model.fit_classifier(x, y));
  ASSERT_TRUE(model.is_fitted());
  EXPECT_TRUE(model.is_classifier());
  EXPECT_EQ(model.n_classes(), 2);

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.size(), y.size());

  for (std::size_t i = 0; i < y.size(); ++i)
    EXPECT_DOUBLE_EQ(predictions[i], y[i]);
}

TEST(RandomForest, ClassificationMultipleClasses) {
  const auto x = random_forest_classification_data();
  const auto y = random_forest_classification_labels();

  ten::ml::random_forest_options options;
  options.n_estimators = 128;
  options.max_depth = 8;
  options.random_state = 123;

  ten::ml::random_forest<double> model(options);

  ASSERT_TRUE(model.fit_classifier(x, y));

  EXPECT_EQ(model.n_classes(), 3);
  ASSERT_EQ(model.classes().size(), 3);

  EXPECT_DOUBLE_EQ(model.classes()[0], -5.);
  EXPECT_DOUBLE_EQ(model.classes()[1], 10.);
  EXPECT_DOUBLE_EQ(model.classes()[2], 42.);

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.size(), y.size());

  for (std::size_t i = 0; i < y.size(); ++i)
    EXPECT_DOUBLE_EQ(predictions[i], y[i]);
}

TEST(RandomForest, ClassificationProbabilities) {
  const auto x = random_forest_classification_data();
  const auto y = random_forest_classification_labels();

  ten::ml::random_forest_options options;
  options.n_estimators = 64;
  options.random_state = 123;

  ten::ml::random_forest<double> model(options);

  ASSERT_TRUE(model.fit_classifier(x, y));

  const auto probabilities = model.predict_proba(x);

  ASSERT_EQ(probabilities.rank(), 2);
  ASSERT_EQ(probabilities.dim(0), x.dim(0));
  ASSERT_EQ(probabilities.dim(1), 3);

  for (std::size_t i = 0; i < probabilities.dim(0); ++i) {
    double sum = 0.0;

    for (std::size_t c = 0; c < probabilities.dim(1); ++c) {
      EXPECT_GE(probabilities(i, c), 0.0);
      EXPECT_LE(probabilities(i, c), 1.0);
      sum += probabilities(i, c);
    }

    EXPECT_NEAR(sum, 1.0, 1e-12);
  }
}

TEST(RandomForest, ClassificationFloat) {
  ten::tensor<float> x({6, 1}, {0.f, 1.f, 2.f, 7.f, 8.f, 9.f});

  ten::tensor<float> y({6}, {0.f, 0.f, 0.f, 1.f, 1.f, 1.f});

  ten::ml::random_forest_options options;
  options.n_estimators = 32;
  options.random_state = 123;

  ten::ml::random_forest<float> model(options);

  ASSERT_TRUE(model.fit_classifier(x, y));

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.size(), y.size());

  for (std::size_t i = 0; i < y.size(); ++i)
    EXPECT_FLOAT_EQ(predictions[i], y[i]);
}

TEST(RandomForest, Regression) {
  ten::tensor<double> x({8, 1}, {0., 1., 2., 3., 7., 8., 9., 10.});

  ten::tensor<double> y({8}, {1., 1., 1., 1., 9., 9., 9., 9.});

  ten::ml::random_forest_options options;
  options.n_estimators = 100;
  options.max_depth = 8;
  options.random_state = 123;

  ten::ml::random_forest<double> model(options);

  ASSERT_TRUE(model.fit_regressor(x, y));
  EXPECT_FALSE(model.is_classifier());

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.size(), y.size());

  for (std::size_t i = 0; i < predictions.size(); ++i)
    EXPECT_TRUE(std::isfinite(predictions[i]));
}

TEST(RandomForest, FeatureSubsampling) {
  ten::tensor<double> x({9, 3}, {0.,  100., 1., 1.,  100., 0., 2.,  100., 1.,
                                 10., 100., 0., 11., 100., 1., 12., 100., 0.,
                                 20., 100., 1., 21., 100., 0., 22., 100., 1.},
                        false, ten::storage_order::row_major);

  ten::tensor<double> y({9}, {0., 0., 0., 1., 1., 1., 2., 2., 2.});

  ten::ml::random_forest_options options;
  options.n_estimators = 64;
  options.max_features = 2;
  options.random_state = 123;

  ten::ml::random_forest<double> model(options);

  ASSERT_TRUE(model.fit_classifier(x, y));
  EXPECT_EQ(model.n_features(), 3);
}

TEST(RandomForest, RefitClassifierAndRegressor) {
  ten::tensor<double> x({6, 1}, {0., 1., 2., 7., 8., 9.});

  ten::tensor<double> y({6}, {0., 0., 0., 1., 1., 1.});

  ten::ml::random_forest_options options;
  options.n_estimators = 32;
  options.random_state = 123;

  ten::ml::random_forest<double> model(options);

  ASSERT_TRUE(model.fit_classifier(x, y));
  EXPECT_TRUE(model.is_classifier());

  ten::tensor<double> regression_y({6}, {2., 2., 2., 8., 8., 8.});

  ASSERT_TRUE(model.fit_regressor(x, regression_y));
  EXPECT_FALSE(model.is_classifier());
  EXPECT_EQ(model.n_classes(), 0);

  const auto predictions = model.predict(x);
  ASSERT_EQ(predictions.size(), regression_y.size());
}

TEST(RandomForest, RejectsInvalidInput) {
  ten::tensor<double> x({4}, {0., 1., 2., 3.});

  ten::tensor<double> y({4}, {0., 0., 1., 1.});

  ten::ml::random_forest<double> model;

  EXPECT_FALSE(model.fit_classifier(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(RandomForest, RejectsInvalidOptions) {
  ten::tensor<double> x({4, 1}, {0., 1., 2., 3.});

  ten::tensor<double> y({4}, {0., 0., 1., 1.});

  ten::ml::random_forest_options options;
  options.max_samples = 0.0;

  ten::ml::random_forest<double> model(options);

  EXPECT_FALSE(model.fit_classifier(x, y));
  EXPECT_FALSE(model.is_fitted());
}

#endif
