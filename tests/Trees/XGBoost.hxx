#ifndef TEN_TESTS_TREES_XGBOOST_HXX
#define TEN_TESTS_TREES_XGBOOST_HXX

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>

#include <ten/learning/xgboost.hxx>
#include <ten/tensor.hxx>

namespace {

ten::tensor<double> xgboost_classification_data() {
  return ten::tensor<double>({9, 1},
                             {0., 1., 2., 10., 11., 12., 20., 21., 22.});
}

ten::tensor<double> xgboost_classification_labels() {
  return ten::tensor<double>({9},
                             {-5., -5., -5., 10., 10., 10., 42., 42., 42.});
}

ten::ml::xgboost_options xgboost_test_options() {
  ten::ml::xgboost_options options;
  options.n_estimators = 100;
  options.max_depth = 2;
  options.learning_rate = 0.1;
  options.min_child_weight = 0.0;
  options.reg_lambda = 1.0;
  options.random_state = 123;
  return options;
}

} // namespace

TEST(XGBoost, ClassificationBinary) {
  ten::tensor<double> x({8, 1}, {0., 1., 2., 3., 7., 8., 9., 10.});

  ten::tensor<double> y({8}, {0., 0., 0., 0., 1., 1., 1., 1.});

  auto options = xgboost_test_options();

  ten::ml::xgboost<double> model(options);

  ASSERT_TRUE(model.fit_classifier(x, y));
  ASSERT_TRUE(model.is_fitted());
  EXPECT_TRUE(model.is_classifier());
  EXPECT_EQ(model.n_classes(), 2);

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.size(), y.size());

  for (std::size_t i = 0; i < y.size(); ++i)
    EXPECT_DOUBLE_EQ(predictions[i], y[i]);
}

TEST(XGBoost, ClassificationMultipleClasses) {
  const auto x = xgboost_classification_data();
  const auto y = xgboost_classification_labels();

  auto options = xgboost_test_options();

  ten::ml::xgboost<double> model(options);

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

TEST(XGBoost, ClassificationProbabilities) {
  const auto x = xgboost_classification_data();
  const auto y = xgboost_classification_labels();

  auto options = xgboost_test_options();

  ten::ml::xgboost<double> model(options);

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

    EXPECT_NEAR(sum, 1.0, 1e-10);
  }
}

TEST(XGBoost, ClassificationFloat) {
  ten::tensor<float> x({6, 1}, {0.f, 1.f, 2.f, 7.f, 8.f, 9.f});

  ten::tensor<float> y({6}, {0.f, 0.f, 0.f, 1.f, 1.f, 1.f});

  auto options = xgboost_test_options();

  ten::ml::xgboost<float> model(options);

  ASSERT_TRUE(model.fit_classifier(x, y));

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.size(), y.size());

  for (std::size_t i = 0; i < y.size(); ++i)
    EXPECT_FLOAT_EQ(predictions[i], y[i]);
}

TEST(XGBoost, Regression) {
  ten::tensor<double> x({9, 1}, {0., 1., 2., 3., 4., 5., 6., 7., 8.});

  ten::tensor<double> y({9}, {1., 3., 5., 7., 9., 11., 13., 15., 17.});

  auto options = xgboost_test_options();

  ten::ml::xgboost<double> model(options);

  ASSERT_TRUE(model.fit_regressor(x, y));
  EXPECT_FALSE(model.is_classifier());

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.size(), y.size());

  double mean_absolute_error = 0.0;

  for (std::size_t i = 0; i < y.size(); ++i) {
    EXPECT_TRUE(std::isfinite(predictions[i]));
    mean_absolute_error += std::abs(predictions[i] - y[i]);
  }

  mean_absolute_error /= static_cast<double>(y.size());
  EXPECT_LT(mean_absolute_error, 2.0);
}

TEST(XGBoost, RegressionFloat) {
  ten::tensor<float> x({6, 1}, {0.f, 1.f, 2.f, 3.f, 4.f, 5.f});

  ten::tensor<float> y({6}, {1.f, 3.f, 5.f, 7.f, 9.f, 11.f});

  auto options = xgboost_test_options();

  ten::ml::xgboost<float> model(options);

  ASSERT_TRUE(model.fit_regressor(x, y));

  const auto predictions = model.predict(x);

  ASSERT_EQ(predictions.size(), y.size());

  for (std::size_t i = 0; i < predictions.size(); ++i)
    EXPECT_TRUE(std::isfinite(predictions[i]));
}

TEST(XGBoost, RefitClassifierAndRegressor) {
  ten::tensor<double> x({6, 1}, {0., 1., 2., 7., 8., 9.});

  ten::tensor<double> y({6}, {0., 0., 0., 1., 1., 1.});

  auto options = xgboost_test_options();

  ten::ml::xgboost<double> model(options);

  ASSERT_TRUE(model.fit_classifier(x, y));
  EXPECT_TRUE(model.is_classifier());

  ten::tensor<double> regression_y({6}, {1., 3., 5., 7., 9., 11.});

  ASSERT_TRUE(model.fit_regressor(x, regression_y));
  EXPECT_FALSE(model.is_classifier());
  EXPECT_EQ(model.n_classes(), 0);

  const auto predictions = model.predict(x);
  ASSERT_EQ(predictions.size(), regression_y.size());
}

TEST(XGBoost, RejectsSingleClass) {
  ten::tensor<double> x({4, 1}, {0., 1., 2., 3.});

  ten::tensor<double> y({4}, {7., 7., 7., 7.});

  auto options = xgboost_test_options();

  ten::ml::xgboost<double> model(options);

  EXPECT_FALSE(model.fit_classifier(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(XGBoost, RejectsInvalidInput) {
  ten::tensor<double> x({4}, {0., 1., 2., 3.});

  ten::tensor<double> y({4}, {0., 0., 1., 1.});

  ten::ml::xgboost<double> model;

  EXPECT_FALSE(model.fit_classifier(x, y));
  EXPECT_FALSE(model.is_fitted());
}

TEST(XGBoost, RejectsInvalidOptions) {
  ten::tensor<double> x({4, 1}, {0., 1., 2., 3.});

  ten::tensor<double> y({4}, {0., 0., 1., 1.});

  ten::ml::xgboost_options options;
  options.reg_lambda = 0.0;

  ten::ml::xgboost<double> model(options);

  EXPECT_FALSE(model.fit_classifier(x, y));
  EXPECT_FALSE(model.is_fitted());
}

#endif
