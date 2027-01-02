#ifndef TEN_TESTS_LEARNING_DECISION_TREE_HXX
#define TEN_TESTS_LEARNING_DECISION_TREE_HXX

#include "ten/types.hxx"
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>

#include <ten/learning/decision_tree.hxx>
#include <ten/tensor>

// Classification
TEST(DecisionTree, ClassificationBinary) {
    ten::tensor<double> x(
        {6, 2},
        {
            1., 2.,
            1.5, 2.5,
            2., 3.,
            7., 8.,
            7.5, 8.5,
            8., 9.
        }, false, ten::storage_order::row_major);

    ten::tensor<double> y(
        {6},
        {0., 0., 0., 1., 1., 1.});

    ten::ml::decision_tree<double> model;

    ASSERT_TRUE(model.fit_classifier(x, y));
    ASSERT_TRUE(model.is_fitted());

    EXPECT_EQ(model.task(), ten::ml::tree_task::classification);
    EXPECT_EQ(model.n_features(), 2);
    EXPECT_EQ(model.n_classes(), 2);

    const auto predictions = model.predict(x);

    ASSERT_EQ(predictions.size(), y.size());

    for (std::size_t i = 0; i < y.size(); ++i)
        EXPECT_DOUBLE_EQ(predictions[i], y[i]);
}

TEST(DecisionTree, ClassificationMultipleClasses) {
    ten::tensor<double> x(
        {9, 1},
        {
            0., 1., 2.,
            3., 4., 5.,
            6., 7., 8.
        });

    ten::tensor<double> y(
        {9},
        {
            10., 10., 10.,
            20., 20., 20.,
            30., 30., 30.
        });

    ten::ml::decision_tree<double> model;

    ASSERT_TRUE(model.fit_classifier(x, y));

    EXPECT_EQ(model.n_classes(), 3);

    const auto predictions = model.predict(x);

    ASSERT_EQ(predictions.size(), 9);

    for (std::size_t i = 0; i < 9; ++i)
        EXPECT_DOUBLE_EQ(predictions[i], y[i]);
}

TEST(DecisionTree, ClassificationFloat) {
    ten::tensor<float> x(
        {6, 1},
        {
            0.f, 1.f, 2.f,
            7.f, 8.f, 9.f
        });

    ten::tensor<float> y(
        {6},
        {0.f, 0.f, 0.f, 1.f, 1.f, 1.f});

    ten::ml::decision_tree<float> model;

    ASSERT_TRUE(model.fit_classifier(x, y));

    const auto predictions = model.predict(x);

    ASSERT_EQ(predictions.size(), 6);

    for (std::size_t i = 0; i < 6; ++i)
        EXPECT_FLOAT_EQ(predictions[i], y[i]);
}

TEST(DecisionTree, ClassificationMajorityLeaf) {
    ten::tensor<double> x(
        {5, 1},
        {1., 1., 1., 1., 1.});

    ten::tensor<double> y(
        {5},
        {0., 0., 0., 1., 1.});

    ten::ml::decision_tree<double> model;

    ASSERT_TRUE(model.fit_classifier(x, y));

    EXPECT_EQ(model.n_nodes(), 1);

    const auto predictions = model.predict(x);

    for (std::size_t i = 0; i < predictions.size(); ++i)
        EXPECT_DOUBLE_EQ(predictions[i], 0.);
}

TEST(DecisionTree, ClassificationNonContiguousLabels) {
    ten::tensor<double> x(
        {6, 1},
        {0., 1., 2., 7., 8., 9.});

    ten::tensor<double> y(
        {6},
        {-10., -10., -10., 42., 42., 42.});

    ten::ml::decision_tree<double> model;

    ASSERT_TRUE(model.fit_classifier(x, y));

    const auto predictions = model.predict(x);

    for (std::size_t i = 0; i < y.size(); ++i)
        EXPECT_DOUBLE_EQ(predictions[i], y[i]);
}

// Regression
TEST(DecisionTree, RegressionPiecewiseConstant) {
    ten::tensor<double> x(
        {6, 1},
        {0., 1., 2., 7., 8., 9.});

    ten::tensor<double> y(
        {6},
        {2., 2., 2., 10., 10., 10.});

    ten::ml::decision_tree<double> model;

    ASSERT_TRUE(model.fit_regressor(x, y));
    ASSERT_TRUE(model.is_fitted());

    EXPECT_EQ(model.task(), ten::ml::tree_task::regression);

    const auto predictions = model.predict(x);

    ASSERT_EQ(predictions.size(), y.size());

    for (std::size_t i = 0; i < y.size(); ++i)
        EXPECT_NEAR(predictions[i], y[i], 1e-12);
}

TEST(DecisionTree, RegressionFloat) {
    ten::tensor<float> x(
        {6, 1},
        {0.f, 1.f, 2.f, 7.f, 8.f, 9.f});

    ten::tensor<float> y(
        {6},
        {1.f, 1.f, 1.f, 5.f, 5.f, 5.f});

    ten::ml::decision_tree<float> model;

    ASSERT_TRUE(model.fit_regressor(x, y));

    const auto predictions = model.predict(x);

    ASSERT_EQ(predictions.size(), 6);

    for (std::size_t i = 0; i < 6; ++i)
        EXPECT_FLOAT_EQ(predictions[i], y[i]);
}

TEST(DecisionTree, RegressionLeafMean) {
    ten::tensor<double> x(
        {4, 1},
        {1., 1., 1., 1.});

    ten::tensor<double> y(
        {4},
        {2., 4., 6., 8.});

    ten::ml::decision_tree<double> model;

    ASSERT_TRUE(model.fit_regressor(x, y));

    EXPECT_EQ(model.n_nodes(), 1);

    const auto predictions = model.predict(x);

    for (std::size_t i = 0; i < predictions.size(); ++i)
        EXPECT_DOUBLE_EQ(predictions[i], 5.);
}

TEST(DecisionTree, RegressionMultipleFeatures) {
    ten::tensor<double> x(
        {8, 2},
        {
            0., 0.,
            1., 0.,
            2., 0.,
            3., 0.,
            7., 1.,
            8., 1.,
            9., 1.,
            10., 1.
        }, false, ten::storage_order::row_major);

    ten::tensor<double> y(
        {8},
        {1., 1., 1., 1., 9., 9., 9., 9.});

    ten::ml::decision_tree<double> model;

    ASSERT_TRUE(model.fit_regressor(x, y));

    const auto predictions = model.predict(x);

    for (std::size_t i = 0; i < y.size(); ++i)
        EXPECT_NEAR(predictions[i], y[i], 1e-12);
}

// Tree configuration
TEST(DecisionTree, MaximumDepth) {
    ten::tensor<double> x(
        {8, 1},
        {0., 1., 2., 3., 4., 5., 6., 7.});

    ten::tensor<double> y(
        {8},
        {0., 0., 0., 0., 1., 1., 1., 1.});

    ten::ml::decision_tree_options options;
    options.max_depth = 0;

    ten::ml::decision_tree<double> model(options);

    ASSERT_TRUE(model.fit_classifier(x, y));

    EXPECT_EQ(model.n_nodes(), 1);
}

TEST(DecisionTree, MinimumSamplesLeaf) {
    ten::tensor<double> x(
        {6, 1},
        {0., 1., 2., 7., 8., 9.});

    ten::tensor<double> y(
        {6},
        {0., 0., 0., 1., 1., 1.});

    ten::ml::decision_tree_options options;
    options.min_samples_leaf = 3;

    ten::ml::decision_tree<double> model(options);

    ASSERT_TRUE(model.fit_classifier(x, y));

    const auto predictions = model.predict(x);

    ASSERT_EQ(predictions.size(), 6);

    for (std::size_t i = 0; i < 6; ++i)
        EXPECT_DOUBLE_EQ(predictions[i], y[i]);
}

TEST(DecisionTree, MinimumImpurityDecrease) {
    ten::tensor<double> x(
        {6, 1},
        {0., 1., 2., 7., 8., 9.});

    ten::tensor<double> y(
        {6},
        {0., 0., 0., 1., 1., 1.});

    ten::ml::decision_tree_options options;
    options.min_impurity_decrease = 2.0;

    ten::ml::decision_tree<double> model(options);

    ASSERT_TRUE(model.fit_classifier(x, y));

    EXPECT_EQ(model.n_nodes(), 1);
}

TEST(DecisionTree, ConstantFeatures) {
    ten::tensor<double> x(
        {6, 2},
        {
            1., 5.,
            1., 5.,
            1., 5.,
            1., 5.,
            1., 5.,
            1., 5.
        }, false, ten::storage_order::row_major);

    ten::tensor<double> y(
        {6},
        {0., 0., 0., 1., 1., 1.});

    ten::ml::decision_tree<double> model;

    ASSERT_TRUE(model.fit_classifier(x, y));

    EXPECT_EQ(model.n_nodes(), 1);
}

// Prediction and state
TEST(DecisionTree, PredictionWithNewSamples) {
    ten::tensor<double> x(
        {6, 1},
        {0., 1., 2., 7., 8., 9.});

    ten::tensor<double> y(
        {6},
        {0., 0., 0., 1., 1., 1.});

    ten::ml::decision_tree<double> model;

    ASSERT_TRUE(model.fit_classifier(x, y));

    ten::tensor<double> samples(
        {4, 1},
        {0.5, 1.5, 7.5, 8.5});

    const auto predictions = model.predict(samples);

    ASSERT_EQ(predictions.size(), 4);

    EXPECT_DOUBLE_EQ(predictions[0], 0.);
    EXPECT_DOUBLE_EQ(predictions[1], 0.);
    EXPECT_DOUBLE_EQ(predictions[2], 1.);
    EXPECT_DOUBLE_EQ(predictions[3], 1.);
}

TEST(DecisionTree, PredictionPreservesInputType) {
    ten::tensor<float> x(
        {4, 1},
        {0.f, 1.f, 7.f, 8.f});

    ten::tensor<float> y(
        {4},
        {0.f, 0.f, 1.f, 1.f});

    ten::ml::decision_tree<float> model;

    ASSERT_TRUE(model.fit_classifier(x, y));

    const auto predictions = model.predict(x);

    ASSERT_EQ(predictions.size(), 4);
}

TEST(DecisionTree, RefitClassifierAndRegressor) {
    ten::tensor<double> x(
        {4, 1},
        {0., 1., 7., 8.});

    ten::tensor<double> y(
        {4},
        {0., 0., 1., 1.});

    ten::ml::decision_tree<double> model;

    ASSERT_TRUE(model.fit_classifier(x, y));
    EXPECT_EQ(model.task(), ten::ml::tree_task::classification);

    ten::tensor<double> regression_y(
        {4},
        {2., 2., 8., 8.});

    ASSERT_TRUE(model.fit_regressor(x, regression_y));
    EXPECT_EQ(model.task(), ten::ml::tree_task::regression);

    const auto predictions = model.predict(x);

    for (std::size_t i = 0; i < 4; ++i)
        EXPECT_NEAR(predictions[i], regression_y[i], 1e-12);
}

// Invalid inputs
TEST(DecisionTree, RejectsInvalidInputRank) {
    ten::tensor<double> x({4}, {0., 1., 2., 3.});
    ten::tensor<double> y({4}, {0., 0., 1., 1.});

    ten::ml::decision_tree<double> model;

    EXPECT_FALSE(model.fit_classifier(x, y));
    EXPECT_FALSE(model.is_fitted());
}

TEST(DecisionTree, RejectsMismatchedSampleCount) {
    ten::tensor<double> x(
        {4, 1},
        {0., 1., 2., 3.});

    ten::tensor<double> y(
        {3},
        {0., 1., 1.});

    ten::ml::decision_tree<double> model;

    EXPECT_FALSE(model.fit_classifier(x, y));
    EXPECT_FALSE(model.is_fitted());
}

TEST(DecisionTree, RejectsEmptyInput) {
    ten::tensor<double> x({0, 2});
    ten::tensor<double> y({0});

    ten::ml::decision_tree<double> model;

    EXPECT_FALSE(model.fit_classifier(x, y));
    EXPECT_FALSE(model.is_fitted());
}

TEST(DecisionTree, RejectsNonFiniteFeatures) {
    const double nan =
        std::numeric_limits<double>::quiet_NaN();

    ten::tensor<double> x(
        {3, 1},
        {0., nan, 2.});

    ten::tensor<double> y(
        {3},
        {0., 1., 1.});

    ten::ml::decision_tree<double> model;

    EXPECT_FALSE(model.fit_classifier(x, y));
}

TEST(DecisionTree, RejectsNonFiniteTargets) {
    const double inf =
        std::numeric_limits<double>::infinity();

    ten::tensor<double> x(
        {3, 1},
        {0., 1., 2.});

    ten::tensor<double> y(
        {3},
        {0., inf, 1.});

    ten::ml::decision_tree<double> model;

    EXPECT_FALSE(model.fit_regressor(x, y));
}

TEST(DecisionTree, RejectsInvalidOptions) {
    ten::tensor<double> x(
        {4, 1},
        {0., 1., 2., 3.});

    ten::tensor<double> y(
        {4},
        {0., 0., 1., 1.});

    ten::ml::decision_tree_options options;
    options.min_samples_leaf = 0;

    ten::ml::decision_tree<double> model(options);

    EXPECT_FALSE(model.fit_classifier(x, y));
}

#endif
