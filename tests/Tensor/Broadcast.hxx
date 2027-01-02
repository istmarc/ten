#ifndef TEN_TEST_TENSOR_BROADCAST_HXX
#define TEN_TEST_TENSOR_BROADCAST_HXX

#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include <ten/functions/broadcast.hxx>
#include <ten/tensor.hxx>

namespace {

constexpr auto row_major = ten::storage_order::row_major;

} // namespace

// Broadcast shape
TEST(TensorBroadcast, BroadcastShapeEqualDimensions) {
  const auto result = ten::details::broadcast_shape({2, 3}, {2, 3});

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(*result, (std::vector<std::size_t>{2, 3}));
}

TEST(TensorBroadcast, BroadcastShapeDifferentRanks) {
  const auto result = ten::details::broadcast_shape({3}, {2, 3});

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(*result, (std::vector<std::size_t>{2, 3}));
}

TEST(TensorBroadcast, BroadcastShapeSingletonDimensions) {
  const auto result = ten::details::broadcast_shape({1, 3}, {2, 1});

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(*result, (std::vector<std::size_t>{2, 3}));
}

TEST(TensorBroadcast, BroadcastShapeIncompatibleDimensions) {
  EXPECT_FALSE(ten::details::broadcast_shape({2, 3}, {2, 4}).has_value());
}

TEST(TensorBroadcast, BroadcastShapeZeroDimension) {
  const auto result = ten::details::broadcast_shape({0, 3}, {1, 3});

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(*result, (std::vector<std::size_t>{0, 3}));
}

// broadcast_to
TEST(TensorBroadcast, VectorToLargerVector) {
  ten::tensor<double> x({1}, {2.0}, false, row_major);

  auto result = ten::broadcast_to(x, {4});

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->shape(), (std::vector<std::size_t>{4}));

  for (std::size_t i = 0; i < 4; ++i)
    EXPECT_DOUBLE_EQ((*result)[i], 2.0);
}

TEST(TensorBroadcast, RowToMatrix) {
  ten::tensor<double> x({1, 3}, {1.0, 2.0, 3.0}, false, row_major);

  auto result = ten::broadcast_to(x, {2, 3});

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->shape(), (std::vector<std::size_t>{2, 3}));

  const double expected[] = {1.0, 2.0, 3.0, 1.0, 2.0, 3.0};

  for (std::size_t i = 0; i < 6; ++i)
    EXPECT_DOUBLE_EQ((*result)[i], expected[i]);
}

TEST(TensorBroadcast, ColumnToMatrix) {
  ten::tensor<double> x({3, 1}, {1.0, 2.0, 3.0}, false, row_major);

  auto result = ten::broadcast_to(x, {3, 4});

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->shape(), (std::vector<std::size_t>{3, 4}));

  const double expected[] = {1.0, 1.0, 1.0, 1.0, 2.0, 2.0,
                             2.0, 2.0, 3.0, 3.0, 3.0, 3.0};

  for (std::size_t i = 0; i < 12; ++i)
    EXPECT_DOUBLE_EQ((*result)[i], expected[i]);
}

TEST(TensorBroadcast, MatrixAndColumn) {
  ten::tensor<double> x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, false,
                        row_major);

  auto result = ten::broadcast_to(x, {2, 3});

  ASSERT_TRUE(result.has_value());

  for (std::size_t i = 0; i < x.size(); ++i)
    EXPECT_DOUBLE_EQ((*result)[i], x[i]);
}

TEST(TensorBroadcast, MultipleSingletonDimensions) {
  ten::tensor<double> x({1, 2, 1}, {3.0, 7.0}, false, row_major);

  auto result = ten::broadcast_to(x, {4, 2, 3});

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->shape(), (std::vector<std::size_t>{4, 2, 3}));

  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      for (std::size_t k = 0; k < 3; ++k) {
        EXPECT_DOUBLE_EQ((*result)[i * 6 + j * 3 + k], j == 0 ? 3.0 : 7.0);
      }
    }
  }
}

TEST(TensorBroadcast, IncompatibleShape) {
  ten::tensor<double> x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, false,
                        row_major);

  EXPECT_FALSE(ten::broadcast_to(x, {2, 4}).has_value());
}

TEST(TensorBroadcast, TargetRankTooSmall) {
  ten::tensor<double> x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, false,
                        row_major);

  EXPECT_FALSE(ten::broadcast_to(x, {3}).has_value());
}

// sum_to_shape
TEST(TensorBroadcast, SumToRowShape) {
  ten::tensor<double> x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, false,
                        row_major);

  auto result = ten::details::sum_to_shape(x, {1, 3});

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->shape(), (std::vector<std::size_t>{1, 3}));

  EXPECT_DOUBLE_EQ((*result)[0], 5.0);
  EXPECT_DOUBLE_EQ((*result)[1], 7.0);
  EXPECT_DOUBLE_EQ((*result)[2], 9.0);
}

TEST(TensorBroadcast, SumToColumnShape) {
  ten::tensor<double> x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, false,
                        row_major);

  auto result = ten::details::sum_to_shape(x, {2, 1});

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->shape(), (std::vector<std::size_t>{2, 1}));

  EXPECT_DOUBLE_EQ((*result)[0], 6.0);
  EXPECT_DOUBLE_EQ((*result)[1], 15.0);
}

TEST(TensorBroadcast, SumToScalarShape) {
  ten::tensor<double> x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, false,
                        row_major);

  auto result = ten::details::sum_to_shape(x, {1, 1});

  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->shape(), (std::vector<std::size_t>{1, 1}));

  EXPECT_DOUBLE_EQ((*result)[0], 21.0);
}

TEST(TensorBroadcast, SumToIncompatibleShape) {
  ten::tensor<double> x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, false,
                        row_major);

  EXPECT_FALSE(ten::details::sum_to_shape(x, {2, 4}).has_value());
}

// Elementwise operations with broadcasting
TEST(TensorBroadcast, AddRowToMatrix) {
  ten::tensor<double> x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, false,
                        row_major);

  ten::tensor<double> y({1, 3}, {10.0, 20.0, 30.0}, false, row_major);

  auto expression = x + y;
  expression.eval();

  const auto &result = expression.value();

  ASSERT_EQ(result.shape(), (std::vector<std::size_t>{2, 3}));

  const double expected[] = {11.0, 22.0, 33.0, 14.0, 25.0, 36.0};

  for (std::size_t i = 0; i < 6; ++i)
    EXPECT_DOUBLE_EQ(result[i], expected[i]);
}

TEST(TensorBroadcast, MultiplyColumnByRow) {
  ten::tensor<double> x({2, 1}, {2.0, 3.0}, false, row_major);

  ten::tensor<double> y({1, 3}, {4.0, 5.0, 6.0}, false, row_major);

  auto expression = x * y;
  expression.eval();

  const auto &result = expression.value();

  ASSERT_EQ(result.shape(), (std::vector<std::size_t>{2, 3}));

  const double expected[] = {8.0, 12.0, 10.0, 15.0, 12.0, 18.0};

  for (std::size_t i = 0; i < 6; ++i)
    EXPECT_DOUBLE_EQ(result[i], expected[i]);
}

TEST(TensorBroadcast, SubtractRowFromMatrix) {
  ten::tensor<double> x({2, 3}, {10.0, 20.0, 30.0, 40.0, 50.0, 60.0}, false,
                        row_major);

  ten::tensor<double> y({1, 3}, {1.0, 2.0, 3.0}, false, row_major);

  auto expression = x - y;
  expression.eval();

  const auto &result = expression.value();

  const double expected[] = {9.0, 18.0, 27.0, 39.0, 48.0, 57.0};

  ASSERT_EQ(result.size(), 6);

  for (std::size_t i = 0; i < 6; ++i)
    EXPECT_DOUBLE_EQ(result[i], expected[i]);
}

TEST(TensorBroadcast, DivideMatrixByColumn) {
  ten::tensor<double> x({2, 3}, {10.0, 20.0, 30.0, 20.0, 40.0, 60.0}, false,
                        row_major);

  ten::tensor<double> y({2, 1}, {2.0, 4.0}, false, row_major);

  auto expression = x / y;
  expression.eval();

  const auto &result = expression.value();

  const double expected[] = {5.0, 10.0, 15.0, 5.0, 10.0, 15.0};

  ASSERT_EQ(result.size(), 6);

  for (std::size_t i = 0; i < 6; ++i)
    EXPECT_DOUBLE_EQ(result[i], expected[i]);
}

#endif
