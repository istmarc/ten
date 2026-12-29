#ifndef TEN_TESTS_TENSOR_INTERNALS_HXX
#define TEN_TESTS_TENSOR_INTERNALS_HXX

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include <ten/tensor>

TEST(TensorInternals, ShapeAndRank) {
  ten::tensor<double> x({2, 3, 4});

  EXPECT_EQ(x.rank(), 3u);
  EXPECT_EQ(x.size(), 24u);

  EXPECT_EQ(x.dim(0), 2u);
  EXPECT_EQ(x.dim(1), 3u);
  EXPECT_EQ(x.dim(2), 4u);

  EXPECT_EQ(x.shape(), (std::vector<std::size_t>{2, 3, 4}));
}

TEST(TensorInternals, VectorShape) {
  ten::tensor<float> x({5});

  EXPECT_EQ(x.rank(), 1u);
  EXPECT_EQ(x.size(), 5u);
  EXPECT_EQ(x.dim(0), 5u);
}

TEST(TensorInternals, EmptyShape) {
  auto x = ten::tensor<float>::make_default();

  EXPECT_EQ(x.rank(), 0u);
  EXPECT_EQ(x.size(), 0u);
  EXPECT_FALSE(x.requires_grad());
}

TEST(TensorInternals, StorageOrderMetadata) {
  ten::tensor<double> column(
      {2, 3}, false, ten::storage_order::col_major);

  ten::tensor<double> row(
      {2, 3}, false, ten::storage_order::row_major);

  EXPECT_EQ(column.storage_order(), ten::storage_order::col_major);
  EXPECT_EQ(row.storage_order(), ten::storage_order::row_major);
}

TEST(TensorInternals, ColumnMajorLinearLayout) {
  ten::tensor<int> x(
      {2, 3}, false, ten::storage_order::col_major);

  x(0, 0) = 1;
  x(1, 0) = 2;
  x(0, 1) = 3;
  x(1, 1) = 4;
  x(0, 2) = 5;
  x(1, 2) = 6;

  const int expected[] = {1, 2, 3, 4, 5, 6};

  for (std::size_t i = 0; i < x.size(); ++i)
    EXPECT_EQ(x.data()[i], expected[i]);
}

TEST(TensorInternals, RowMajorLinearLayout) {
  ten::tensor<int> x(
      {2, 3}, false, ten::storage_order::row_major);

  x(0, 0) = 1;
  x(0, 1) = 2;
  x(0, 2) = 3;
  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;

  const int expected[] = {1, 2, 3, 4, 5, 6};

  for (std::size_t i = 0; i < x.size(); ++i)
    EXPECT_EQ(x.data()[i], expected[i]);
}

TEST(TensorInternals, DataAndLinearIndexAccess) {
  ten::tensor<int> x({3}, {10, 20, 30});

  EXPECT_EQ(x.data()[0], 10);
  EXPECT_EQ(x.data()[1], 20);
  EXPECT_EQ(x.data()[2], 30);

  EXPECT_EQ(&x[0], &x.data()[0]);
  EXPECT_EQ(&x[1], &x.data()[1]);
  EXPECT_EQ(&x[2], &x.data()[2]);
}

TEST(TensorInternals, GradientMetadata) {
  ten::tensor<double> x({2, 2}, true);

  EXPECT_TRUE(x.requires_grad());
  EXPECT_NE(x.node(), nullptr);
}

TEST(TensorInternals, CopySharesNode) {
  ten::tensor<int> original({3});
  original[0] = 1;
  original[1] = 2;
  original[2] = 3;

  ten::tensor<int> copied(original);

  EXPECT_EQ(original.node(), copied.node());

  copied[1] = 42;

  EXPECT_EQ(original[1], 42);
  EXPECT_EQ(copied[1], 42);
}

TEST(TensorInternals, CopyAssignmentSharesNode) {
  ten::tensor<int> original({2});
  original[0] = 7;
  original[1] = 9;

  ten::tensor<int> copied({1});
  copied = original;

  EXPECT_EQ(original.node(), copied.node());
  EXPECT_EQ(copied.size(), 2u);

  copied[0] = 100;

  EXPECT_EQ(original[0], 100);
}

TEST(TensorInternals, MoveConstructionTransfersNode) {
  ten::tensor<int> original({2});
  original[0] = 11;
  original[1] = 22;

  auto original_node = original.node();
  ten::tensor<int> moved(std::move(original));

  EXPECT_EQ(moved.node(), original_node);
  EXPECT_EQ(moved[0], 11);
  EXPECT_EQ(moved[1], 22);
}

TEST(TensorInternals, FormatMetadata) {
  ten::tensor<double> x({2, 2});

  EXPECT_EQ(x.format(), ten::storage_format::dense);
  EXPECT_TRUE(x.is_dense());
  EXPECT_FALSE(x.is_transposed());
  EXPECT_FALSE(x.is_symmetric());
  EXPECT_FALSE(x.is_hermitian());
}

#endif
