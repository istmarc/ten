#ifndef TEN_TESTS_SUBSTITUTION_HXX
#define TEN_TESTS_SUBSTITUTION_HXX

#include <gtest/gtest.h>

#include <ten/linalg>
#include <ten/tensor>

namespace {

template <ten::storage_order Order> void test_forward_substitution() {
  ten::tensor<double> l({3, 3}, ten::storage_format::dense, false, Order);
  l(0, 0) = 2.0;
  l(0, 1) = 0.0;
  l(0, 2) = 0.0;
  l(1, 0) = 3.0;
  l(1, 1) = 1.0;
  l(1, 2) = 0.0;
  l(2, 0) = 1.0;
  l(2, 1) = -2.0;
  l(2, 2) = 1.0;

  // Expected solution: x = [1, 2, -1]
  // b = L*x = [2, 5, -4]
  ten::tensor<double> b({3}, {2.0, 5.0, -4.0});

  ten::tensor<double> x({3});

  ASSERT_TRUE(ten::linalg::forward_substitution(l, b, x));

  EXPECT_NEAR(x[0], 1.0, 1e-12);
  EXPECT_NEAR(x[1], 2.0, 1e-12);
  EXPECT_NEAR(x[2], -1.0, 1e-12);
}

template <ten::storage_order Order> void test_backward_substitution() {
  ten::tensor<double> u({3, 3}, ten::storage_format::dense, false, Order);
  u(0, 0) = 2.0;
  u(0, 1) = 1.0;
  u(0, 2) = -1.0;
  u(1, 0) = 0.0;
  u(1, 1) = 3.0;
  u(1, 2) = 2.0;
  u(2, 0) = 0.0;
  u(2, 1) = 0.0;
  u(2, 2) = 4.0;

  // Expected solution: x = [1, -2, 3].
  // b = U*x = [-3, 0, 12].
  ten::tensor<double> b({3}, {-3.0, 0.0, 12.0});

  ten::tensor<double> x({3});

  ASSERT_TRUE(ten::linalg::backward_substitution(u, b, x));

  EXPECT_NEAR(x[0], 1.0, 1e-12);
  EXPECT_NEAR(x[1], -2.0, 1e-12);
  EXPECT_NEAR(x[2], 3.0, 1e-12);
}

} // namespace

TEST(LinearAlgebraSubstitution, ForwardColumnMajor) {
  test_forward_substitution<ten::storage_order::col_major>();
}

TEST(LinearAlgebraSubstitution, ForwardRowMajor) {
  test_forward_substitution<ten::storage_order::row_major>();
}

TEST(LinearAlgebraSubstitution, BackwardColumnMajor) {
  test_backward_substitution<ten::storage_order::col_major>();
}

TEST(LinearAlgebraSubstitution, BackwardRowMajor) {
  test_backward_substitution<ten::storage_order::row_major>();
}

TEST(LinearAlgebraSubstitution, ForwardRejectsInvalidDimensions) {
  ten::tensor<double> l({2, 2});
  ten::tensor<double> b({3});
  ten::tensor<double> x({3});

  EXPECT_FALSE(ten::linalg::forward_substitution(l, b, x));
}

TEST(LinearAlgebraSubstitution, BackwardRejectsInvalidDimensions) {
  ten::tensor<double> u({2, 2});
  ten::tensor<double> b({3});
  ten::tensor<double> x({3});

  EXPECT_FALSE(ten::linalg::backward_substitution(u, b, x));
}

TEST(LinearAlgebraSubstitution, ForwardRejectsInvalidOutputSize) {
  ten::tensor<double> l({2, 2});
  ten::tensor<double> b({2});
  ten::tensor<double> x({3});

  EXPECT_FALSE(ten::linalg::forward_substitution(l, b, x));
}

TEST(LinearAlgebraSubstitution, BackwardRejectsInvalidOutputSize) {
  ten::tensor<double> u({2, 2});
  ten::tensor<double> b({2});
  ten::tensor<double> x({3});

  EXPECT_FALSE(ten::linalg::backward_substitution(u, b, x));
}

TEST(LinearAlgebraSubstitution, ForwardRejectsSingularMatrix) {
  ten::tensor<double> l({2, 2}, {1.0, 2.0, 0.0, 0.0});

  ten::tensor<double> b({2}, {1.0, 2.0});

  ten::tensor<double> x({2});

  EXPECT_FALSE(ten::linalg::forward_substitution(l, b, x));
}

TEST(LinearAlgebraSubstitution, BackwardRejectsSingularMatrix) {
  ten::tensor<double> u({2, 2}, {1.0, 0.0, 2.0, 0.0});

  ten::tensor<double> b({2}, {1.0, 2.0});

  ten::tensor<double> x({2});

  EXPECT_FALSE(ten::linalg::backward_substitution(u, b, x));
}

#endif
