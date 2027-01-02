#ifndef TEN_TESTS_LINEAR_ALGEBRA_HXX
#define TEN_TESTS_LINEAR_ALGEBRA_HXX

#include <gtest/gtest.h>

#include <cmath>
#include <complex>

#include <ten/linalg>
#include <ten/tensor>
#include <ten/tests.hxx>

// Vector norms
TEST(LinearAlgebra, VectorL2Norm) {
  ten::tensor<double> x({3}, {3., 4., 12.});

  EXPECT_DOUBLE_EQ(ten::linalg::norm(x, ten::linalg::vector_norm::l2), 13.0);
}

TEST(LinearAlgebra, VectorL1Norm) {
  ten::tensor<double> x({4}, {-1., 2., -3., 4.});

  EXPECT_DOUBLE_EQ(ten::linalg::norm(x, ten::linalg::vector_norm::l1), 10.0);
}

TEST(LinearAlgebra, VectorInfinityNorm) {
  ten::tensor<double> x({4}, {-1., 2., -8., 4.});

  EXPECT_DOUBLE_EQ(ten::linalg::norm(x, ten::linalg::vector_norm::linf), 8.0);
}

TEST(LinearAlgebra, VectorL2NormFloat) {
  ten::tensor<float> x({3}, {3.f, 4.f, 12.f});

  EXPECT_NEAR(ten::linalg::norm(x, ten::linalg::vector_norm::l2), 13.f, 1e-5f);
}

TEST(LinearAlgebra, VectorL2NormComplex) {
  using C = std::complex<double>;

  ten::tensor<C> x({2}, {C(3., 4.), C(0., 12.)});

  EXPECT_NEAR(ten::linalg::norm(x, ten::linalg::vector_norm::l2), 13.0, 1e-12);
}

TEST(LinearAlgebra, VectorNormEmpty) {
  ten::tensor<double> x({0});

  EXPECT_DOUBLE_EQ(ten::linalg::norm(x, ten::linalg::vector_norm::l2), 0.0);

  EXPECT_DOUBLE_EQ(ten::linalg::norm(x, ten::linalg::vector_norm::l1), 0.0);

  EXPECT_DOUBLE_EQ(ten::linalg::norm(x, ten::linalg::vector_norm::linf), 0.0);
}

// General p-norm
TEST(LinearAlgebra, PNormOne) {
  ten::tensor<double> x({3}, {3., -4., 12.});

  EXPECT_DOUBLE_EQ(ten::linalg::pnorm(x, 1), 19.0);
}

TEST(LinearAlgebra, PNormTwo) {
  ten::tensor<double> x({3}, {3., 4., 12.});

  EXPECT_DOUBLE_EQ(ten::linalg::pnorm(x, 2), 13.0);
}

TEST(LinearAlgebra, PNormThree) {
  ten::tensor<double> x({2}, {3., 4.});

  const double expected = std::pow(91.0, 1.0 / 3.0);

  EXPECT_NEAR(ten::linalg::pnorm(x, 3), expected, 1e-12);
}

TEST(LinearAlgebra, PNormZeroReturnsNaN) {
  ten::tensor<double> x({3}, {1., 2., 3.});

  EXPECT_TRUE(std::isnan(ten::linalg::pnorm(x, 0)));
}

// Matrix norms
TEST(LinearAlgebra, MatrixFrobeniusNorm) {
  ten::tensor<double> a({2, 2}, {1., 2., 3., 4.});

  EXPECT_DOUBLE_EQ(ten::linalg::mnorm(a, ten::linalg::matrix_norm::frobenius),
                   std::sqrt(30.0));
}

TEST(LinearAlgebra, MatrixL1Norm) {
  ten::tensor<double> a({2, 3}, {1., -2., 3., -4., 5., -6.});

  EXPECT_DOUBLE_EQ(ten::linalg::mnorm(a, ten::linalg::matrix_norm::l1), 11.0);
}

TEST(LinearAlgebra, MatrixInfinityNorm) {
  ten::tensor<double> a({2, 3}, {1., -2., 3., -4., 5., -6.});

  EXPECT_DOUBLE_EQ(ten::linalg::mnorm(a, ten::linalg::matrix_norm::linf), 12.0);
}

TEST(LinearAlgebra, MatrixFrobeniusNormComplex) {
  using C = std::complex<double>;

  ten::tensor<C> a({2, 2}, {C(3., 4.), C(0., 0.), C(0., 0.), C(0., 12.)});

  EXPECT_DOUBLE_EQ(ten::linalg::mnorm(a, ten::linalg::matrix_norm::frobenius),
                   13.0);
}

// Dot product
TEST(LinearAlgebra, DotProductDouble) {
  ten::tensor<double> a({3}, {1., 2., 3.});
  ten::tensor<double> b({3}, {4., 5., 6.});

  EXPECT_DOUBLE_EQ(ten::linalg::dot(a, b), 32.0);
}

TEST(LinearAlgebra, DotProductFloat) {
  ten::tensor<float> a({3}, {1.f, 2.f, 3.f});
  ten::tensor<float> b({3}, {4.f, 5.f, 6.f});

  EXPECT_FLOAT_EQ(ten::linalg::dot(a, b), 32.f);
}

TEST(LinearAlgebra, DotProductIntegral) {
  ten::tensor<int> a({3}, {1, 2, 3});
  ten::tensor<int> b({3}, {4, 5, 6});

  EXPECT_EQ(ten::linalg::dot(a, b), 32);
}

TEST(LinearAlgebra, DotProductComplex) {
  using C = std::complex<double>;

  ten::tensor<C> a({2}, {C(1., 1.), C(2., 0.)});
  ten::tensor<C> b({2}, {C(1., -1.), C(3., 0.)});

  EXPECT_EQ(ten::linalg::dot(a, b), C(6., -2.));
}

TEST(LinearAlgebra, DotProductEmpty) {
  ten::tensor<double> a({0});
  ten::tensor<double> b({0});

  EXPECT_DOUBLE_EQ(ten::linalg::dot(a, b), 0.0);
}

TEST(LinearAlgebra, DotProductDifferentSizes) {
  ten::tensor<double> a({2}, {1., 2.});
  ten::tensor<double> b({3}, {1., 2., 3.});

  EXPECT_DOUBLE_EQ(ten::linalg::dot(a, b), 0.0);
}

// Outer product
TEST(LinearAlgebra, OuterProductSquare) {
  ten::tensor<double> a({2}, {1., 2.});
  ten::tensor<double> b({2}, {3., 4.});

  auto c = ten::linalg::outer(a, b);

  ASSERT_EQ(c.rank(), 2);
  EXPECT_EQ(c.dim(0), 2);
  EXPECT_EQ(c.dim(1), 2);

  ten::tensor<double> expected({2, 2}, {3., 6., 4., 8.});

  EXPECT_TRUE(ten::tests::equal(c, expected));
}

TEST(LinearAlgebra, OuterProductRectangular) {
  ten::tensor<double> a({2}, {1., 2.});
  ten::tensor<double> b({3}, {3., 4., 5.});

  auto c = ten::linalg::outer(a, b);

  ASSERT_EQ(c.dim(0), 2);
  ASSERT_EQ(c.dim(1), 3);

  ten::tensor<double> expected({2, 3}, {3., 6., 4., 8., 5., 10.});

  EXPECT_TRUE(ten::tests::equal(c, expected));
}

TEST(LinearAlgebra, OuterProductMixedTypes) {
  ten::tensor<float> a({2}, {1.f, 2.f});
  ten::tensor<double> b({2}, {3., 4.});

  auto c = ten::linalg::outer(a, b);

  static_assert(std::is_same_v<typename decltype(c)::value_type, double>);

  EXPECT_DOUBLE_EQ(c(0, 0), 3.0);
  EXPECT_DOUBLE_EQ(c(0, 1), 4.0);
  EXPECT_DOUBLE_EQ(c(1, 0), 6.0);
  EXPECT_DOUBLE_EQ(c(1, 1), 8.0);
}

TEST(LinearAlgebra, OuterProductComplex) {
  using C = std::complex<double>;

  ten::tensor<C> a({2}, {C(1., 1.), C(2., 0.)});
  ten::tensor<C> b({2}, {C(2., 0.), C(0., 1.)});

  auto c = ten::linalg::outer(a, b);

  EXPECT_EQ(c(0, 0), C(2., 2.));
  EXPECT_EQ(c(0, 1), C(-1., 1.));
  EXPECT_EQ(c(1, 0), C(4., 0.));
  EXPECT_EQ(c(1, 1), C(0., 2.));
}

// Matrix inverse
TEST(LinearAlgebra, InverseTwoByTwo) {
  ten::tensor<double> a({2, 2}, {4., 7., 2., 6.});

  auto x = ten::linalg::inv(a);

  ten::tensor<double> expected({2, 2}, {0.6, -0.7, -0.2, 0.4});

  EXPECT_TRUE(ten::tests::equal(x, expected, 1e-12));
}

TEST(LinearAlgebra, InverseReconstruction) {
  ten::tensor<double> a({3, 3}, {4., 7., 2., 3., 6., 1., 2., 5., 3.});

  auto x = ten::linalg::inv(a);
  ASSERT_EQ(x.rank(), 2);

  ten::tensor<double> identity = a * x;

  EXPECT_TRUE(
      ten::tests::equal(identity, ten::identity<double>({3, 3}), 1e-10));
}

TEST(LinearAlgebra, InverseRequiresPivoting) {
  ten::tensor<double> a({2, 2}, {0., 1., 1., 0.});

  auto x = ten::linalg::inv(a);

  ten::tensor<double> expected({2, 2}, {0., 1., 1., 0.});

  EXPECT_TRUE(ten::tests::equal(x, expected, 1e-12));
}

TEST(LinearAlgebra, InverseSingularMatrix) {
  ten::tensor<double> a({2, 2}, {1., 2., 2., 4.});

  auto x = ten::linalg::inv(a);

  EXPECT_EQ(x.size(), 0);
}

TEST(LinearAlgebra, InverseNonSquareMatrix) {
  ten::tensor<double> a({2, 3}, {1., 2., 3., 4., 5., 6.});

  auto x = ten::linalg::inv(a);

  EXPECT_EQ(x.size(), 0);
}

// Determinant
TEST(LinearAlgebra, DeterminantOneByOne) {
  ten::tensor<double> a({1, 1}, {5.});

  EXPECT_DOUBLE_EQ(ten::linalg::det(a), 5.0);
}

TEST(LinearAlgebra, DeterminantTwoByTwo) {
  ten::tensor<double> a({2, 2}, {4., 7., 2., 6.});

  EXPECT_DOUBLE_EQ(ten::linalg::det(a), 10.0);
}

TEST(LinearAlgebra, DeterminantThreeByThree) {
  ten::tensor<double> a({3, 3}, {1., 2., 3., 0., 1., 4., 5., 6., 0.});

  EXPECT_NEAR(ten::linalg::det(a), 1.0, 1e-12);
}

TEST(LinearAlgebra, DeterminantRequiresPivoting) {
  ten::tensor<double> a({2, 2}, {0., 1., 1., 0.});

  EXPECT_DOUBLE_EQ(ten::linalg::det(a), -1.0);
}

TEST(LinearAlgebra, DeterminantSingularMatrix) {
  ten::tensor<double> a({2, 2}, {1., 2., 2., 4.});

  EXPECT_DOUBLE_EQ(ten::linalg::det(a), 0.0);
}

TEST(LinearAlgebra, DeterminantEmptyMatrix) {
  ten::tensor<double> a({0, 0});

  EXPECT_DOUBLE_EQ(ten::linalg::det(a), 1.0);
}

TEST(LinearAlgebra, DeterminantNonSquareMatrix) {
  ten::tensor<double> a({2, 3}, {1., 2., 3., 4., 5., 6.});

  EXPECT_DOUBLE_EQ(ten::linalg::det(a), 0.0);
}

#endif
