
#ifndef TEN_TESTS_BLAS_BLAS_HXX
#define TEN_TESTS_BLAS_BLAS_HXX

#include <gtest/gtest.h>

#include <cmath>
#include <complex>

#include <ten/blas.hxx>
#include <ten/tensor>

using ten::tensor;

// BLAS Level 1
TEST(Blas, Asum) {
  tensor<double> x({3}, {1.0, -2.0, 3.0});

  EXPECT_DOUBLE_EQ(ten::asum(x), 6.0);
}

TEST(Blas, Axpy) {
  tensor<double> x({3}, {1.0, 2.0, 3.0});
  tensor<double> y({3}, {4.0, 5.0, 6.0});

  ten::axpy(2.0, x, y);

  EXPECT_DOUBLE_EQ(y[0], 6.0);
  EXPECT_DOUBLE_EQ(y[1], 9.0);
  EXPECT_DOUBLE_EQ(y[2], 12.0);
}

TEST(Blas, AxpyWithExpression) {
  tensor<double> x({3}, {1.0, 2.0, 3.0});
  tensor<double> z({3}, {2.0, 3.0, 4.0});
  tensor<double> y({3}, {1.0, 1.0, 1.0});

  ten::axpy(2.0, x + z, y);

  EXPECT_DOUBLE_EQ(y[0], 7.0);
  EXPECT_DOUBLE_EQ(y[1], 11.0);
  EXPECT_DOUBLE_EQ(y[2], 15.0);
}

TEST(Blas, Copy) {
  tensor<double> x({3}, {1.0, 2.0, 3.0});
  tensor<double> y({3}, {0.0, 0.0, 0.0});

  ten::copy(x, y);

  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(x[i], y[i]);
  }
}

TEST(Blas, Dot) {
  tensor<double> x({3}, {1.0, 2.0, 3.0});
  tensor<double> y({3}, {4.0, 5.0, 6.0});

  EXPECT_DOUBLE_EQ(ten::dot(x, y), 32.0);
}

TEST(Blas, Dotc) {
  using complex = std::complex<double>;

  tensor<complex> x({2}, {complex{1.0, 1.0}, complex{2.0, 0.0}});
  tensor<complex> y({2}, {complex{1.0, 0.0}, complex{0.0, 1.0}});

  const complex result = ten::dotc(x, y);

  EXPECT_NEAR(result.real(), 1.0, 1e-12);
  EXPECT_NEAR(result.imag(), 1.0, 1e-12);
}

TEST(Blas, Iamax) {
  tensor<double> x({4}, {1.0, -5.0, 3.0, 2.0});

  // BLAS indices are zero-based.
  EXPECT_EQ(ten::iamax(x), 1);
}

TEST(Blas, Nrm2) {
  tensor<double> x({3}, {3.0, 4.0, 0.0});

  EXPECT_DOUBLE_EQ(ten::nrm2(x), 5.0);
}

TEST(Blas, Scal) {
  tensor<double> x({3}, {1.0, 2.0, 3.0});

  ten::scal(3.0, x);

  EXPECT_DOUBLE_EQ(x[0], 3.0);
  EXPECT_DOUBLE_EQ(x[1], 6.0);
  EXPECT_DOUBLE_EQ(x[2], 9.0);
}

TEST(Blas, Swap) {
  tensor<double> x({3}, {1.0, 2.0, 3.0});
  tensor<double> y({3}, {4.0, 5.0, 6.0});

  ten::swap(x, y);

  EXPECT_DOUBLE_EQ(x[0], 4.0);
  EXPECT_DOUBLE_EQ(x[1], 5.0);
  EXPECT_DOUBLE_EQ(x[2], 6.0);

  EXPECT_DOUBLE_EQ(y[0], 1.0);
  EXPECT_DOUBLE_EQ(y[1], 2.0);
  EXPECT_DOUBLE_EQ(y[2], 3.0);
}

// BLAS Level 2

TEST(Blas, Gemv) {
  // Column-major matrix:
  //
  // A = [ 1  3 ]
  //     [ 2  4 ]
  //
  // x = [ 1  2 ]^T
  // y = [ 0  0 ]^T
  //
  // y = A*x = [ 7  10 ]^T

  tensor<double> a({2, 2}, {1.0, 2.0, 3.0, 4.0});
  tensor<double> x({2}, {1.0, 2.0});
  tensor<double> y({2}, {0.0, 0.0});

  ten::gemv(1.0, a, x, 0.0, y);

  EXPECT_DOUBLE_EQ(y[0], 7.0);
  EXPECT_DOUBLE_EQ(y[1], 10.0);
}

TEST(Blas, GemvWithBeta) {
  tensor<double> a({2, 2}, {1.0, 2.0, 3.0, 4.0});
  tensor<double> x({2}, {1.0, 2.0});
  tensor<double> y({2}, {1.0, 1.0});

  // y <- 2*A*x + 3*y
  ten::gemv(2.0, a, x, 3.0, y);

  EXPECT_DOUBLE_EQ(y[0], 17.0);
  EXPECT_DOUBLE_EQ(y[1], 23.0);
}

TEST(Blas, Ger) {
  // A <- A + x*y^T
  //
  // x = [1  2]^T
  // y = [3  4]^T
  //
  // A = [3  4]
  //     [6  8]

  tensor<double> x({2}, {1.0, 2.0});
  tensor<double> y({2}, {3.0, 4.0});
  tensor<double> a({2, 2}, {0.0, 0.0, 0.0, 0.0});

  ten::ger(1.0, x, y, a);

  EXPECT_DOUBLE_EQ(a(0, 0), 3.0);
  EXPECT_DOUBLE_EQ(a(1, 0), 6.0);
  EXPECT_DOUBLE_EQ(a(0, 1), 4.0);
  EXPECT_DOUBLE_EQ(a(1, 1), 8.0);
}

// BLAS Level 3

TEST(Blas, Gemm) {
  // Column-major matrices:
  //
  // A = [1  3]    B = [5  7]
  //     [2  4]        [6  8]
  //
  // C = A*B
  //
  // C = [23  31]
  //     [34  46]

  tensor<double> a({2, 2}, {1.0, 2.0, 3.0, 4.0});
  tensor<double> b({2, 2}, {5.0, 6.0, 7.0, 8.0});
  tensor<double> c({2, 2}, {0.0, 0.0, 0.0, 0.0});

  ten::gemm(1.0, a, b, 0.0, c);

  EXPECT_DOUBLE_EQ(c(0, 0), 23.0);
  EXPECT_DOUBLE_EQ(c(1, 0), 34.0);
  EXPECT_DOUBLE_EQ(c(0, 1), 31.0);
  EXPECT_DOUBLE_EQ(c(1, 1), 46.0);
}

TEST(Blas, GemmWithBeta) {
  tensor<double> a({2, 2}, {1.0, 2.0, 3.0, 4.0});
  tensor<double> b({2, 2}, {5.0, 6.0, 7.0, 8.0});
  tensor<double> c({2, 2}, {1.0, 1.0, 1.0, 1.0});

  // C <- 2*A*B + 3*C
  ten::gemm(2.0, a, b, 3.0, c);

  EXPECT_DOUBLE_EQ(c(0, 0), 49.0);
  EXPECT_DOUBLE_EQ(c(1, 0), 71.0);
  EXPECT_DOUBLE_EQ(c(0, 1), 65.0);
  EXPECT_DOUBLE_EQ(c(1, 1), 95.0);
}

TEST(Blas, GemmWithExpression) {
  tensor<double> a({2, 2}, {1.0, 2.0, 3.0, 4.0});
  tensor<double> b({2, 2}, {5.0, 6.0, 7.0, 8.0});
  tensor<double> identity({2, 2}, {1.0, 0.0, 0.0, 1.0});
  tensor<double> c({2, 2}, {0.0, 0.0, 0.0, 0.0});

  ten::gemm(1.0, a + identity, b, 0.0, c);

  EXPECT_DOUBLE_EQ(c(0, 0), 28.0);
  EXPECT_DOUBLE_EQ(c(1, 0), 40.0);
  EXPECT_DOUBLE_EQ(c(0, 1), 38.0);
  EXPECT_DOUBLE_EQ(c(1, 1), 54.0);
}

#endif
