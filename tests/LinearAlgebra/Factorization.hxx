#ifndef TEN_TESTS_LINEAR_ALGEBRA_FACTORIZATION_HXX
#define TEN_TESTS_LINEAR_ALGEBRA_FACTORIZATION_HXX

#include <gtest/gtest.h>
#include <ten/linalg>
#include <ten/tensor>
#include <ten/tests.hxx>

TEST(LinearAlgebraFactorization, QRFactorization) {
  using namespace ten;
  auto a = ten::range<double>({4, 4});
  auto [q, r] = ten::linalg::qr(a);
  ten::tensor<double> x = q * r;
  ASSERT_TRUE(tests::equal(a, x, 1e-3));
}

TEST(LinearAlgebraFactorization, LUFactorization) {
  using namespace ten;
  auto a = ten::range<float>({4, 4});
  auto [p, l, u] = ten::linalg::lu(a);
  ten::tensor<float> x = p * l * u;
  ASSERT_TRUE(tests::equal(a, x, 1e-3));
}

TEST(LinearAlgebraFactorization, CholeskyFactorization) {
  using namespace ten;
  tensor<double> a({3, 3}, {4., 12., -16., 12., 37., -43., -16., -43., 98.});
  auto [l, u] = ten::linalg::cholesky(a);
  ten::tensor<double> x = l * u;
  ASSERT_TRUE(tests::equal(a, x, 1e-3));
}

TEST(LinearAlgebraFactorization, SVDFactorization) {
  using namespace ten;
  tensor<double> a({3, 3}, {4., 12., -16., 12., 37., -43., -16., -43., 98.});
  auto [u, s, vt] = ten::linalg::svd(a);
  auto sigma = ten::zeros<double>({3, 3});
  for (size_t i = 0; i < 3; ++i)
    sigma(i, i) = s[i];
  ten::tensor<double> x = u * sigma * vt;
  ASSERT_TRUE(tests::equal(a, x, 1e-3));
}

TEST(LinearAlgebraFactorization, RectangularQRUsesEconomyShapes) {
  ten::tensor<double> a({4, 2}, {1., 0., 1., 1., 1., 2., 1., 3.});
  ten::linalg::qr_fact<double> f;
  ASSERT_TRUE(f.factorize(a));
  auto [q, r] = f.factors();
  EXPECT_EQ(q.dim(0), 4);
  EXPECT_EQ(q.dim(1), 2);
  EXPECT_EQ(r.dim(0), 2);
  EXPECT_EQ(r.dim(1), 2);
  ten::tensor<double> rec = q * r;
  for (size_t i = 0; i < 4; ++i)
    for (size_t j = 0; j < 2; ++j)
      EXPECT_NEAR(rec(i, j), a(i, j), 1e-10);
}

TEST(LinearAlgebraFactorization, PivotedLUDouble) {
  ten::tensor<double> a({3, 3}, {0., 2., 1., 1., 1., 0., 2., 0., 1.});
  ten::linalg::lu_fact<double> f;
  ASSERT_TRUE(f.factorize(a));
  auto [p, l, u] = f.factors();
  ten::tensor<double> rec = p * l * u;
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j)
      EXPECT_NEAR(rec(i, j), a(i, j), 1e-10);
}

TEST(LinearAlgebraFactorization, RankRevealingLeastSquares) {
  ten::tensor<double> a({4, 2}, {1., 0., 1., 1., 1., 2., 1., 3.});
  ten::tensor<double> b({4}, {1., 2., 2., 4.});
  auto r = ten::linalg::least_squares(a, b, ten::linalg::ls_method::qr);
  ASSERT_TRUE(r.success());
  EXPECT_EQ(r.rank, 2);
  EXPECT_LT(r.residual_norm, 1.);
}

TEST(LinearAlgebraFactorization, SVDWideMatrixShapes) {
  ten::tensor<double> a({2, 3}, {1., 2., 3., 4., 5., 6.});
  ten::linalg::svd_fact<double> f;
  ASSERT_TRUE(f.factorize(a));
  auto u = f.u(), vt = f.vt();
  EXPECT_EQ(u.dim(0), 2);
  EXPECT_EQ(u.dim(1), 2);
  EXPECT_EQ(vt.dim(0), 3);
  EXPECT_EQ(vt.dim(1), 3);
}

#endif
