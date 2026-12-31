#ifndef TEN_TESTS_FFT_FFT_HXX
#define TEN_TESTS_FFT_FFT_HXX

#include <cmath>
#include <complex>
#include <cstddef>

#include <gtest/gtest.h>

#include <ten/ffts/fft.hxx>

namespace {
template <typename T>
void expect_fft_near(const ten::tensor<std::complex<T>> &actual,
                     const ten::tensor<std::complex<T>> &expected,
                     T tolerance = T(1e-5)) {
  ASSERT_EQ(actual.size(), expected.size());

  for (std::size_t i = 0; i < actual.size(); ++i) {
    EXPECT_NEAR(actual[i].real(), expected[i].real(), tolerance)
        << "Real part differs at index " << i;

    EXPECT_NEAR(actual[i].imag(), expected[i].imag(), tolerance)
        << "Imaginary part differs at index " << i;
  }
}

} // namespace

TEST(FFT, EmptyInput) {
  ten::tensor<double> x({0});

  const auto y = ten::fft(x);

  EXPECT_EQ(y.size(), 0);
}

TEST(FFT, SingleElement) {
  ten::tensor<double> x({1}, {3.0});

  const auto y = ten::fft(x);

  ASSERT_EQ(y.size(), 1);
  EXPECT_NEAR(y[0].real(), 3.0, 1e-10);
  EXPECT_NEAR(y[0].imag(), 0.0, 1e-10);
}

TEST(FFT, Impulse) {
  ten::tensor<double> x({8}, {1., 0., 0., 0., 0., 0., 0., 0.});

  const auto y = ten::fft(x);

  ASSERT_EQ(y.size(), 8);

  for (std::size_t i = 0; i < y.size(); ++i) {
    EXPECT_NEAR(y[i].real(), 1.0, 1e-10);
    EXPECT_NEAR(y[i].imag(), 0.0, 1e-10);
  }
}

TEST(FFT, ConstantSignal) {
  ten::tensor<double> x({8}, {2., 2., 2., 2., 2., 2., 2., 2.});

  const auto y = ten::fft(x);

  ASSERT_EQ(y.size(), 8);
  EXPECT_NEAR(y[0].real(), 16.0, 1e-10);
  EXPECT_NEAR(y[0].imag(), 0.0, 1e-10);

  for (std::size_t i = 1; i < y.size(); ++i) {
    EXPECT_NEAR(y[i].real(), 0.0, 1e-10);
    EXPECT_NEAR(y[i].imag(), 0.0, 1e-10);
  }
}

TEST(FFT, AlternatingSignal) {
  ten::tensor<double> x({8}, {1., -1., 1., -1., 1., -1., 1., -1.});

  const auto y = ten::fft(x);

  ASSERT_EQ(y.size(), 8);

  for (std::size_t i = 0; i < y.size(); ++i) {
    const double expected = (i == 4) ? 8.0 : 0.0;
    EXPECT_NEAR(y[i].real(), expected, 1e-10);
    EXPECT_NEAR(y[i].imag(), 0.0, 1e-10);
  }
}

TEST(FFT, PowerOfTwoSinusoid) {
  constexpr std::size_t n = 8;
  constexpr std::size_t frequency = 2;

  ten::tensor<double> x({n});

  for (std::size_t i = 0; i < n; ++i) {
    const double angle = 2.0 * std::numbers::pi * frequency * i / n;
    x[i] = std::cos(angle);
  }

  const auto y = ten::fft(x);

  ASSERT_EQ(y.size(), n);

  for (std::size_t i = 0; i < n; ++i) {
    const double expected =
        (i == frequency || i == n - frequency) ? n / 2.0 : 0.0;

    EXPECT_NEAR(y[i].real(), expected, 1e-9);
    EXPECT_NEAR(y[i].imag(), 0.0, 1e-9);
  }
}

TEST(FFT, NonPowerOfTwoSinusoid) {
  constexpr std::size_t n = 5;
  constexpr std::size_t frequency = 1;

  ten::tensor<double> x({n});

  for (std::size_t i = 0; i < n; ++i) {
    const double angle = 2.0 * std::numbers::pi * frequency * i / n;
    x[i] = std::cos(angle);
  }

  const auto y = ten::fft(x);

  ASSERT_EQ(y.size(), n);

  // Compare against the direct DFT definition
  for (std::size_t k = 0; k < n; ++k) {
    std::complex<double> expected{0.0, 0.0};

    for (std::size_t j = 0; j < n; ++j) {
      const double angle = -2.0 * std::numbers::pi * k * j / n;

      expected += x[j] * std::complex<double>(std::cos(angle), std::sin(angle));
    }

    EXPECT_NEAR(y[k].real(), expected.real(), 1e-9);
    EXPECT_NEAR(y[k].imag(), expected.imag(), 1e-9);
  }
}

TEST(FFT, FloatInput) {
  ten::tensor<float> x({4}, {1.f, 0.f, 0.f, 0.f});

  const auto y = ten::fft(x);

  ASSERT_EQ(y.size(), 4);

  for (std::size_t i = 0; i < y.size(); ++i) {
    EXPECT_NEAR(y[i].real(), 1.f, 1e-5f);
    EXPECT_NEAR(y[i].imag(), 0.f, 1e-5f);
  }
}

TEST(FFT, DoubleInput) {
  ten::tensor<double> x({4}, {1., 0., 0., 0.});

  const auto y = ten::fft(x);

  ASSERT_EQ(y.size(), 4);

  for (std::size_t i = 0; i < y.size(); ++i) {
    EXPECT_NEAR(y[i].real(), 1.0, 1e-10);
    EXPECT_NEAR(y[i].imag(), 0.0, 1e-10);
  }
}

TEST(FFT, NonPowerOfTwoOutputSize) {
  ten::tensor<double> x({7}, {1., 2., 3., 4., 5., 6., 7.});

  const auto y = ten::fft(x);

  EXPECT_EQ(y.size(), x.size());
}

#endif
