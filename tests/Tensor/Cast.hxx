#ifndef TEN_TESTS_TENSOR_CAST_HXX
#define TEN_TESTS_TENSOR_CAST_HXX

#include <gtest/gtest.h>

#include <complex>
#include <type_traits>

#include <ten/stensor.hxx>
#include <ten/tensor.hxx>
#include <ten/tests.hxx>
#include <ten/types.hxx>

// Static tensor casts
template <class From, class To, std::size_t... dims>
testing::AssertionResult testCastStaticTensor() {
  using input_type = ten::stensor<From, dims...>;
  using output_type = ten::stensor<To, dims...>;

  input_type input = ten::srange<From, dims...>();
  auto output = ten::cast<To>(input);

  static_assert(std::is_same_v<decltype(output), output_type>);

  return ten::tests::same_values(input, output);
}

template <typename> class Cast : public ::testing::Test {};

TYPED_TEST_SUITE_P(Cast);

template <class From, class To> struct TypesHolder {
  using from_type = From;
  using to_type = To;
};

TYPED_TEST_P(Cast, StaticTensor) {
  using from_type = typename TypeParam::from_type;
  using to_type = typename TypeParam::to_type;

  EXPECT_TRUE((testCastStaticTensor<from_type, to_type, 2>()));
  EXPECT_TRUE((testCastStaticTensor<from_type, to_type, 2, 3>()));
  EXPECT_TRUE((testCastStaticTensor<from_type, to_type, 2, 3, 4>()));
  EXPECT_TRUE((testCastStaticTensor<from_type, to_type, 2, 3, 4, 5>()));
}

REGISTER_TYPED_TEST_SUITE_P(Cast, StaticTensor);

using floating_cast_types =
    ::testing::Types<TypesHolder<float, double>, TypesHolder<double, float>>;

INSTANTIATE_TYPED_TEST_SUITE_P(FloatingPoint, Cast, floating_cast_types);

// Dynamic tensor casts
template <class From, class To, ten::storage_order Order>
void testDynamicCast() {
  ten::tensor<From> input({2, 3}, false, Order);

  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = static_cast<From>(i + 1);

  auto output = ten::cast<To>(input);

  static_assert(std::is_same_v<decltype(output), ten::tensor<To>>);

  ASSERT_EQ(output.shape(), input.shape());
  ASSERT_EQ(output.rank(), input.rank());
  ASSERT_EQ(output.size(), input.size());

  EXPECT_EQ(output.storage_order(), input.storage_order());
  EXPECT_EQ(output.format(), input.format());

  for (std::size_t i = 0; i < input.size(); ++i)
    EXPECT_EQ(output[i], static_cast<To>(input[i]));
}

TEST(TensorCast, DynamicFloatToDouble) {
  testDynamicCast<float, double, ten::storage_order::col_major>();
}

TEST(TensorCast, DynamicDoubleToFloat) {
  testDynamicCast<double, float, ten::storage_order::col_major>();
}

TEST(TensorCast, DynamicIntToDouble) {
  testDynamicCast<int, double, ten::storage_order::col_major>();
}

TEST(TensorCast, DynamicDoubleToInt) {
  testDynamicCast<double, int, ten::storage_order::col_major>();
}

TEST(TensorCast, DynamicRowMajor) {
  testDynamicCast<float, double, ten::storage_order::row_major>();
}

// Numeric conversion semantics
TEST(TensorCast, FloatingPointToInteger) {
  ten::tensor<double> input({4}, {1.9, -2.9, 3.0, 0.5});

  auto output = ten::cast<int>(input);

  EXPECT_EQ(output[0], 1);
  EXPECT_EQ(output[1], -2);
  EXPECT_EQ(output[2], 3);
  EXPECT_EQ(output[3], 0);
}

TEST(TensorCast, IntegerToFloatingPoint) {
  ten::tensor<int> input({4}, {-10, 0, 42, 100});

  auto output = ten::cast<double>(input);

  EXPECT_DOUBLE_EQ(output[0], -10.0);
  EXPECT_DOUBLE_EQ(output[1], 0.0);
  EXPECT_DOUBLE_EQ(output[2], 42.0);
  EXPECT_DOUBLE_EQ(output[3], 100.0);
}

// Complex conversions
TEST(TensorCast, ComplexFloatToComplexDouble) {
  using input_type = std::complex<float>;
  using output_type = std::complex<double>;

  ten::tensor<input_type> input({3});

  input[0] = input_type(1.0f, 2.0f);
  input[1] = input_type(-3.0f, 4.0f);
  input[2] = input_type(0.0f, -5.0f);

  auto output = ten::cast<output_type>(input);

  static_assert(std::is_same_v<decltype(output), ten::tensor<output_type>>);

  ASSERT_EQ(output.size(), input.size());

  for (std::size_t i = 0; i < input.size(); ++i) {
    EXPECT_DOUBLE_EQ(output[i].real(), input[i].real());
    EXPECT_DOUBLE_EQ(output[i].imag(), input[i].imag());
  }
}

// Metadata preservation
TEST(TensorCast, PreservesShapeAndStorageOrder) {
  ten::tensor<float> input({2, 3, 4}, false, ten::storage_order::row_major);

  auto output = ten::cast<double>(input);

  EXPECT_EQ(output.shape(), input.shape());
  EXPECT_EQ(output.storage_order(), input.storage_order());
  EXPECT_EQ(output.size(), input.size());
  EXPECT_EQ(output.rank(), input.rank());
}

TEST(TensorCast, PreservesGradientRequirement) {
  ten::tensor<float> input({2, 2}, true);

  input[0] = 1.0f;
  input[1] = 2.0f;
  input[2] = 3.0f;
  input[3] = 4.0f;

  auto output = ten::cast<double>(input);

  EXPECT_TRUE(input.requires_grad());
  EXPECT_TRUE(output.requires_grad());
}

TEST(TensorCast, DoesNotShareStorage) {
  ten::tensor<float> input({3}, {1.0f, 2.0f, 3.0f});

  auto output = ten::cast<double>(input);

  EXPECT_NE(static_cast<const void *>(input.data()),
            static_cast<const void *>(output.data()));

  output[0] = 100.0;

  EXPECT_FLOAT_EQ(input[0], 1.0f);
  EXPECT_DOUBLE_EQ(output[0], 100.0);
}

#endif
