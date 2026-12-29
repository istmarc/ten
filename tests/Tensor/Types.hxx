#ifndef TEN_TESTS_TENSOR_TYPES_HXX
#define TEN_TESTS_TENSOR_TYPES_HXX

#include <gtest/gtest.h>

#include <complex>
#include <type_traits>

#include <ten/tensor>
#include <ten/types.hxx>

namespace {

using dense_int = ten::dense_storage<int>;
using sparse_double = ten::sparse_storage<double>;
using tensor_float = ten::tensor<float>;

static_assert(ten::Tensor<tensor_float>);
static_assert(ten::Tensor<const tensor_float &>);
static_assert(!ten::Tensor<int>);

static_assert(ten::is_tensor_v<tensor_float>);
static_assert(!ten::is_tensor_v<int>);

static_assert(ten::is_storage<dense_int>::value);
static_assert(ten::is_storage<sparse_double>::value);
static_assert(!ten::is_storage<int>::value);

static_assert(ten::is_dense_storage_v<dense_int>);
static_assert(!ten::is_dense_storage_v<sparse_double>);

static_assert(ten::is_complex<std::complex<float>>::value);
static_assert(ten::is_complex<std::complex<double>>::value);
static_assert(!ten::is_complex<double>::value);

static_assert(ten::is_float<float>::value);
static_assert(ten::is_double<double>::value);
static_assert(ten::is_int32<std::int32_t>::value);
static_assert(ten::is_int64<std::int64_t>::value);
static_assert(ten::is_bool<bool>::value);

} // namespace

TEST(TensorTypes, TensorClassification) {
  EXPECT_TRUE((ten::is_tensor<ten::tensor<float>>::value));
  EXPECT_TRUE((ten::is_tensor<ten::tensor<double>>::value));
  EXPECT_FALSE((ten::is_tensor<int>::value));
  EXPECT_FALSE((ten::is_tensor<void>::value));
}

TEST(TensorTypes, StorageClassification) {
  EXPECT_TRUE((ten::is_storage<ten::dense_storage<float>>::value));
  EXPECT_TRUE((ten::is_storage<ten::sparse_storage<double>>::value));
  EXPECT_FALSE((ten::is_storage<float>::value));

  EXPECT_TRUE((ten::is_dense_storage_v<ten::dense_storage<float>>));
  EXPECT_FALSE((ten::is_dense_storage_v<ten::sparse_storage<float>>));
}

TEST(TensorTypes, ComplexClassification) {
  EXPECT_TRUE((ten::is_complex<std::complex<float>>::value));
  EXPECT_TRUE((ten::is_complex<std::complex<double>>::value));
  EXPECT_FALSE((ten::is_complex<float>::value));
  EXPECT_FALSE((ten::is_complex<double>::value));
}

TEST(TensorTypes, ScalarClassification) {
  EXPECT_TRUE((ten::is_float<float>::value));
  EXPECT_TRUE((ten::is_double<double>::value));
  EXPECT_TRUE((ten::is_int32<std::int32_t>::value));
  EXPECT_TRUE((ten::is_int64<std::int64_t>::value));
  EXPECT_TRUE((ten::is_bool<bool>::value));

  EXPECT_FALSE((ten::is_float<int>::value));
  EXPECT_FALSE((ten::is_double<float>::value));
}

TEST(TensorTypes, StorageFormatFlags) {
  using ten::storage_format;

  const auto format =
      storage_format::dense | storage_format::transposed;

  EXPECT_TRUE(format & storage_format::dense);
  EXPECT_TRUE(format & storage_format::transposed);
  EXPECT_FALSE(format & storage_format::symmetric);
}

#endif

