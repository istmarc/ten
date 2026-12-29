#ifndef TEN_TESTS_TENSOR_STORAGE_HXX
#define TEN_TESTS_TENSOR_STORAGE_HXX

#include <gtest/gtest.h>

#include <complex>
#include <string>
#include <type_traits>
#include <utility>

#include <ten/storage/dense_storage.hxx>
#include <ten/storage/sparse_storage.hxx>

TEST(DenseStorage, DefaultConstruction) {
  ten::dense_storage<double> storage;

  EXPECT_EQ(storage.size(), 0u);
  EXPECT_TRUE(storage.empty());
  EXPECT_TRUE(storage.valid());
}

TEST(DenseStorage, SizedConstruction) {
  ten::dense_storage<int> storage(5);

  ASSERT_EQ(storage.size(), 5u);
  EXPECT_FALSE(storage.empty());
  EXPECT_TRUE(storage.valid());

  for (std::size_t i = 0; i < storage.size(); ++i)
    storage[i] = static_cast<int>(i * 2);

  for (std::size_t i = 0; i < storage.size(); ++i)
    EXPECT_EQ(storage[i], static_cast<int>(i * 2));
}

TEST(DenseStorage, DataAccess) {
  ten::dense_storage<double> storage(3);

  storage[0] = 1.5;
  storage[1] = 2.5;
  storage[2] = 3.5;

  ASSERT_NE(storage.data(), nullptr);

  EXPECT_EQ(storage.data()[0], 1.5);
  EXPECT_EQ(storage.data()[1], 2.5);
  EXPECT_EQ(storage.data()[2], 3.5);
}

TEST(DenseStorage, ZeroSizeConstruction) {
  ten::dense_storage<int> storage(0);

  EXPECT_EQ(storage.size(), 0u);
  EXPECT_TRUE(storage.empty());
  EXPECT_TRUE(storage.valid());
  EXPECT_EQ(storage.data(), nullptr);
}

TEST(DenseStorage, MoveConstruction) {
  ten::dense_storage<int> original(3);

  original[0] = 10;
  original[1] = 20;
  original[2] = 30;

  int *original_data = original.data();

  ten::dense_storage<int> moved(std::move(original));

  EXPECT_EQ(moved.size(), 3u);
  EXPECT_EQ(moved.data(), original_data);
  EXPECT_EQ(moved[0], 10);
  EXPECT_EQ(moved[1], 20);
  EXPECT_EQ(moved[2], 30);

  EXPECT_EQ(original.size(), 0u);
  EXPECT_TRUE(original.empty());
}

TEST(DenseStorage, MoveAssignment) {
  ten::dense_storage<int> source(2);
  source[0] = 4;
  source[1] = 8;

  ten::dense_storage<int> destination(4);
  destination[0] = 1;

  destination = std::move(source);

  EXPECT_EQ(destination.size(), 2u);
  EXPECT_EQ(destination[0], 4);
  EXPECT_EQ(destination[1], 8);

  EXPECT_EQ(source.size(), 0u);
  EXPECT_TRUE(source.empty());
}

TEST(DenseStorage, ComplexValues) {
  using value_type = std::complex<double>;

  ten::dense_storage<value_type> storage(2);

  storage[0] = value_type(1.0, 2.0);
  storage[1] = value_type(3.0, -4.0);

  EXPECT_EQ(storage[0], value_type(1.0, 2.0));
  EXPECT_EQ(storage[1], value_type(3.0, -4.0));
}

TEST(DenseStorage, NonTrivialValues) {
  ten::dense_storage<std::string> storage(2);

  storage[0] = "ten";
  storage[1] = "tensor";

  EXPECT_EQ(storage[0], "ten");
  EXPECT_EQ(storage[1], "tensor");
}

TEST(SparseStorage, DefaultConstruction) {
  ten::sparse_storage<double> storage;

  EXPECT_EQ(storage.size(), 0u);
}

TEST(SparseStorage, SizedConstruction) {
  ten::sparse_storage<double> storage(10);

  EXPECT_EQ(storage.size(), 10u);
}

TEST(SparseStorage, SetAndReadValues) {
  ten::sparse_storage<double> storage(8);

  storage.set(1, 2.5);
  storage.set(5, 7.5);

  EXPECT_EQ(storage[1], 2.5);
  EXPECT_EQ(storage[5], 7.5);
}

TEST(SparseStorage, UpdateExistingValue) {
  ten::sparse_storage<int> storage(4);

  storage.set(2, 10);
  storage.set(2, 20);

  EXPECT_EQ(storage[2], 20);
}

#endif
