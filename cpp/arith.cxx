#include <ten/io>
#include <ten/tensor>

#include <cassert>
#include <cmath>
#include <type_traits>

int main() {
  using namespace ten;

  auto a = range<float>({4}, 1.0f);
  auto b = range<float>({4}, 2.0f);

  tensor<float> sum = a + b;
  tensor<float> difference = a - b;
  tensor<float> product = a * b;
  tensor<float> quotient = a / b;

  static_assert(std::is_same_v<typename decltype(sum)::value_type, float>);
  static_assert(
      std::is_same_v<typename decltype(difference)::value_type, float>);
  static_assert(std::is_same_v<typename decltype(product)::value_type, float>);
  static_assert(std::is_same_v<typename decltype(quotient)::value_type, float>);

  for (std::size_t i = 0; i < a.size(); ++i) {
    assert(std::abs(sum[i] - (a[i] + b[i])) < 1e-5f);
    assert(std::abs(difference[i] - (a[i] - b[i])) < 1e-5f);
    assert(std::abs(product[i] - (a[i] * b[i])) < 1e-5f);
    assert(std::abs(quotient[i] - (a[i] / b[i])) < 1e-5f);
  }

  auto integers_a = range<int>({4}, 1);
  auto integers_b = range<int>({4}, 2);

  tensor<int> integer_sum = integers_a + integers_b;
  tensor<int> integer_difference = integers_a - integers_b;
  // TODO FIX this
  // tensor<int> integer_product = integers_a * integers_b;
  tensor<int> integer_quotient = integers_b / integers_a;

  static_assert(
      std::is_same_v<typename decltype(integer_sum)::value_type, int>);
  // static_assert(std::is_same_v<typename
  // decltype(integer_product)::value_type, int>);

  for (std::size_t i = 0; i < integers_a.size(); ++i) {
    assert(integer_sum[i] == integers_a[i] + integers_b[i]);
    assert(integer_difference[i] == integers_a[i] - integers_b[i]);
    // assert(integer_product[i] == integers_a[i] * integers_b[i]);
    assert(integer_quotient[i] == integers_b[i] / integers_a[i]);
  }

  auto matrix_a = range<float>({2, 2}, 1.0f);
  auto matrix_b = range<float>({2, 2}, 2.0f);

  tensor<float> matrix_sum = matrix_a + matrix_b;
  tensor<float> matrix_difference = matrix_a - matrix_b;
  tensor<float> matrix_elementwise_product =
      ten::flatten(matrix_a) * ten::flatten(matrix_b);
  tensor<float> matrix_quotient = matrix_b / matrix_a;

  for (std::size_t i = 0; i < matrix_a.size(); ++i) {
    assert(std::abs(matrix_sum[i] - (matrix_a[i] + matrix_b[i])) < 1e-5f);
    assert(std::abs(matrix_difference[i] - (matrix_a[i] - matrix_b[i])) <
           1e-5f);
    assert(std::abs(matrix_elementwise_product[i] -
                    (matrix_a[i] * matrix_b[i])) < 1e-5f);
    assert(std::abs(matrix_quotient[i] - (matrix_b[i] / matrix_a[i])) < 1e-5f);
  }

  tensor<float> lhs({2, 2}, {1.f, 3.f, 2.f, 4.f});
  tensor<float> rhs({2, 2}, {5.f, 7.f, 6.f, 8.f});
  std::vector<float> matmul_result({19.f, 43.f, 22.f, 50.f});

  tensor<float> matrix_product = lhs * rhs;

  for (std::size_t i = 0; i < 4; i++) {
    assert(std::abs(matrix_product[i] - matmul_result[i]) < 1e-5f);
  }

  tensor<float> v({2}, {5.f, 6.f});

  tensor<float> matrix_vector_product = lhs * v;

  assert(std::abs(matrix_vector_product[0] - 17.0f) < 1e-5f);
  assert(std::abs(matrix_vector_product[1] - 39.0f) < 1e-5f);
}
