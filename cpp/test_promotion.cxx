#include <ten/tensor>
#include <ten/io>

#include <type_traits>
#include <utility>

namespace {

using scalar_i = ten::scalar<int>;
using scalar_f = ten::scalar<float>;
using scalar_d = ten::scalar<double>;

using tensor_i = ten::tensor<int>;
using tensor_f = ten::tensor<float>;
using tensor_d = ten::tensor<double>;

static_assert(std::is_same_v<
              ten::details::mul_result_t<scalar_i, scalar_f>,
              ten::scalar<float>>);

static_assert(std::is_same_v<
              ten::details::mul_result_t<tensor_i, tensor_f>,
              ten::tensor<float>>);

static_assert(std::is_same_v<
              ten::details::mul_result_t<scalar_d, tensor_f>,
              tensor_f>);

static_assert(std::is_same_v<
              ten::details::mul_result_t<tensor_f, scalar_d>,
              tensor_f>);

using sum_expr = decltype(std::declval<tensor_f>() +
                          std::declval<tensor_d>());
static_assert(std::is_same_v<
              ten::details::mul_result_t<sum_expr, scalar_d>,
              typename sum_expr::output_type>);
static_assert(std::is_same_v<
              ten::details::mul_result_t<scalar_d, sum_expr>,
              typename sum_expr::output_type>);

static_assert(std::is_same_v<
              ten::details::mul_result_t<sum_expr, tensor_i>,
              ten::details::mul_result_t<typename sum_expr::output_type,
                                         tensor_i>>);
static_assert(std::is_same_v<
              ten::details::mul_result_t<tensor_i, sum_expr>,
              ten::details::mul_result_t<typename sum_expr::output_type,
                                         tensor_i>>);

} // namespace

int main() {
  using namespace ten;

  auto x = range<float>({4}, 1.0f);
  auto y = (2.0f * x).eval();
  std::cout << "2 * x =\n" << y << '\n';

  auto z = (x * x).eval();
  std::cout << "x * x =\n" << z << '\n';

  auto a = range<float>({2, 2}, 1.0f);
  auto b = range<float>({2, 2}, 1.0f);
  auto c = (a * b).eval();
  std::cout << "a * b =\n" << c << '\n';
}
