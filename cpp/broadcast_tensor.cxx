#include <ten/tensor>
#include <ten/broadcast.hxx>
#include <ten/io>

int main() {
  {
    auto x = ten::range<float>({4, 1});
    auto y = ten::broadcast_to(x, {4, 3});
    if (y.has_value()) {
      std::cout << *y << std::endl;
    }
  }

  {
    auto x = ten::range<float>({1, 4});
    auto y = ten::broadcast_to(x, {3, 4});
    if (y.has_value()) {
      std::cout << *y << std::endl;
    }
  }
}
