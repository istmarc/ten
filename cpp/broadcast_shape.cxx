#include <ten/tensor>
#include <iostream>

void print_vector(const std::vector<std::size_t>& x) {
  std::cout << "vector(" << x.size() << ") : [";
  for (size_t i=0; i <x.size(); i++) {
    std::cout << x[i];
    if (i+1<x.size()) std::cout << ", ";
  }
  std::cout << "]\n";
}

int main(){
  auto a = ten::details::broadcast_shape({4, 3}, {3});
  print_vector(a);

  auto b = ten::details::broadcast_shape({4, 3}, {4, 1});
  print_vector(b);

  auto c = ten::details::broadcast_shape({1, 3}, {5, 1});
  print_vector(c);

}
