#include <ten/tensor>
#include <ten/io>

void print_vector(const std::vector<size_t>& x) {
  std::cout << x.size() << " : [";
  for (size_t i = 0; i < x.size(); i++) {
    std::cout << x[i];
    if (i+1<x.size()) std::cout << ", ";
  }
  std::cout << "]\n";
}

int main() {

   { // Tensor node
      auto x = ten::range<float>({3, 4});
      std::ofstream ofs("ten_0.ten", std::ios_base::binary);
      ten::serialize(ofs, x);
      ofs.close();

      std::ifstream ifs("ten_0.ten", std::ios_base::binary);
      using tensor_type = decltype(x);
      auto y = ten::deserialize<tensor_type>(ifs);
      print_vector(y.shape());
      print_vector(y.strides());
      std::cout << "Size " << x.size() << std::endl;
      std::cout << "Data  = \n";
      for (size_t i = 0; i < y.size(); i++)
         std::cout << y[i] << std::endl;
      ifs.close();
   }

   { // Tensor
      std::cout << "Tensor using save and load" << std::endl;
      auto x = ten::range<float>({3, 4});
      ten::io::save(x, "ten_1.ten");
      auto y = ten::io::load<decltype(x)>("ten_1.ten").value();
      print_vector(y.shape());
      print_vector(y.strides());
      std::cout << "data = \n" << y << std::endl;
   }
}
