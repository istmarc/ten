#include <ten/tensor>

#if !defined(__cpp_pack_indexing) || __cpp_pack_indexing < 202311L
#error "ten requires C++26 pack indexing support (P2662R3)"
#endif

int main() {
  ten::tensor<float> values({2, 2});
  values[0] = 1.0f;
  values[1] = 2.0f;
  values[2] = 3.0f;
  values[3] = 4.0f;

  if (values.size() != 4 || values.rank() != 2) {
    return 1;
  }
  if (values.storage_order() != ten::storage_order::col_major) {
    return 2;
  }

  const ten::mdseq range(ten::seq(0, 1), ten::seq(0, 1));
  if (range._start.size() != 2 || range._end.size() != 2) {
    return 3;
  }

  return 0;
}
