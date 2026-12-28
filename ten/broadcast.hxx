#ifndef TEN_BROADCAST_HXX
#define TEN_BROADCAST_HXX

#include <algorithm>
#include <optional>
#include <vector>

#include <ten/tensor.hxx>

namespace ten {

/// Broadcast a tensor to the requested broadcasted shape.
template <typename T>
[[nodiscard]] std::optional<tensor<T>>
broadcast_to(const tensor<T> &input,
             const std::vector<std::size_t> &target_shape) {

  // Allocate the result tensor
  tensor<T> result(target_shape, false, input.storage_order());

  const auto &input_shape = input.shape();
  const auto &input_strides = input.strides();
  const auto output_strides =
      details::compute_strides(target_shape, input.storage_order());

  const std::size_t output_rank = target_shape.size();
  const std::size_t input_rank = input_shape.size();
  const std::size_t input_offset = output_rank - input_rank;

  // Copy values
  for (std::size_t output_index = 0; output_index < result.size();
       ++output_index) {

    std::size_t input_index = 0;

    for (std::size_t axis = 0; axis < output_rank; ++axis) {

      const std::size_t coordinate =
          (output_index / output_strides[axis]) % target_shape[axis];

      // Ignore dimensions introduced by broadcasting
      if (axis < input_offset) {
        continue;
      }

      const std::size_t input_axis = axis - input_offset;

      // Singleton dimensions
      if (input_shape[input_axis] != 1) {
        input_index += coordinate * input_strides[input_axis];
      }
    }

    result[output_index] = input[input_index];
  }

  return result;
}

} // namespace ten

#endif
