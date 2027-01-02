#ifndef TEN_FUNCTIONS_BROADCAST_HXX
#define TEN_FUNCTIONS_BROADCAST_HXX

#include <algorithm>
#include <cstddef>
#include <optional>
#include <vector>

#include <ten/types.hxx>

namespace ten::details {

/// Compute the common broadcast shape of two tensors.
inline std::optional<std::vector<std::size_t>>
broadcast_shape(const std::vector<std::size_t> &lhs,
                const std::vector<std::size_t> &rhs) {
  const auto rank = std::max(lhs.size(), rhs.size());
  std::vector<std::size_t> result(rank, 1);

  for (std::size_t i = 0; i < rank; ++i) {
    const auto li = i < rank - lhs.size() ? 1 : lhs[i - (rank - lhs.size())];

    const auto ri = i < rank - rhs.size() ? 1 : rhs[i - (rank - rhs.size())];

    if (li != ri && li != 1 && ri != 1)
      return std::nullopt;

    // Handles zero-sized dimensions correctly as well.
    result[i] = li == 1 ? ri : li;
  }

  return result;
}

/// Reduce a broadcasted tensor to its original shape.
template <typename T>
[[nodiscard]] std::optional<tensor<T>>
sum_to_shape(const tensor<T> &input,
             const std::vector<std::size_t> &target_shape) {
  if (target_shape.size() > input.rank())
    return std::nullopt;

  const auto offset = input.rank() - target_shape.size();

  // Validate the target shape.
  for (std::size_t axis = 0; axis < target_shape.size(); ++axis) {
    const auto source_dim = input.shape()[offset + axis];

    if (target_shape[axis] != 1 && target_shape[axis] != source_dim)
      return std::nullopt;
  }

  tensor<T> result(target_shape, false, input.storage_order());

  const auto &source_strides = input.strides();
  const auto target_strides =
      ten::details::compute_strides(target_shape, input.storage_order());

  for (std::size_t i = 0; i < input.size(); ++i) {
    std::size_t target_index = 0;

    for (std::size_t axis = 0; axis < input.rank(); ++axis) {
      const auto coordinate = (i / source_strides[axis]) % input.shape()[axis];

      if (axis < offset)
        continue;

      const auto target_axis = axis - offset;

      if (target_shape[target_axis] != 1) {
        target_index += coordinate * target_strides[target_axis];
      }
    }

    result[target_index] += input[i];
  }

  return result;
}

} // namespace ten::details

namespace ten {

/// Broadcast a tensor to the requested shape.
template <typename T>
[[nodiscard]] std::optional<tensor<T>>
broadcast_to(const tensor<T> &input,
             const std::vector<std::size_t> &target_shape) {
  const auto &input_shape = input.shape();

  if (target_shape.size() < input.rank())
    return std::nullopt;

  const auto input_offset = target_shape.size() - input.rank();

  // Validate broadcasting compatibility.
  for (std::size_t axis = 0; axis < input.rank(); ++axis) {
    const auto output_axis = input_offset + axis;

    if (input_shape[axis] != 1 &&
        input_shape[axis] != target_shape[output_axis])
      return std::nullopt;
  }

  tensor<T> result(target_shape, false, input.storage_order());

  const auto &input_strides = input.strides();
  const auto output_strides =
      details::compute_strides(target_shape, input.storage_order());

  for (std::size_t output_index = 0; output_index < result.size();
       ++output_index) {
    std::size_t input_index = 0;

    for (std::size_t axis = 0; axis < target_shape.size(); ++axis) {
      const auto coordinate =
          (output_index / output_strides[axis]) % target_shape[axis];

      if (axis < input_offset)
        continue;

      const auto input_axis = axis - input_offset;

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
