#ifndef TEN_BROADCAST_HXX
#define TEN_BROADCAST_HXX

#include <algorithm>
#include <optional>
#include <vector>

#include <ten/types.hxx>

namespace ten::details{
inline std::optional<std::vector<std::size_t>>
broadcast_shape(const std::vector<std::size_t>& lhs,
                const std::vector<std::size_t>& rhs) {
  const auto rank = std::max(lhs.size(), rhs.size());
  std::vector<std::size_t> result(rank, 1);
  for (std::size_t i = 0; i < rank; ++i) {
    const auto li = i < rank - lhs.size()
                        ? 1
                        : lhs[i - (rank - lhs.size())];
    const auto ri = i < rank - rhs.size()
                        ? 1
                        : rhs[i - (rank - rhs.size())];
    if (li != ri && li != 1 && ri != 1)
      return std::nullopt;
    result[i] = std::max(li, ri);
  }
  return result;
}
template <typename T>
[[nodiscard]] std::optional<tensor<T>>
sum_to_shape(const tensor<T>& input,
             const std::vector<std::size_t>& target_shape) {

  if (target_shape.size() > input.rank())
    return std::nullopt;

  const auto offset = input.rank() - target_shape.size();

  for (std::size_t axis = 0; axis < target_shape.size(); ++axis) {
    const auto source_dim = input.shape()[offset + axis];

    if (target_shape[axis] != 1 &&
        target_shape[axis] != source_dim)
      return std::nullopt;
  }

  tensor<T> result(target_shape, false, input.storage_order());

  for (std::size_t i = 0; i < input.size(); ++i) {
    std::size_t source_index = i;
    std::size_t target_index = 0;

    const auto source_strides = input.strides();
    const auto target_strides =
        ten::details::compute_strides(
            target_shape, input.storage_order());

    for (std::size_t axis = 0; axis < input.rank(); ++axis) {
      const auto coordinate =
          (source_index / source_strides[axis]) %
          input.shape()[axis];

      if (axis >= offset) {
        const auto target_axis = axis - offset;

        if (target_shape[target_axis] != 1)
          target_index += coordinate * target_strides[target_axis];
      }
    }

    result[target_index] += input[i];
  }

  return result;
}
}

namespace ten {

/// Broadcast a tensor to the requested broadcasted shape.
template <typename T>
[[nodiscard]] std::optional<tensor<T>>
broadcast_to(const tensor<T> &input,
             const std::vector<std::size_t> &target_shape) {

  if (target_shape.size() < input.rank()) {
    return std::nullopt;
  }
  for (std::size_t i = 0; i < input.rank(); ++i) {
    const auto output_axis = target_shape.size() - input.rank() + i;
  if (input.shape()[i] != 1 &&
      input.shape()[i] != target_shape[output_axis])
    return std::nullopt;
  }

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
