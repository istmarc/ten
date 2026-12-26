#ifndef TEN_SERIALIZATION_HXX
#define TEN_SERIALIZATION_HXX

#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <limits>
#include <ostream>
#include <string>
#include <type_traits>

#include <ten/datetime.hxx>
#include <ten/storage/dense_storage.hxx>
#include <ten/tensor.hxx>

namespace ten {

template <class T, class = void> struct serialization_traits;

namespace serialization_detail {

template <class T>
inline constexpr bool is_ten_numeric_v =
    std::same_as<T, float> || std::same_as<T, double> ||
    std::same_as<T, std::int32_t> || std::same_as<T, std::int64_t> ||
    std::same_as<T, std::uint32_t> || std::same_as<T, std::uint64_t>;

template <class T> bool write_native(std::ostream &os, const T &value) {
  static_assert(std::is_trivially_copyable_v<T>);
  os.write(reinterpret_cast<const char *>(&value),
           static_cast<std::streamsize>(sizeof(T)));
  return os.good();
}

template <class T> bool read_native(std::istream &is, T &value) {
  static_assert(std::is_trivially_copyable_v<T>);
  is.read(reinterpret_cast<char *>(&value),
          static_cast<std::streamsize>(sizeof(T)));
  return is.good();
}

inline bool write_count(std::ostream &os, std::uint64_t count) {
  return write_native(os, count);
}

inline bool read_count(std::istream &is, std::uint64_t &count) {
  count = 0;
  return read_native(is, count);
}

inline bool checked_shape_size(const std::vector<std::size_t> &shape,
                               std::size_t &size) noexcept {
  size = 1;
  for (const std::size_t dimension : shape) {
    if (dimension != 0 &&
        size > std::numeric_limits<std::size_t>::max() / dimension)
      return false;
    size *= dimension;
  }
  return true;
}

} // namespace serialization_detail

template <class T>
  requires(serialization_detail::is_ten_numeric_v<T>)
struct serialization_traits<T> {
  static bool write(std::ostream &os, const T &value) {
    return serialization_detail::write_native(os, value);
  }

  static bool read(std::istream &is, T &value) {
    return serialization_detail::read_native(is, value);
  }
};

template <> struct serialization_traits<bool> {
  static bool write(std::ostream &os, bool value) {
    const std::uint8_t encoded = value ? 1u : 0u;
    return serialization_detail::write_native(os, encoded);
  }

  static bool read(std::istream &is, bool &value) {
    std::uint8_t encoded = 0;
    if (!serialization_detail::read_native(is, encoded) || encoded > 1u)
      return false;
    value = encoded != 0;
    return true;
  }
};

template <class T>
  requires(std::same_as<T, float> || std::same_as<T, double>)
struct serialization_traits<std::complex<T>> {
  static bool write(std::ostream &os, const std::complex<T> &value) {
    return serialization_traits<T>::write(os, value.real()) &&
           serialization_traits<T>::write(os, value.imag());
  }

  static bool read(std::istream &is, std::complex<T> &value) {
    T real{};
    T imag{};
    if (!serialization_traits<T>::read(is, real) ||
        !serialization_traits<T>::read(is, imag))
      return false;
    value = {real, imag};
    return true;
  }
};

template <> struct serialization_traits<std::string> {
  static bool write(std::ostream &os, const std::string &value) {
    const auto count = static_cast<std::uint64_t>(value.size());

    if (!serialization_detail::write_count(os, count) ||
        count > static_cast<std::uint64_t>(
                    std::numeric_limits<std::streamsize>::max()))
      return false;

    os.write(value.data(), static_cast<std::streamsize>(count));
    return os.good();
  }

  static bool read(std::istream &is, std::string &value) {
    std::uint64_t count = 0;

    if (!serialization_detail::read_count(is, count) ||
        count > value.max_size() ||
        count > static_cast<std::uint64_t>(
                    std::numeric_limits<std::streamsize>::max()))
      return false;

    std::string temporary;
    temporary.resize(static_cast<std::string::size_type>(count));

    if (count != 0)
      is.read(temporary.data(), static_cast<std::streamsize>(count));

    if (!is.good())
      return false;

    value.swap(temporary);
    return true;
  }
};

template <> struct serialization_traits<ten::date> {
  static bool write(std::ostream &os, const ten::date &value) {
    const auto year = static_cast<std::int64_t>(value.year);
    const auto month = static_cast<std::uint8_t>(value.month);
    const auto day = static_cast<std::uint64_t>(value.day);

    return serialization_traits<std::int64_t>::write(os, year) &&
           serialization_detail::write_native(os, month) &&
           serialization_traits<std::uint64_t>::write(os, day);
  }

  static bool read(std::istream &is, ten::date &value) {
    std::int64_t year = 0;
    std::uint8_t month = 0;
    std::uint64_t day = 0;

    if (!serialization_traits<std::int64_t>::read(is, year) ||
        !serialization_detail::read_native(is, month) ||
        !serialization_traits<std::uint64_t>::read(is, day) ||
        month > static_cast<std::uint8_t>(ten::month::dec) ||
        year < static_cast<std::int64_t>(std::numeric_limits<long>::min()) ||
        year > static_cast<std::int64_t>(std::numeric_limits<long>::max()) ||
        day >
            static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
      return false;

    value = ten::date{static_cast<long>(year), static_cast<ten::month>(month),
                      static_cast<std::size_t>(day)};
    return true;
  }
};

template <class T>
concept serializable = requires(std::ostream &os, std::istream &is,
                                const T &source, T &destination) {
  { serialization_traits<T>::write(os, source) } -> std::same_as<bool>;
  { serialization_traits<T>::read(is, destination) } -> std::same_as<bool>;
};

template <class T>
  requires serializable<T>
bool serialize_value(std::ostream &os, const T &value) {
  return serialization_traits<T>::write(os, value);
}

template <class T>
  requires serializable<T>
bool deserialize_value(std::istream &is, T &value) {
  return serialization_traits<T>::read(is, value);
}

template <class T>
  requires serializable<T>
bool serialize(std::ostream &os, const dense_storage<T> &storage) {
  const auto count = static_cast<std::uint64_t>(storage.size());

  if (!serialization_detail::write_count(os, count))
    return false;

  for (std::uint64_t i = 0; i < count; ++i) {
    if (!serialization_traits<T>::write(
            os, storage[static_cast<typename dense_storage<T>::size_type>(i)]))
      return false;
  }

  return os.good();
}

template <class DenseStorage>
  requires(::ten::is_dense_storage_v<DenseStorage> &&
           std::is_nothrow_default_constructible_v<
               typename DenseStorage::value_type> &&
           serializable<typename DenseStorage::value_type>)
DenseStorage deserialize(std::istream &is) {
  using value_type = typename DenseStorage::value_type;
  using size_type = typename DenseStorage::size_type;

  std::uint64_t count = 0;

  if (!serialization_detail::read_count(is, count) ||
      count > static_cast<std::uint64_t>(std::numeric_limits<size_type>::max()))
    return {};

  DenseStorage result(static_cast<size_type>(count));

  if (result.size() != count || (count != 0 && result.data() == nullptr))
    return {};

  for (std::uint64_t i = 0; i < count; ++i) {
    if (!serialization_traits<value_type>::read(
            is, result[static_cast<size_type>(i)]))
      return {};
  }

  return result;
}

// Serialize a dense tensor node
template <class TensorNode>
  requires(::ten::TensorNode<TensorNode> &&
           serializable<typename TensorNode::storage_type::value_type>)
bool serialize(std::ostream &os, const TensorNode &node) {
  return serialize(os, node.storage());
}

// Deserialize a tensor node
template <class TensorNode>
  requires(::ten::TensorNode<TensorNode> &&
           std::is_nothrow_default_constructible_v<
               typename TensorNode::storage_type::value_type> &&
           serializable<typename TensorNode::storage_type::value_type>)
TensorNode deserialize(std::istream &is) {
  using storage_type = typename TensorNode::storage_type;
  auto storage = deserialize<storage_type>(is);
  auto storage_ptr = std::make_unique<storage_type>(std::move(storage));
  return TensorNode(std::move(storage_ptr));
}

// Serialize a tensor's metadata and its tensor node
template <class Tensor>
  requires(::ten::Tensor<Tensor> && serializable<typename Tensor::value_type>)
bool serialize(std::ostream &os, const Tensor &value) {
  const auto node = value.node();
  if (!node)
    return false;

  const auto &shape = value.shape();
  std::size_t expected_size = 0;
  if (!serialization_detail::checked_shape_size(shape, expected_size) ||
      expected_size != value.size() || node->size() != value.size())
    return false;

  const auto rank = static_cast<std::uint64_t>(shape.size());
  if (!serialization_detail::write_count(os, rank))
    return false;

  for (const std::size_t dimension : shape) {
    if (dimension > std::numeric_limits<std::uint64_t>::max() ||
        !serialization_detail::write_count(
            os, static_cast<std::uint64_t>(dimension)))
      return false;
  }

  const auto format = static_cast<std::uint16_t>(value.format());
  const auto order = static_cast<std::uint8_t>(value.storage_order());
  if (!serialization_detail::write_native(os, format) ||
      !serialization_detail::write_native(os, order) ||
      !serialization_traits<bool>::write(os, value.requires_grad()))
    return false;

  return serialize(os, *node);
}

// Deserialize tensor
template <class Tensor>
  requires(
      ::ten::Tensor<Tensor> &&
      std::is_nothrow_default_constructible_v<typename Tensor::value_type> &&
      serializable<typename Tensor::value_type>)
Tensor deserialize(std::istream &is) {
  using value_type = typename Tensor::value_type;
  using node_type = typename Tensor::node_type;

  std::uint64_t rank = 0;
  if (!serialization_detail::read_count(is, rank) ||
      rank > static_cast<std::uint64_t>(std::vector<std::size_t>{}.max_size()))
    return Tensor::make_default();

  std::vector<std::size_t> shape(static_cast<std::size_t>(rank));
  for (std::size_t i = 0; i < shape.size(); ++i) {
    std::uint64_t dimension = 0;
    if (!serialization_detail::read_count(is, dimension) ||
        dimension >
            static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
      return Tensor::make_default();
    shape[i] = static_cast<std::size_t>(dimension);
  }

  std::size_t expected_size = 0;
  if (!serialization_detail::checked_shape_size(shape, expected_size))
    return Tensor::make_default();

  std::uint16_t format_value = 0;
  std::uint8_t order_value = 0;
  bool requires_grad = false;
  constexpr std::uint16_t known_format_bits = 2047u;

  if (!serialization_detail::read_native(is, format_value) ||
      format_value == 0 || (format_value & ~known_format_bits) != 0 ||
      !serialization_detail::read_native(is, order_value) || order_value > 1u ||
      !serialization_traits<bool>::read(is, requires_grad))
    return Tensor::make_default();

  auto node = deserialize<node_type>(is);
  if (node.size() != expected_size)
    return Tensor::make_default();

  auto node_ptr = std::make_shared<node_type>(std::move(node));
  return Tensor(std::move(node_ptr), shape,
                static_cast<ten::storage_format>(format_value), requires_grad,
                static_cast<ten::storage_order>(order_value));
}

} // namespace ten

#endif
