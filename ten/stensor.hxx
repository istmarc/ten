#ifndef TEN_STENSOR_HXX
#define TEN_STENSOR_HXX

#include <cassert>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <type_traits>
#include <utility>

#include <ten/sshape.hxx>
#include <ten/storage/sdense_storage.hxx>
#include <ten/types.hxx>

namespace ten {

// Static tensor node
template <typename T, std::size_t N> class stensor_node {
public:
  using value_type = T;
  using storage_type = sdense_storage<T, N>;
  using size_type = std::size_t;

private:
  storage_type _storage{};

public:
  stensor_node() noexcept(std::is_nothrow_default_constructible_v<T>) {
    fill(T{});
  }

  explicit stensor_node(const T &value) noexcept(
      std::is_nothrow_copy_assignable_v<T>) {
    fill(value);
  }

  stensor_node(const stensor_node &) = delete;
  stensor_node &operator=(const stensor_node &) = delete;

  [[nodiscard]] static constexpr size_type size() noexcept { return N; }

  [[nodiscard]] T *data() noexcept { return _storage.data(); }

  [[nodiscard]] const T *data() const noexcept { return _storage.data(); }

  [[nodiscard]] storage_type &storage() noexcept { return _storage; }

  [[nodiscard]] const storage_type &storage() const noexcept {
    return _storage;
  }

  [[nodiscard]] T &operator[](size_type index) noexcept {
    return _storage[index];
  }

  [[nodiscard]] const T &operator[](size_type index) const noexcept {
    return _storage[index];
  }

  void fill(const T &value) noexcept(std::is_nothrow_copy_assignable_v<T>) {
    for (size_type i = 0; i < N; ++i)
      _storage[i] = value;
  }
};

/// Static tensor
/// stensor<T, Dims...>
template <typename T, std::size_t... Dims>
class stensor final : public expr, public tensor_base {
  static_assert(sizeof...(Dims) > 0,
                "stensor requires at least one dimension.");

  static_assert(((Dims > 0) && ...), "stensor dimensions must be positive.");

public:
  using value_type = T;
  using size_type = std::size_t;

  using shape_type = sshape<Dims...>;

  static constexpr storage_order order = storage_order::col_major;

  using stride_type = sstride<shape_type, order>;

  static constexpr size_type static_rank = shape_type::rank();
  static constexpr size_type static_size = shape_type::size();

  using node_type = stensor_node<T, static_size>;
  using storage_type = typename node_type::storage_type;

private:
  std::shared_ptr<node_type> _node = nullptr;

  // Multidimensional index calculation
  template <std::integral... Indices>
    requires(sizeof...(Indices) == static_rank)
  [[nodiscard]] static constexpr size_type
  linear_index(Indices... indices) noexcept {
    const size_type idx[static_rank] = {static_cast<size_type>(indices)...};

    const shape_type shape{};
    const stride_type stride{};

    size_type offset = 0;

    for (size_type i = 0; i < static_rank; ++i) {
      assert(idx[i] < shape.size(i));
      offset += idx[i] * stride.size(i);
    }

    return offset;
  }

public:
  // Constructors
  stensor() : _node(std::make_shared<node_type>()) {}

  explicit stensor(const T &value)
      : _node(std::make_shared<node_type>(value)) {}

  explicit stensor(std::initializer_list<T> values) : stensor() {
    size_type i = 0;
    for (const auto &value : values) {
      if (i == static_size)
        break;
      (*_node)[i++] = value;
    }
  }

  template <typename... Values>
    requires(sizeof...(Values) == static_size &&
             (std::convertible_to<Values, T> && ...))
  explicit stensor(Values &&...values) : stensor() {
    size_type i = 0;
    (((*_node)[i++] = static_cast<T>(std::forward<Values>(values))), ...);
  }

  // Default copy/move semantics intentionally share the node.
  stensor(const stensor &) noexcept = default;
  stensor(stensor &&) noexcept = default;

  stensor &operator=(const stensor &) noexcept = default;
  stensor &operator=(stensor &&) noexcept = default;

  // Get the rank
  [[nodiscard]] static constexpr size_type rank() noexcept {
    return static_rank;
  }

  // Get the size
  [[nodiscard]] static constexpr size_type size() noexcept {
    return static_size;
  }

  // Get the dimension at Index
  template <size_type Index>
  [[nodiscard]] static constexpr size_type dim() noexcept {
    static_assert(Index < static_rank);
    return shape_type::template size<Index>();
  }

  // Get the stride at Index
  template <size_type Index>
  [[nodiscard]] static constexpr size_type stride() noexcept {
    static_assert(Index < static_rank);
    return stride_type::template size<Index>();
  }

  // Returns the shape
  [[nodiscard]] static constexpr shape_type shape() noexcept { return {}; }

  // Returns the strides
  [[nodiscard]] static constexpr stride_type strides() noexcept { return {}; }

  // Get the storage order
  [[nodiscard]] static constexpr storage_order storage_order() noexcept {
    return order;
  }

  // Get the storage format
  [[nodiscard]] static constexpr storage_format format() noexcept {
    return storage_format::dense;
  }

  // Returns whether it requires gradient
  [[nodiscard]] constexpr bool requires_grad() const noexcept { return false; }

  // Get the node
  [[nodiscard]] std::shared_ptr<node_type> node() const noexcept {
    return _node;
  }

  // Get the storage
  [[nodiscard]] storage_type &storage() noexcept { return _node->storage(); }
  [[nodiscard]] const storage_type &storage() const noexcept {
    return _node->storage();
  }

  // Get the data
  [[nodiscard]] T *data() noexcept { return _node->data(); }
  [[nodiscard]] const T *data() const noexcept { return _node->data(); }

  // Linear indexing
  [[nodiscard]] T &operator[](size_type index) noexcept {
    return (*_node)[index];
  }

  [[nodiscard]] const T &operator[](size_type index) const noexcept {
    return (*_node)[index];
  }

  // Multidimensional indexing
  template <std::integral... Indices>
    requires(sizeof...(Indices) == static_rank)
  [[nodiscard]] T &operator()(Indices... indices) noexcept {
    return (*_node)[linear_index(indices...)];
  }

  template <std::integral... Indices>
    requires(sizeof...(Indices) == static_rank)
  [[nodiscard]] const T &operator()(Indices... indices) const noexcept {
    return (*_node)[linear_index(indices...)];
  }

  // Iterators
  [[nodiscard]] T *begin() noexcept { return data(); }

  [[nodiscard]] T *end() noexcept { return data() + static_size; }

  [[nodiscard]] const T *begin() const noexcept { return data(); }

  [[nodiscard]] const T *end() const noexcept { return data() + static_size; }

  // Fill value
  void fill(const T &value) noexcept(std::is_nothrow_copy_assignable_v<T>) {
    _node->fill(value);
  }

  // Assign a value
  stensor &
  operator=(const T &value) noexcept(std::is_nothrow_copy_assignable_v<T>) {
    fill(value);
    return *this;
  }
};

/// Cast a static tensor to another scalar type
template <typename To, typename From, std::size_t... Dims>
  requires(std::is_convertible_v<From, To>)
[[nodiscard]] constexpr stensor<To, Dims...>
cast(const stensor<From, Dims...> &x) {
  stensor<To, Dims...> result{};
  for (std::size_t i = 0; i < x.size(); ++i)
    result[i] = static_cast<To>(x[i]);
  return result;
}

/// Create a static tensor containing consecutive values starting from value
template <typename T, std::size_t... Dims>
  requires(std::is_arithmetic_v<T>)
[[nodiscard]] constexpr stensor<T, Dims...> srange(T value = T(0)) {
  static_assert(sizeof...(Dims) > 0, "srange requires at least one dimension.");
  static_assert(((Dims > 0) && ...), "All srange dimensions must be positive.");
  stensor<T, Dims...> result{};
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = value + static_cast<T>(i);
  return result;
}

} // namespace ten

#endif
