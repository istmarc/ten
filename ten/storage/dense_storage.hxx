#ifndef TEN_STORAGE_DENSE_STORAGE
#define TEN_STORAGE_DENSE_STORAGE

#include <algorithm>
#include <istream>
#include <limits>
#include <memory>
#include <new>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <ten/types.hxx>

namespace ten {

/// \class dense_storage
/// Dense array
template <typename T> class dense_storage final {
public:
  using value_type = T;
  using allocator_type = std::allocator<T>;
  using allocator_traits = std::allocator_traits<allocator_type>;
  using pointer = typename allocator_traits::pointer;
  using size_type = typename allocator_type::size_type;

private:
  [[no_unique_address]] allocator_type _allocator{};
  size_type _size = 0;
  pointer _data = nullptr;

  static constexpr bool supported_type =
      std::is_nothrow_default_constructible_v<T> &&
      std::is_nothrow_destructible_v<T>;

  void release() noexcept {
    if (!_data)
      return;
    if (std::is_same_v<T, std::string>) {
      for (size_type i = _size; i > 0; --i) {
        allocator_traits::destroy(_allocator, std::to_address(_data) + (i - 1));
      }
      allocator_traits::deallocate(_allocator, _data, _size);
    } else {
      delete[] _data;
    }

    _data = nullptr;
    _size = 0;
  }

public:
  dense_storage() noexcept = default;

  dense_storage(allocator_type allocator, size_type size, T *data) noexcept
      : _allocator(std::move(allocator)), _size(data ? size : 0), _data(data) {}

  explicit dense_storage(size_type size) noexcept : _size(size) {
    static_assert(supported_type,
                  "dense_storage<T> requires nothrow default construction "
                  "and nothrow destruction when exceptions are disabled");
    if (_size == 0)
      return;
    if (_size > std::numeric_limits<std::size_t>::max() / sizeof(T))
      return;
    _data = allocator_traits::allocate(_allocator, _size * sizeof(T));
    if (std::is_same_v<T, std::string>) {
      for (size_type i = 0; i < size; ++i) {
        allocator_traits::construct(_allocator, std::to_address(_data) + i);
      }
    }
  }

  ~dense_storage() { release(); }

  dense_storage(const dense_storage &) = delete;
  dense_storage &operator=(const dense_storage &) = delete;

  dense_storage(dense_storage &&other) noexcept
      : _allocator(std::move(other._allocator)), _size(other._size),
        _data(std::exchange(other._data, nullptr)) {
    other._size = 0;
  }

  dense_storage &operator=(dense_storage &&other) noexcept {
    if (this != &other) {
      release();
      _allocator = std::move(other._allocator);
      _size = other._size;
      _data = std::exchange(other._data, nullptr);
      other._size = 0;
    }
    return *this;
  }

  [[nodiscard]] inline const T *data() const noexcept {
    return std::to_address(_data);
  }

  [[nodiscard]] inline T *data() noexcept { return std::to_address(_data); }

  [[nodiscard]] inline size_type size() const noexcept { return _size; }

  [[nodiscard]] bool valid() const noexcept { return _size == 0 || _data; }

  [[nodiscard]] bool empty() const noexcept { return _size == 0; }

  /// Get/Set the element at index
  [[nodiscard]] inline const T &operator[](size_type index) const noexcept {
    return _data[index];
  }
  [[nodiscard]] inline T &operator[](size_type index) noexcept {
    return _data[index];
  }

  template <typename Type>
  friend bool serialize(std::ostream &os, const dense_storage<Type> &storage);

  template <class DenseStorage>
    requires(::ten::is_dense_storage_v<DenseStorage>)
  friend DenseStorage deserialize(std::ostream &os);
};

/// \class sdense_storage
/// Static dense array
template <typename T, size_t N> class sdense_storage final {
public:
  using value_type = T;

  // template <class To> using casted_type = sdense_storage<To, N>;

  // using allocator_type = void;

private:
  alignas(T) T _data[N];

public:
  sdense_storage() noexcept {}

  ~sdense_storage() {}

  [[nodiscard]] inline const T *data() const {
    return std::launder(reinterpret_cast<const T *>(&_data));
  }

  [[nodiscard]] inline T *data() {
    return std::launder(reinterpret_cast<T *>(&_data));
  }

  [[nodiscard]] inline static constexpr size_type size() { return N; }

  /// Get/Set the element at index
  [[nodiscard]] inline const T &operator[](size_t index) const noexcept {
    return *std::launder(reinterpret_cast<const T *>(&_data[index]));
  }
  [[nodiscard]] inline T &operator[](size_t index) noexcept {
    return *std::launder(reinterpret_cast<T *>(&_data[index]));
  }
};

} // namespace ten

#endif
