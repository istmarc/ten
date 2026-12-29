#ifndef TEN_STORAGE_SDENSE_STORAGE_HXX
#define TEN_STORAGE_SDENSE_STORAGE_HXX

#include <new>
#include <ostream>

#include <ten/types.hxx>

namespace ten {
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
