#ifndef TEN_FUNCTIONS_CREATION_HXX
#define TEN_FUNCTIONS_CREATION_HXX

#include <ten/types.hxx>

#include <vector>

namespace ten {
////////////////////////////////////////////////////////////////////////////////
// Functions for creating a new tensor

// fill<tensor<...>>(Shape, value)
template <class T>
  requires(::ten::is_tensor<T>::value)
[[nodiscard]] auto fill(const std::vector<std::size_t> &shape,
                        typename T::value_type value,
                        const bool requires_grad = false,
                        const storage_order order = storage_order::col_major) {
  T x(shape, ::ten::storage_format::dense, requires_grad, order);
  for (size_type i = 0; i < x.size(); i++) {
    x[i] = value;
  }
  return x;
}

template <class T>
  requires(::ten::is_tensor<T>::value)
[[nodiscard]] auto fill(std::initializer_list<std::size_t> &&dims,
                        typename T::value_type value,
                        const bool requires_grad = false,
                        const storage_order order = storage_order::col_major) {
  std::vector<size_t> shape(std::move(dims));
  return fill<T>(shape, value, requires_grad, order);
}

// fill<T>(shape, value)
template <typename T = float>
[[nodiscard]] auto fill(const std::vector<std::size_t> &dims, T value,
                        const bool requires_grad = false,
                        const storage_order order = storage_order::col_major) {
  using tensor_type = tensor<T>;
  return fill<tensor_type>(dims, value, requires_grad, order);
}
template <typename T = float>
[[nodiscard]] auto fill(std::initializer_list<std::size_t> &&dims, T value,
                        bool requires_grad = false,
                        const storage_order order = storage_order::col_major) {
  std::vector<std::size_t> shape(std::move(dims));
  using tensor_type = tensor<T>;
  return fill<tensor_type>(shape, value, requires_grad, order);
}

// zeros<tensor<...>>(shape)
template <class T>
  requires(::ten::is_tensor_v<T>)
[[nodiscard]] auto zeros(const std::vector<std::size_t> &dims,
                         const bool requires_grad = false,
                         const storage_order order = storage_order::col_major) {
  using value_type = typename T::value_type;
  return fill<T>(dims, value_type(0), requires_grad, order);
}
template <class T>
  requires(::ten::is_tensor_v<T>)
[[nodiscard]] auto zeros(std::initializer_list<std::size_t> &&dims,
                         const bool requires_grad = false,
                         const storage_order order = storage_order::col_major) {
  return zeros<T>(std::move(dims), requires_grad, order);
}
// zeros<T>(shape)
template <typename T = float>
[[nodiscard]] auto zeros(const std::vector<std::size_t> &dims,
                         const bool requires_grad = false,
                         const storage_order order = storage_order::col_major) {
  return zeros<tensor<T>>(dims, requires_grad, order);
}
template <typename T = float>
[[nodiscard]] auto zeros(std::initializer_list<std::size_t> &&dims,
                         const bool requires_grad = false,
                         const storage_order order = storage_order::col_major) {
  const std::vector<std::size_t> shape(std::move(dims));
  return zeros<tensor<T>>(shape, requires_grad, order);
}

// ones<tensor<...>>(shape)
template <class T>
  requires(::ten::is_tensor_v<T>)
[[nodiscard]] auto ones(const std::vector<std::size_t> &dims,
                        const bool requires_grad = false,
                        const storage_order order = storage_order::col_major) {
  using value_type = typename T::value_type;
  return fill<T>(dims, value_type(1), requires_grad, order);
}

template <class T>
  requires(::ten::is_tensor_v<T>)
[[nodiscard]] auto ones(std::initializer_list<std::size_t> &&dims,
                        const bool requires_grad = false,
                        const storage_order order = storage_order::col_major) {
  using value_type = typename T::value_type;
  const std::vector<std::size_t> shape(std::move(dims));
  return fill<T>(shape, value_type(1), requires_grad, order);
}

// ones<T>(shape)
template <class T = float>
[[nodiscard]] auto ones(const std::vector<std::size_t> &dims,
                        const bool requires_grad = false,
                        const storage_order order = storage_order::col_major) {
  return fill<tensor<T>>(dims, T(1), requires_grad, order);
}
template <class T = float>
[[nodiscard]] auto ones(std::initializer_list<std::size_t> &&dims,
                        const bool requires_grad = false,
                        const storage_order order = storage_order::col_major) {
  const std::vector<std::size_t> shape(std::move(dims));
  return fill<tensor<T>>(shape, T(1), requires_grad, order);
}

// range<tensor<...>>(shape, value)
template <class T>
  requires(::ten::is_tensor_v<T>)
[[nodiscard]] auto
range(const std::vector<std::size_t> &dims,
      typename T::value_type value = typename T::value_type(0),
      const bool requires_grad = false,
      const storage_order order = storage_order::col_major) {
  using value_type = typename T::value_type;
  T x(dims, requires_grad, order);
  x[0] = value;
  for (std::size_t i = 1; i < x.size(); i++) {
    x[i] = x[i - 1] + value_type(1);
  }
  return x;
}
template <class T>
  requires(::ten::is_tensor_v<T>)
[[nodiscard]] auto
range(std::initializer_list<size_type> &&dims,
      typename T::value_type value = typename T::value_type(0),
      const bool requires_grad = false,
      const storage_order order = storage_order::col_major) {
  const std::vector<std::size_t> shape(std::move(dims));
  return range<T>(shape, value, requires_grad, order);
}

// range<T>(shape, value)
template <class T = float>
[[nodiscard]] auto range(const std::vector<std::size_t> &dims, T value = T(0),
                         const bool requires_grad = false,
                         const storage_order order = storage_order::col_major) {
  return range<tensor<T>>(dims, value, requires_grad, order);
}
template <class T = float>
[[nodiscard]] auto range(std::initializer_list<std::size_t> &&dims,
                         T value = T(0), const bool requires_grad = false,
                         const storage_order order = storage_order::col_major) {
  const std::vector<std::size_t> shape(std::move(dims));
  return range<tensor<T>>(shape, value, requires_grad, order);
}

// linear<tensor<...>>(shape, start, stop, requires_grad, order)
template <class T>
  requires(::ten::is_tensor_v<T>)
[[nodiscard]] auto
linear(const std::vector<std::size_t> &dims, typename T::value_type start,
       typename T::value_type stop, const bool requires_grad = false,
       const storage_order order = storage_order::col_major) {
  using value_type = typename T::value_type;
  T x(dims, requires_grad, order);
  x[0] = start;
  size_t n = x.size();
  value_type step = (stop - start) / (n - 1);
  for (std::size_t i = 1; i < x.size(); i++) {
    x[i] = x[i - 1] + step;
  }
  return x;
}
template <class T>
  requires(::ten::is_tensor_v<T>)
[[nodiscard]] auto
linear(std::initializer_list<std::size_t> &&dims, typename T::value_type start,
       typename T::value_type stop, const bool requires_grad = false,
       const storage_order order = storage_order::col_major) {
  const std::vector<std::size_t> shape(std::move(dims));
  return linear<T>(shape, start, stop, requires_grad, order);
}

// linear<T>(shape, start, stop, requires_grad, order)
template <typename T = float>
[[nodiscard]] auto
linear(const std::vector<std::size_t> &dims, T start, T stop,
       const bool requires_grad = false,
       const storage_order order = storage_order::col_major) {
  return linear<tensor<T>>(dims, start, stop, requires_grad, order);
}
template <typename T = float>
[[nodiscard]] auto
linear(std::initializer_list<std::size_t> &&dims, T start, T stop,
       const bool requires_grad = false,
       const storage_order order = storage_order::col_major) {
  const std::vector<std::size_t> shape(std::move(dims));
  return linear<tensor<T>>(shape, start, stop, requires_grad, order);
}

////////////////////////////////////////////////////////////////////////////////
// Identity

// identity<matrix<...>>(shape)
template <typename T>
[[nodiscard]] auto
identity(const std::vector<std::size_t> &dims,
         const storage_order order = storage_order::col_major) {
  std::size_t m = std::min(dims[0], dims[1]);
  ten::tensor<T> x(dims, false, order);
  for (size_type i = 0; i < m; i++) {
    x(i, i) = T(1);
  }
  return x;
}

} // namespace ten

#endif
