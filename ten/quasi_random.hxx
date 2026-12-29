#ifndef TEN_QUASIRANDOM_HXX
#define TEN_QUASIRANDOM_HXX

#include <ten/tensor.hxx>

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ten {

namespace quasi_random_detail {

inline bool is_prime(std::size_t n) noexcept {
  if (n < 2)
    return false;

  if (n % 2 == 0)
    return n == 2;

  for (std::size_t d = 3; d <= n / d; d += 2) {
    if (n % d == 0)
      return false;
  }

  return true;
}

inline std::size_t next_prime(std::size_t n) noexcept {
  if (n <= 2)
    return 2;

  if (n % 2 == 0)
    ++n;

  while (!is_prime(n)) {
    if (n > std::numeric_limits<std::size_t>::max() - 2)
      return 0;
    n += 2;
  }

  return n;
}

inline std::size_t prime_at(std::size_t index) noexcept {
  std::size_t p = 2;

  while (index != 0) {
    if (p > std::numeric_limits<std::size_t>::max() - 1)
      return 0;

    p = next_prime(p + 1);
    if (p == 0)
      return 0;

    --index;
  }

  return p;
}

template <std::floating_point T>
inline T radical_inverse(std::uint64_t index, std::size_t base) noexcept {
  if (base < 2)
    return T{0};

  const T inverse_base = T{1} / static_cast<T>(base);
  T factor = inverse_base;
  T result = T{0};

  while (index != 0) {
    const auto digit = index % base;
    result += static_cast<T>(digit) * factor;

    index /= base;
    factor *= inverse_base;
  }

  // Floating-point rounding must not produce exactly 1
  return result < T{1} ? result : std::nextafter(T{1}, T{0});
}

} // namespace quasi_random_detail

/// Incremental Halton sequence generator
template <std::floating_point T = double> class halton_sequence {
public:
  using value_type = T;
  using index_type = std::uint64_t;
  using size_type = std::size_t;

private:
  static constexpr size_type digit_capacity = 64;
  static constexpr index_type rebase_interval = 4096;

  size_type _dimension = 0;
  index_type _index = 0;

  tensor<size_type> _bases;
  tensor<size_type> _digits;
  tensor<T> _point;

  void initialize_bases() noexcept {
    for (size_type d = 0; d < _dimension; ++d)
      _bases[d] = quasi_random_detail::prime_at(d);
  }

  void initialize_digits(index_type index) noexcept {
    for (size_type d = 0; d < _dimension; ++d) {
      const size_type base = _bases[d];
      index_type n = index;

      for (size_type k = 0; k < digit_capacity; ++k) {
        const size_type digit = static_cast<size_type>(n % base);

        _digits[d * digit_capacity + k] = digit;
        n /= base;
      }
    }

    recompute_point();
  }

  /// Recompute coordinates from the stored digits
  void recompute_point() noexcept {
    for (size_type d = 0; d < _dimension; ++d) {
      const size_type base = _bases[d];

      const T inverse_base = T{1} / static_cast<T>(base);
      T factor = inverse_base;
      T value = T{0};

      for (size_type k = 0; k < digit_capacity; ++k) {
        value += static_cast<T>(_digits[d * digit_capacity + k]) * factor;
        factor *= inverse_base;
      }

      _point[d] = value < T{1} ? value : std::nextafter(T{1}, T{0});
    }
  }

  /// Increment one coordinate using its base-b representation
  void advance_coordinate(size_type d) noexcept {
    const size_type base = _bases[d];

    const T inverse_base = T{1} / static_cast<T>(base);
    T factor = inverse_base;

    const size_type offset = d * digit_capacity;

    for (size_type k = 0; k < digit_capacity; ++k) {
      size_type &digit = _digits[offset + k];
      if (digit < base - 1) {
        ++digit;
        _point[d] += factor;
        break;
      }
      _point[d] -= static_cast<T>(digit) * factor;
      digit = 0;
      factor *= inverse_base;
    }

    if (_point[d] < T{0})
      _point[d] = T{0};

    if (_point[d] >= T{1})
      _point[d] = std::nextafter(T{1}, T{0});
  }

public:
  explicit halton_sequence(size_type dimension, index_type first_index = 1)
      : _dimension(dimension), _index(first_index),
        _bases(std::vector<size_type>{dimension}),
        _digits(std::vector<size_type>{dimension * digit_capacity}),
        _point(std::vector<size_type>{dimension}) {

    initialize_bases();
    initialize_digits(first_index);
  }

  halton_sequence(const halton_sequence &) = delete;
  halton_sequence &operator=(const halton_sequence &) = delete;

  halton_sequence(halton_sequence &&) noexcept = default;
  halton_sequence &operator=(halton_sequence &&) noexcept = default;

  [[nodiscard]] size_type dimension() const noexcept { return _dimension; }

  [[nodiscard]] index_type index() const noexcept { return _index; }

  [[nodiscard]] const tensor<T> &current() const noexcept { return _point; }

  /// Advance to the next point
  bool advance() noexcept {
    if (_index == std::numeric_limits<index_type>::max())
      return false;

    ++_index;

    for (size_type d = 0; d < _dimension; ++d)
      advance_coordinate(d);

    if ((_index & (rebase_interval - 1)) == 0)
      recompute_point();

    return true;
  }

  /// Advance and return the new point
  [[nodiscard]] const tensor<T> &next() noexcept {
    advance();
    return _point;
  }

  /// Function-call interface: advance and return the new point
  [[nodiscard]] const tensor<T> &operator()() noexcept { return next(); }

  /// Reset the sequence
  void reset(index_type first_index = 1) noexcept {
    _index = first_index;
    initialize_digits(first_index);
  }

  /// Random access to an arbitrary sequence index
  [[nodiscard]] tensor<T> at(index_type index) const {
    tensor<T> result(std::vector<size_type>{_dimension});

    for (size_type d = 0; d < _dimension; ++d) {
      result[d] = quasi_random_detail::radical_inverse<T>(index, _bases[d]);
    }

    return result;
  }
};

/// Generate a batch of Halton points
/// Output shape: {count, dimension} and each row represents one point
template <std::floating_point T = double>
[[nodiscard]] tensor<T> halton(std::size_t count, std::size_t dimension,
                               std::uint64_t first_index = 1,
                               bool requires_grad = false,
                               storage_order order = storage_order::row_major) {

  tensor<T> result(std::vector<std::size_t>{count, dimension},
                   storage_format::dense, requires_grad, order);

  if (count == 0 || dimension == 0)
    return result;

  halton_sequence<T> sequence(dimension, first_index);

  T *output = result.data();

  for (std::size_t i = 0; i < count; ++i) {
    const T *point = sequence.current().data();

    if (order == storage_order::row_major) {
      T *destination = output + i * dimension;

      for (std::size_t d = 0; d < dimension; ++d)
        destination[d] = point[d];
    } else {
      for (std::size_t d = 0; d < dimension; ++d)
        output[d * count + i] = point[d];
    }

    if (i + 1 < count)
      sequence.advance();
  }

  return result;
}

} // namespace ten

#endif
