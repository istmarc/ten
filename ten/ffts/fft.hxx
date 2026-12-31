#ifndef TEN_FFTS_FFT_HXX
#define TEN_FFTS_FFT_HXX

#include <cmath>
#include <complex>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <numbers>
#include <type_traits>
#include <vector>

#include <ten/tensor>
#include <ten/types.hxx>

namespace ten {

/// FFT algorithms
enum class fft_algorithm { radix2, bluestein };

/// FFT configuration
struct fft_options {
  /// Algorithm used when the input size is a power of two
  fft_algorithm power_of_two_algorithm = fft_algorithm::radix2;

  /// Algorithm used for arbitrary input sizes
  fft_algorithm arbitrary_size_algorithm = fft_algorithm::bluestein;

  /// Compute the inverse transform.
  bool inverse = false;
};

namespace details {

template <typename T> struct fft_real_type {
  using type = std::conditional_t<std::is_floating_point_v<T>, T, double>;
};

template <typename T> struct fft_real_type<std::complex<T>> {
  using type = T;
};

template <typename T> using fft_real_type_t = typename fft_real_type<T>::type;

template <typename T> using fft_complex = std::complex<T>;

/// Check whether n is a power of two.
[[nodiscard]] inline bool is_power_of_two(std::size_t n) noexcept {
  return n != 0 && (n & (n - 1)) == 0;
}

/// Return the smallest power of two greater than or equal to n
/// Returns zero if the result would overflow
[[nodiscard]] inline std::size_t next_power_of_two(std::size_t n) noexcept {
  if (n <= 1)
    return 1;

  --n;

  for (std::size_t shift = 1; shift < std::numeric_limits<std::size_t>::digits;
       shift <<= 1)
    n |= n >> shift;

  if (n == std::numeric_limits<std::size_t>::max())
    return 0;

  return n + 1;
}

/// Radix-2 iterative Cooley-Tukey FFT
///
/// Requires n to be a power of two
///
/// Complexity: O(n log n)
template <typename T>
void fft_radix2(std::vector<fft_complex<T>> &values, bool inverse = false) {
  const std::size_t n = values.size();

  if (n <= 1)
    return;

  // Bit-reversal permutation
  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1;

    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }

    j ^= bit;

    if (i < j)
      std::swap(values[i], values[j]);
  }

  const T direction = inverse ? T(1) : T(-1);

  // Butterfly stages
  for (std::size_t length = 2;; length <<= 1) {
    const std::size_t half = length / 2;
    const T angle = direction * T(2) * std::numbers::pi_v<T> / T(length);
    const fft_complex<T> root(std::cos(angle), std::sin(angle));

    for (std::size_t i = 0; i < n; i += length) {
      fft_complex<T> w(T(1), T(0));
      for (std::size_t j = 0; j < half; ++j) {
        const auto even = values[i + j];
        const auto odd = values[i + j + half] * w;
        values[i + j] = even + odd;
        values[i + j + half] = even - odd;
        w *= root;
      }
    }

    if (length == n)
      break;
  }

  if (inverse) {
    const T scale = T(1) / T(n);

    for (auto &value : values)
      value *= scale;
  }
}

/// Compute a chirp phase while reducing the squared index modulo 2n
///
/// Using long double avoids integer overflow in k*k
template <typename T>
[[nodiscard]] fft_complex<T> chirp(std::size_t k, std::size_t n, T direction) {
  const long double period = 2.0L * static_cast<long double>(n);

  const long double square =
      static_cast<long double>(k) * static_cast<long double>(k);

  const long double reduced = std::fmod(square, period);

  const T angle = direction * std::numbers::pi_v<T> *
                  static_cast<T>(reduced / static_cast<long double>(n));

  return {std::cos(angle), std::sin(angle)};
}

/// Bluestein FFT.
///
/// Converts an arbitrary-length DFT into a convolution and evaluates
/// that convolution using radix-2 FFTs
///
/// Complexity: O(n log n)
template <typename T>
void fft_bluestein(std::vector<fft_complex<T>> &values, bool inverse = false) {
  const std::size_t n = values.size();

  if (n <= 1)
    return;

  // Bluestein requires a convolution of length at least 2*n - 1
  if (n > (std::numeric_limits<std::size_t>::max()/ 2 + std::size_t(1)))
    return;

  const std::size_t convolution_size = 2 * n - 1;
  const std::size_t m = next_power_of_two(convolution_size);

  if (m == 0)
    return;

  std::vector<fft_complex<T>> a(m, {T(0), T(0)});
  std::vector<fft_complex<T>> b(m, {T(0), T(0)});

  const T direction = inverse ? T(1) : T(-1);

  for (std::size_t k = 0; k < n; ++k) {
    const auto positive_chirp = chirp<T>(k, n, direction);
    const auto negative_chirp = std::conj(positive_chirp);

    a[k] = values[k] * positive_chirp;

    b[k] = negative_chirp;

    if (k != 0)
      b[m - k] = negative_chirp;
  }

  // Convolution in the frequency domain
  fft_radix2(a);
  fft_radix2(b);

  for (std::size_t i = 0; i < m; ++i)
    a[i] *= b[i];

  fft_radix2(a, true);

  // Apply the final chirp
  for (std::size_t k = 0; k < n; ++k)
    values[k] = a[k] * chirp<T>(k, n, direction);

  if (inverse) {
    const T scale = T(1) / T(n);

    for (auto &value : values)
      value *= scale;
  }
}

/// Convert a tensor to a complex workspace
template <typename T, typename R>
[[nodiscard]] std::vector<fft_complex<R>> to_complex(const tensor<T> &input) {
  std::vector<fft_complex<R>> values(input.size());

  for (std::size_t i = 0; i < input.size(); ++i) {
    if constexpr (is_complex<T>::value) {
      values[i] = {static_cast<R>(input[i].real()),
                   static_cast<R>(input[i].imag())};
    } else {
      values[i] = {static_cast<R>(input[i]), R(0)};
    }
  }

  return values;
}

} // namespace details

/// Fast Fourier transform
///
/// Real and complex arithmetic input types are supported.
/// Integral input types are promoted to double
///
/// Power-of-two sizes use radix-2 by default
/// Arbitrary sizes use Bluestein by default
///
/// The result is always a tensor of complex values
template <typename T>
[[nodiscard]] auto fft(const tensor<T> &input, const fft_options &options = {})
    -> tensor<std::complex<details::fft_real_type_t<T>>> {

  static_assert(std::is_arithmetic_v<T> || is_complex<T>::value,
                "FFT requires an arithmetic or complex input type");

  using R = details::fft_real_type_t<T>;
  using C = std::complex<R>;

  const std::size_t n = input.size();

  tensor<C> output({n});

  if (n == 0)
    return output;

  auto values = details::to_complex<T, R>(input);

  if (details::is_power_of_two(n)) {
    if (options.power_of_two_algorithm == fft_algorithm::radix2)
      details::fft_radix2(values, options.inverse);
    else
      details::fft_bluestein(values, options.inverse);
  } else {
    // Radix-2 cannot directly process arbitrary sizes
    // If selected explicitly, Bluestein is used as the fallback
    if (options.arbitrary_size_algorithm == fft_algorithm::bluestein ||
        options.arbitrary_size_algorithm == fft_algorithm::radix2)
      details::fft_bluestein(values, options.inverse);
  }

  for (std::size_t i = 0; i < n; ++i)
    output[i] = values[i];

  return output;
}

/// Inverse FFT convenience function
template <typename T>
[[nodiscard]] auto ifft(const tensor<T> &input, fft_options options = {})
    -> tensor<std::complex<details::fft_real_type_t<T>>> {
  options.inverse = true;
  return fft(input, options);
}

} // namespace ten

#endif
