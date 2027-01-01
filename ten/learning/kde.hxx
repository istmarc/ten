#ifndef TEN_LEARNING_KDE_HXX
#define TEN_LEARNING_KDE_HXX

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <type_traits>
#include <utility>
#include <vector>

#include <ten/ffts/fft.hxx>
#include <ten/tensor>

namespace ten::ml {

enum class kde_kernel {
  gaussian,
  epanechnikov,
  uniform,
  triangular,
  biweight,
  triweight,
  cosine
};

enum class kde_bandwidth_method {
  fixed,
  scott,
  silverman,
  least_squares_cv,
  likelihood_cv
};

struct kde_options {
  kde_kernel kernel = kde_kernel::gaussian;

  kde_bandwidth_method bandwidth_method = kde_bandwidth_method::silverman;

  // Used when bandwidth_method == fixed
  double bandwidth = 0.0;

  // Number of equally spaced evaluation points
  std::size_t grid_size = 512;

  // Number of bandwidth candidates evaluated by cross-validation
  std::size_t cv_candidates = 9;
};

namespace details {

template <typename T> [[nodiscard]] bool finite(T x) {
  return std::isfinite(static_cast<double>(x));
}

/// Evaluate a kernel at a standardized coordinate.
template <typename T> [[nodiscard]] T kernel_value(kde_kernel kernel, T u) {
  const T a = std::abs(u);
  switch (kernel) {
  case kde_kernel::gaussian:
    return std::exp(-T(0.5) * u * u) / std::sqrt(T(2) * std::numbers::pi_v<T>);
  case kde_kernel::epanechnikov:
    return a <= T(1) ? T(0.75) * (T(1) - u * u) : T(0);
  case kde_kernel::uniform:
    return a <= T(1) ? T(0.5) : T(0);
  case kde_kernel::triangular:
    return a <= T(1) ? T(1) - a : T(0);
  case kde_kernel::biweight:
    return a <= T(1) ? T(15) / T(16) * (T(1) - u * u) * (T(1) - u * u) : T(0);
  case kde_kernel::triweight: {
    if (a > T(1))
      return T(0);

    const T q = T(1) - u * u;
    return T(35) / T(32) * q * q * q;
  }
  case kde_kernel::cosine:
    return a <= T(1) ? std::numbers::pi_v<T> / T(4) *
                           std::cos(std::numbers::pi_v<T> * u / T(2))
                     : T(0);
  }

  return T(0);
}

/// Kernel support in standardized coordinates
template <typename T> [[nodiscard]] T kernel_support(kde_kernel kernel) {
  return kernel == kde_kernel::gaussian ? T(6) : T(1);
}

template <typename T>
[[nodiscard]] T quantile(std::vector<T> values, T probability) {
  if (values.empty())
    return T(0);
  std::sort(values.begin(), values.end());
  const T position = probability * T(values.size() - 1);
  const auto lower = static_cast<std::size_t>(position);
  const auto upper = std::min(lower + 1, values.size() - 1);
  const T fraction = position - T(lower);
  return values[lower] * (T(1) - fraction) + values[upper] * fraction;
}

template <typename T> struct sample_statistics {
  T minimum = T(0);
  T maximum = T(0);
  T mean = T(0);
  T standard_deviation = T(0);
  T robust_scale = T(0);
  bool valid = false;
};

template <typename T>
[[nodiscard]] sample_statistics<T>
compute_statistics(const ten::tensor<T> &data) {
  sample_statistics<T> result;

  const std::size_t n = data.size();
  if (n == 0)
    return result;

  result.minimum = data[0];
  result.maximum = data[0];

  std::vector<T> samples;
  samples.reserve(n);

  for (std::size_t i = 0; i < n; ++i) {
    const T value = data[i];
    if (!finite(value))
      return result;
    result.minimum = std::min(result.minimum, value);
    result.maximum = std::max(result.maximum, value);
    result.mean += value;
    samples.push_back(value);
  }

  result.mean /= T(n);

  if (n > 1) {
    T variance = T(0);
    for (const T value : samples) {
      const T difference = value - result.mean;
      variance += difference * difference;
    }
    result.standard_deviation = std::sqrt(variance / T(n - 1));
  }

  const T q1 = quantile(samples, T(0.25));
  const T q3 = quantile(samples, T(0.75));
  const T iqr_scale = (q3 - q1) / T(1.349);
  if (result.standard_deviation > T(0) && iqr_scale > T(0)) {
    result.robust_scale = std::min(result.standard_deviation, iqr_scale);
  } else {
    result.robust_scale = std::max(result.standard_deviation, iqr_scale);
  }

  result.valid = true;

  return result;
}

/// Linearly interpolate a sampled function.
template <typename T>
[[nodiscard]] T interpolate(const std::vector<T> &values, T position) {
  if (values.empty())
    return T(0);

  if (position <= T(0))
    return values.front();

  if (position >= T(values.size() - 1))
    return values.back();

  const auto index = static_cast<std::size_t>(position);
  const T fraction = position - T(index);

  return values[index] * (T(1) - fraction) + values[index + 1] * fraction;
}

/// Build a binned representation of the observations.
///
/// Linear binning distributes each observation between its two
/// neighboring grid points, reducing discretization bias.
template <typename T>
[[nodiscard]] std::vector<T> linear_bin(const ten::tensor<T> &data,
                                        std::size_t grid_size, T minimum,
                                        T spacing) {
  std::vector<T> bins(grid_size, T(0));

  for (std::size_t i = 0; i < data.size(); ++i) {
    const T position = (data[i] - minimum) / spacing;

    if (position <= T(0)) {
      bins.front() += T(1);
      continue;
    }

    if (position >= T(grid_size - 1)) {
      bins.back() += T(1);
      continue;
    }

    const auto index = static_cast<std::size_t>(position);
    const T fraction = position - T(index);

    bins[index] += T(1) - fraction;
    bins[index + 1] += fraction;
  }

  return bins;
}

/// FFT-based linear convolution using Ten's FFT implementation.
///
/// The kernel is stored around the zero-displacement position.
/// Padding prevents circular wraparound.
///
/// The FFT size need not be a power of two: ten::fft() handles
/// arbitrary sizes through its Bluestein implementation.
template <typename T>
[[nodiscard]] std::vector<T> fft_convolution(const std::vector<T> &input,
                                             const std::vector<T> &kernel,
                                             std::size_t radius) {
  using complex_type = std::complex<T>;

  const std::size_t n = input.size();

  if (n == 0 || kernel.size() != 2 * radius + 1)
    return {};

  // A size of n + radius is sufficient to avoid circular
  // wraparound for the requested output interval [0, n - 1].
  if (radius > std::numeric_limits<std::size_t>::max() - n)
    return {};

  const std::size_t fft_size = n + radius;

  if (fft_size == 0)
    return {};

  ten::tensor<complex_type> signal({fft_size});
  ten::tensor<complex_type> filter({fft_size});

  for (std::size_t i = 0; i < n; ++i)
    signal[i] = complex_type(input[i], T(0));

  // Zero displacement.
  filter[0] = complex_type(kernel[radius], T(0));

  // Positive and negative displacements are stored at opposite
  // ends of the circular convolution workspace.
  for (std::size_t d = 1; d <= radius; ++d) {
    filter[d] = complex_type(kernel[radius + d], T(0));
    filter[fft_size - d] = complex_type(kernel[radius - d], T(0));
  }

  // Forward transforms using ten/ffts/fft.hxx.
  const auto signal_frequency = ten::fft(signal);
  const auto filter_frequency = ten::fft(filter);

  ten::tensor<complex_type> product({fft_size});

  for (std::size_t i = 0; i < fft_size; ++i)
    product[i] = signal_frequency[i] * filter_frequency[i];

  // Inverse transform is normalized by ten::ifft().
  const auto convolution = ten::ifft(product);

  std::vector<T> result(n);

  for (std::size_t i = 0; i < n; ++i)
    result[i] = convolution[i].real();

  return result;
}

template <typename T> struct kde_grid {
  std::vector<T> x;
  std::vector<T> density;
};

/// Estimate the density on a regular grid using FFT convolution.
template <typename T>
[[nodiscard]] kde_grid<T> fft_kde(const ten::tensor<T> &data, T bandwidth,
                                  kde_kernel kernel, std::size_t grid_size) {
  kde_grid<T> result;

  if (data.size() == 0 || !(bandwidth > T(0)) || grid_size < 2)
    return result;

  const auto statistics = compute_statistics(data);

  if (!statistics.valid)
    return result;

  const T support = kernel_support<T>(kernel);
  const T minimum = statistics.minimum - support * bandwidth;
  const T maximum = statistics.maximum + support * bandwidth;
  const T spacing = (maximum - minimum) / T(grid_size - 1);
  if (!(spacing > T(0)) || !finite(spacing))
    return result;
  const auto binned = linear_bin(data, grid_size, minimum, spacing);
  const T grid_support = support * bandwidth / spacing;
  const std::size_t radius = std::min(
      grid_size - 1, static_cast<std::size_t>(std::ceil(grid_support)));
  if (radius > (std::numeric_limits<std::size_t>::max() - 1) / 2)
    return result;

  std::vector<T> discrete_kernel(2 * radius + 1);
  T normalization = T(0);

  for (std::size_t i = 0; i < discrete_kernel.size(); ++i) {
    const T offset = T(i) - T(radius);
    const T u = offset * spacing / bandwidth;
    discrete_kernel[i] = kernel_value<T>(kernel, u);
    normalization += discrete_kernel[i];
  }

  // Normalize the discrete kernel so that its integral is one.
  normalization *= spacing / bandwidth;

  if (!(normalization > T(0)) || !finite(normalization))
    return result;

  // Each observation contributes K((x - xi) / h) / (h * n).
  // The discrete normalization corrects the kernel's grid integral.
  const T scale = T(1) / (bandwidth * normalization * T(data.size()));
  for (auto &value : discrete_kernel)
    value *= scale;
  result.density = fft_convolution(binned, discrete_kernel, radius);
  if (result.density.size() != grid_size)
    return {};

  result.x.resize(grid_size);

  for (std::size_t i = 0; i < grid_size; ++i) {
    result.x[i] = minimum + T(i) * spacing;

    // Numerical roundoff may produce tiny negative values.
    if (result.density[i] < T(0))
      result.density[i] = T(0);
  }

  return result;
}

template <typename T>
[[nodiscard]] T
normal_reference_bandwidth(const sample_statistics<T> &statistics,
                           std::size_t n, kde_bandwidth_method method) {
  if (n < 2 || !(statistics.robust_scale > T(0)))
    return T(0);

  const T factor = std::pow(T(n), T(-0.2));

  if (method == kde_bandwidth_method::scott)
    return T(1.06) * statistics.standard_deviation * factor;

  // Silverman's robust normal-reference rule.
  return T(0.9) * statistics.robust_scale * factor;
}

template <typename T>
[[nodiscard]] T cross_validation_score(const ten::tensor<T> &data,
                                       const kde_grid<T> &estimate, T bandwidth,
                                       kde_kernel kernel,
                                       kde_bandwidth_method method) {
  const std::size_t n = data.size();

  if (n < 2 || estimate.x.size() < 2 ||
      estimate.density.size() != estimate.x.size())
    return std::numeric_limits<T>::infinity();

  const T spacing = estimate.x[1] - estimate.x[0];
  if (!(spacing > T(0)))
    return std::numeric_limits<T>::infinity();
  T integrated_square = T(0);
  for (const T value : estimate.density)
    integrated_square += value * value * spacing;
  const T self_contribution =
      kernel_value<T>(kernel, T(0)) / (bandwidth * T(n));

  T validation = T(0);

  for (std::size_t i = 0; i < n; ++i) {
    const T position = (data[i] - estimate.x.front()) / spacing;
    const T density = interpolate(estimate.density, position);
    const T leave_one_out = std::max(
        T(0), (T(n) * density - kernel_value<T>(kernel, T(0)) / bandwidth) /
                  T(n - 1));
    if (method == kde_bandwidth_method::least_squares_cv) {
      validation += leave_one_out;
    } else {
      const T safe_density =
          std::max(leave_one_out, std::numeric_limits<T>::min());
      validation += std::log(safe_density);
    }
  }

  validation /= T(n);

  if (method == kde_bandwidth_method::least_squares_cv)
    return integrated_square - T(2) * validation;

  // Negative average leave-one-out log likelihood
  // smaller values are preferred
  return -validation;
}

} // namespace details

/// One-dimensional kernel density estimation.
///
/// The estimator uses linear binning followed by FFT-based convolution.
/// Its complexity is approximately O(G log G + N), where G is the
/// evaluation grid size and N is the number of observations.
template <typename T = double> class kde {
  static_assert(std::is_floating_point_v<T>,
                "KDE requires a floating-point type");

private:
  kde_options _options;

  T _bandwidth = T(0);
  T _score = std::numeric_limits<T>::quiet_NaN();

  bool _is_fitted = false;

  tensor<T> _grid = tensor<T>::make_default();
  tensor<T> _density = tensor<T>::make_default();

  [[nodiscard]] T
  select_bandwidth(const tensor<T> &data,
                   const details::sample_statistics<T> &statistics) {
    const std::size_t n = data.size();

    if (_options.bandwidth_method == kde_bandwidth_method::fixed)
      return static_cast<T>(_options.bandwidth);

    const T reference = details::normal_reference_bandwidth(
        statistics, n,
        _options.bandwidth_method == kde_bandwidth_method::scott
            ? kde_bandwidth_method::scott
            : kde_bandwidth_method::silverman);

    if (_options.bandwidth_method == kde_bandwidth_method::scott ||
        _options.bandwidth_method == kde_bandwidth_method::silverman)
      return reference;

    if (!(reference > T(0)) || n < 2)
      return T(0);

    // Search a logarithmically spaced neighborhood around the
    // normal-reference bandwidth.
    const std::size_t candidates =
        std::max(std::size_t(3), _options.cv_candidates);
    const T lower = T(0.5);
    const T upper = T(2.0);

    T best_bandwidth = reference;
    T best_score = std::numeric_limits<T>::infinity();

    for (std::size_t i = 0; i < candidates; ++i) {
      const T fraction = T(i) / T(candidates - 1);
      const T factor = lower * std::pow(upper / lower, fraction);
      const T candidate_bandwidth = reference * factor;
      const auto estimate = details::fft_kde(
          data, candidate_bandwidth, _options.kernel, _options.grid_size);
      const T score = details::cross_validation_score(
          data, estimate, candidate_bandwidth, _options.kernel,
          _options.bandwidth_method);
      if (details::finite(score) && score < best_score) {
        best_score = score;
        best_bandwidth = candidate_bandwidth;
      }
    }

    _score = best_score;

    return best_bandwidth;
  }

public:
  explicit kde(const kde_options &options = {}) : _options(options) {}

  explicit kde(kde_options &&options) : _options(std::move(options)) {}

  /// Fit the density estimator.
  ///
  /// Invalid data or invalid options leave the estimator unfitted.
  [[nodiscard]] bool fit(const tensor<T> &data) {
    _is_fitted = false;
    _bandwidth = T(0);
    _score = std::numeric_limits<T>::quiet_NaN();

    _grid = tensor<T>::make_default();
    _density = tensor<T>::make_default();

    if (data.rank() != 1 || data.size() < 2)
      return false;

    if (_options.grid_size < 32)
      return false;

    if ((_options.bandwidth_method == kde_bandwidth_method::least_squares_cv ||
         _options.bandwidth_method == kde_bandwidth_method::likelihood_cv) &&
        _options.cv_candidates < 3)
      return false;

    const auto statistics = details::compute_statistics(data);

    if (!statistics.valid)
      return false;

    _bandwidth = select_bandwidth(data, statistics);

    if (!details::finite(_bandwidth) || !(_bandwidth > T(0)))
      return false;

    auto result =
        details::fft_kde(data, _bandwidth, _options.kernel, _options.grid_size);

    if (result.x.size() != _options.grid_size ||
        result.density.size() != _options.grid_size)
      return false;

    _grid = tensor<T>({_options.grid_size});
    _density = tensor<T>({_options.grid_size});

    for (std::size_t i = 0; i < _options.grid_size; ++i) {
      _grid[i] = result.x[i];
      _density[i] = result.density[i];

      if (!details::finite(_density[i]))
        return false;
    }

    _is_fitted = true;

    return true;
  }

  /// Evaluate the estimated density at arbitrary points.
  ///
  /// Values outside the fitted grid are zero.
  [[nodiscard]] tensor<T> predict(const tensor<T> &points) const {
    if (!_is_fitted || points.rank() != 1)
      return tensor<T>::make_default();

    tensor<T> result({points.size()});
    const T spacing = _grid[1] - _grid[0];

    // Convert the fitted density once rather than allocating a vector
    // for every prediction point
    std::vector<T> density_values(_density.size());

    for (std::size_t i = 0; i < _density.size(); ++i)
      density_values[i] = _density[i];

    for (std::size_t i = 0; i < points.size(); ++i) {
      if (!details::finite(points[i]) || points[i] < _grid[0] ||
          points[i] > _grid[_grid.size() - 1]) {
        result[i] = T(0);
        continue;
      }
      const T position = (points[i] - _grid[0]) / spacing;
      result[i] = details::interpolate(density_values, position);
    }

    return result;
  }

  /// Evaluation grid
  [[nodiscard]] tensor<T> grid() const { return _grid; }

  /// Estimated density values on the evaluation grid
  [[nodiscard]] tensor<T> density() const { return _density; }

  /// Selected bandwidth
  [[nodiscard]] T bandwidth() const noexcept { return _bandwidth; }

  /// Cross-validation score, when applicable
  [[nodiscard]] T score() const noexcept { return _score; }

  [[nodiscard]] bool is_fitted() const noexcept { return _is_fitted; }

  [[nodiscard]] const kde_options &options() const noexcept { return _options; }
};

} // namespace ten::ml

#endif
