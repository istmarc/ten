#ifndef TEN_LEARNING_HISTOGRAM_HXX
#define TEN_LEARNING_HISTOGRAM_HXX

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <ten/tensor>

namespace ten::ml {

enum class histogram_cv_method { leave_one_out_likelihood, least_squares };

struct histogram_options {
  bool cv = false;
  bool standartize = false;
  bool cumulative = false;
  bool density = false;
  std::size_t nbins = 0;
  histogram_cv_method cv_method = histogram_cv_method::least_squares;
};

namespace details {

template <typename T> struct histogram_result {
  tensor<T> counts = tensor<T>::make_default();
  tensor<T> bins = tensor<T>::make_default();
  T score = std::numeric_limits<T>::quiet_NaN();
  std::size_t nbins = 0;
};

template <typename T>
std::size_t bin_index(T value, T minimum, T width, std::size_t nbins) {
  if (value >= minimum + width * T(nbins))
    return nbins - 1;

  const auto index = static_cast<std::size_t>((value - minimum) / width);

  return std::min(index, nbins - 1);
}

template <typename T>
histogram_result<T> make_histogram(const tensor<T> &data, std::size_t nbins,
                                   T minimum, T maximum) {

  histogram_result<T> result;

  const std::size_t n = data.size();

  if (n == 0 || nbins == 0)
    return result;

  // Handle constant-valued samples
  if (minimum == maximum) {
    const T half_width = T(0.5);
    minimum -= half_width;
    maximum += half_width;
  }

  const T width = (maximum - minimum) / T(nbins);

  if (!(width > T(0)) || !std::isfinite(width))
    return result;

  result.counts = ten::zeros<T>({nbins});
  result.bins = tensor<T>({nbins + 1});

  for (std::size_t i = 0; i <= nbins; ++i)
    result.bins[i] = minimum + T(i) * width;

  // The final bin includes its right endpoint
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t j = bin_index(data[i], minimum, width, nbins);
    result.counts[j] += T(1);
  }

  result.nbins = nbins;
  return result;
}

template <typename T>
T likelihood_cv(const histogram_result<T> &histogram, std::size_t n) {

  if (n <= 1 || histogram.nbins == 0)
    return -std::numeric_limits<T>::infinity();

  const T width = histogram.bins[1] - histogram.bins[0];

  T score = T(0);

  for (std::size_t i = 0; i < histogram.nbins; ++i) {
    const T count = histogram.counts[i];

    if (count > T(0) && count <= T(1))
      return -std::numeric_limits<T>::infinity();

    if (count > T(1))
      score += count * std::log((count - T(1)) / (T(n - 1) * width));
  }

  return score / T(n);
}

template <typename T>
T least_squares_cv(const histogram_result<T> &histogram, std::size_t n) {

  if (n <= 1 || histogram.nbins == 0)
    return std::numeric_limits<T>::infinity();

  const T width = histogram.bins[1] - histogram.bins[0];

  T integrated_square = T(0);
  T leave_one_out = T(0);

  for (std::size_t i = 0; i < histogram.nbins; ++i) {
    const T count = histogram.counts[i];

    integrated_square += count * count;
    leave_one_out += count * (count - T(1));
  }

  integrated_square /= T(n) * T(n) * width;

  leave_one_out *= T(2) / (T(n) * T(n - 1) * width);

  return integrated_square - leave_one_out;
}

template <typename T>
std::size_t select_bins(const tensor<T> &data, histogram_cv_method method,
                        T minimum, T maximum) {

  const std::size_t n = data.size();

  if (n <= 1 || minimum == maximum)
    return 1;

  const std::size_t max_bins =
      std::max(std::size_t(2),
               static_cast<std::size_t>(std::ceil(T(2) * std::sqrt(T(n)))));

  std::size_t best_bins = 1;

  T best_score = method == histogram_cv_method::least_squares
                     ? std::numeric_limits<T>::infinity()
                     : -std::numeric_limits<T>::infinity();

  for (std::size_t bins = 1; bins <= max_bins; ++bins) {
    auto candidate = make_histogram(data, bins, minimum, maximum);

    if (candidate.nbins == 0)
      continue;

    const T score = method == histogram_cv_method::least_squares
                        ? least_squares_cv(candidate, n)
                        : likelihood_cv(candidate, n);

    if (!std::isfinite(score))
      continue;

    const bool better = method == histogram_cv_method::least_squares
                            ? score < best_score
                            : score > best_score;

    if (better) {
      best_score = score;
      best_bins = bins;
    }
  }

  return best_bins;
}

} // namespace details

template <typename T = float> class histogram {
  static_assert(std::is_floating_point_v<T>, "T must be a floating-point type");

private:
  T _score = std::numeric_limits<T>::quiet_NaN();

  tensor<T> _bins = tensor<T>::make_default();
  tensor<T> _hist = tensor<T>::make_default();

  histogram_options _options;

public:
  explicit histogram(const histogram_options &options) : _options(options) {}

  explicit histogram(histogram_options &&options)
      : _options(std::move(options)) {}

  void fit(const tensor<T> &data) {
    _hist = tensor<T>::make_default();
    _bins = tensor<T>::make_default();
    _score = std::numeric_limits<T>::quiet_NaN();

    const std::size_t n = data.size();

    if (n == 0)
      return;

    T minimum = data[0];
    T maximum = data[0];

    for (std::size_t i = 0; i < n; ++i) {
      if (!std::isfinite(data[i]))
        return;

      minimum = std::min(minimum, data[i]);
      maximum = std::max(maximum, data[i]);
    }

    std::size_t nbins = _options.nbins;

    if (_options.cv) {
      nbins = details::select_bins(data, _options.cv_method, minimum, maximum);
    } else if (nbins == 0) {
      // Square-root rule
      nbins = std::max(std::size_t(1),
                       static_cast<std::size_t>(std::ceil(std::sqrt(T(n)))));
    }

    if (nbins == 0)
      return;

    auto result = details::make_histogram(data, nbins, minimum, maximum);

    if (result.nbins == 0)
      return;

    _hist = result.counts;
    _bins = result.bins;

    if (_options.cv) {
      _score = _options.cv_method == histogram_cv_method::least_squares
                   ? details::least_squares_cv(result, n)
                   : details::likelihood_cv(result, n);
    }

    const T width = _bins[1] - _bins[0];

    for (std::size_t i = 0; i < _hist.size(); ++i) {
      if (_options.standartize)
        _hist[i] /= T(n);
      if (_options.density)
        _hist[i] /= T(n) * width;
      if (_options.cumulative && i > 0)
        _hist[i] += _hist[i - 1];
    }
  }

  [[nodiscard]]
  std::tuple<tensor<T>, tensor<T>> hist() const {
    return std::make_tuple(_hist, _bins);
  }

  [[nodiscard]]
  T score() const {
    return _score;
  }

  [[nodiscard]]
  std::size_t nbins() const {
    return _hist.size();
  }

  [[nodiscard]]
  bool is_fitted() const {
    return _hist.size() > 0;
  }
};

} // namespace ten::ml

#endif
