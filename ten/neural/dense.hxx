#ifndef TEN_NEURAL_DENSE_HXX
#define TEN_NEURAL_DENSE_HXX

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <type_traits>
#include <vector>

#include <ten/neural/net.hxx>
#include <ten/tensor.hxx>

namespace ten::nn {

/// Fully connected (dense) linear layer.
///
/// Computes:
///
///     y = W * x + b
///
/// where:
///     W has shape (out_features, in_features)
///     x has shape (in_features)
///     b has shape (out_features)
template <class T> class dense : public ten::nn::net<T> {
  static_assert(std::is_floating_point_v<T>,
                "dense requires a floating-point value type.");

public:
  using value_type = T;
  using base_type = ten::nn::net<T>;
  using tensor_type = typename base_type::tensor_type;

private:
  std::size_t _in_features;
  std::size_t _out_features;
  bool _use_bias;

  tensor_type _weight;
  tensor_type _bias;

  void initialize(std::uint64_t seed) {
    // Xavier/Glorot uniform initialization.
    const T limit =
        std::sqrt(T{6} / static_cast<T>(_in_features + _out_features));

    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<T> distribution(-limit, limit);

    for (std::size_t i = 0; i < _weight.size(); ++i)
      _weight[i] = distribution(generator);

    // Bias starts at zero.
    for (std::size_t i = 0; i < _bias.size(); ++i)
      _bias[i] = T{};
  }

public:
  /// Construct a dense layer.
  ///
  /// The weight matrix has shape (out_features, in_features).
  /// The optional bias has shape (out_features).
  ///
  /// The seed makes initialization reproducible.
  explicit dense(std::size_t in_features, std::size_t out_features,
                 bool use_bias = true, std::uint64_t seed = 0)
      : base_type("dense"), _in_features(in_features),
        _out_features(out_features), _use_bias(use_bias),
        _weight(std::vector<std::size_t>{out_features, in_features}, true),
        _bias(std::vector<std::size_t>{out_features}, use_bias) {
    initialize(seed);

    this->register_parameter("weight", _weight);

    if (_use_bias)
      this->register_parameter("bias", _bias);
  }

  /// Return the number of input features.
  [[nodiscard]]
  std::size_t in_features() const noexcept {
    return _in_features;
  }

  /// Return the number of output features.
  [[nodiscard]]
  std::size_t out_features() const noexcept {
    return _out_features;
  }

  /// Return whether this layer has a trainable bias.
  [[nodiscard]]
  bool has_bias() const noexcept {
    return _use_bias;
  }

  /// Access the weight matrix.
  [[nodiscard]]
  tensor_type &weight() noexcept {
    return _weight;
  }

  [[nodiscard]]
  const tensor_type &weight() const noexcept {
    return _weight;
  }

  /// Access the bias.
  ///
  /// Returns nullptr when the layer was constructed without bias.
  [[nodiscard]]
  tensor_type *bias() noexcept {
    return _use_bias ? &_bias : nullptr;
  }

  [[nodiscard]]
  const tensor_type *bias() const noexcept {
    return _use_bias ? &_bias : nullptr;
  }

  /// Construct the differentiable expression.
  [[nodiscard]]
  auto forward(tensor_type &input) {
    // y = W * x + b
    return _weight * input + _bias;
  }

  [[nodiscard]] auto operator()(tensor_type &input) { return forward(input); }
};

} // namespace ten::nn

#endif
