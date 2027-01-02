#ifndef TEN_LEARNING_XGBOOST_HXX
#define TEN_LEARNING_XGBOOST_HXX

#include <ten/tensor.hxx>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace ten::ml {

struct xgboost_options {
  std::size_t n_estimators = 100;
  std::size_t max_depth = 6;
  std::size_t min_samples_split = 2;

  double learning_rate = 0.1;
  double min_child_weight = 1.0;

  double reg_alpha = 0.0;
  double reg_lambda = 1.0;

  double gamma = 0.0;

  double subsample = 1.0;
  double colsample_bytree = 1.0;

  // Zero disables the leaf-weight limit.
  double max_delta_step = 0.0;

  std::uint64_t random_state = 42;
};

template <typename T = float> class xgboost {
  static_assert(std::is_floating_point_v<T>,
                "xgboost requires a floating-point type.");

private:
  static constexpr std::size_t no_child =
      std::numeric_limits<std::size_t>::max();

  struct node {
    std::size_t feature = no_child;
    T threshold = T{};

    double value = 0.0;

    std::size_t left = no_child;
    std::size_t right = no_child;

    bool leaf = true;
  };

  struct split_result {
    bool valid = false;
    std::size_t feature = 0;
    T threshold = T{};
    double gain = 0.0;
  };

  struct tree_model {
    std::vector<node> nodes;

    [[nodiscard]]
    double predict_one(const tensor<T> &x, std::size_t row) const noexcept {

      std::size_t index = 0;

      while (!nodes[index].leaf) {
        const node &current = nodes[index];

        index = x(row, current.feature) <= current.threshold ? current.left
                                                             : current.right;
      }

      return nodes[index].value;
    }
  };

  xgboost_options options_;

  // estimators_[iteration][class]
  // Regression has exactly one tree per iteration.
  std::vector<std::vector<tree_model>> estimators_;

  std::vector<T> classes_;
  std::vector<double> base_scores_;

  std::size_t n_features_ = 0;

  bool fitted_ = false;
  bool classification_ = false;

  [[nodiscard]]
  double soft_threshold(double value) const noexcept {
    if (value > options_.reg_alpha)
      return value - options_.reg_alpha;

    if (value < -options_.reg_alpha)
      return value + options_.reg_alpha;

    return 0.0;
  }

  [[nodiscard]]
  double leaf_weight(double gradient, double hessian) const noexcept {

    const double denominator = hessian + options_.reg_lambda;

    if (denominator <= 0.0)
      return 0.0;

    double weight = -soft_threshold(gradient) / denominator;

    if (options_.max_delta_step > 0.0) {
      weight =
          std::clamp(weight, -options_.max_delta_step, options_.max_delta_step);
    }

    return weight;
  }

  [[nodiscard]]
  double leaf_score(double gradient, double hessian) const noexcept {

    const double thresholded = soft_threshold(gradient);

    const double denominator = hessian + options_.reg_lambda;

    if (denominator <= 0.0)
      return 0.0;

    return thresholded * thresholded / denominator;
  }

  [[nodiscard]]
  static std::vector<double> softmax(const std::vector<double> &logits) {

    std::vector<double> probabilities(logits.size());

    if (logits.empty())
      return probabilities;

    const double maximum = *std::max_element(logits.begin(), logits.end());

    double sum = 0.0;

    for (std::size_t i = 0; i < logits.size(); ++i) {
      probabilities[i] = std::exp(logits[i] - maximum);
      sum += probabilities[i];
    }

    if (sum > 0.0) {
      for (double &p : probabilities)
        p /= sum;
    }

    return probabilities;
  }

  [[nodiscard]]
  static double sigmoid(double value) noexcept {
    if (value >= 0.0) {
      const double e = std::exp(-value);
      return 1.0 / (1.0 + e);
    }

    const double e = std::exp(value);
    return e / (1.0 + e);
  }

  [[nodiscard]]
  static bool valid_input(const tensor<T> &x, const tensor<T> &y) noexcept {

    if (x.rank() != 2 || y.rank() != 1 || x.dim(0) == 0 || x.dim(1) == 0 ||
        x.dim(0) != y.size())
      return false;

    for (std::size_t i = 0; i < x.dim(0); ++i) {
      if (!std::isfinite(y[i]))
        return false;

      for (std::size_t j = 0; j < x.dim(1); ++j) {
        if (!std::isfinite(x(i, j)))
          return false;
      }
    }

    return true;
  }

  [[nodiscard]]
  std::size_t class_index(T label) const noexcept {
    const auto it = std::lower_bound(classes_.begin(), classes_.end(), label);

    if (it == classes_.end() || *it != label)
      return classes_.size();

    return static_cast<std::size_t>(it - classes_.begin());
  }

  [[nodiscard]]
  bool valid_options() const noexcept {
    return options_.n_estimators > 0 && options_.max_depth > 0 &&
           options_.min_samples_split >= 2 &&
           std::isfinite(options_.learning_rate) &&
           options_.learning_rate > 0.0 && options_.learning_rate <= 1.0 &&
           std::isfinite(options_.min_child_weight) &&
           options_.min_child_weight >= 0.0 &&
           std::isfinite(options_.reg_alpha) && options_.reg_alpha >= 0.0 &&
           std::isfinite(options_.reg_lambda) && options_.reg_lambda > 0.0 &&
           std::isfinite(options_.gamma) && options_.gamma >= 0.0 &&
           std::isfinite(options_.subsample) && options_.subsample > 0.0 &&
           options_.subsample <= 1.0 &&
           std::isfinite(options_.colsample_bytree) &&
           options_.colsample_bytree > 0.0 &&
           options_.colsample_bytree <= 1.0 &&
           std::isfinite(options_.max_delta_step) &&
           options_.max_delta_step >= 0.0;
  }

  [[nodiscard]]
  split_result
  find_best_split(const tensor<T> &x, const std::vector<std::size_t> &samples,
                  const std::vector<std::size_t> &features,
                  const std::vector<double> &gradients,
                  const std::vector<double> &hessians, double total_gradient,
                  double total_hessian) const {

    split_result best;

    const double parent_score = leaf_score(total_gradient, total_hessian);

    for (const std::size_t feature : features) {
      std::vector<std::size_t> order(samples);

      std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return x(a, feature) < x(b, feature);
      });

      double left_gradient = 0.0;
      double left_hessian = 0.0;

      for (std::size_t i = 0; i + 1 < order.size(); ++i) {

        const std::size_t sample = order[i];

        left_gradient += gradients[sample];
        left_hessian += hessians[sample];

        const double right_gradient = total_gradient - left_gradient;

        const double right_hessian = total_hessian - left_hessian;

        if (left_hessian < options_.min_child_weight ||
            right_hessian < options_.min_child_weight)
          continue;

        const T a = x(order[i], feature);
        const T b = x(order[i + 1], feature);

        if (!(a < b))
          continue;

        // Using a as the threshold guarantees that the
        // resulting partition matches this sorted boundary,
        // even for adjacent floating-point values.
        const double gain =
            0.5 * (leaf_score(left_gradient, left_hessian) +
                   leaf_score(right_gradient, right_hessian) - parent_score) -
            options_.gamma;

        if (gain > best.gain) {
          best.valid = true;
          best.feature = feature;
          best.threshold = a;
          best.gain = gain;
        }
      }
    }

    return best;
  }

  std::size_t build_node(tree_model &tree, const tensor<T> &x,
                         const std::vector<std::size_t> &samples,
                         const std::vector<double> &gradients,
                         const std::vector<double> &hessians,
                         const std::vector<std::size_t> &features,
                         std::size_t depth) const {

    double gradient_sum = 0.0;
    double hessian_sum = 0.0;

    for (const std::size_t i : samples) {
      gradient_sum += gradients[i];
      hessian_sum += hessians[i];
    }

    const std::size_t index = tree.nodes.size();
    tree.nodes.emplace_back();

    tree.nodes[index].value = leaf_weight(gradient_sum, hessian_sum);

    if (depth >= options_.max_depth ||
        samples.size() < options_.min_samples_split || samples.size() < 2)
      return index;

    const split_result split = find_best_split(
        x, samples, features, gradients, hessians, gradient_sum, hessian_sum);

    if (!split.valid || split.gain <= 0.0)
      return index;

    std::vector<std::size_t> left_samples;
    std::vector<std::size_t> right_samples;

    left_samples.reserve(samples.size());
    right_samples.reserve(samples.size());

    for (const std::size_t sample : samples) {
      if (x(sample, split.feature) <= split.threshold)
        left_samples.push_back(sample);
      else
        right_samples.push_back(sample);
    }

    if (left_samples.empty() || right_samples.empty())
      return index;

    const std::size_t left = build_node(tree, x, left_samples, gradients,
                                        hessians, features, depth + 1);

    const std::size_t right = build_node(tree, x, right_samples, gradients,
                                         hessians, features, depth + 1);

    tree.nodes[index].feature = split.feature;
    tree.nodes[index].threshold = split.threshold;
    tree.nodes[index].left = left;
    tree.nodes[index].right = right;
    tree.nodes[index].leaf = false;

    return index;
  }

  [[nodiscard]]
  tree_model build_tree(const tensor<T> &x,
                        const std::vector<std::size_t> &samples,
                        const std::vector<std::size_t> &features,
                        const std::vector<double> &gradients,
                        const std::vector<double> &hessians) const {

    tree_model tree;

    build_node(tree, x, samples, gradients, hessians, features, 0);

    return tree;
  }

  [[nodiscard]]
  bool fit_regression(const tensor<T> &x, const tensor<T> &y) {

    const std::size_t n = x.dim(0);
    n_features_ = x.dim(1);
    classification_ = false;

    classes_.clear();
    estimators_.clear();
    base_scores_.clear();

    double mean = 0.0;

    for (std::size_t i = 0; i < n; ++i)
      mean += static_cast<double>(y[i]);

    mean /= static_cast<double>(n);
    base_scores_.push_back(mean);

    std::vector<double> raw_prediction(n, mean);

    std::mt19937_64 rng(options_.random_state);

    const std::size_t row_count = std::max<std::size_t>(
        1, static_cast<std::size_t>(
               std::ceil(options_.subsample * static_cast<double>(n))));

    const std::size_t feature_count = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::ceil(
               options_.colsample_bytree * static_cast<double>(n_features_))));

    std::vector<std::size_t> all_rows(n);
    std::iota(all_rows.begin(), all_rows.end(), 0);

    std::vector<std::size_t> all_features(n_features_);
    std::iota(all_features.begin(), all_features.end(), 0);

    estimators_.reserve(options_.n_estimators);

    for (std::size_t iteration = 0; iteration < options_.n_estimators;
         ++iteration) {

      std::vector<double> gradients(n);
      std::vector<double> hessians(n, 1.0);

      for (std::size_t i = 0; i < n; ++i) {
        gradients[i] = raw_prediction[i] - static_cast<double>(y[i]);
      }

      std::shuffle(all_rows.begin(), all_rows.end(), rng);

      std::vector<std::size_t> samples(all_rows.begin(),
                                       all_rows.begin() + row_count);

      std::shuffle(all_features.begin(), all_features.end(), rng);

      std::vector<std::size_t> features(all_features.begin(),
                                        all_features.begin() + feature_count);

      std::sort(features.begin(), features.end());

      tree_model tree = build_tree(x, samples, features, gradients, hessians);

      for (std::size_t i = 0; i < n; ++i) {
        raw_prediction[i] += options_.learning_rate * tree.predict_one(x, i);
      }

      std::vector<tree_model> iteration_estimators;
      iteration_estimators.push_back(std::move(tree));
      estimators_.push_back(std::move(iteration_estimators));
    }

    return !estimators_.empty();
  }

  [[nodiscard]]
  bool fit_classification(const tensor<T> &x, const tensor<T> &y) {

    const std::size_t n = x.dim(0);
    const std::size_t k = classes_.size();

    if (k < 2)
      return false;

    n_features_ = x.dim(1);
    classification_ = true;

    std::vector<std::size_t> targets(n);
    std::vector<std::size_t> counts(k, 0);

    for (std::size_t i = 0; i < n; ++i) {
      targets[i] = class_index(y[i]);

      if (targets[i] >= k)
        return false;

      ++counts[targets[i]];
    }

    base_scores_.resize(k);

    for (std::size_t c = 0; c < k; ++c) {
      const double prior =
          static_cast<double>(counts[c]) / static_cast<double>(n);

      base_scores_[c] = std::log(std::max(prior, 1e-15));
    }

    std::vector<std::vector<double>> raw_prediction(n, std::vector<double>(k));

    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t c = 0; c < k; ++c)
        raw_prediction[i][c] = base_scores_[c];
    }

    std::mt19937_64 rng(options_.random_state);

    const std::size_t row_count = std::max<std::size_t>(
        1, static_cast<std::size_t>(
               std::ceil(options_.subsample * static_cast<double>(n))));

    const std::size_t feature_count = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::ceil(
               options_.colsample_bytree * static_cast<double>(n_features_))));

    std::vector<std::size_t> all_rows(n);
    std::iota(all_rows.begin(), all_rows.end(), 0);

    std::vector<std::size_t> all_features(n_features_);
    std::iota(all_features.begin(), all_features.end(), 0);

    estimators_.reserve(options_.n_estimators);

    for (std::size_t iteration = 0; iteration < options_.n_estimators;
         ++iteration) {

      std::vector<std::vector<double>> probabilities(n);

      for (std::size_t i = 0; i < n; ++i)
        probabilities[i] = softmax(raw_prediction[i]);

      std::shuffle(all_rows.begin(), all_rows.end(), rng);

      std::vector<std::size_t> samples(all_rows.begin(),
                                       all_rows.begin() + row_count);

      std::shuffle(all_features.begin(), all_features.end(), rng);

      std::vector<std::size_t> features(all_features.begin(),
                                        all_features.begin() + feature_count);

      std::sort(features.begin(), features.end());

      std::vector<tree_model> iteration_estimators;
      iteration_estimators.reserve(k);

      for (std::size_t c = 0; c < k; ++c) {
        std::vector<double> gradients(n);
        std::vector<double> hessians(n);

        for (std::size_t i = 0; i < n; ++i) {
          const double target = targets[i] == c ? 1.0 : 0.0;

          const double probability = probabilities[i][c];

          gradients[i] = probability - target;

          // Diagonal approximation to the softmax
          // multinomial Hessian.
          hessians[i] = std::max(probability * (1.0 - probability), 1e-12);
        }

        tree_model tree = build_tree(x, samples, features, gradients, hessians);

        for (std::size_t i = 0; i < n; ++i) {
          raw_prediction[i][c] +=
              options_.learning_rate * tree.predict_one(x, i);
        }

        iteration_estimators.push_back(std::move(tree));
      }

      estimators_.push_back(std::move(iteration_estimators));
    }

    return !estimators_.empty();
  }

  [[nodiscard]]
  tensor<T> predict_logits(const tensor<T> &x) const {
    const std::size_t k = classification_ ? classes_.size() : 1;

    tensor<T> result({x.dim(0), k});

    for (std::size_t i = 0; i < x.dim(0); ++i) {
      for (std::size_t c = 0; c < k; ++c)
        result(i, c) = static_cast<T>(base_scores_[c]);
    }

    for (const auto &iteration : estimators_) {
      for (std::size_t c = 0; c < k; ++c) {
        for (std::size_t i = 0; i < x.dim(0); ++i) {
          result(i, c) += static_cast<T>(options_.learning_rate *
                                         iteration[c].predict_one(x, i));
        }
      }
    }

    return result;
  }

public:
  explicit xgboost(xgboost_options options = {}) : options_(options) {}

  [[nodiscard]]
  bool fit_regressor(const tensor<T> &x, const tensor<T> &y) {

    fitted_ = false;
    estimators_.clear();
    base_scores_.clear();
    classes_.clear();

    if (!valid_input(x, y) || !valid_options())
      return false;

    fitted_ = fit_regression(x, y);
    return fitted_;
  }

  [[nodiscard]]
  bool fit_classifier(const tensor<T> &x, const tensor<T> &y) {

    fitted_ = false;
    estimators_.clear();
    base_scores_.clear();
    classes_.clear();

    if (!valid_input(x, y) || !valid_options())
      return false;

    classes_.reserve(y.size());

    for (std::size_t i = 0; i < y.size(); ++i)
      classes_.push_back(y[i]);

    std::sort(classes_.begin(), classes_.end());
    classes_.erase(std::unique(classes_.begin(), classes_.end()),
                   classes_.end());

    if (classes_.size() < 2)
      return false;

    fitted_ = fit_classification(x, y);
    return fitted_;
  }

  // Regression returns predictions.
  // Classification returns original class labels.
  [[nodiscard]]
  tensor<T> predict(const tensor<T> &x) const {
    if (!fitted_ || x.rank() != 2 || x.dim(1) != n_features_ || x.dim(0) == 0)
      return tensor<T>::make_default();

    const tensor<T> logits = predict_logits(x);

    if (logits.size() == 0)
      return tensor<T>::make_default();

    if (!classification_) {
      tensor<T> result({x.dim(0)});

      for (std::size_t i = 0; i < x.dim(0); ++i)
        result[i] = logits(i, 0);

      return result;
    }

    tensor<T> result({x.dim(0)});

    for (std::size_t i = 0; i < x.dim(0); ++i) {
      std::size_t best = 0;

      for (std::size_t c = 1; c < classes_.size(); ++c) {
        if (logits(i, c) > logits(i, best))
          best = c;
      }

      result[i] = classes_[best];
    }

    return result;
  }

  // Classification probabilities. Shape: [samples, classes].
  [[nodiscard]]
  tensor<T> predict_proba(const tensor<T> &x) const {
    if (!fitted_ || !classification_ || x.rank() != 2 ||
        x.dim(1) != n_features_ || x.dim(0) == 0)
      return tensor<T>::make_default();

    const tensor<T> logits = predict_logits(x);

    if (logits.size() == 0)
      return tensor<T>::make_default();

    tensor<T> result({x.dim(0), classes_.size()});
    std::vector<double> row_logits(classes_.size());

    for (std::size_t i = 0; i < x.dim(0); ++i) {
      for (std::size_t c = 0; c < classes_.size(); ++c)
        row_logits[c] = logits(i, c);

      const auto probabilities = softmax(row_logits);

      for (std::size_t c = 0; c < classes_.size(); ++c)
        result(i, c) = static_cast<T>(probabilities[c]);
    }

    return result;
  }

  [[nodiscard]]
  bool is_fitted() const noexcept {
    return fitted_;
  }

  [[nodiscard]]
  bool is_classifier() const noexcept {
    return classification_;
  }

  [[nodiscard]]
  std::size_t n_estimators() const noexcept {
    return estimators_.size();
  }

  [[nodiscard]]
  std::size_t n_features() const noexcept {
    return n_features_;
  }

  [[nodiscard]]
  std::size_t n_classes() const noexcept {
    return classes_.size();
  }

  [[nodiscard]]
  const std::vector<T> &classes() const noexcept {
    return classes_;
  }

  [[nodiscard]]
  const xgboost_options &options() const noexcept {
    return options_;
  }
};

} // namespace ten::ml

#endif
