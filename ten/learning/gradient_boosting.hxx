#ifndef TEN_LEARNING_GRADIENT_BOOSTING_HXX
#define TEN_LEARNING_GRADIENT_BOOSTING_HXX

#include <ten/learning/decision_tree.hxx>
#include <ten/tensor.hxx>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace ten::ml {

struct gradient_boosting_options {
  std::size_t n_estimators = 100;
  std::size_t max_depth = 3;
  std::size_t min_samples_split = 2;
  std::size_t min_samples_leaf = 1;

  double learning_rate = 0.1;
  double min_impurity_decrease = 1e-7;
};

template <typename T = float> class gradient_boosting {
  static_assert(std::is_floating_point_v<T>,
                "gradient_boosting requires a floating-point type.");

private:
  gradient_boosting_options options_;

  // estimators_[iteration][class]
  std::vector<std::vector<decision_tree<T>>> estimators_;

  std::vector<T> classes_;
  std::vector<double> base_scores_;

  std::size_t n_features_ = 0;
  bool fitted_ = false;
  bool classification_ = false;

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
  std::size_t class_index(T label) const noexcept {
    const auto it = std::lower_bound(classes_.begin(), classes_.end(), label);

    if (it == classes_.end() || *it != label)
      return classes_.size();

    return static_cast<std::size_t>(it - classes_.begin());
  }

  [[nodiscard]]
  bool valid_options() const noexcept {
    return options_.n_estimators > 0 && options_.max_depth > 0 &&
           options_.min_samples_split >= 2 && options_.min_samples_leaf > 0 &&
           std::isfinite(options_.learning_rate) &&
           options_.learning_rate > 0.0 && options_.learning_rate <= 1.0 &&
           std::isfinite(options_.min_impurity_decrease) &&
           options_.min_impurity_decrease >= 0.0;
  }

  [[nodiscard]]
  bool fit_regression(const tensor<T> &x, const tensor<T> &y) {

    const std::size_t n = x.dim(0);

    classification_ = false;
    n_features_ = x.dim(1);
    classes_.clear();
    estimators_.clear();
    base_scores_.clear();

    double mean = 0.0;

    for (std::size_t i = 0; i < n; ++i)
      mean += static_cast<double>(y[i]);

    mean /= static_cast<double>(n);

    base_scores_.push_back(mean);

    std::vector<double> raw_prediction(n, mean);

    decision_tree_options tree_options;
    tree_options.max_depth = options_.max_depth;
    tree_options.min_samples_split = options_.min_samples_split;
    tree_options.min_samples_leaf = options_.min_samples_leaf;
    tree_options.min_impurity_decrease = options_.min_impurity_decrease;

    estimators_.reserve(options_.n_estimators);

    for (std::size_t iteration = 0; iteration < options_.n_estimators;
         ++iteration) {

      tensor<T> residuals({n});

      for (std::size_t i = 0; i < n; ++i) {
        residuals[i] =
            static_cast<T>(static_cast<double>(y[i]) - raw_prediction[i]);
      }

      decision_tree<T> estimator(tree_options);

      if (!estimator.fit_regressor(x, residuals)) {
        estimators_.clear();
        return false;
      }

      const tensor<T> update = estimator.predict(x);

      if (update.size() != n) {
        estimators_.clear();
        return false;
      }

      for (std::size_t i = 0; i < n; ++i) {
        raw_prediction[i] +=
            options_.learning_rate * static_cast<double>(update[i]);
      }

      std::vector<decision_tree<T>> iteration_estimators;
      iteration_estimators.push_back(std::move(estimator));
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

    // Initial logits are log class priors.
    // Subtracting a common constant is unnecessary for softmax.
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

    decision_tree_options tree_options;
    tree_options.max_depth = options_.max_depth;
    tree_options.min_samples_split = options_.min_samples_split;
    tree_options.min_samples_leaf = options_.min_samples_leaf;
    tree_options.min_impurity_decrease = options_.min_impurity_decrease;

    estimators_.reserve(options_.n_estimators);

    for (std::size_t iteration = 0; iteration < options_.n_estimators;
         ++iteration) {

      std::vector<std::vector<double>> probabilities(n);

      for (std::size_t i = 0; i < n; ++i)
        probabilities[i] = softmax(raw_prediction[i]);

      std::vector<decision_tree<T>> iteration_estimators;
      iteration_estimators.reserve(k);

      for (std::size_t c = 0; c < k; ++c) {
        tensor<T> residuals({n});

        for (std::size_t i = 0; i < n; ++i) {
          const double target = targets[i] == c ? 1.0 : 0.0;

          residuals[i] = static_cast<T>(target - probabilities[i][c]);
        }

        decision_tree<T> estimator(tree_options);

        if (!estimator.fit_regressor(x, residuals)) {
          estimators_.clear();
          return false;
        }

        const tensor<T> update = estimator.predict(x);

        if (update.size() != n) {
          estimators_.clear();
          return false;
        }

        for (std::size_t i = 0; i < n; ++i) {
          raw_prediction[i][c] +=
              options_.learning_rate * static_cast<double>(update[i]);
        }

        iteration_estimators.push_back(std::move(estimator));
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
        const tensor<T> update = iteration[c].predict(x);

        if (update.size() != x.dim(0))
          return tensor<T>::make_default();

        for (std::size_t i = 0; i < x.dim(0); ++i) {
          result(i, c) += static_cast<T>(options_.learning_rate * update[i]);
        }
      }
    }

    return result;
  }

public:
  explicit gradient_boosting(gradient_boosting_options options = {})
      : options_(options) {}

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

  // Regression returns predicted values.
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
  const gradient_boosting_options &options() const noexcept {
    return options_;
  }
};

} // namespace ten::ml

#endif
