#ifndef TEN_LEARNING_RANDOM_FOREST_HXX
#define TEN_LEARNING_RANDOM_FOREST_HXX

#include <ten/learning/decision_tree.hxx>
#include <ten/tensor.hxx>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace ten::ml {

struct random_forest_options {
  std::size_t n_estimators = 100;
  std::size_t max_depth = 32;
  std::size_t min_samples_split = 2;
  std::size_t min_samples_leaf = 1;

  // Zero selects sqrt(number of features) for classification
  // and all features for regression.
  std::size_t max_features = 0;

  double min_impurity_decrease = 1e-7;
  double max_samples = 1.0;
  std::uint64_t random_state = 42;
};

template <typename T = float> class random_forest {
  static_assert(std::is_floating_point_v<T>,
                "random_forest requires a floating-point type.");

private:
  struct tree_model {
    decision_tree<T> tree;
    std::vector<std::size_t> features;

    tree_model(decision_tree<T> &&t, std::vector<std::size_t> &&f)
        : tree(std::move(t)), features(std::move(f)) {}
  };

  random_forest_options options_;
  std::vector<tree_model> trees_;
  std::vector<T> classes_;

  std::size_t n_features_ = 0;
  bool fitted_ = false;
  bool classification_ = false;

  [[nodiscard]]
  static bool valid_input(const tensor<T> &x, const tensor<T> &y) noexcept {

    if (x.rank() != 2 || y.rank() != 1)
      return false;

    if (x.dim(0) == 0 || x.dim(1) == 0 || x.dim(0) != y.size())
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
  std::size_t feature_count() const noexcept {
    if (options_.max_features != 0)
      return std::min(options_.max_features, n_features_);

    if (classification_) {
      return std::max<std::size_t>(1, static_cast<std::size_t>(std::sqrt(
                                          static_cast<double>(n_features_))));
    }

    return n_features_;
  }

  [[nodiscard]]
  static tensor<T>
  select_rows_and_features(const tensor<T> &x,
                           const std::vector<std::size_t> &rows,
                           const std::vector<std::size_t> &features) {

    tensor<T> result({rows.size(), features.size()});

    for (std::size_t i = 0; i < rows.size(); ++i) {
      for (std::size_t j = 0; j < features.size(); ++j)
        result(i, j) = x(rows[i], features[j]);
    }

    return result;
  }

  [[nodiscard]]
  static tensor<T> select_features(const tensor<T> &x,
                                   const std::vector<std::size_t> &features) {

    std::vector<std::size_t> rows(x.dim(0));
    std::iota(rows.begin(), rows.end(), 0);

    return select_rows_and_features(x, rows, features);
  }

  [[nodiscard]]
  bool fit_impl(const tensor<T> &x, const tensor<T> &y, bool classification) {

    fitted_ = false;
    trees_.clear();
    classes_.clear();
    n_features_ = 0;

    if (!valid_input(x, y) || options_.n_estimators == 0 ||
        !std::isfinite(options_.max_samples) || options_.max_samples <= 0.0 ||
        options_.max_samples > 1.0 || options_.min_samples_split < 2 ||
        options_.min_samples_leaf == 0)
      return false;

    n_features_ = x.dim(1);
    classification_ = classification;

    if (classification) {
      classes_.reserve(y.size());

      for (std::size_t i = 0; i < y.size(); ++i)
        classes_.push_back(y[i]);

      std::sort(classes_.begin(), classes_.end());
      classes_.erase(std::unique(classes_.begin(), classes_.end()),
                     classes_.end());
    }

    const std::size_t n = x.dim(0);
    const std::size_t sample_count = std::max<std::size_t>(
        1, static_cast<std::size_t>(
               std::ceil(options_.max_samples * static_cast<double>(n))));

    std::mt19937_64 rng(options_.random_state);
    std::uniform_int_distribution<std::size_t> row_distribution(0, n - 1);

    std::vector<std::size_t> all_features(n_features_);
    std::iota(all_features.begin(), all_features.end(), 0);

    const std::size_t selected_count = feature_count();

    decision_tree_options tree_options;
    tree_options.max_depth = options_.max_depth;
    tree_options.min_samples_split = options_.min_samples_split;
    tree_options.min_samples_leaf = options_.min_samples_leaf;
    tree_options.min_impurity_decrease = options_.min_impurity_decrease;

    trees_.reserve(options_.n_estimators);

    for (std::size_t t = 0; t < options_.n_estimators; ++t) {
      std::vector<std::size_t> rows(sample_count);

      for (auto &row : rows)
        row = row_distribution(rng);

      std::vector<std::size_t> features = all_features;
      std::shuffle(features.begin(), features.end(), rng);
      features.resize(selected_count);
      std::sort(features.begin(), features.end());

      tensor<T> bx = select_rows_and_features(x, rows, features);

      tensor<T> by({sample_count});

      for (std::size_t i = 0; i < sample_count; ++i)
        by[i] = y[rows[i]];

      decision_tree<T> tree(tree_options);

      const bool success = classification ? tree.fit_classifier(bx, by)
                                          : tree.fit_regressor(bx, by);

      if (!success) {
        trees_.clear();
        return false;
      }

      trees_.emplace_back(std::move(tree), std::move(features));
    }

    fitted_ = !trees_.empty();
    return fitted_;
  }

public:
  explicit random_forest(random_forest_options options = {})
      : options_(options) {}

  [[nodiscard]]
  bool fit_classifier(const tensor<T> &x, const tensor<T> &y) {
    return fit_impl(x, y, true);
  }

  [[nodiscard]]
  bool fit_regressor(const tensor<T> &x, const tensor<T> &y) {
    return fit_impl(x, y, false);
  }

  // Classification probabilities are the fraction of trees
  // voting for each class. Shape: [number_of_samples, number_of_classes].
  [[nodiscard]]
  tensor<T> predict_proba(const tensor<T> &x) const {
    if (!fitted_ || !classification_ || x.rank() != 2 ||
        x.dim(1) != n_features_ || x.dim(0) == 0 || classes_.empty())
      return tensor<T>::make_default();

    tensor<T> result({x.dim(0), classes_.size()});

    for (const auto &model : trees_) {
      const tensor<T> reduced = select_features(x, model.features);

      const tensor<T> prediction = model.tree.predict(reduced);

      if (prediction.size() != x.dim(0))
        return tensor<T>::make_default();

      for (std::size_t i = 0; i < x.dim(0); ++i) {
        const auto it =
            std::lower_bound(classes_.begin(), classes_.end(), prediction[i]);

        if (it != classes_.end() && *it == prediction[i]) {
          const std::size_t class_id =
              static_cast<std::size_t>(it - classes_.begin());

          result(i, class_id) += T{1} / static_cast<T>(trees_.size());
        }
      }
    }

    return result;
  }

  // Classification returns original class labels.
  // Regression returns the mean prediction of all trees.
  [[nodiscard]]
  tensor<T> predict(const tensor<T> &x) const {
    if (!fitted_ || x.rank() != 2 || x.dim(1) != n_features_ || x.dim(0) == 0)
      return tensor<T>::make_default();

    if (classification_) {
      const tensor<T> probabilities = predict_proba(x);

      if (probabilities.size() == 0)
        return tensor<T>::make_default();

      tensor<T> result({x.dim(0)});

      for (std::size_t i = 0; i < x.dim(0); ++i) {
        std::size_t best = 0;

        for (std::size_t c = 1; c < classes_.size(); ++c) {
          if (probabilities(i, c) > probabilities(i, best))
            best = c;
        }

        result[i] = classes_[best];
      }

      return result;
    }

    tensor<T> result({x.dim(0)});

    for (const auto &model : trees_) {
      const tensor<T> reduced = select_features(x, model.features);

      const tensor<T> prediction = model.tree.predict(reduced);

      if (prediction.size() != x.dim(0))
        return tensor<T>::make_default();

      for (std::size_t i = 0; i < x.dim(0); ++i) {
        result[i] += prediction[i] / static_cast<T>(trees_.size());
      }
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
    return trees_.size();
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
  const random_forest_options &options() const noexcept {
    return options_;
  }
};

} // namespace ten::ml

#endif
