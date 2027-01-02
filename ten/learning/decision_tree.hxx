#ifndef TEN_LEARNING_DECISION_TREE_HXX
#define TEN_LEARNING_DECISION_TREE_HXX

#include <ten/tensor.hxx>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ten::ml {

enum class tree_task {
    classification,
    regression
};

struct decision_tree_options {
    std::size_t max_depth = 32;
    std::size_t min_samples_split = 2;
    std::size_t min_samples_leaf = 1;

    // Minimum reduction in normalized impurity required for a split.
    double min_impurity_decrease = 1e-7;

    // Zero means consider all features.
    std::size_t max_features = 0;
};

template<typename T = float>
class decision_tree {
    static_assert(std::is_floating_point_v<T>,
                  "decision_tree requires a floating-point tensor type.");

private:
    static constexpr std::size_t no_child =
        std::numeric_limits<std::size_t>::max();

    struct node {
        std::size_t feature = no_child;
        T threshold = T{};

        T value = T{};

        std::size_t left = no_child;
        std::size_t right = no_child;

        bool leaf = true;
    };

    struct split_result {
        bool valid = false;

        std::size_t feature = 0;
        T threshold = T{};

        double improvement = 0.0;
    };

    decision_tree_options options_;

    tree_task task_ = tree_task::classification;
    bool fitted_ = false;

    std::size_t n_features_ = 0;
    std::size_t n_classes_ = 0;

    std::vector<T> classes_;
    std::vector<std::size_t> class_ids_;

    std::vector<node> nodes_;

    // Input validation
    [[nodiscard]]
    static bool valid_input(
        const tensor<T>& x,
        const tensor<T>& y) noexcept {

        if (x.rank() != 2 || y.rank() != 1)
            return false;
        if (x.dim(0) == 0 || x.dim(1) == 0)
            return false;
        if (x.dim(0) != y.size())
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

    // Regression impurity
    [[nodiscard]]
    static double regression_impurity(
        double sum,
        double sum_squared,
        std::size_t count) noexcept {

        if (count == 0)
            return 0.0;

        const double n = static_cast<double>(count);

        const double result =
            sum_squared - (sum * sum) / n;

        return std::max(0.0, result / n);
    }

    // Classification impurity
    [[nodiscard]]
    static double classification_impurity(
        const std::vector<std::size_t>& counts,
        std::size_t count) noexcept {

        if (count == 0)
            return 0.0;

        const double n = static_cast<double>(count);
        double squared_sum = 0.0;

        for (const auto value : counts) {
            const double p =
                static_cast<double>(value) / n;

            squared_sum += p * p;
        }

        return 1.0 - squared_sum;
    }

    // Leaf values
    [[nodiscard]]
    T regression_leaf(
        const std::vector<std::size_t>& samples,
        const tensor<T>& y) const noexcept {

        double sum = 0.0;

        for (const auto i : samples)
            sum += static_cast<double>(y[i]);

        return static_cast<T>(
            sum / static_cast<double>(samples.size()));
    }

    [[nodiscard]]
    T classification_leaf(
        const std::vector<std::size_t>& samples) const noexcept {

        std::vector<std::size_t> counts(n_classes_, 0);

        for (const auto i : samples)
            ++counts[class_ids_[i]];

        std::size_t best_class = 0;

        for (std::size_t c = 1; c < n_classes_; ++c) {
            if (counts[c] > counts[best_class])
                best_class = c;
        }

        return classes_[best_class];
    }

    // Best split: regression
    [[nodiscard]]
    split_result find_regression_split(
        const tensor<T>& x,
        const tensor<T>& y,
        const std::vector<std::size_t>& samples,
        std::size_t feature,
        double parent_impurity) const {

        split_result best;

        const std::size_t n = samples.size();

        std::vector<std::size_t> order(samples);

        std::sort(
            order.begin(),
            order.end(),
            [&](std::size_t a, std::size_t b) {
                return x(a, feature) < x(b, feature);
            });

        double total_sum = 0.0;
        double total_squared = 0.0;

        for (const auto i : order) {
            const double value = static_cast<double>(y[i]);

            total_sum += value;
            total_squared += value * value;
        }

        double left_sum = 0.0;
        double left_squared = 0.0;

        const std::size_t minimum =
            options_.min_samples_leaf;

        for (std::size_t i = 0; i + 1 < n; ++i) {

            const double value =
                static_cast<double>(y[order[i]]);

            left_sum += value;
            left_squared += value * value;

            const std::size_t left_count = i + 1;
            const std::size_t right_count = n - left_count;

            if (left_count < minimum ||
                right_count < minimum)
                continue;

            const T a = x(order[i], feature);
            const T b = x(order[i + 1], feature);

            if (!(a < b))
                continue;

            const double right_sum =
                total_sum - left_sum;

            const double right_squared =
                total_squared - left_squared;

            const double left_impurity =
                regression_impurity(
                    left_sum,
                    left_squared,
                    left_count);

            const double right_impurity =
                regression_impurity(
                    right_sum,
                    right_squared,
                    right_count);

            const double weighted =
                (static_cast<double>(left_count) * left_impurity +
                 static_cast<double>(right_count) * right_impurity) /
                static_cast<double>(n);

            const double improvement =
                parent_impurity - weighted;

            if (improvement > best.improvement) {

                best.valid = true;
                best.feature = feature;

                best.threshold = static_cast<T>(
                    static_cast<double>(a) * 0.5 +
                    static_cast<double>(b) * 0.5);

                best.improvement = improvement;
            }
        }

        return best;
    }

    // Best split: classification
    [[nodiscard]]
    split_result find_classification_split(
        const tensor<T>& x,
        const std::vector<std::size_t>& samples,
        std::size_t feature,
        double parent_impurity) const {

        split_result best;

        const std::size_t n = samples.size();

        std::vector<std::size_t> order(samples);

        std::sort(
            order.begin(),
            order.end(),
            [&](std::size_t a, std::size_t b) {
                return x(a, feature) < x(b, feature);
            });

        std::vector<std::size_t> left_counts(n_classes_, 0);
        std::vector<std::size_t> right_counts(n_classes_, 0);

        for (const auto i : order)
            ++right_counts[class_ids_[i]];

        // Sum of squared class counts.
        std::size_t left_squared = 0;
        std::size_t right_squared = 0;

        for (const auto count : right_counts)
            right_squared += count * count;

        const std::size_t minimum =
            options_.min_samples_leaf;

        for (std::size_t i = 0; i + 1 < n; ++i) {

            const std::size_t class_id =
                class_ids_[order[i]];

            const std::size_t old_left =
                left_counts[class_id];

            const std::size_t old_right =
                right_counts[class_id];

            left_squared -= old_left * old_left;
            right_squared -= old_right * old_right;

            ++left_counts[class_id];
            --right_counts[class_id];

            left_squared +=
                left_counts[class_id] *
                left_counts[class_id];

            right_squared +=
                right_counts[class_id] *
                right_counts[class_id];

            const std::size_t left_count = i + 1;
            const std::size_t right_count = n - left_count;

            if (left_count < minimum ||
                right_count < minimum)
                continue;

            const T a = x(order[i], feature);
            const T b = x(order[i + 1], feature);

            if (!(a < b))
                continue;

            const double left_n =
                static_cast<double>(left_count);

            const double right_n =
                static_cast<double>(right_count);

            const double left_impurity =
                1.0 - static_cast<double>(left_squared) /
                          (left_n * left_n);

            const double right_impurity =
                1.0 - static_cast<double>(right_squared) /
                          (right_n * right_n);

            const double weighted =
                (left_n * left_impurity +
                 right_n * right_impurity) /
                static_cast<double>(n);

            const double improvement =
                parent_impurity - weighted;

            if (improvement > best.improvement) {

                best.valid = true;
                best.feature = feature;

                best.threshold = static_cast<T>(
                    static_cast<double>(a) * 0.5 +
                    static_cast<double>(b) * 0.5);

                best.improvement = improvement;
            }
        }

        return best;
    }

    // Find best feature and threshold
    [[nodiscard]]
    split_result find_best_split(
        const tensor<T>& x,
        const tensor<T>& y,
        const std::vector<std::size_t>& samples,
        double parent_impurity) const {

        split_result best;

        for (std::size_t feature = 0;
             feature < n_features_;
             ++feature) {

            split_result candidate;

            if (task_ == tree_task::regression) {
                candidate = find_regression_split(
                    x, y, samples, feature, parent_impurity);
            } else {
                candidate = find_classification_split(
                    x, samples, feature, parent_impurity);
            }

            if (candidate.valid &&
                candidate.improvement > best.improvement) {
                best = candidate;
            }
        }

        return best;
    }

    // Node impurity
    [[nodiscard]]
    double node_impurity(
        const tensor<T>& y,
        const std::vector<std::size_t>& samples) const {

        if (task_ == tree_task::classification) {

            std::vector<std::size_t> counts(n_classes_, 0);

            for (const auto i : samples)
                ++counts[class_ids_[i]];

            return classification_impurity(
                counts, samples.size());
        }

        double sum = 0.0;
        double squared = 0.0;

        for (const auto i : samples) {
            const double value =
                static_cast<double>(y[i]);

            sum += value;
            squared += value * value;
        }

        return regression_impurity(
            sum, squared, samples.size());
    }

    // Recursive tree construction
    std::size_t build_node(
        const tensor<T>& x,
        const tensor<T>& y,
        const std::vector<std::size_t>& samples,
        std::size_t depth) {

        const std::size_t index = nodes_.size();

        nodes_.emplace_back();

        node current;

        current.leaf = true;

        if (task_ == tree_task::classification) {
            current.value = classification_leaf(samples);
        } else {
            current.value = regression_leaf(samples, y);
        }

        nodes_[index] = current;

        if (depth >= options_.max_depth ||
            samples.size() < options_.min_samples_split ||
            samples.size() < 2 * options_.min_samples_leaf) {
            return index;
        }

        const double impurity =
            node_impurity(y, samples);

        if (impurity <= 0.0)
            return index;

        const split_result split =
            find_best_split(x, y, samples, impurity);

        if (!split.valid ||
            split.improvement < options_.min_impurity_decrease) {
            return index;
        }

        std::vector<std::size_t> left_samples;
        std::vector<std::size_t> right_samples;

        left_samples.reserve(samples.size());
        right_samples.reserve(samples.size());

        for (const auto i : samples) {
            if (x(i, split.feature) <= split.threshold) {
                left_samples.push_back(i);
            } else {
                right_samples.push_back(i);
            }
        }

        if (left_samples.size() < options_.min_samples_leaf ||
            right_samples.size() < options_.min_samples_leaf) {
            return index;
        }

        const std::size_t left =
            build_node(x, y, left_samples, depth + 1);

        const std::size_t right =
            build_node(x, y, right_samples, depth + 1);

        nodes_[index].feature = split.feature;
        nodes_[index].threshold = split.threshold;
        nodes_[index].left = left;
        nodes_[index].right = right;
        nodes_[index].leaf = false;

        return index;
    }

    // Internal training
    [[nodiscard]]
    bool fit_impl(
        const tensor<T>& x,
        const tensor<T>& y,
        tree_task task) {

        fitted_ = false;

        nodes_.clear();
        classes_.clear();
        class_ids_.clear();

        n_features_ = 0;
        n_classes_ = 0;
        task_ = task;

        if (!valid_input(x, y))
            return false;

        if (options_.min_samples_split < 2 ||
            options_.min_samples_leaf == 0 ||
            !std::isfinite(options_.min_impurity_decrease) ||
            options_.min_impurity_decrease < 0.0) {
            return false;
        }

        const std::size_t n = x.dim(0);

        n_features_ = x.dim(1);

        if (task == tree_task::classification) {

            classes_.reserve(n);

            for (std::size_t i = 0; i < n; ++i)
                classes_.push_back(y[i]);

            std::sort(classes_.begin(), classes_.end());

            classes_.erase(
                std::unique(classes_.begin(), classes_.end()),
                classes_.end());

            n_classes_ = classes_.size();

            class_ids_.resize(n);

            for (std::size_t i = 0; i < n; ++i) {
                class_ids_[i] = static_cast<std::size_t>(
                    std::lower_bound(
                        classes_.begin(),
                        classes_.end(),
                        y[i]) - classes_.begin());
            }
        }

        std::vector<std::size_t> samples(n);
        std::iota(samples.begin(), samples.end(), 0);
        // A binary tree with n leaves has at most 2n - 1 nodes.
        nodes_.reserve(2 * n - 1);
        build_node(x, y, samples, 0);
        fitted_ = !nodes_.empty();
        return fitted_;
    }

    // Prediction
    [[nodiscard]]
    T predict_one(const tensor<T>& x, std::size_t row) const noexcept {

        std::size_t index = 0;

        while (!nodes_[index].leaf) {
            const node& current = nodes_[index];
            if (x(row, current.feature) <= current.threshold) {
                index = current.left;
            } else {
                index = current.right;
            }
        }

        return nodes_[index].value;
    }

public:
    // Construction
    explicit decision_tree(
        decision_tree_options options = {})
        : options_(options) {}

    // Classification
    [[nodiscard]]
    bool fit_classifier(
        const tensor<T>& x,
        const tensor<T>& y) {

        return fit_impl(x, y, tree_task::classification);
    }

    // Regression
    [[nodiscard]]
    bool fit_regressor(
        const tensor<T>& x,
        const tensor<T>& y) {

        return fit_impl(x, y, tree_task::regression);
    }

    // Prediction

    [[nodiscard]]
    tensor<T> predict(const tensor<T>& x) const {

        if (!fitted_ ||
            x.rank() != 2 ||
            x.dim(1) != n_features_) {
            return tensor<T>::make_default();
        }

        tensor<T> result({x.dim(0)});

        for (std::size_t i = 0; i < x.dim(0); ++i) {
            result[i] = predict_one(x, i);
        }

        return result;
    }

    // Accessors
    [[nodiscard]]
    bool is_fitted() const noexcept {
        return fitted_;
    }

    [[nodiscard]]
    tree_task task() const noexcept {
        return task_;
    }

    [[nodiscard]]
    std::size_t n_features() const noexcept {
        return n_features_;
    }

    [[nodiscard]]
    std::size_t n_classes() const noexcept {
        return n_classes_;
    }

    [[nodiscard]]
    std::size_t n_nodes() const noexcept {
        return nodes_.size();
    }

    [[nodiscard]]
    std::size_t max_depth() const noexcept {
        return options_.max_depth;
    }

    [[nodiscard]]
    const decision_tree_options& options() const noexcept {
        return options_;
    }

    [[nodiscard]]
    const std::vector<T>& classes() const noexcept {
        return classes_;
    }
};

} // namespace ten::ml

#endif
