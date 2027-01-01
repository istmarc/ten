#ifndef TEN_NEURAL_NET_HXX
#define TEN_NEURAL_NET_HXX

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <ten/tensor.hxx>

namespace ten::nn {

/// Base class for all neural network modules.
///
/// Modules own their parameters through their derived classes.
/// The base class keeps non-owning references to registered parameters.
///
/// A module accepts one tensor as input and returns one tensor.
/// This can be generalized later to arbitrary input/output structures.
template <class T> class net {
public:
  using value_type = T;
  using tensor_type = ten::tensor<T>;
  using module_type = net<T>;

  struct named_parameter {
    std::string name;
    tensor_type *value;
  };

  struct named_module {
    std::string name;
    std::shared_ptr<module_type> value;
  };

private:
  std::string _name;

  std::vector<named_parameter> _parameters;
  std::vector<named_module> _modules;

  bool _training = true;

  // Avoid returning the same parameter more than once.
  static bool contains_parameter(const std::vector<tensor_type *> &parameters,
                                 const tensor_type *parameter) {
    return std::find(parameters.begin(), parameters.end(), parameter) !=
           parameters.end();
  }

  void collect_parameters(std::vector<tensor_type *> &result,
                          bool recurse) const {
    for (const auto &parameter : _parameters) {
      if (!contains_parameter(result, parameter.value))
        result.push_back(parameter.value);
    }
    if (!recurse)
      return;
    for (const auto &module : _modules) {
      if (module.value)
        module.value->collect_parameters(result, true);
    }
  }

  void collect_named_parameters(std::vector<named_parameter> &result,
                                const std::string &prefix, bool recurse) const {
    for (const auto &parameter : _parameters) {
      const auto name =
          prefix.empty() ? parameter.name : prefix + "." + parameter.name;
      const auto duplicate = std::find_if(
          result.begin(), result.end(), [&](const named_parameter &entry) {
            return entry.value == parameter.value;
          });
      if (duplicate == result.end())
        result.push_back({name, parameter.value});
    }
    if (!recurse)
      return;
    for (const auto &module : _modules) {
      if (!module.value)
        continue;
      const auto child_prefix =
          prefix.empty() ? module.name : prefix + "." + module.name;
      module.value->collect_named_parameters(result, child_prefix, true);
    }
  }

protected:
  explicit net(std::string name = "net") : _name(std::move(name)) {}

  /// Register a trainable parameter.
  ///
  /// The tensor must remain alive for the lifetime of this module.
  bool register_parameter(std::string name, tensor_type &parameter) {

    if (name.empty())
      return false;

    const auto duplicate = std::find_if(
        _parameters.begin(), _parameters.end(),
        [&](const named_parameter &entry) { return entry.name == name; });

    if (duplicate != _parameters.end())
      return false;

    parameter.allocate_gradient();

    _parameters.push_back({std::move(name), &parameter});

    return true;
  }

  /// Register a child module.
  bool register_module(std::string name, std::shared_ptr<module_type> module) {

    if (name.empty() || !module)
      return false;

    const auto duplicate = std::find_if(
        _modules.begin(), _modules.end(),
        [&](const named_module &entry) { return entry.name == name; });

    if (duplicate != _modules.end())
      return false;

    _modules.push_back({std::move(name), std::move(module)});

    return true;
  }

public:
  virtual ~net() = default;

  net(const net &) = delete;
  net &operator=(const net &) = delete;

  net(net &&) = delete;
  net &operator=(net &&) = delete;

  /// Evaluate the module.
  virtual tensor_type forward(const tensor_type &input) = 0;

  /// Callable module interface.
  tensor_type operator()(const tensor_type &input) { return forward(input); }

  /// Return the module name.
  [[nodiscard]]
  const std::string &name() const noexcept {
    return _name;
  }

  /// Return the direct parameters.
  [[nodiscard]]
  std::vector<tensor_type *> parameters(bool recurse = true) const {

    std::vector<tensor_type *> result;
    collect_parameters(result, recurse);
    return result;
  }

  /// Return named parameters.
  [[nodiscard]]
  std::vector<named_parameter> named_parameters(bool recurse = true) const {

    std::vector<named_parameter> result;
    collect_named_parameters(result, "", recurse);
    return result;
  }

  /// Return direct child modules.
  [[nodiscard]]
  const std::vector<named_module> &children() const noexcept {
    return _modules;
  }

  /// Return the number of registered parameters.
  [[nodiscard]]
  std::size_t parameter_count(bool recurse = true) const {
    std::size_t result = 0;

    for (const auto *parameter : parameters(recurse))
      result += parameter->size();

    return result;
  }

  /// Clear gradients of all registered parameters.
  void zero_grad(bool recurse = true) {
    for (auto *parameter : parameters(recurse))
      parameter->zero_grad();
  }

  /// Set training mode recursively.
  virtual void train(bool mode = true) {
    _training = mode;

    for (auto &module : _modules) {
      if (module.value)
        module.value->train(mode);
    }
  }

  /// Set evaluation mode recursively.
  void eval() { train(false); }

  /// Return whether the module is in training mode.
  [[nodiscard]]
  bool is_training() const noexcept {
    return _training;
  }

  /// Return whether the module is in evaluation mode.
  [[nodiscard]]
  bool is_evaluating() const noexcept {
    return !_training;
  }
};

} // namespace ten::nn

#endif
