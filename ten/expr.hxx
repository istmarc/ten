#ifndef TEN_EXPR_HXX
#define TEN_EXPR_HXX

#include <cassert>
#include <memory>
#include <type_traits>
#include <utility>

#include <ten/types.hxx>
#include <ten/functions/functional.hxx>
//#include <ten/functions.hxx>

namespace ten::details {

// Input and output type traits
template <class> struct input_type;

template <class T> struct input_type<scalar<T>> {
  using type = scalar<T>;
};

template <class T> struct input_type<tensor<T>> {
  using type = tensor<T>;
};

template <class Input, class Output, class Func>
  requires(ten::is_scalar_v<Input> || ten::is_tensor_v<Input>)
struct input_type<ten::unary_expr<Input, Output, Func>> {
  using type = Input;
};

template <class Input, class Output, class Func>
  requires(ten::is_unary_expr_v<Input> || ten::is_binary_expr_v<Input>)
struct input_type<ten::unary_expr<Input, Output, Func>> {
  using type = typename Input::output_type;
};

template <class X, class Y, class Output, class Func>
struct input_type<ten::binary_expr<X, Y, Output, Func>> {
  using type = Output;
};

template <class> struct output_type;

template <class T> struct output_type<scalar<T>> {
  using type = scalar<T>;
};

template <class T> struct output_type<tensor<T>> {
  using type = tensor<T>;
};

template <class Input, class Output, class Func>
struct output_type<ten::unary_expr<Input, Output, Func>> {
  using type = Output;
};

template <class X, class Y, class Output, class Func>
struct output_type<ten::binary_expr<X, Y, Output, Func>> {
  using type = Output;
};

// Resolve the evaluated value of an expression operand
template <class T> [[nodiscard]] inline T &evaluated_value(T &value) noexcept {
  return value;
}

template <class T>
  requires(ten::is_unary_expr_v<T> || ten::is_binary_expr_v<T>)
[[nodiscard]] inline auto &evaluated_value(T &expression) {
  return expression.value();
}

// Resolve the shared node passed to functional operations
template <class T>
[[nodiscard]] inline std::shared_ptr<T>
input_node(const std::shared_ptr<T> &value) noexcept {
  return value;
}

template <class T>
  requires(ten::is_unary_expr_v<T> || ten::is_binary_expr_v<T>)
[[nodiscard]] inline auto input_node(const std::shared_ptr<T> &expression) {
  return expression->value_node();
}

} // namespace ten::details

namespace ten {

// Unary node
template <class Input, class Output, class Func> struct unary_node {
  using input_type = Input;
  using output_type = Output;
  using func_type = Func;

  bool _evaluated = false;
  bool _retain_grad = false;

  std::unique_ptr<Func> _func;
  std::shared_ptr<Input> _input;
  std::shared_ptr<Output> _value;

  [[nodiscard]] Input &input() noexcept { return *_input; }

  [[nodiscard]] const Input &input() const noexcept { return *_input; }

  [[nodiscard]] std::shared_ptr<Input> input_node() const noexcept {
    return _input;
  }

  [[nodiscard]] Output &value() noexcept {
    assert(_value);
    return *_value;
  }

  [[nodiscard]] const Output &value() const noexcept {
    assert(_value);
    return *_value;
  }

  [[nodiscard]] std::shared_ptr<Output> value_node() const noexcept {
    return _value;
  }

  [[nodiscard]] Func &func() noexcept {
    assert(_func);
    return *_func;
  }

  [[nodiscard]] const Func &func() const noexcept {
    assert(_func);
    return *_func;
  }

  unary_node(Input &input, Func *function)
      : _func(function), _input(std::make_shared<Input>(input)) {}

  unary_node(const unary_node &) = delete;
  unary_node &operator=(const unary_node &) = delete;

  unary_node(unary_node &&) noexcept = default;
  unary_node &operator=(unary_node &&) noexcept = default;
};

// Unary expression
template <class Input, class Output, class Func>
class unary_expr : public ten::expr {
public:
  using node_type = unary_node<Input, Output, Func>;

  using input_type = typename node_type::input_type;
  using output_type = typename node_type::output_type;
  using func_type = typename node_type::func_type;

  using value_type = typename output_type::value_type;
  using expr_type = unary_expr<Input, Output, Func>;

private:
  std::shared_ptr<node_type> _node;

public:
  unary_expr() = default;

  unary_expr(Input &input, Func *function)
      : _node(std::make_shared<node_type>(input, function)) {}

  unary_expr(const unary_expr &) noexcept = default;
  unary_expr(unary_expr &&) noexcept = default;

  unary_expr &operator=(const unary_expr &) noexcept = default;
  unary_expr &operator=(unary_expr &&) noexcept = default;

  ~unary_expr() = default;

  [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(_node); }

  [[nodiscard]] bool requires_grad() const {
    assert(_node);
    return _node->_input->requires_grad();
  }

  [[nodiscard]] bool has_retain_grad() const noexcept {
    assert(_node);
    return _node->_retain_grad;
  }

  void retain_grad() noexcept {
    assert(_node);
    _node->_retain_grad = true;
  }

  [[nodiscard]] Input &input() noexcept {
    assert(_node);
    return *_node->_input;
  }

  [[nodiscard]] const Input &input() const noexcept {
    assert(_node);
    return *_node->_input;
  }

  [[nodiscard]] std::shared_ptr<Input> input_node() const noexcept {
    assert(_node);
    return _node->_input;
  }

  [[nodiscard]] bool evaluated() const noexcept {
    return _node && _node->_evaluated;
  }

  [[nodiscard]] Output &value() noexcept {
    assert(evaluated());
    return *_node->_value;
  }

  [[nodiscard]] const Output &value() const noexcept {
    assert(evaluated());
    return *_node->_value;
  }

  [[nodiscard]] std::shared_ptr<Output> value_node() const noexcept {
    assert(_node);
    return _node->_value;
  }

  [[nodiscard]] Func &func() noexcept {
    assert(_node);
    return _node->func();
  }

  [[nodiscard]] const Func &func() const noexcept {
    assert(_node);
    return _node->func();
  }

  [[nodiscard]] auto grad() {
    assert(evaluated());
    return _node->_value->grad();
  }

  // Evaluate the expression. The result is cached in the shared node.
  [[maybe_unused]] Output eval() {
    assert(_node);

    if (_node->_evaluated)
      return *_node->_value;

    if constexpr (ten::is_unary_expr_v<Input> || ten::is_binary_expr_v<Input>) {
      if (!_node->_input->evaluated())
        _node->_input->eval();
    }

    auto input = ten::details::input_node(_node->_input);
    _node->func().call(input, _node->_value);

    _node->_evaluated = true;

    return *_node->_value;
  }
};

// Binary node
template <class X, class Y, class Output, class Func> struct binary_node {
  using left_type = X;
  using right_type = Y;
  using output_type = Output;
  using func_type = Func;

  bool _evaluated = false;
  bool _retain_grad = false;

  std::unique_ptr<Func> _func;

  std::shared_ptr<X> _left;
  std::shared_ptr<Y> _right;
  std::shared_ptr<Output> _value;

  [[nodiscard]] X &left() noexcept { return *_left; }

  [[nodiscard]] const X &left() const noexcept { return *_left; }

  [[nodiscard]] std::shared_ptr<X> left_node() const noexcept { return _left; }

  [[nodiscard]] Y &right() noexcept { return *_right; }

  [[nodiscard]] const Y &right() const noexcept { return *_right; }

  [[nodiscard]] std::shared_ptr<Y> right_node() const noexcept {
    return _right;
  }

  [[nodiscard]] Output &value() noexcept {
    assert(_value);
    return *_value;
  }

  [[nodiscard]] const Output &value() const noexcept {
    assert(_value);
    return *_value;
  }

  [[nodiscard]] std::shared_ptr<Output> value_node() const noexcept {
    return _value;
  }

  [[nodiscard]] Func &func() noexcept {
    assert(_func);
    return *_func;
  }

  [[nodiscard]] const Func &func() const noexcept {
    assert(_func);
    return *_func;
  }

  binary_node(X &left, Y &right, Func *function)
      : _func(function), _left(std::make_shared<X>(left)),
        _right(std::make_shared<Y>(right)) {}

  binary_node(const binary_node &) = delete;
  binary_node &operator=(const binary_node &) = delete;

  binary_node(binary_node &&) noexcept = default;
  binary_node &operator=(binary_node &&) noexcept = default;
};

// Binary expression
template <class X, class Y, class Output, class Func>
class binary_expr : public ten::expr {
public:
  using left_type = X;
  using right_type = Y;
  using output_type = Output;
  using func_type = Func;

  using node_type = binary_node<X, Y, Output, Func>;

  using value_type = typename output_type::value_type;
  using expr_type = binary_expr<X, Y, Output, Func>;

private:
  std::shared_ptr<node_type> _node;

public:
  binary_expr() = default;

  binary_expr(X &left, Y &right, Func *function)
      : _node(std::make_shared<node_type>(left, right, function)) {}

  binary_expr(const binary_expr &) noexcept = default;
  binary_expr(binary_expr &&) noexcept = default;

  binary_expr &operator=(const binary_expr &) noexcept = default;
  binary_expr &operator=(binary_expr &&) noexcept = default;

  ~binary_expr() = default;

  [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(_node); }

  [[nodiscard]] bool requires_left_grad() const {
    assert(_node);
    return _node->_left->requires_grad();
  }

  [[nodiscard]] bool requires_right_grad() const {
    assert(_node);
    return _node->_right->requires_grad();
  }

  [[nodiscard]] bool requires_grad() const {
    return requires_left_grad() || requires_right_grad();
  }

  void retain_grad() noexcept {
    assert(_node);
    _node->_retain_grad = true;
  }

  [[nodiscard]] bool has_retain_grad() const noexcept {
    assert(_node);
    return _node->_retain_grad;
  }

  [[nodiscard]] X &left() noexcept {
    assert(_node);
    return *_node->_left;
  }

  [[nodiscard]] const X &left() const noexcept {
    assert(_node);
    return *_node->_left;
  }

  [[nodiscard]] std::shared_ptr<X> left_node() const noexcept {
    assert(_node);
    return _node->_left;
  }

  [[nodiscard]] Y &right() noexcept {
    assert(_node);
    return *_node->_right;
  }

  [[nodiscard]] const Y &right() const noexcept {
    assert(_node);
    return *_node->_right;
  }

  [[nodiscard]] std::shared_ptr<Y> right_node() const noexcept {
    assert(_node);
    return _node->_right;
  }

  [[nodiscard]] bool evaluated() const noexcept {
    return _node && _node->_evaluated;
  }

  [[nodiscard]] Output &value() noexcept {
    assert(evaluated());
    return *_node->_value;
  }

  [[nodiscard]] const Output &value() const noexcept {
    assert(evaluated());
    return *_node->_value;
  }

  [[nodiscard]] std::shared_ptr<Output> value_node() const noexcept {
    assert(_node);
    return _node->_value;
  }

  [[nodiscard]] Func &func() noexcept {
    assert(_node);
    return _node->func();
  }

  [[nodiscard]] const Func &func() const noexcept {
    assert(_node);
    return _node->func();
  }

  [[nodiscard]] auto grad() {
    assert(evaluated());
    return _node->_value->grad();
  }

  // Evaluate both operands before invoking the binary operation.
  [[maybe_unused]] Output eval() {
    assert(_node);

    if (_node->_evaluated)
      return *_node->_value;

    if constexpr (ten::is_unary_expr_v<X> || ten::is_binary_expr_v<X>) {
      if (!_node->_left->evaluated())
        _node->_left->eval();
    }

    if constexpr (ten::is_unary_expr_v<Y> || ten::is_binary_expr_v<Y>) {
      if (!_node->_right->evaluated())
        _node->_right->eval();
    }

    auto left = ten::details::input_node(_node->_left);
    auto right = ten::details::input_node(_node->_right);

    _node->func().call(left, right, _node->_value);

    _node->_evaluated = true;

    return *_node->_value;
  }
};

} // namespace ten

#endif
