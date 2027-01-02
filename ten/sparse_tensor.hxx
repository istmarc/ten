#ifndef TEN_SPARSE_TENSOR_HXX
#define TEN_SPARSE_TENSOR_HXX

#include <ten/storage/sparse_storage.hxx>
#include <ten/types.hxx>

namespace ten {
////////////////////////////////////////////////////////////////////////////////
// Sparse tensor node

/// \class sparse_tensor_node
/// Sparse tensor node
template <typename T> class sparse_tensor_node {
public:
  using storage_type = sparse_storage<T>;

private:
  /// storage
  std::unique_ptr<storage_type> _storage = nullptr;

public:
  /// Construct a sparse_sparse_tensor_node from storage
  explicit sparse_tensor_node(std::unique_ptr<storage_type> &&st) noexcept
      : _storage(std::move(st)) {}

  /// Move constructor
  sparse_tensor_node(sparse_tensor_node &&) = default;

  /// Copy constructor
  sparse_tensor_node(const sparse_tensor_node &) = default;

  /// Assignment operator
  sparse_tensor_node &operator=(sparse_tensor_node &&) = default;

  // Assignement operator
  sparse_tensor_node &operator=(const sparse_tensor_node &node) {
    this->_storage = node._storage;
    return *this;
  }

  /// Get the size
  [[nodiscard]] std::size_t size() const { return _storage.get()->size(); }

  /// Get the storage
  [[nodiscard]] storage_type &storage() const { return *_storage.get(); }

  /// Overloading the [] operator
  [[nodiscard]] inline const T &operator[](std::size_t index) const noexcept {
    return (*_storage.get())[index];
  }

  /// Overloading the [] operator
  [[nodiscard]] inline T &operator[](std::size_t index) noexcept {
    return (*_storage.get())[index];
  }

  /// Set the value at index
  void set(std::size_t index, T value) { _storage->set(index, value); }
};

////////////////////////////////////////////////////////////////////////////////
// Sparse tensors

/// \class sparse_tensor
/// Sparse tensor
template <class T> class sparse_tensor final : public expr, public tensor_base {
public:
  using value_type = T;
  using node_type = sparse_tensor_node<T>;
  using storage_type = sparse_storage<T>;

private:
  /// Requires gradient
  bool _requires_grad = false;
  /// Storage format (must be coo, csc or csr)
  storage_format _format = storage_format::coo;
  /// Storage order
  storage_order _order = storage_order::col_major;
  /// Size
  std::size_t _size = 0;
  /// Shape
  std::vector<std::size_t> _shape = {};
  /// Strides
  std::vector<std::size_t> _stride = {};
  /// Shared pointer to the node
  std::shared_ptr<node_type> _node = nullptr;
  /// Gradient information
  std::shared_ptr<node_type> _grad = nullptr;

private:
  /// Returns the value at the indices
  [[nodiscard]] inline T &at(size_type index, auto... tail) noexcept {
    constexpr std::size_t tail_size = sizeof...(tail);
    if constexpr (tail_size == 0) {
      return (*_node.get())[index];
    }
    std::vector<std::size_t> indices = {index,
                                        static_cast<std::size_t>(tail)...};
    std::size_t idx = details::linear_index(_stride, indices);
    return (*_node.get())[idx];
  }

  /// Returns the value at the indices
  [[nodiscard]] inline const T &at(size_type index,
                                   auto... tail) const noexcept {
    constexpr std::size_t tail_size = sizeof...(tail);
    if constexpr (tail_size == 0) {
      return (*_node.get())[index];
    }
    std::vector<std::size_t> indices = {index,
                                        static_cast<std::size_t>(tail)...};
    std::size_t idx = details::linear_index(_stride, indices);
    return (*_node.get())[idx];
  }

public:
  // Constructor for sparse tensor
  explicit sparse_tensor(
      const std::vector<std::size_t> &dims,
      const storage_format format = storage_format::coo,
      const bool requires_grad = false,
      const storage_order order = storage_order::col_major) noexcept
      : _requires_grad(requires_grad), _format(format), _order(order),
        _shape(dims), _stride(details::compute_strides(dims, order)) {
    _size = details::compute_size(_shape);
    // node
    auto storage = std::make_unique<storage_type>(_size);
    _node = std::make_shared<node_type>(std::move(storage));
    // gradient
    if (requires_grad) {
      auto st = std::make_unique<storage_type>(_size);
      _grad = std::make_shared<node_type>(std::move(st));
    }
  }
  explicit sparse_tensor(
      std::initializer_list<size_t> &&dims,
      const storage_format format = storage_format::coo,
      const bool requires_grad = false,
      const storage_order order = storage_order::col_major) noexcept
      : _requires_grad(requires_grad), _format(format), _order(order),
        _shape(std::move(dims)),
        _stride(details::compute_strides(_shape, order)) {
    _size = details::compute_size(_shape);
    // node
    auto storage = std::make_unique<storage_type>(_size);
    _node = std::make_shared<node_type>(std::move(storage));
    // gradient
    if (requires_grad) {
      auto st = std::make_unique<storage_type>(_size);
      _grad = std::make_shared<node_type>(std::move(st));
    }
  }

  /// Set the value
  void set(const std::vector<std::size_t> &index, T value) {
    std::size_t idx = details::linear_index(_stride, index);
    _node->set(idx, value);
  }
  /*
  void set(std::initializer_list<std::size_t>&& index, T value) {
    const std::vector<std::size_t> idx(std::move(index));
    set(idx, value);
  }*/

  /// COO ({{{0, 0}, 1.}, {{1,1}, 2.}})
  static sparse_tensor
  coo(const std::vector<std::size_t> &dims,
      const std::vector<std::tuple<std::vector<std::size_t>, T>> &values,
      const bool requires_grad = false,
      const storage_order order = storage_order::col_major) noexcept {
    const std::size_t r = std::get<0>(values[0]).size();
    for (std::size_t i = 1; i < values.size(); i++) {
      if (std::get<0>(values[i]).size() != r) {
        std::cerr << "COO Sparse tensor, error different indices rank.\n";
      }
    }
    sparse_tensor x(dims, storage_format::coo, requires_grad, order);
    for (std::size_t i = 0; i < values.size(); i++) {
      x.set(std::get<0>(values[i]), std::get<1>(values[i]));
    }
    return x;
  }

  // TODO DOK
  // TODO csc
  // TODO csr

  /// Copy constructor
  sparse_tensor(const sparse_tensor &t) {
    _requires_grad = t._requires_grad;
    _format = t._format;
    _order = t._order;
    _size = t._size;
    _shape = t._shape;
    _stride = t._stride;
    _node = t._node;
    _grad = t._grad;
  }

  /// Move constructor
  sparse_tensor(sparse_tensor &&t) {
    _requires_grad = std::move(t._requires_grad);
    _format = std::move(t._format);
    _order = std::move(t._order);
    _size = std::move(t._size);
    _shape = std::move(t._shape);
    _stride = std::move(t._stride);
    _node = std::move(t._node);
    _grad = std::move(t._grad);
  }

  /// Assignment operator
  sparse_tensor &operator=(const sparse_tensor &t) {
    _requires_grad = t._requires_grad;
    _format = t._format;
    _order = t._order;
    _size = t._size;
    _shape = t._shape;
    _stride = t._stride;
    _node = t._node;
    _grad = t._grad;
    return *this;
  }

  /// Assignment operator
  sparse_tensor &operator=(sparse_tensor &&t) {
    _requires_grad = std::move(t._requires_grad);
    _format = std::move(t._format);
    _order = std::move(t._order);
    _size = std::move(t._size);
    _shape = std::move(t._shape);
    _stride = std::move(t._stride);
    _node = std::move(t._node);
    _grad = std::move(t._grad);
    return *this;
  }

  /// Get the rank
  [[nodiscard]] inline std::size_t rank() const { return _shape.size(); }

  /// Get the dimension at index
  [[nodiscard]] inline std::size_t dim(std::size_t index) const {
    return _shape[index];
  }

  /// Returns the shape
  [[nodiscard]] inline const std::vector<std::size_t> &shape() const {
    return _shape;
  }

  /// Returns the strides
  [[nodiscard]] inline const std::vector<std::size_t> &strides() const {
    return _stride;
  }

  /// Returns the size
  [[nodiscard]] inline std::size_t size() const { return _size; }

  /// Get the storage format
  [[nodiscard]] inline storage_format format() const { return _format; }

  /// Get the storage order
  [[nodiscard]] inline ten::storage_order storage_order() const {
    return _order;
  }

  /// Is sparse
  [[nodiscard]] constexpr bool is_sparse() const { return true; }

  /// Return whether the tensor is sparse coo
  [[nodiscard]] bool is_sparse_coo() const {
    return _format == ::ten::storage_format::coo;
  }

  /// Return whether the tensor is sparse csc
  [[nodiscard]] bool is_sparse_csc() const {
    return _format == ::ten::storage_format::csc;
  }

  /// Return whether the tensor is sparse csr
  [[nodiscard]] bool is_sparse_csr() const {
    return _format == ::ten::storage_format::csr;
  }

  // Returns the shared ptr to the node
  [[nodiscard]] std::shared_ptr<node_type> node() const { return _node; }

  /// Returns the storage
  [[nodiscard]] storage_type &storage() const { return _node.get()->storage(); }

  /// Overloading the [] operator
  [[nodiscard]] inline const T &operator[](size_type index) const noexcept {
    return (*_node.get())[index];
  }

  /// TODO Overloading the [] operator
  /*[[nodiscard]] inline T& operator[](size_type index) noexcept {
    return (*_node.get())[index];
  }*/

  /// Overloading the () operator
  [[nodiscard]] inline const T &operator()(auto... index) const noexcept {
    return at(index...);
  }

  /// TODO Overloading the () operator
  /*[[nodiscard]] inline T& operator()(auto... index) noexcept {
    return at(index...);
  }*/
};
} // namespace ten

#endif
