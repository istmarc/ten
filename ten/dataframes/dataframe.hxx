#ifndef TEN_DATAFRAMES_DATAFRAME_HXX
#define TEN_DATAFRAMES_DATAFRAME_HXX

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <ten/tensor>

namespace ten {

// Cell types
using cell_type =
    std::variant<bool, int32_t, uint32_t, int64_t, uint64_t, float, double,
                 std::complex<float>, std::complex<double>, std::string>;

// Type deduction
namespace dataframe_detail {

template <typename T> constexpr data_type type_of() {
  using U = std::remove_cvref_t<T>;

  if constexpr (std::is_same_v<U, bool>)
    return data_type::boolean;
  else if constexpr (std::is_same_v<U, int32_t>)
    return data_type::int32;
  else if constexpr (std::is_same_v<U, uint32_t>)
    return data_type::uint32;
  else if constexpr (std::is_same_v<U, int64_t>)
    return data_type::int64;
  else if constexpr (std::is_same_v<U, uint64_t>)
    return data_type::uint64;
  else if constexpr (std::is_same_v<U, float>)
    return data_type::float32;
  else if constexpr (std::is_same_v<U, double>)
    return data_type::float64;
  else if constexpr (std::is_same_v<U, std::complex<float>>)
    return data_type::complexfloat32;
  else if constexpr (std::is_same_v<U, std::complex<double>>)
    return data_type::complexfloat64;
  else
    return data_type::string;
}

inline std::string to_string(const cell_type &value) {
  return std::visit(
      [](const auto &x) -> std::string {
        using T = std::remove_cvref_t<decltype(x)>;

        if constexpr (std::is_same_v<T, std::string>) {
          return x;
        } else if constexpr (std::is_same_v<T, std::complex<float>> ||
                             std::is_same_v<T, std::complex<double>>) {
          return "(" + std::to_string(x.real()) + (x.imag() < 0 ? "" : "+") +
                 std::to_string(x.imag()) + "i)";
        } else {
          return std::to_string(x);
        }
      },
      value);
}

inline std::string center_string(const std::string &value, std::size_t width) {
  if (value.size() >= width)
    return value;
  const std::size_t padding = width - value.size();
  const std::size_t left = padding / 2;
  const std::size_t right = padding - left;
  return std::string(left, ' ') + value + std::string(right, ' ');
}

} // namespace dataframe_detail

// Data frame node
struct dataframe_node {

  using column_type = ten::tensor<cell_type>;
  using column_ptr = std::shared_ptr<column_type>;

  std::size_t _rows = 0;
  std::size_t _cols = 0;

  data_type _indices_type = data_type::uint64;

  std::vector<cell_type> _indices;
  std::vector<std::string> _names;
  std::vector<data_type> _types;

  // Column name -> tensor storing column values.
  std::map<std::string, column_ptr> _data;

  [[nodiscard]]
  std::size_t rows() const noexcept {
    return _rows;
  }

  [[nodiscard]]
  std::size_t cols() const noexcept {
    return _cols;
  }

  [[nodiscard]]
  bool has_column_name(const std::string &name) const {
    return _data.find(name) != _data.end();
  }

  [[nodiscard]]
  long index_from_name(const std::string &name) const {
    for (std::size_t i = 0; i < _names.size(); ++i) {
      if (_names[i] == name)
        return static_cast<long>(i);
    }
    return -1;
  }

  [[nodiscard]]
  std::string column_name(std::size_t index) const {
    if (index >= _names.size())
      return {};
    return _names[index];
  }

  [[nodiscard]]
  std::vector<std::size_t>
  column_indices(const std::vector<std::string> &names) const {
    std::vector<std::size_t> result;
    result.reserve(names.size());
    for (const auto &name : names) {
      const long index = index_from_name(name);
      if (index >= 0)
        result.push_back(static_cast<std::size_t>(index));
    }
    return result;
  }

  [[nodiscard]]
  std::vector<std::string>
  column_names(const std::vector<std::size_t> &indices) const {
    std::vector<std::string> result;
    result.reserve(indices.size());
    for (const auto index : indices) {
      if (index < _names.size())
        result.push_back(_names[index]);
    }
    return result;
  }

  [[nodiscard]]
  data_type type(std::size_t index) const {
    if (index >= _types.size())
      return data_type::uint64;
    return _types[index];
  }

  [[nodiscard]]
  cell_type index(std::size_t row) const {
    if (row >= _indices.size())
      return uint64_t{0};
    return _indices[row];
  }

  [[nodiscard]]
  bool valid_row(std::size_t row) const noexcept {
    return row < _rows;
  }

  [[nodiscard]]
  bool valid_column(std::size_t col) const noexcept {
    return col < _cols;
  }

  [[nodiscard]]
  column_ptr column(const std::string &name) const {
    const auto it = _data.find(name);
    if (it == _data.end())
      return nullptr;
    return it->second;
  }

  [[nodiscard]]
  column_ptr column(std::size_t index) const {
    if (!valid_column(index))
      return nullptr;
    return column(_names[index]);
  }

  cell_type &at(const std::string &name, std::size_t row) {
    static cell_type invalid_value{uint64_t{0}};
    auto ptr = column(name);
    if (!ptr || row >= _rows)
      return invalid_value;
    return (*ptr)[row];
  }

  const cell_type &at(const std::string &name, std::size_t row) const {
    static const cell_type invalid_value{uint64_t{0}};
    auto ptr = column(name);
    if (!ptr || row >= _rows)
      return invalid_value;
    return (*ptr)[row];
  }

  cell_type &at(std::size_t row, std::size_t col) {
    if (!valid_column(col)) {
      static cell_type invalid_value{uint64_t{0}};
      return invalid_value;
    }
    return at(_names[col], row);
  }

  const cell_type &at(std::size_t row, std::size_t col) const {
    if (!valid_column(col)) {
      static const cell_type invalid_value{uint64_t{0}};
      return invalid_value;
    }
    return at(_names[col], row);
  }

  // Rename columns atomically. Invalid names leave the node unchanged.
  bool set_names(const std::vector<std::string> &names) {
    if (names.size() != _cols)
      return false;
    std::map<std::string, column_ptr> renamed;
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (names[i].empty() || renamed.contains(names[i]))
        return false;
      renamed.emplace(names[i], _data.at(_names[i]));
    }
    _names = names;
    _data = std::move(renamed);
    return true;
  }

  void remove_column(std::size_t index) {
    if (!valid_column(index))
      return;
    _data.erase(_names[index]);
    _names.erase(_names.begin() + index);
    _types.erase(_types.begin() + index);
    --_cols;
    if (_cols == 0) {
      _rows = 0;
      _indices.clear();
    }
  }

  bool set_indices(const std::vector<cell_type> &indices) {
    if (indices.size() != _rows)
      return false;
    _indices = indices;
    return true;
  }
};

// Data frame view
class dataframe_view {

private:
  std::shared_ptr<dataframe_node> _node;

  std::vector<std::size_t> _row_indices;
  std::vector<std::string> _col_names;
  std::vector<data_type> _types;

public:
  dataframe_view() = default;

  dataframe_view(std::shared_ptr<dataframe_node> node,
                 const std::vector<std::size_t> &row_indices,
                 const std::vector<std::string> &col_names)
      : _node(std::move(node)) {

    if (!_node)
      return;

    for (const auto row : row_indices) {
      if (_node->valid_row(row))
        _row_indices.push_back(row);
    }

    for (const auto &name : col_names) {
      const long index = _node->index_from_name(name);

      if (index < 0)
        continue;

      _col_names.push_back(name);
      _types.push_back(_node->type(static_cast<std::size_t>(index)));
    }
  }

  [[nodiscard]]
  std::size_t rows() const noexcept {
    return _row_indices.size();
  }

  [[nodiscard]]
  std::size_t cols() const noexcept {
    return _col_names.size();
  }

  [[nodiscard]]
  bool empty() const noexcept {
    return !_node || _row_indices.empty() || _col_names.empty();
  }

  [[nodiscard]]
  std::vector<std::string> names() const {
    return _col_names;
  }

  [[nodiscard]]
  const std::vector<std::size_t> &row_indices() const noexcept {
    return _row_indices;
  }

  [[nodiscard]]
  cell_type operator()(std::size_t row, std::size_t col) const {
    if (!_node || row >= rows() || col >= cols())
      return uint64_t{0};

    return _node->at(
        _row_indices[row],
        static_cast<std::size_t>(_node->index_from_name(_col_names[col])));
  }

  // Assign a scalar value to the selected cells.
  template <typename T> dataframe_view &operator=(const T &value) {
    if (!_node)
      return *this;

    const cell_type cell = value;

    for (const auto &name : _col_names) {
      for (const auto row : _row_indices)
        _node->at(name, row) = cell;
    }

    return *this;
  }

  // Assign a tensor to every selected column.
  template <typename T>
  dataframe_view &operator=(const ten::tensor<T> &values) {
    if (!_node || values.size() != rows())
      return *this;

    for (const auto &name : _col_names) {
      for (std::size_t i = 0; i < rows(); ++i)
        _node->at(name, _row_indices[i]) = cell_type(values[i]);
    }

    return *this;
  }

  // Assign a std::vector to every selected column.
  template <typename T>
  dataframe_view &operator=(const std::vector<T> &values) {
    if (!_node || values.size() != rows())
      return *this;

    for (const auto &name : _col_names) {
      for (std::size_t i = 0; i < rows(); ++i)
        _node->at(name, _row_indices[i]) = cell_type(values[i]);
    }

    return *this;
  }

  friend std::ostream &operator<<(std::ostream &os, const dataframe_view &df);
};

// Data frame formatting
namespace dataframe_detail {
template <typename DataFrame>
inline std::ostream &print_dataframe(std::ostream &os, const DataFrame &df,
                                     const std::string &label) {
  const std::size_t rows = df.rows();
  const std::size_t cols = df.cols();

  os << label << "[" << rows << "x" << cols << "]\n";

  if (cols == 0)
    return os;

  const auto names = df.names();

  std::vector<std::size_t> widths(cols, 0);

  for (std::size_t col = 0; col < cols; ++col)
    widths[col] = names[col].size();

  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t col = 0; col < cols; ++col) {
      const std::string value = dataframe_detail::to_string(df(row, col));

      widths[col] = std::max(widths[col], value.size());
    }
  }

  const auto print_separator = [&]() {
    os << "+";

    for (std::size_t col = 0; col < cols; ++col) {
      os << std::string(widths[col] + 2, '-');
      os << "+";
    }

    os << "\n";
  };

  print_separator();

  os << "|";

  for (std::size_t col = 0; col < cols; ++col) {
    os << " " << dataframe_detail::center_string(names[col], widths[col])
       << " |";
  }

  os << "\n";

  print_separator();

  for (std::size_t row = 0; row < rows; ++row) {
    os << "|";

    for (std::size_t col = 0; col < cols; ++col) {
      const std::string value = dataframe_detail::to_string(df(row, col));

      os << " " << dataframe_detail::center_string(value, widths[col]) << " |";
    }

    os << "\n";
  }

  print_separator();

  return os;
}

} // namespace dataframe_detail

// Data frame
class dataframe {

public:
  using column_type = ten::tensor<cell_type>;
  using vector_type = std::vector<cell_type>;

private:
  std::shared_ptr<dataframe_node> _node;

  void ensure_node() {
    if (!_node)
      _node = std::make_shared<dataframe_node>();
  }

  template <typename T, typename Container>
  bool add_column_impl(const std::string &name, const Container &values) {
    if (name.empty())
      return false;

    ensure_node();

    if (_node->has_column_name(name))
      return false;

    const std::size_t size = values.size();

    if (_node->_cols != 0 && size != _node->_rows)
      return false;

    column_type column({size});

    for (std::size_t i = 0; i < size; ++i)
      column[i] = cell_type(values[i]);

    auto ptr = std::make_shared<column_type>(std::move(column));

    if (_node->_cols == 0) {
      _node->_rows = size;
      _node->_indices.resize(size);

      for (std::size_t i = 0; i < size; ++i)
        _node->_indices[i] = static_cast<uint64_t>(i);
    }

    _node->_names.push_back(name);
    _node->_types.push_back(dataframe_detail::type_of<T>());
    _node->_data.emplace(name, std::move(ptr));
    ++_node->_cols;

    return true;
  }

public:
  dataframe() = default;

  explicit dataframe(const std::vector<std::string> &names) {
    if (!names.empty())
      set_names(names);
  }

  [[nodiscard]]
  bool empty() const noexcept {
    return !_node || _node->_cols == 0;
  }

  [[nodiscard]]
  std::size_t rows() const noexcept {
    return _node ? _node->_rows : 0;
  }

  [[nodiscard]]
  std::size_t cols() const noexcept {
    return _node ? _node->_cols : 0;
  }

  [[nodiscard]]
  data_type indices_type() const noexcept {
    return _node ? _node->_indices_type : data_type::uint64;
  }

  [[nodiscard]]
  cell_type index(std::size_t row) const {
    if (!_node)
      return uint64_t{0};

    return _node->index(row);
  }

  [[nodiscard]]
  std::vector<cell_type> indices() const {
    return _node ? _node->_indices : std::vector<cell_type>{};
  }

  // Set custom row indices.
  bool set_index(const std::vector<cell_type> &indices) {
    if (!_node || indices.size() != _node->_rows)
      return false;
    return _node->set_indices(indices);
  }

  // Set sequential row indices starting at a specified value.
  bool set_index(int64_t start = 0) {
    if (!_node)
      return false;
    std::vector<cell_type> indices;
    indices.reserve(_node->_rows);
    for (std::size_t i = 0; i < _node->_rows; ++i)
      indices.emplace_back(start + static_cast<int64_t>(i));
    return _node->set_indices(indices);
  }

  [[nodiscard]]
  std::vector<std::string> names() const {
    return _node ? _node->_names : std::vector<std::string>{};
  }

  [[nodiscard]]
  data_type type(std::size_t index) const {
    if (!_node)
      return data_type::uint64;

    return _node->type(index);
  }

  [[nodiscard]]
  bool has_column_name(const std::string &name) const {
    return _node && _node->has_column_name(name);
  }

  [[nodiscard]]
  long index_from_name(const std::string &name) const {
    return _node ? _node->index_from_name(name) : -1;
  }

  // Adding columns
  template <typename T>
  bool add_col(const std::string &name, const ten::tensor<T> &values) {
    return add_column_impl<T>(name, values);
  }

  template <typename T>
  bool add_col(const std::string &name, const std::vector<T> &values) {
    return add_column_impl<T>(name, values);
  }

  bool add_col(const std::string &name, data_type type,
               const std::vector<cell_type> &values) {
    if (name.empty())
      return false;

    ensure_node();

    if (_node->has_column_name(name))
      return false;

    if (_node->_cols != 0 && values.size() != _node->_rows)
      return false;

    column_type column({values.size()});

    for (std::size_t i = 0; i < values.size(); ++i)
      column[i] = values[i];

    auto ptr = std::make_shared<column_type>(std::move(column));

    if (_node->_cols == 0) {
      _node->_rows = values.size();
      _node->_indices.resize(values.size());

      for (std::size_t i = 0; i < values.size(); ++i)
        _node->_indices[i] = static_cast<uint64_t>(i);
    }

    _node->_names.push_back(name);
    _node->_types.push_back(type);
    _node->_data.emplace(name, std::move(ptr));
    ++_node->_cols;

    return true;
  }

  // Renaming columns
  bool set_names(const std::vector<std::string> &names) {
    if (!_node)
      return names.empty();
    return _node->set_names(names);
  }

  // Removing columns
  void remove(const std::string &name) {
    if (!_node)
      return;
    const long index = _node->index_from_name(name);
    if (index < 0)
      return;
    _node->remove_column(static_cast<std::size_t>(index));
  }

  void remove(std::size_t index) {
    if (!_node)
      return;
    _node->remove_column(index);
  }

  // Accessing columns
  [[nodiscard]]
  column_type *column(const std::string &name) {
    if (!_node)
      return nullptr;
    auto ptr = _node->column(name);
    return ptr.get();
  }

  [[nodiscard]]
  const column_type *column(const std::string &name) const {
    if (!_node)
      return nullptr;
    auto ptr = _node->column(name);
    return ptr.get();
  }

  // Selecting rows and columns
  dataframe_view select(const std::vector<std::size_t> &row_indices,
                        const std::vector<std::string> &names) {
    return dataframe_view(_node, row_indices, names);
  }

  dataframe_view select(const std::vector<std::size_t> &row_indices,
                        const std::vector<std::size_t> &col_indices) {
    if (!_node)
      return {};
    return dataframe_view(_node, row_indices, _node->column_names(col_indices));
  }

  dataframe_view select(const ten::seq &row_seq,
                        const std::vector<std::string> &names) {
    std::vector<std::size_t> rows;
    const std::size_t start = row_seq._start;
    const std::size_t end = std::min(row_seq._end, this->rows());
    for (std::size_t i = start; i < end; ++i)
      rows.push_back(i);
    return select(rows, names);
  }

  dataframe_view select(const ten::seq &row_seq,
                        const std::vector<std::size_t> &col_indices) {
    std::vector<std::size_t> rows;
    const std::size_t start = row_seq._start;
    const std::size_t end = std::min(row_seq._end, this->rows());
    for (std::size_t i = start; i < end; ++i)
      rows.push_back(i);
    return select(rows, col_indices);
  }

  dataframe_view operator[](const std::vector<std::string> &names) {
    std::vector<std::size_t> rows(this->rows());
    for (std::size_t i = 0; i < rows.size(); ++i)
      rows[i] = i;
    return select(rows, names);
  }

  dataframe_view operator[](const std::vector<std::size_t> &col_indices) {
    std::vector<std::size_t> rows(this->rows());
    for (std::size_t i = 0; i < rows.size(); ++i)
      rows[i] = i;
    return select(rows, col_indices);
  }

  dataframe_view operator[](const ten::seq &col_seq) {
    std::vector<std::size_t> rows(this->rows());
    std::vector<std::size_t> columns;
    for (std::size_t i = 0; i < rows.size(); ++i)
      rows[i] = i;
    const std::size_t end = std::min(col_seq._end, cols());
    for (std::size_t i = col_seq._start; i < end; ++i)
      columns.push_back(i);
    return select(rows, columns);
  }

  // Element access
  [[nodiscard]]
  cell_type operator()(std::size_t row, std::size_t col) const {
    if (!_node)
      return uint64_t{0};
    return _node->at(row, col);
  }

  // Stream output
  friend std::ostream &operator<<(std::ostream &os, const dataframe &df);

  friend std::ostream &operator<<(std::ostream &os, const dataframe_view &df);
};

// Stream operators
inline std::ostream &operator<<(std::ostream &os, const dataframe &df) {
  if (df.empty()) {
    os << "dataframe[0x0]\n";
    return os;
  }

  struct accessor {
    const dataframe &df;

    std::size_t rows() const { return df.rows(); }
    std::size_t cols() const { return df.cols(); }

    std::vector<std::string> names() const { return df.names(); }

    cell_type operator()(std::size_t row, std::size_t col) const {
      return df(row, col);
    }
  };

  return dataframe_detail::print_dataframe(os, accessor{df}, "dataframe");
}

inline std::ostream &operator<<(std::ostream &os, const dataframe_view &df) {
  if (df.empty()) {
    os << "dataframe_view[0x0]\n";
    return os;
  }

  struct accessor {
    const dataframe_view &df;

    std::size_t rows() const { return df.rows(); }
    std::size_t cols() const { return df.cols(); }

    std::vector<std::string> names() const { return df.names(); }

    cell_type operator()(std::size_t row, std::size_t col) const {
      return df(row, col);
    }
  };

  return dataframe_detail::print_dataframe(os, accessor{df}, "dataframe_view");
}

} // namespace ten

#endif
