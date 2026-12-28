#ifndef TEN_UTILS_HXX
#define TEN_UTILS_HXX

#include <ten/datetime.hxx>
#include <ten/types.hxx>

#include <complex>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace ten {
template <class> std::string to_string();

template <> std::string to_string<bool>() { return "bool"; }

template <> std::string to_string<float>() { return "float32"; }

template <> std::string to_string<double>() { return "float64"; }

template <> std::string to_string<int32_t>() { return "int32"; }

template <> std::string to_string<uint32_t>() { return "uint32"; }

template <> std::string to_string<int64_t>() { return "int64"; }

template <> std::string to_string<uint64_t>() { return "uint64"; }

template <> std::string to_string<std::complex<float>>() {
  return "complex<float32>";
}

template <> std::string to_string<std::complex<double>>() {
  return "complex<float64>";
}

template <> std::string to_string<std::string>() { return "string"; }

template <> std::string to_string<ten::date>() { return "date"; }

template <class> ten::data_type to_data_type();

template <> ten::data_type to_data_type<bool>() {
  return ten::data_type::boolean;
}
template <> ten::data_type to_data_type<float>() {
  return ten::data_type::float32;
}
template <> ten::data_type to_data_type<double>() {
  return ten::data_type::float64;
}
template <> ten::data_type to_data_type<int32_t>() {
  return ten::data_type::int32;
}
template <> ten::data_type to_data_type<int64_t>() {
  return ten::data_type::int64;
}
template <> ten::data_type to_data_type<uint32_t>() {
  return ten::data_type::uint32;
}
template <> ten::data_type to_data_type<uint64_t>() {
  return ten::data_type::uint64;
}
template <> ten::data_type to_data_type<std::complex<float>>() {
  return ten::data_type::complexfloat32;
}
template <> ten::data_type to_data_type<std::complex<double>>() {
  return ten::data_type::complexfloat64;
}
template <> ten::data_type to_data_type<std::string>() {
  return ten::data_type::string;
}
template <> ten::data_type to_data_type<ten::date>() {
  return ten::data_type::date;
}

inline std::ostream &operator<<(std::ostream &os, const data_type d) {
  switch (d) {
  case data_type::boolean:
    os << "bool";
    break;
  case data_type::float32:
    os << "float32";
    break;
  case data_type::float64:
    os << "float64";
    break;
  case data_type::int32:
    os << "int32";
    break;
  case data_type::int64:
    os << "int64";
    break;
  case data_type::uint32:
    os << "uint32";
    break;
  case data_type::uint64:
    os << "uint64";
    break;
  case data_type::complexfloat32:
    os << "std::complex<float32>";
    break;
  case data_type::complexfloat64:
    os << "std::complex<float64>";
    break;
  case data_type::string:
    os << "std::string";
    break;
  case data_type::date:
    os << "ten::date";
    break;
  }
  return os;
}

inline std::ostream &operator<<(std::ostream &os, const storage_format format) {
  switch (format) {
  case storage_format::dense:
    os << "dense";
    break;
  case storage_format::coo:
    os << "coo";
    break;
  case storage_format::csc:
    os << "csc";
    break;
  case storage_format::csr:
    os << "csr";
    break;
  default:
    os << "other format";
    break;
  }
  return os;
}

} // namespace ten

namespace ten::details {
/// \fn linear_index
/// Compute the linear index from the stride and the indices
[[nodiscard]] inline ::ten::size_type
linear_index(const std::vector<std::size_t> &strides,
             const std::vector<std::size_t> &indices) {
  ::ten::size_type index = 0;
  for (::ten::size_type i = 0; i < strides.size(); i++)
    index += indices[i] * strides[i];
  return index;
}

/// Compute the strides
[[nodiscard]] auto compute_strides(const std::vector<std::size_t> &dims,
                                   ten::storage_order order) {
  const size_type n = dims.size();
  std::vector<size_type> strides(n);
  if (order == storage_order::row_major) {
    strides[n - 1] = 1;
    for (size_type i = n - 1; i > 0; i--) {
      strides[i - 1] = dims[i] * strides[i];
    }
  } else if (order == storage_order::col_major) {
    strides[0] = 1;
    for (size_type i = 1; i < n; i++)
      strides[i] = dims[i - 1] * strides[i - 1];
  }
  return strides;
}

/// Compute the size from shape
[[nodiscard]] size_type compute_size(const std::vector<std::size_t> &dims) {
  size_type size = 1;
  for (std::size_t i = 0; i < dims.size(); i++) {
    size *= dims[i];
  }
  return size;
}

// Test if two shapes are equal
[[nodiscard]] bool same_shape(const std::vector<std::size_t> &a,
                              const std::vector<std::size_t> &b) {
  if (a.size() != b.size()) {
    return false;
  } else {
    bool same = true;
    for (std::size_t i = 0; i < a.size(); i++) {
      if (a[i] != b[i]) {
        same = false;
        break;
      }
    }
    return same;
  }
}

/// Compute the broadcasted shape of two input shapes
[[nodiscard]] inline std::vector<std::size_t>
broadcast_shape(const std::vector<std::size_t> &a,
                const std::vector<std::size_t> &b) {
  const size_type rank = std::max(a.size(), b.size());

  std::vector<std::size_t> result(rank, 1);

  const size_type a_offset = rank - a.size();
  const size_type b_offset = rank - b.size();

  for (size_type axis = 0; axis < rank; ++axis) {
    const std::size_t a_dim = axis < a_offset ? 1 : a[axis - a_offset];

    const std::size_t b_dim = axis < b_offset ? 1 : b[axis - b_offset];

    if (a_dim == b_dim) {
      result[axis] = a_dim;
    } else if (a_dim == 1) {
      result[axis] = b_dim;
    } else if (b_dim == 1) {
      result[axis] = a_dim;
    } else {
      return {};
    }
  }

  return result;
}

} // namespace ten::details

#endif
