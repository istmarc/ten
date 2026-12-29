#ifndef TENSEUR_IOS_TENSOR
#define TENSEUR_IOS_TENSOR

#include <iostream>
#include <ten/types.hxx>
#include <ten/utils.hxx>

namespace ten {

/// Overload for scalar
template <typename T>
std::ostream &operator<<(std::ostream &os, const ::ten::scalar<T> &s) {
  os << s.value();
  return os;
}

/// Print shape
static void print_shape(std::ostream &os,
                        const std::vector<std::size_t> &dims) {
  os << dims[0];
  for (std::size_t i = 1; i < dims.size(); i++) {
    os << "x" << dims[i];
  }
}

// Recursively print a tensor
template <class T>
static void print_tensor_recursive(std::ostream &os, const tensor<T> &t,
                                   std::vector<std::size_t> &indices,
                                   const std::size_t axis) {

  if (axis == t.rank()) {
    os << t[indices];
    return;
  }

  os << "[";

  const std::size_t dim_size = t.dim(axis);
  for (std::size_t i = 0; i < dim_size; ++i) {
    if (i != 0) {
      if (axis == t.rank() - 2) {
        os << ",\n" << std::string(axis + 1, ' ');
      } else if (axis == t.rank() - 3) {
        os << ",\n" << std::string(axis + 1, ' ');
      } else {
        os << ", ";
      }
    }
    indices[axis] = i;
    print_tensor_recursive(os, t, indices, axis + 1);
  }

  os << "]";
}

/// Overload << operator for tensor
template <class T>
std::ostream &operator<<(std::ostream &os, const tensor<T> &t) {
  const size_t rank = t.rank();
  if (rank == 1) {
    std::size_t size = t.size();
    os << "tensor<" << ::ten::to_string<T>() << ",";
    os << size;
    os << ">";
    if (t.storage_order() == ten::storage_order::col_major) {
      if (size <= 10) {
        for (std::size_t i = 0; i < t.size(); i++) {
          os << "\n" << t[i];
        }
      } else {
        for (std::size_t i = 0; i < 5; i++) {
          os << "\n" << t[i];
        }
        os << "\n⋮";
        for (std::size_t i = t.size() - 5; i < t.size(); i++) {
          os << "\n" << t[i];
        }
      }
    } else { // row_major
      if (size <= 10) {
        os << "\n" << t[0];
        for (std::size_t i = 1; i < t.size(); i++) {
          os << " " << t[i];
        }
      } else {
        os << "\n" << t[0];
        for (std::size_t i = 1; i < 5; i++) {
          os << " " << t[i];
        }
        os << " ...";
        for (std::size_t i = t.size() - 5; i < t.size(); i++) {
          os << " " << t[i];
        }
      }
    }
  } else if (rank == 2) {
    os << "tensor<" << ::ten::to_string<T>() << ",";
    print_shape(os, t.shape());
    os << ">";
    std::size_t m = t.dim(0);
    std::size_t n = t.dim(1);
    for (std::size_t i = 0; i < m; i++) {
      os << "\n";
      os << t(i, 0);
      for (std::size_t j = 1; j < n; j++) {
        os << "   " << t(i, j);
      }
    }
  } else {
    os << "tensor<" << ::ten::to_string<T>() << ",";
    print_shape(os, t.shape());
    os << ">\n";

    std::vector<std::size_t> indices(rank, 0);
    print_tensor_recursive(os, t, indices, 0);
  }
  return os;
}

/// Overload << operator for diagonal matrix
template <class T>
std::ostream &operator<<(std::ostream &os, const diagonal<T> &t) {
  os << "diagonal<" << ::ten::to_string<T>() << ",";
  print_shape(os, t.shape());
  os << ">\n";
  std::size_t size = t.size();
  if (size <= 10) {
    for (std::size_t i = 0; i < t.size(); i++) {
      os << "\n" << t[i];
    }
  } else {
    for (std::size_t i = 0; i < 5; i++) {
      os << "\n" << t[i];
    }
    os << "\n⋮";
    for (std::size_t i = t.size() - 5; i < t.size(); i++) {
      os << "\n" << t[i];
    }
  }
  return os;
}

/// Overload << operator for column
template <class T>
std::ostream &operator<<(std::ostream &os, const column<T> &t) {
  os << "column<" << ::ten::to_string<T>() << "," << t.size() << ">";
  size_type size = t.size();
  if (size <= 10) {
    for (size_type i = 0; i < t.size(); i++) {
      os << "\n" << t[i];
    }
  } else {
    for (size_type i = 0; i < 5; i++) {
      os << "\n" << t[i];
    }
    os << "\n⋮";
    for (size_type i = t.size() - 5; i < t.size(); i++) {
      os << "\n" << t[i];
    }
  }
  return os;
}

/// Overload << operator for row
template <class T> std::ostream &operator<<(std::ostream &os, const row<T> &t) {
  os << "row<" << ::ten::to_string<T>() << "," << t.size() << ">\n";
  size_type size = t.size();
  if (size <= 10) {
    os << t[0];
    for (size_type i = 1; i < t.size(); i++) {
      os << " " << t[i];
    }
  } else {
    os << t[0];
    for (size_type i = 0; i < 5; i++) {
      os << " " << t[i];
    }
    os << "\n...";
    for (size_type i = t.size() - 5; i < t.size(); i++) {
      os << " " << t[i];
    }
  }
  return os;
}

} // namespace ten
#endif
