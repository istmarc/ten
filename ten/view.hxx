#ifndef TEN_VIEW_HXX
#define TEN_VIEW_HXX

#include <ten/types.hxx>

#include <vector>

namespace ten {

////////////////////////////////////////////////////////////////////////////////
// tensor view
template <class T> class view final {
public:
  using tensor_type = tensor<T>;

private:
  tensor_type _data;
  std::vector<std::size_t> _start = {};
  std::vector<std::size_t> _end = {};

public:
  explicit view(const tensor_type &data, const std::vector<std::size_t> &start,
                const std::vector<std::size_t> &end)
      : _data(data), _start(start), _end(end) {}

  explicit view(const tensor_type &data, std::vector<std::size_t> &&start,
                std::vector<std::size_t> &&end)
      : _data(data), _start(std::move(start)), _end(std::move(end)) {}

  /// Get the rank
  [[nodiscard]] std::size_t rank() const { return _data.rank(); }

  // Assign a value
  view &operator=(T value) noexcept {
    std::size_t r = rank();

    if (r > 5) {
      std::cerr << "Assignemnt is supported only for up to 5d tensors.\n";
    }

    if (r == 1) {
      for (size_t i = _start[0]; i < _end[0]; i++) {
        _data[i] = value;
      }
    } else if (r == 2) {
      for (size_t i = _start[0]; i < _end[0]; i++) {
        for (size_t j = _start[1]; j < _end[1]; j++) {
          _data(i, j) = value;
        }
      }
    } else if (r == 3) {
      for (size_t i = _start[0]; i < _end[0]; i++) {
        for (size_t j = _start[1]; j < _end[1]; j++) {
          for (size_t k = _start[2]; k < _end[2]; k++) {
            _data(i, j, k) = value;
          }
        }
      }
    } else if (r == 4) {
      for (size_t i = _start[0]; i < _end[0]; i++) {
        for (size_t j = _start[1]; j < _end[1]; j++) {
          for (size_t k = _start[2]; j < _end[2]; k++) {
            for (size_t l = _start[3]; l < _end[3]; l++) {
              _data(i, j, k, l) = value;
            }
          }
        }
      }
    } else if (r == 5) {
      for (size_t i = _start[0]; i < _end[0]; i++) {
        for (size_t j = _start[1]; j < _end[1]; j++) {
          for (size_t k = _start[2]; j < _end[2]; k++) {
            for (size_t l = _start[3]; l < _end[3]; l++) {
              for (size_t m = _start[4]; m < _end[4]; m++) {
                _data(i, j, k, l, m) = value;
              }
            }
          }
        }
      }
    }
    return *this;
  }

  // Assign a vector
  view &operator=(const ten::tensor<T> &values) noexcept {
    std::size_t values_rank = values.rank();

    if (values_rank == 1) {
      std::size_t r = rank();
      if (r > 5) {
        std::cerr << "Vector assignemnt is supported only for slices of up to "
                     "5d tensors.\n";
      }

      if (r == 1) {
        if (values.size() != (_end[0] - _start[0])) {
          std::cerr << "Error Assigning a vector to a vector slice, "
                       "incompatible sizes.\n";
        } else {
          for (std::size_t i = _start[0]; i < _end[0]; i++) {
            _data[i] = values[i - _start[0]];
          }
        }
      } else if (r == 2) {
        if (values.size() != (_end[0] - _start[0]) * (_end[1] - _start[1])) {
          std::cerr << "Error Assigning a vector to a matrix slice, "
                       "incompatible sizes.\n";
        } else {
          std::size_t k = 0;
          for (std::size_t i = _start[0]; i < _end[0]; i++) {
            for (std::size_t j = _start[1]; j < _end[1]; j++) {
              _data(i, j) = values[k];
              k++;
            }
          }
        }
      } else if (r == 3) {
        if (values.size() != (_end[0] - _start[0]) * (_end[1] - _start[1]) *
                                 (_end[2] - _start[2])) {
          std::cerr << "Error Assigning a vector to a tensor slice, "
                       "incompatible sizes.\n";
        } else {
          std::size_t l = 0;
          for (std::size_t i = _start[0]; i < _end[0]; i++) {
            for (std::size_t j = _start[1]; j < _end[1]; j++) {
              for (std::size_t k = _start[2]; k < _end[2]; k++) {
                _data(i, j, k) = values[l];
                l++;
              }
            }
          }
        }
      } else if (r == 4) {
        if (values.size() != (_end[0] - _start[0]) * (_end[1] - _start[1]) *
                                 (_end[2] - _start[2]) *
                                 (_end[3] - _start[3])) {
          std::cerr << "Error Assigning a vector to a tensor slice, "
                       "incompatible sizes.\n";
        } else {
          std::size_t m = 0;
          for (std::size_t i = _start[0]; i < _end[0]; i++) {
            for (std::size_t j = _start[1]; j < _end[1]; j++) {
              for (std::size_t k = _start[2]; k < _end[2]; k++) {
                for (std::size_t l = _start[3]; l < _end[3]; l++) {
                  _data(i, j, k, l) = values[m];
                  m++;
                }
              }
            }
          }
        }
      } else if (r == 5) {
        if (values.size() != (_end[0] - _start[0]) * (_end[1] - _start[1]) *
                                 (_end[2] - _start[2]) * (_end[3] - _start[3]) *
                                 (_end[4] - _start[4])) {
          std::cerr << "Error Assigning a vector to a tensor slice, "
                       "incompatible sizes.\n";
        } else {
          std::size_t n = 0;
          for (std::size_t i = _start[0]; i < _end[0]; i++) {
            for (std::size_t j = _start[1]; j < _end[1]; j++) {
              for (std::size_t k = _start[2]; k < _end[2]; k++) {
                for (std::size_t l = _start[3]; l < _end[3]; l++) {
                  for (std::size_t m = _start[4]; m < _end[4]; m++) {
                    _data(i, j, k, l, m) = values[n];
                    n++;
                  }
                }
              }
            }
          }
        }
      }
    } else if (values_rank == 2) {
      // Assign a matrix
      std::size_t r = rank();
      if (r > 5) {
        std::cerr << "Matrix assignemnt is supported only for slices of 2d to "
                     "5d tensors.";
      }

      if (r == 2) {
        if (values.size() != (_end[0] - _start[0]) * (_end[1] - _start[1])) {
          std::cerr << "Error Assigning a matrix to a matrix slice, "
                       "incompatible sizes.\n";
        } else {
          // FIXME Maybe Different data access for col major and row major
          // matrices
          for (std::size_t i = _start[0]; i < _end[0]; i++) {
            for (std::size_t j = _start[1]; j < _end[1]; j++) {
              for (std::size_t k = 0; k < values.dim(0); k++) {
                for (std::size_t l = 0; l < values.dim(1); l++) {
                  _data(i, j) = values(k, l);
                }
              }
            }
          }
        }
      } else if (r == 3) {
        if (values.size() != (_end[0] - _start[0]) * (_end[1] - _start[1]) *
                                 (_end[2] - _start[2])) {
          std::cerr << "Error Assigning a matrix to a tensor slice, "
                       "incompatible sizes.\n";
        } else {
          for (std::size_t i = _start[0]; i < _end[0]; i++) {
            for (std::size_t j = _start[1]; j < _end[1]; j++) {
              for (std::size_t k = _start[2]; k < _end[2]; k++) {
                for (std::size_t l = 0; l < values.dim(0); l++) {
                  for (std::size_t m = 0; m < values.dim(1); m++) {
                    _data(i, j, k) = values(l, m);
                  }
                }
              }
            }
          }
        }
      } else if (r == 4) {
        if (values.size() != (_end[0] - _start[0]) * (_end[1] - _start[1]) *
                                 (_end[2] - _start[2]) *
                                 (_end[3] - _start[3])) {
          std::cerr << "Error Assigning a matrix to a tensor slice, "
                       "incompatible sizes.\n";
        } else {
          for (std::size_t i = _start[0]; i < _end[0]; i++) {
            for (std::size_t j = _start[1]; j < _end[1]; j++) {
              for (std::size_t k = _start[2]; k < _end[2]; k++) {
                for (std::size_t l = _start[3]; l < _end[3]; l++) {
                  for (std::size_t m = 0; m < values.dim(0); m++) {
                    for (std::size_t n = 0; n < values.dim(1); n++) {
                      _data(i, j, k, l) = values(m, n);
                    }
                  }
                }
              }
            }
          }
        }
      } else if (r == 5) {
        if (values.size() != (_end[0] - _start[0]) * (_end[1] - _start[1]) *
                                 (_end[2] - _start[2]) * (_end[3] - _start[3]) *
                                 (_end[4] - _start[4])) {
          std::cerr << "Error Assigning a matrix to a tensor slice, "
                       "incompatible sizes.\n";
        } else {
          for (std::size_t i = _start[0]; i < _end[0]; i++) {
            for (std::size_t j = _start[1]; j < _end[1]; j++) {
              for (std::size_t k = _start[2]; k < _end[2]; k++) {
                for (std::size_t l = _start[3]; l < _end[3]; l++) {
                  for (std::size_t m = _start[4]; m < _end[4]; m++) {
                    for (std::size_t n = 0; n < values.shape().dim(0); n++) {
                      for (std::size_t p = 0; p < values.shape().dim(1); p++) {
                        _data(i, j, k, l, m) = values(n, p);
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }

    // TODO Assign a 3d, 4d and 5d tensor

    return *this;
  }
};

} // namespace ten

#endif
