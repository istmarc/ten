#ifndef TEN_LINALGEBRA_LEAST_SQUARES_HXX
#define TEN_LINALGEBRA_LEAST_SQUARES_HXX

#include <ten/kernels/lapack_api.hxx>
#include <ten/tensor.hxx>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace ten::linalg {
// Least squares method
enum class ls_method { qr = 1, lu = 2, svd = 3 };
// Least square option
struct ls_options {
  ls_method _method = ls_method::qr;
  explicit ls_options(ls_method m = ls_method::qr) : _method(m) {}
};
// Least square result
template <class T> struct least_squares_result {
  ten::tensor<T> x = ten::tensor<T>::make_default();
  lapack_int rank = 0, info = -1;
  T residual_norm{};
  [[nodiscard]] bool success() const noexcept { return info == 0; }
};

// Solve least square
template <Tensor A, Tensor B>
auto least_squares(const A &a, const B &b, ls_method method = ls_method::qr,
                   typename A::value_type rcond = typename A::value_type{-1}) {
  using T = typename A::value_type;
  least_squares_result<T> out;
  if (a.rank() != 2 || b.rank() != 1 || a.dim(0) != b.size() || !a.dim(0) ||
      !a.dim(1))
    return out;
  const size_t m = a.dim(0), n = a.dim(1), k = std::min(m, n),
               nr = std::max(m, n);
  ten::tensor<T> aw({m, n}), bw = ten::zeros<T>({nr});
  for (size_t j = 0; j < n; ++j)
    for (size_t i = 0; i < m; ++i)
      aw(i, j) = a(i, j);
  for (size_t i = 0; i < m; ++i)
    bw[i] = b[i];
  const T rc = rcond < T{} ? std::numeric_limits<T>::epsilon() *
                                 static_cast<T>(std::max(m, n))
                           : rcond;
  if (method == ls_method::svd) {
    ten::tensor<T> s({k});
    out.info =
        kernels::lapack::gelsd<T>(storage_order::col_major, m, n, 1, aw.data(),
                                  m, bw.data(), nr, s.data(), rc, &out.rank);
  } else if (method == ls_method::qr) {
    ten::tensor<lapack_int> p({n});
    for (size_t j = 0; j < n; ++j)
      p[j] = 0;
    out.info =
        kernels::lapack::gelsy<T>(storage_order::col_major, m, n, 1, aw.data(),
                                  m, bw.data(), nr, p.data(), rc, &out.rank);
  } else {
    if (m != n)
      return out;
    ten::tensor<lapack_int> p({n});
    out.info = kernels::lapack::gesv<T>(storage_order::col_major, n, 1,
                                        aw.data(), n, p.data(), bw.data(), n);
    out.rank = out.info == 0 ? static_cast<lapack_int>(n) : 0;
  }
  if (out.info)
    return out;
  out.x = ten::tensor<T>({n});
  for (size_t j = 0; j < n; ++j)
    out.x[j] = bw[j];
  T ss{};
  for (size_t i = 0; i < m; ++i) {
    T ri = -b[i];
    for (size_t j = 0; j < n; ++j)
      ri += a(i, j) * out.x[j];
    ss += ri * ri;
  }
  out.residual_norm = std::sqrt(ss);
  return out;
}

// Solve a linear system
template <class T = float> class linear_system {
  ten::tensor<T> _x = ten::tensor<T>::make_default();
  ls_options _options{};
  lapack_int _info = -1;

public:
  explicit linear_system(ls_options o = ls_options{}) : _options(o) {}
  bool solve(const ten::tensor<T> &a, const ten::tensor<T> &b) {
    auto r = least_squares(a, b, _options._method);
    _info = r.info;
    if (!_info)
      _x = std::move(r.x);
    return _info == 0;
  }
  [[nodiscard]] auto solution() const { return _x; }
  [[nodiscard]] lapack_int info() const noexcept { return _info; }
};

template <Tensor A, Tensor B>
auto solve(const A &a, const B &b, ls_method method = ls_method::qr) {
  return least_squares(a, b, method).x;
}

template <Tensor A, Tensor B>
auto lsqr(const A &a, const B &b, ls_method method = ls_method::qr) {
  return least_squares(a, b, method).x;
}

} // namespace ten::linalg
#endif
