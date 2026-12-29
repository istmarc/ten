#ifndef TEN_LINALGEBRA_FACTORIZATION_SVD_HXX
#define TEN_LINALGEBRA_FACTORIZATION_SVD_HXX


#include <ten/kernels/lapack_api.hxx>
#include <ten/tensor.hxx>

#include <algorithm>
#include <tuple>

namespace ten::linalg {
// SVD decomposition
template <class T = float> class svd_fact {
  ten::tensor<T> _u = ten::tensor<T>::make_default(),
                 _vt = ten::tensor<T>::make_default();
  ten::diagonal<T> _sigma = ten::diagonal<T>::make_default();
  lapack_int _info = 0;

public:
  using value_type = T;
  bool factorize(const ten::tensor<T> &a) {
    if (a.rank() != 2 || a.dim(0) == 0 || a.dim(1) == 0)
      return false;
    const size_t m = a.dim(0), n = a.dim(1), k = std::min(m, n);
    auto order = a.storage_order();
    ten::tensor<T> w({m, n}, ten::storage_format::dense, false, order);
    for (size_t j = 0; j < n; ++j)
      for (size_t i = 0; i < m; ++i)
        w(i, j) = a(i, j);
    _u = ten::tensor<T>({m, m}, ten::storage_format::dense, false, order);
    _vt = ten::tensor<T>({n, n}, ten::storage_format::dense, false, order);
    _sigma = ten::diagonal<T>({m, n});
    ten::tensor<T> superb({k > 1 ? k - 1 : 1});
    _info = ten::kernels::lapack::gesvd<T>(
        order, 'A', 'A', m, n, w.data(),
        static_cast<lapack_int>(order == ten::storage_order::col_major ? m : n),
        _sigma.data(), _u.data(), static_cast<lapack_int>(m), _vt.data(),
        static_cast<lapack_int>(n), superb.data());
    return _info == 0;
  }
  [[nodiscard]] lapack_int info() const noexcept { return _info; }
  [[nodiscard]] auto u() const { return _u; }
  [[nodiscard]] auto sigma() const { return _sigma; }
  [[nodiscard]] auto vt() const { return _vt; }
  [[nodiscard]] auto factors() const { return std::tuple{_u, _sigma, _vt}; }
};

template <Tensor M> auto svd(const M &a) {
  using T = typename M::value_type;
  svd_fact<T> f;
  f.factorize(a);
  return f.factors();
}
} // namespace ten::linalg
#endif
