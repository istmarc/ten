#ifndef TEN_LINALGEBRA_FACTORIZATION_QR_HXX
#define TEN_LINALGEBRA_FACTORIZATION_QR_HXX

#include <ten/kernels/lapack_api.hxx>
#include <ten/tensor.hxx>

#include <algorithm>
#include <tuple>

namespace ten::linalg {
// QR factorization
template <class T = float> class qr_fact {
  ten::tensor<T> _q = ten::tensor<T>::make_default(),
                 _r = ten::tensor<T>::make_default();
  lapack_int _info = 0;

public:
  using value_type = T;
  bool factorize(const ten::tensor<T> &input) {
    if (input.rank() != 2 || !input.dim(0) || !input.dim(1))
      return false;
    const size_t m = input.dim(0), n = input.dim(1), k = std::min(m, n);
    auto o = input.storage_order();
    ten::tensor<T> a({m, n}, ten::storage_format::dense, false, o);
    for (size_t j = 0; j < n; ++j)
      for (size_t i = 0; i < m; ++i)
        a(i, j) = input(i, j);
    ten::tensor<T> tau({k});
    const lapack_int lda =
        static_cast<lapack_int>(o == storage_order::col_major ? m : n);
    _info = kernels::lapack::geqrf<T>(o, m, n, a.data(), lda, tau.data());
    if (_info)
      return false;
    _q = ten::tensor<T>({m, k}, ten::storage_format::dense, false, o);
    _r = ten::zeros<T>({k, n});
    for (size_t j = 0; j < k; ++j)
      for (size_t i = 0; i < m; ++i)
        _q(i, j) = a(i, j);
    for (size_t i = 0; i < k; ++i)
      for (size_t j = i; j < n; ++j)
        _r(i, j) = a(i, j);
    const lapack_int ldq =
        static_cast<lapack_int>(o == storage_order::col_major ? m : k);
    _info = kernels::lapack::orgqr<T>(o, m, k, k, _q.data(), ldq, tau.data());
    return _info == 0;
  }
  [[nodiscard]] lapack_int info() const noexcept { return _info; }
  [[nodiscard]] auto q() const { return _q; }
  [[nodiscard]] auto r() const { return _r; }
  [[nodiscard]] auto factors() const { return std::tuple{_q, _r}; }
};

template <Tensor M> auto qr(const M &a) {
  using T = typename M::value_type;
  qr_fact<T> f;
  f.factorize(a);
  return f.factors();
}
} // namespace ten::linalg

#endif
