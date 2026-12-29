#ifndef TEN_LINALGEBRA_FACTORIZATION_CHOLESKY_HXX
#define TEN_LINALGEBRA_FACTORIZATION_CHOLESKY_HXX

#include <ten/kernels/lapack_api.hxx>
#include <ten/tensor.hxx>

#include <tuple>

namespace ten::linalg {
// Cholesky factorization
template <class T = float> class cholesky_fact {
  ten::tensor<T> _l = ten::tensor<T>::make_default(),
                 _u = ten::tensor<T>::make_default();
  lapack_int _info = 0;

public:
  using value_type = T;
  bool factorize(const ten::tensor<T> &a) {
    if (a.rank() != 2 || a.dim(0) == 0 || a.dim(0) != a.dim(1))
      return false;
    const size_t n = a.dim(0);
    auto order = a.storage_order();
    ten::tensor<T> w({n, n}, ten::storage_format::dense, false, order);
    for (size_t j = 0; j < n; ++j)
      for (size_t i = 0; i < n; ++i)
        w(i, j) = a(i, j);
    const lapack_int lda = static_cast<lapack_int>(n);
    _info = ten::kernels::lapack::potrf<T>(order, 'L', n, w.data(), lda);
    if (_info != 0)
      return false;
    _l = ten::zeros<T>({n, n});
    _u = ten::zeros<T>({n, n});
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j <= i; ++j) {
        _l(i, j) = w(i, j);
        _u(j, i) = w(i, j);
      }
    return true;
  }
  [[nodiscard]] lapack_int info() const noexcept { return _info; }
  [[nodiscard]] auto l() const { return _l; }
  [[nodiscard]] auto u() const { return _u; }
  [[nodiscard]] auto factors() const { return std::tuple{_l, _u}; }
};

template <Tensor M> auto cholesky(const M &a) {
  using T = typename M::value_type;
  cholesky_fact<T> f;
  f.factorize(a);
  return f.factors();
}
} // namespace ten::linalg
#endif
