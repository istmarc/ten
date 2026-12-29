#ifndef TEN_LINALGEBRA_FACTORIZATION_LU_HXX
#define TEN_LINALGEBRA_FACTORIZATION_LU_HXX


#include <ten/kernels/lapack_api.hxx>
#include <ten/tensor.hxx>

#include <algorithm>
#include <tuple>

namespace ten::linalg {
// LU factorization
template <class T = float> class lu_fact {
  ten::tensor<T> _lu = ten::tensor<T>::make_default();
  ten::tensor<lapack_int> _piv = ten::tensor<lapack_int>::make_default();
  ten::tensor<T> _l = ten::tensor<T>::make_default(),
                 _u = ten::tensor<T>::make_default(),
                 _p = ten::tensor<T>::make_default();
  lapack_int _info = 0;

public:
  using value_type = T;
  bool factorize(const ten::tensor<T> &a) {
    if (a.rank() != 2 || a.dim(0) == 0 || a.dim(0) != a.dim(1))
      return false;
    const size_t n = a.dim(0);
    auto order = a.storage_order();
    _lu = ten::tensor<T>({n, n}, ten::storage_format::dense, false, order);
    for (size_t j = 0; j < n; ++j)
      for (size_t i = 0; i < n; ++i)
        _lu(i, j) = a(i, j);
    _piv = ten::tensor<lapack_int>({n});
    const lapack_int lda =
        static_cast<lapack_int>(order == ten::storage_order::col_major ? n : n);
    _info = ten::kernels::lapack::getrf<T>(order, n, n, _lu.data(), lda,
                                           _piv.data());
    if (_info < 0)
      return false;
    _l = ten::zeros<T>({n, n});
    _u = ten::zeros<T>({n, n});
    _p = ten::zeros<T>({n, n});
    ten::tensor<size_t> perm({n});
    for (size_t i = 0; i < n; ++i)
      perm[i] = i;
    for (size_t i = 0; i < n; ++i) {
      const size_t p = static_cast<size_t>(_piv[i] - 1);
      if (p >= n)
        return false;
      std::swap(perm[i], perm[p]);
    }
    for (size_t i = 0; i < n; ++i) {
      _l(i, i) = T{1};
      for (size_t j = 0; j < i; ++j)
        _l(i, j) = _lu(i, j);
      for (size_t j = i; j < n; ++j)
        _u(i, j) = _lu(i, j);
      _p(perm[i], i) = T{1}; // A = P L U
    }
    return _info == 0;
  }
  [[nodiscard]] lapack_int info() const noexcept { return _info; }
  [[nodiscard]] auto l() const { return _l; }
  [[nodiscard]] auto u() const { return _u; }
  [[nodiscard]] auto p() const { return _p; }
  [[nodiscard]] auto pivots() const { return _piv; }
  [[nodiscard]] auto factors() const { return std::tuple{_p, _l, _u}; }
};

template <Tensor M> auto lu(const M &a) {
  using T = typename M::value_type;
  lu_fact<T> f;
  f.factorize(a);
  return f.factors();
}
} // namespace ten::linalg
#endif
