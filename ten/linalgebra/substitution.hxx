#ifndef TEN_LINALGEBRA_SUBSTITUTION_HXX
#define TEN_LINALGEBRA_SUBSTITUTION_HXX

#include <ten/kernels/lapack_api.hxx>
#include <ten/tensor.hxx>

namespace ten::linalg {
// Foward subtitution
template <Tensor M, Tensor V>
bool forward_substitution(const M &l, const V &b, V &x) {
  const size_t n = b.size();
  if (l.rank() != 2 || l.dim(0) != n || l.dim(1) != n || x.size() != n)
    return false;
  for (size_t i = 0; i < n; ++i)
    x[i] = b[i];
  const auto o = l.storage_order();
  const lapack_int lda =
      static_cast<lapack_int>(o == storage_order::col_major ? n : n);
  return ten::kernels::lapack::trtrs<typename M::value_type>(
             o, 'L', 'N', 'N', n, 1, l.data(), lda, x.data(),
             o == storage_order::col_major ? static_cast<lapack_int>(n) : 1) ==
         0;
}

// Backward subtitution
template <Tensor M, Tensor V>
bool backward_substitution(const M &u, const V &b, V &x) {
  const size_t n = b.size();
  if (u.rank() != 2 || u.dim(0) != n || u.dim(1) != n || x.size() != n)
    return false;
  for (size_t i = 0; i < n; ++i)
    x[i] = b[i];
  const auto o = u.storage_order();
  const lapack_int lda = static_cast<lapack_int>(n);
  return ten::kernels::lapack::trtrs<typename M::value_type>(
             o, 'U', 'N', 'N', n, 1, u.data(), lda, x.data(),
             o == storage_order::col_major ? static_cast<lapack_int>(n) : 1) ==
         0;
}

template <Tensor M, Tensor V>
bool forward_subtitution(const M &a, const V &b, V &x) {
  return forward_substitution(a, b, x);
}

template <Tensor M, Tensor V>
bool backward_subtitution(const M &a, const V &b, V &x) {
  return backward_substitution(a, b, x);
}

} // namespace ten::linalg
#endif
