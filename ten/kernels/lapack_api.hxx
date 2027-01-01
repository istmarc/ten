#ifndef TEN_KERNELS_LAPACK_API
#define TEN_KERNELS_LAPACK_API
#include <ten/types.hxx>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#include <lapacke.h>
#endif
namespace ten {
#ifdef __APPLE__
using lapack_int = __CLPK_integer;
#else
using lapack_int = ::lapack_int;
#endif
namespace kernels::lapack {
inline int cast(storage_order o) noexcept {
  return o == storage_order::col_major ? LAPACK_COL_MAJOR : LAPACK_ROW_MAJOR;
}
template <class T>
lapack_int getrf(storage_order, lapack_int, lapack_int, T *, lapack_int,
                 lapack_int *);
template <>
inline lapack_int getrf<float>(storage_order o, lapack_int m, lapack_int n,
                               float *a, lapack_int ld, lapack_int *p) {
  return LAPACKE_sgetrf(cast(o), m, n, a, ld, p);
}
template <>
inline lapack_int getrf<double>(storage_order o, lapack_int m, lapack_int n,
                                double *a, lapack_int ld, lapack_int *p) {
  return LAPACKE_dgetrf(cast(o), m, n, a, ld, p);
}

template <class T>
lapack_int getri(storage_order, lapack_int, T *, lapack_int,
                 const lapack_int *);
template <>
inline lapack_int getri<float>(storage_order o, lapack_int n, float *a,
                               lapack_int ld, const lapack_int *p) {
  return LAPACKE_sgetri(cast(o), n, a, ld, p);
}
template <>
inline lapack_int getri<double>(storage_order o, lapack_int n, double *a,
                                lapack_int ld, const lapack_int *p) {
  return LAPACKE_dgetri(cast(o), n, a, ld, p);
}

template <class T>
lapack_int geqrf(storage_order, lapack_int, lapack_int, T *, lapack_int, T *);
template <>
inline lapack_int geqrf<float>(storage_order o, lapack_int m, lapack_int n,
                               float *a, lapack_int ld, float *t) {
  return LAPACKE_sgeqrf(cast(o), m, n, a, ld, t);
}
template <>
inline lapack_int geqrf<double>(storage_order o, lapack_int m, lapack_int n,
                                double *a, lapack_int ld, double *t) {
  return LAPACKE_dgeqrf(cast(o), m, n, a, ld, t);
}

template <class T>
lapack_int orgqr(storage_order, lapack_int, lapack_int, lapack_int, T *,
                 lapack_int, const T *);
template <>
inline lapack_int orgqr<float>(storage_order o, lapack_int m, lapack_int n,
                               lapack_int k, float *a, lapack_int ld,
                               const float *t) {
  return LAPACKE_sorgqr(cast(o), m, n, k, a, ld, t);
}
template <>
inline lapack_int orgqr<double>(storage_order o, lapack_int m, lapack_int n,
                                lapack_int k, double *a, lapack_int ld,
                                const double *t) {
  return LAPACKE_dorgqr(cast(o), m, n, k, a, ld, t);
}

template <class T>
lapack_int potrf(storage_order, char, lapack_int, T *, lapack_int);
template <>
inline lapack_int potrf<float>(storage_order o, char u, lapack_int n, float *a,
                               lapack_int ld) {
  return LAPACKE_spotrf(cast(o), u, n, a, ld);
}
template <>
inline lapack_int potrf<double>(storage_order o, char u, lapack_int n,
                                double *a, lapack_int ld) {
  return LAPACKE_dpotrf(cast(o), u, n, a, ld);
}

template <class T>
lapack_int gesvd(storage_order, char, char, lapack_int, lapack_int, T *,
                 lapack_int, T *, T *, lapack_int, T *, lapack_int, T *);
template <>
inline lapack_int gesvd<float>(storage_order o, char ju, char jv, lapack_int m,
                               lapack_int n, float *a, lapack_int lda, float *s,
                               float *u, lapack_int ldu, float *vt,
                               lapack_int ldvt, float *sb) {
  return LAPACKE_sgesvd(cast(o), ju, jv, m, n, a, lda, s, u, ldu, vt, ldvt, sb);
}
template <>
inline lapack_int gesvd<double>(storage_order o, char ju, char jv, lapack_int m,
                                lapack_int n, double *a, lapack_int lda,
                                double *s, double *u, lapack_int ldu,
                                double *vt, lapack_int ldvt, double *sb) {
  return LAPACKE_dgesvd(cast(o), ju, jv, m, n, a, lda, s, u, ldu, vt, ldvt, sb);
}

template <class T>
lapack_int gelsy(storage_order, lapack_int, lapack_int, lapack_int, T *,
                 lapack_int, T *, lapack_int, lapack_int *, T, lapack_int *);
template <>
inline lapack_int gelsy<float>(storage_order o, lapack_int m, lapack_int n,
                               lapack_int nr, float *a, lapack_int lda,
                               float *b, lapack_int ldb, lapack_int *p,
                               float rc, lapack_int *r) {
  return LAPACKE_sgelsy(cast(o), m, n, nr, a, lda, b, ldb, p, rc, r);
}
template <>
inline lapack_int gelsy<double>(storage_order o, lapack_int m, lapack_int n,
                                lapack_int nr, double *a, lapack_int lda,
                                double *b, lapack_int ldb, lapack_int *p,
                                double rc, lapack_int *r) {
  return LAPACKE_dgelsy(cast(o), m, n, nr, a, lda, b, ldb, p, rc, r);
}

template <class T>
lapack_int gelsd(storage_order, lapack_int, lapack_int, lapack_int, T *,
                 lapack_int, T *, lapack_int, T *, T, lapack_int *);
template <>
inline lapack_int gelsd<float>(storage_order o, lapack_int m, lapack_int n,
                               lapack_int nr, float *a, lapack_int lda,
                               float *b, lapack_int ldb, float *s, float rc,
                               lapack_int *r) {
  return LAPACKE_sgelsd(cast(o), m, n, nr, a, lda, b, ldb, s, rc, r);
}
template <>
inline lapack_int gelsd<double>(storage_order o, lapack_int m, lapack_int n,
                                lapack_int nr, double *a, lapack_int lda,
                                double *b, lapack_int ldb, double *s, double rc,
                                lapack_int *r) {
  return LAPACKE_dgelsd(cast(o), m, n, nr, a, lda, b, ldb, s, rc, r);
}

template <class T>
lapack_int gesv(storage_order, lapack_int, lapack_int, T *, lapack_int,
                lapack_int *, T *, lapack_int);
template <>
inline lapack_int gesv<float>(storage_order o, lapack_int n, lapack_int nr,
                              float *a, lapack_int lda, lapack_int *p, float *b,
                              lapack_int ldb) {
  return LAPACKE_sgesv(cast(o), n, nr, a, lda, p, b, ldb);
}
template <>
inline lapack_int gesv<double>(storage_order o, lapack_int n, lapack_int nr,
                               double *a, lapack_int lda, lapack_int *p,
                               double *b, lapack_int ldb) {
  return LAPACKE_dgesv(cast(o), n, nr, a, lda, p, b, ldb);
}

template <class T>
lapack_int trtrs(storage_order, char, char, char, lapack_int, lapack_int,
                 const T *, lapack_int, T *, lapack_int);
template <>
inline lapack_int trtrs<float>(storage_order o, char u, char t, char d,
                               lapack_int n, lapack_int nr, const float *a,
                               lapack_int lda, float *b, lapack_int ldb) {
  return LAPACKE_strtrs(cast(o), u, t, d, n, nr, a, lda, b, ldb);
}
template <>
inline lapack_int trtrs<double>(storage_order o, char u, char t, char d,
                                lapack_int n, lapack_int nr, const double *a,
                                lapack_int lda, double *b, lapack_int ldb) {
  return LAPACKE_dtrtrs(cast(o), u, t, d, n, nr, a, lda, b, ldb);
}
} // namespace kernels::lapack
} // namespace ten
#endif
