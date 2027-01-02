#ifndef TEN_KERNELS_BINARY_OPS_HXX
#define TEN_KERNELS_BINARY_OPS_HXX

#include <experimental/bits/simd.h>
#include <experimental/simd>

#include <ten/config.hxx>
#include <ten/types.hxx>

namespace ten::kernels {

template <::ten::binary_operation kind, typename T, class A, class B, class C>
static void binary_ops_simd(const A &a, const B &b, C &c) {
  static_assert(std::is_same_v<typename C::value_type, T>);
  static_assert(std::is_same_v<typename A::value_type, T>);
  static_assert(std::is_same_v<typename B::value_type, T>);

  size_t n = a.size();
  using ::ten::binary_operation;
  using vector_type = std::experimental::simd<T>;
  constexpr size_t vlen = vector_type::size();
  using alignment = std::experimental::element_aligned_tag;

  for (size_t i = 0; i < n / vlen; i++) {
    // Load a and b
    size_t offset = i * vlen;
    vector_type a_vec;
    a_vec.copy_from(a.data() + offset, alignment{});
    vector_type b_vec;
    b_vec.copy_from(b.data() + offset, alignment{});
    // c_vec = a_vec ops b_vec
    vector_type c_vec;
    switch (kind) {
    case binary_operation::add:
      c_vec = a_vec + b_vec;
      break;
    case binary_operation::sub:
      c_vec = a_vec - b_vec;
      break;
    case binary_operation::div:
      c_vec = a_vec / b_vec;
      break;
    case binary_operation::mul:
      c_vec = a_vec * b_vec;
      break;
    }
    // Copy back
    c_vec.copy_to(c.data() + offset, alignment{});
  }
  // Rest
  for (size_t i = vlen * (n / vlen); i < n; i++) {
    switch (kind) {
    case binary_operation::add:
      c[i] = a[i] + b[i];
      break;
    case binary_operation::sub:
      c[i] = a[i] - b[i];
      break;
    case binary_operation::div:
      c[i] = a[i] / b[i];
      break;
    case binary_operation::mul:
      c[i] = a[i] * b[i];
      break;
    }
  }
}

/// Binary operation for float
template <::ten::binary_operation kind, class A, class B, class C>
  requires(::ten::is_float<typename C::value_type>::value)
static void binary_ops(const A &a, const B &b, C &c) {
  binary_ops_simd<kind, float>(a, b, c);
}

/// Binary operation for double
template <::ten::binary_operation kind, class A, class B, class C>
  requires(::ten::is_double<typename C::value_type>::value)
static void binary_ops(const A &a, const B &b, C &c) {
  binary_ops_simd<kind, double>(a, b, c);
}

/// Binary operation for int32
template <::ten::binary_operation kind, class A, class B, class C>
  requires(::ten::is_int32<typename C::value_type>::value)
static void binary_ops(const A &a, const B &b, C &c) {
  binary_ops_simd<kind, int32_t>(a, b, c);
}

/// Binary operation for uint32
template <::ten::binary_operation kind, class A, class B, class C>
  requires(::ten::is_uint32<typename C::value_type>::value)
static void binary_ops(const A &a, const B &b, C &c) {
  binary_ops_simd<kind, uint32_t>(a, b, c);
}

/// Binary operation for int64
template <::ten::binary_operation kind, class A, class B, class C>
  requires(::ten::is_int64<typename C::value_type>::value)
static void binary_ops(const A &a, const B &b, C &c) {
  binary_ops_simd<kind, int64_t>(a, b, c);
}

/// Binary operation for uint64
template <::ten::binary_operation kind, class A, class B, class C>
  requires(::ten::is_uint64<typename C::value_type>::value)
static void binary_ops(const A &a, const B &b, C &c) {
  binary_ops_simd<kind, uint64_t>(a, b, c);
}

/// Extract the underlying scalar type of std::complex<T>.
template <typename> struct complex_component;

template <typename T> struct complex_component<std::complex<T>> {
  using type = T;
};

/// SIMD binary operations for complex<float> and complex<double>.
template <::ten::binary_operation kind, typename T, class A, class B, class C>
static void complex_binary_ops_simd(const A &a, const B &b, C &c) {
  using complex_type = std::complex<T>;
  using vector_type = std::experimental::simd<T>;
  using alignment = std::experimental::element_aligned_tag;

  static_assert(std::is_same_v<typename A::value_type, complex_type>);
  static_assert(std::is_same_v<typename B::value_type, complex_type>);
  static_assert(std::is_same_v<typename C::value_type, complex_type>);

  const size_t n = a.size();

  using ::ten::binary_operation;

  constexpr size_t vlen = vector_type::size();

  // Process full SIMD blocks.
  for (size_t i = 0; i < n / vlen; ++i) {
    const size_t offset = i * vlen;

    vector_type ar;
    vector_type ai;
    vector_type br;
    vector_type bi;

    // Load interleaved complex values into split SIMD vectors.
    for (size_t lane = 0; lane < vlen; ++lane) {
      const complex_type av = a[offset + lane];
      const complex_type bv = b[offset + lane];

      ar[lane] = av.real();
      ai[lane] = av.imag();

      br[lane] = bv.real();
      bi[lane] = bv.imag();
    }

    vector_type cr;
    vector_type ci;

    switch (kind) {
    case binary_operation::add:
      cr = ar + br;
      ci = ai + bi;
      break;

    case binary_operation::sub:
      cr = ar - br;
      ci = ai - bi;
      break;

    case binary_operation::mul:
      cr = ar * br - ai * bi;
      ci = ar * bi + ai * br;
      break;

    case binary_operation::div: {
      // (a + ib) / (c + id)
      // = ((ac + bd) + i(bc - ad)) / (c² + d²)
      const vector_type denominator = br * br + bi * bi;

      cr = (ar * br + ai * bi) / denominator;
      ci = (ai * br - ar * bi) / denominator;
      break;
    }
    }

    // Store split SIMD vectors back as interleaved complex values.
    for (size_t lane = 0; lane < vlen; ++lane) {
      c[offset + lane] = complex_type(cr[lane], ci[lane]);
    }
  }

  // Scalar remainder.
  for (size_t i = vlen * (n / vlen); i < n; ++i) {
    switch (kind) {
    case binary_operation::add:
      c[i] = a[i] + b[i];
      break;

    case binary_operation::sub:
      c[i] = a[i] - b[i];
      break;

    case binary_operation::mul:
      c[i] = a[i] * b[i];
      break;

    case binary_operation::div:
      c[i] = a[i] / b[i];
      break;
    }
  }
}

/// Binary operation for complex<float>.
template <::ten::binary_operation kind, class A, class B, class C>
  requires(::ten::is_complex<typename C::value_type>::value &&
           std::is_same_v<
               typename complex_component<typename C::value_type>::type, float>)
static void binary_ops(const A &a, const B &b, C &c) {
  complex_binary_ops_simd<kind, float>(a, b, c);
}

/// Binary operation for complex<double>.
template <::ten::binary_operation kind, class A, class B, class C>
  requires(
      ::ten::is_complex<typename C::value_type>::value &&
      std::is_same_v<typename complex_component<typename C::value_type>::type,
                     double>)
static void binary_ops(const A &a, const B &b, C &c) {
  complex_binary_ops_simd<kind, double>(a, b, c);
}

} // namespace ten::kernels

#endif
