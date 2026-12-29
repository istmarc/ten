#include <cassert>
#include <complex>
#include <ten/storage/dense_storage.hxx>

int main() {
  using namespace ten;

  {
    dense_storage<std::complex<float>> storage(4);

    assert(storage.valid());
    assert(storage.size() == 4);

    storage[0] = {1.0f, 2.0f};
    storage[1] = {3.0f, 4.0f};

    assert(storage[0].real() == 1.0f);
    assert(storage[0].imag() == 2.0f);
  }

  {
    dense_storage<std::complex<double>> storage(4);

    assert(storage.valid());
    assert(storage.size() == 4);

    storage[0] = {5.0, 6.0};

    assert(storage[0].real() == 5.0);
    assert(storage[0].imag() == 6.0);
  }
}
