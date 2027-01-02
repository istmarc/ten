#ifndef TEN_PYTHON_BINDING_TYPES_HXX
#define TEN_PYTHON_BINDING_TYPES_HXX

#include "tensor.hxx"

namespace ten::python {
namespace py = pybind11;

inline void register_tensor_types(py::module_ &module) {
  register_tensor_type<float>(module, "tensorf32");
  register_tensor_type<double>(module, "tensorf64");
  register_tensor_type<std::int32_t>(module, "tensori32");
  register_tensor_type<std::int64_t>(module, "tensori64");
  register_tensor_type<std::uint32_t>(module, "tensoru32");
  register_tensor_type<std::uint64_t>(module, "tensoru64");
  register_tensor_type<bool>(module, "tensorbool");
  register_tensor_type<std::complex<float>>(module, "tensorc64");
  register_tensor_type<std::complex<double>>(module, "tensorc128");
}
} // namespace ten::python

#endif
