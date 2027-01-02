#ifndef TEN_PYTHON_BINDING_FACTORY_HXX
#define TEN_PYTHON_BINDING_FACTORY_HXX

#include "types.hxx"

namespace ten::python {
namespace py = pybind11;

inline void register_tensor_factory(py::module_ &module) {
  // `ten.tensor(...)` is the ergonomic default factory (float32).
  module.def("tensor", [](const py::array &array, const std::string &dtype,
                          bool requires_grad) -> py::object {
    if (dtype == "float32" || dtype == "f32")
      return py::cast(from_numpy<float>(array, requires_grad));
    if (dtype == "float64" || dtype == "f64")
      return py::cast(from_numpy<double>(array, requires_grad));
    if (dtype == "int32" || dtype == "i32")
      return py::cast(from_numpy<std::int32_t>(array, requires_grad));
    if (dtype == "int64" || dtype == "i64")
      return py::cast(from_numpy<std::int64_t>(array, requires_grad));
    if (dtype == "uint32" || dtype == "u32")
      return py::cast(from_numpy<std::uint32_t>(array, requires_grad));
    if (dtype == "uint64" || dtype == "u64")
      return py::cast(from_numpy<std::uint64_t>(array, requires_grad));
    if (dtype == "bool")
      return py::cast(from_numpy<bool>(array, requires_grad));
    if (dtype == "complex64" || dtype == "c64")
      return py::cast(from_numpy<std::complex<float>>(array, requires_grad));
    if (dtype == "complex128" || dtype == "c128")
      return py::cast(from_numpy<std::complex<double>>(array, requires_grad));
    throw py::value_error("Unsupported dtype: " + dtype);
  }, py::arg("data"), py::arg("dtype") = "float32",
     py::arg("requires_grad") = false);

  module.def("from_numpy", [](const py::array &array,
                              const std::string &dtype,
                              bool requires_grad) -> py::object {
    return module.attr("tensor")(array, dtype, requires_grad);
  }, py::arg("array"), py::arg("dtype") = "float32",
     py::arg("requires_grad") = false);

  module.def("asarray", [](const py::array &array,
                           const std::string &dtype) -> py::object {
    return module.attr("tensor")(array, dtype, false);
  }, py::arg("array"), py::arg("dtype") = "float32");
}
} // namespace ten::python

#endif
