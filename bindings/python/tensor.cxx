#include <pybind11/pybind11.h>

#include "binding/module.hxx"

namespace py = pybind11;

PYBIND11_MODULE(ten, module) {
  module.doc() = "Python bindings for the TEN tensor library";

  ten::python::register_enums(module);
  ten::python::register_tensor_types(module);
  ten::python::register_tensor_factory(module);
}
