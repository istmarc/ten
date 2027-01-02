#pragma once

#include "common.hxx"

#include <ten/types.hxx>
#include <ten/io>

#include <sstream>

namespace ten::python {

template<class T>
void bind_tensor_type(
    py::module_& module,
    const char* name) {

    using tensor_type = ten::tensor<T>;

    py::class_<tensor_type>(module, name)

        .def(
            py::init([](
                const std::vector<std::size_t>& shape,
                bool requires_grad,
                ten::storage_order order) {

                return tensor_type(
                    shape,
                    requires_grad,
                    order
                );
            }),
            py::arg("shape"),
            py::arg("requires_grad") = false,
            py::arg("order") =
                ten::storage_order::col_major
        )

        .def_static(
            "from_numpy",
            [](
                py::array array,
                bool requires_grad) {

                return tensor_from_numpy<T>(
                    array,
                    requires_grad
                );
            },
            py::arg("array"),
            py::arg("requires_grad") = false
        )

        .def(
            "numpy",
            &tensor_to_numpy<T>
        )

        .def_property_readonly(
            "shape",
            [](const tensor_type& x) {
                return x.shape();
            }
        )

        .def_property_readonly(
            "strides",
            [](const tensor_type& x) {
                return x.strides();
            }
        )

        .def_property_readonly(
          "rank",
          [](const tensor_type& x) -> std::size_t {
            return x.rank();
          }
        )

        .def_property_readonly(
          "size",
          [](const tensor_type& x) -> std::size_t {
            return x.size();
          }
        )

        .def_property_readonly(
            "requires_grad",
            &tensor_type::requires_grad
        )

        .def_property_readonly(
            "storage_order",
            &tensor_type::storage_order
        )

        .def(
            "fill",
            &tensor_type::fill
        )

        .def(
            "zero_grad",
            &tensor_type::zero_grad
        )

        .def(
            "item",
            [](const tensor_type& x) {

                if (x.size() != 1)
                    throw py::value_error(
                        "item() requires exactly one element"
                    );

                return x.data()[0];
            }
        )

        .def(
            "__len__",
            [](const tensor_type& x) {
                return x.size();
            }
        )

        .def(
            "__getitem__",
            [](const tensor_type& x, std::size_t i) {
                if (i >= x.size())
                    throw py::index_error();
                return x.data()[i];
            }
        )

        .def(
            "__setitem__",
            [](tensor_type& x, std::size_t i, T value) {
                if (i >= x.size())
                    throw py::index_error();
                x.data()[i] = value;
            }
        )

        .def(
            "__repr__",
            [](const tensor_type& x) {
              std::stringstream ss;
              ss << x;
              return ss.str();
            }
        )

        .def(
            "__add__",
            [](tensor_type& a, tensor_type& b) {
                return (a + b).eval();
            },
            py::is_operator()
        )

        .def(
            "__sub__",
            [](tensor_type& a, tensor_type& b) {
                return (a - b).eval();
            },
            py::is_operator()
        )

        .def(
            "__mul__",
            [](tensor_type& a, tensor_type& b) {
                return (a * b).eval();
            },
            py::is_operator()
        )

        .def(
            "__truediv__",
            [](tensor_type& a, tensor_type& b) {
                return (a / b).eval();
            },
            py::is_operator()
        );
}

}
