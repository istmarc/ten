#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include <ten/tensor.hxx>
#include <ten/types.hxx>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace py = pybind11;

namespace ten::python {

inline std::size_t element_count(
    const std::vector<std::size_t>& shape) {

    return std::accumulate(
        shape.begin(),
        shape.end(),
        std::size_t{1},
        std::multiplies<>{}
    );
}

inline std::size_t column_major_offset(
    const std::vector<std::size_t>& shape,
    const std::vector<std::size_t>& index) {

    std::size_t offset = 0;
    std::size_t stride = 1;

    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        offset += index[axis] * stride;
        stride *= shape[axis];
    }

    return offset;
}

inline std::vector<std::size_t> unravel(
    std::size_t linear,
    const std::vector<std::size_t>& shape) {

    std::vector<std::size_t> index(shape.size());

    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        index[axis] = shape[axis]
            ? linear % shape[axis]
            : 0;

        if (shape[axis])
            linear /= shape[axis];
    }

    return index;
}

/*
 * Convert NumPy to TEN.
 *
 * NumPy input is read using its logical multidimensional indices.
 * TEN output is always allocated in column-major order.
 *
 * This works for both C-contiguous and Fortran-contiguous arrays.
 */
template<class T>
ten::tensor<T> tensor_from_numpy(
    py::array input,
    bool requires_grad = false) {

    auto array =
        py::array_t<T, py::array::forcecast>::ensure(input);

    if (!array)
        throw py::type_error(
            "Cannot convert NumPy array to requested TEN dtype."
        );

    std::vector<std::size_t> shape;

    shape.reserve(
        static_cast<std::size_t>(array.ndim())
    );

    for (py::ssize_t i = 0; i < array.ndim(); ++i) {
        shape.push_back(
            static_cast<std::size_t>(array.shape(i))
        );
    }

    ten::tensor<T> result(
        shape,
        requires_grad,
        ten::storage_order::col_major
    );

    const auto count = element_count(shape);

    const auto* source = array.data();

    for (std::size_t linear = 0; linear < count; ++linear) {

        auto index = unravel(linear, shape);

        std::size_t numpy_offset = 0;

        for (std::size_t axis = 0; axis < shape.size(); ++axis) {
            numpy_offset +=
                index[axis] *
                static_cast<std::size_t>(
                    array.strides(
                        static_cast<py::ssize_t>(axis)
                    ) / sizeof(T)
                );
        }

        const auto destination =
            column_major_offset(shape, index);

        result.data()[destination] =
            source[numpy_offset];
    }

    return result;
}

/*
 * Convert TEN to NumPy.
 *
 * The NumPy output has the same logical shape and values.
 * Its memory layout is independent of TEN's internal layout.
 */
template<class T>
py::array_t<T> tensor_to_numpy(
    const ten::tensor<T>& value) {

    const auto& shape = value.shape();

    std::vector<py::ssize_t> dimensions(
        shape.begin(),
        shape.end()
    );

    py::array_t<T> output(dimensions);

    auto* destination = output.mutable_data();

    const auto count = value.size();

    for (std::size_t linear = 0; linear < count; ++linear) {

        const auto index = unravel(linear, shape);

        const auto source =
            column_major_offset(shape, index);

        destination[linear] = value.data()[source];
    }

    return output;
}

template<class T>
void bind_tensor_type(
    py::module_& module,
    const char* name
);

void bind_tensor_types(py::module_& module);
void bind_functions(py::module_& module);
void bind_linalg(py::module_& module);
void bind_learning(py::module_& module);
void bind_neural(py::module_& module);
void bind_image(py::module_& module);

}
