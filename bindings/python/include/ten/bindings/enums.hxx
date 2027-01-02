#pragma once

#include "common.hxx"

namespace ten::python {

inline void bind_enums(py::module_& module) {

    py::enum_<ten::storage_order>(
        module,
        "storage_order"
    )
        .value(
            "column_major",
            ten::storage_order::col_major
        )
        .value(
            "row_major",
            ten::storage_order::row_major
        );

    py::enum_<ten::storage_format>(
        module,
        "storage_format"
    )
        .value("dense", ten::storage_format::dense)
        .value("coo", ten::storage_format::coo)
        .value("csc", ten::storage_format::csc)
        .value("csr", ten::storage_format::csr)
        .value("diagonal", ten::storage_format::diagonal)
        .value("lower_triangular", ten::storage_format::lower_tr)
        .value("upper_triangular", ten::storage_format::upper_tr)
        .value("symmetric", ten::storage_format::symmetric)
        .value("transposed", ten::storage_format::transposed)
        .value("hermitian", ten::storage_format::hermitian)
        .value("conjugated", ten::storage_format::conj);

    py::enum_<ten::data_type>(
        module,
        "data_type"
    )
        .value("float32", ten::data_type::float32)
        .value("float64", ten::data_type::float64)
        .value("boolean", ten::data_type::boolean)
        .value("int32", ten::data_type::int32)
        .value("int64", ten::data_type::int64)
        .value("uint32", ten::data_type::uint32)
        .value("uint64", ten::data_type::uint64)
        .value("complex64", ten::data_type::complexfloat32)
        .value("complex128", ten::data_type::complexfloat64);
}

}
