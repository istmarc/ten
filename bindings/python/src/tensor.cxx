#include <ten/bindings/module.hxx>

namespace ten::python {

void bind_tensor_types(py::module_& module) {

    bind_tensor_type<float>(
        module,
        "tensorf32"
    );

    bind_tensor_type<double>(
        module,
        "tensorf64"
    );

    bind_tensor_type<std::int32_t>(
        module,
        "tensori32"
    );

    bind_tensor_type<std::int64_t>(
        module,
        "tensori64"
    );

    bind_tensor_type<std::uint32_t>(
        module,
        "tensoru32"
    );

    bind_tensor_type<std::uint64_t>(
        module,
        "tensoru64"
    );

    bind_tensor_type<std::complex<float>>(
        module,
        "tensorc64"
    );

    bind_tensor_type<std::complex<double>>(
        module,
        "tensorc128"
    );
}

}
