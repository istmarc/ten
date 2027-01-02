#include <ten/bindings/module.hxx>
#include <ten/linalg>

namespace ten::python {

void bind_linalg(py::module_& module) {

    auto linalg = module.def_submodule(
        "linalg",
        "Linear algebra operations"
    );

    linalg.def(
        "dot",
        [](
            const ten::tensor<double>& a,
            const ten::tensor<double>& b) {

            return ten::linalg::dot(a, b);
        }
    );

    linalg.def(
        "norm",
        [](const ten::tensor<double>& a) {
            return ten::linalg::norm(a);
        }
    );
}

}
