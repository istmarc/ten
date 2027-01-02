#include <ten/bindings/module.hxx>
#include <ten/bindings/linear_model.hxx>

namespace ten::python {

void bind_learning(py::module_& module) {

    auto ml = module.def_submodule(
        "learning",
        "Machine-learning algorithms"
    );

    bind_linear_model(ml);
}

}
