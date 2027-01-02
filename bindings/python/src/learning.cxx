#include <ten/bindings/module.hxx>

#include <ten/learning/linear_model.hxx>
#include <ten/learning/kde.hxx>
#include <ten/learning/histogram.hxx>

namespace ten::python {

void bind_learning(py::module_& module) {

    auto ml = module.def_submodule(
        "learning",
        "Machine-learning algorithms"
    );

    py::class_<ten::ml::linear_model<double>>(
        ml,
        "linear_model"
    )
        .def(py::init<>())

        .def(
            "fit",
            &ten::ml::linear_model<double>::fit
        )

        .def(
            "predict",
            &ten::ml::linear_model<double>::predict
        )

        .def_property_readonly(
            "is_fitted",
            &ten::ml::linear_model<double>::is_fitted
        );
}

}
