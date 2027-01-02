#include <ten/bindings/linear_model.hxx>

#include <ten/learning/linear_model.hxx>

namespace ten::python {

void bind_linear_model(py::module_& module) {

    using model_type = ten::ml::linear_model<double>;
    using method_type = ten::ml::lm_method;
    using variant_type = ten::ml::gd_variant;
    using options_type = ten::ml::gradient_descent_options;

    // Regression solver.
    py::enum_<method_type>(module, "lm_method")
        .value("qr", method_type::qr)
        .value("lu", method_type::lu)
        .value("svd", method_type::svd)
        .value("gd", method_type::gd)
        .export_values();

    // Gradient descent variant.
    py::enum_<variant_type>(module, "gd_variant")
        .value("fixed_step", variant_type::fixed_step)
        .value("backtracking", variant_type::backtracking)
        .export_values();

    // Gradient descent configuration.
    py::class_<options_type>(
        module,
        "gradient_descent_options"
    )
        .def(py::init<>())

        .def_readwrite(
            "variant",
            &options_type::variant
        )

        .def_readwrite(
            "max_iterations",
            &options_type::max_iterations
        )

        .def_readwrite(
            "tolerance",
            &options_type::tolerance
        )

        .def_readwrite(
            "step_size",
            &options_type::step_size
        )

        .def_readwrite(
            "initial_step",
            &options_type::initial_step
        )

        .def_readwrite(
            "backtracking_factor",
            &options_type::backtracking_factor
        )

        .def_readwrite(
            "armijo_constant",
            &options_type::armijo_constant
        )

        .def_readwrite(
            "max_line_search_iterations",
            &options_type::max_line_search_iterations
        );

    // Linear regression model.
    py::class_<model_type>(
        module,
        "linear_model"
    )
        .def(
            py::init<
                method_type,
                bool,
                options_type
            >(),
            py::arg("method") = method_type::qr,
            py::arg("fit_intercept") = true,
            py::arg("gd_options") = options_type{}
        )

        .def(
            "fit",
            &model_type::fit,
            py::arg("x"),
            py::arg("y"),
            py::arg("fitted") = true
        )

        .def(
            "predict",
            &model_type::predict,
            py::arg("x")
        )

        .def(
            "coef",
            &model_type::coef
        )

        .def(
            "fitted",
            &model_type::fitted
        )

        .def_property_readonly(
            "is_fitted",
            &model_type::is_fitted
        )

        .def_property_readonly(
            "fit_intercept",
            &model_type::fit_intercept
        )

        .def_property_readonly(
            "n_features",
            &model_type::n_features
        )

        .def_property_readonly(
            "rank",
            &model_type::rank
        )

        .def_property_readonly(
            "info",
            &model_type::info
        )

        .def_property_readonly(
            "method",
            &model_type::method
        )

        .def_property_readonly(
            "iterations",
            &model_type::iterations
        )

        .def_property_readonly(
            "gradient_error",
            &model_type::gradient_error
        )

        .def_property_readonly(
            "gradient_options",
            &model_type::gradient_options,
            py::return_value_policy::reference_internal
        );
}

}
