#include <ten/bindings/linear_model.hxx>
#include <ten/learning/linear_model.hxx>

#include <cstddef>
#include <utility>

namespace ten::python {

namespace {

using tensorf32 = ten::tensor<float>;
using tensorf64 = ten::tensor<double>;

using model_f32 = ten::ml::linear_model<float>;
using model_f64 = ten::ml::linear_model<double>;

using method_type = ten::ml::lm_method;
using variant_type = ten::ml::gd_variant;
using options_type = ten::ml::gradient_descent_options;

class python_linear_model {
public:
    explicit python_linear_model(
        method_type method = method_type::qr,
        bool fit_intercept = true,
        options_type options = {})
        : model32_(method, fit_intercept, options),
          model64_(method, fit_intercept, options) {}

    bool fit(
        tensorf32& x,
        const tensorf32& y,
        bool fitted = true) {

        const bool result = model32_.fit(x, y, fitted);

        if (result) {
            active_ = precision::float32;
        }

        return result;
    }

    bool fit(
        tensorf64& x,
        const tensorf64& y,
        bool fitted = true) {

        const bool result = model64_.fit(x, y, fitted);

        if (result) {
            active_ = precision::float64;
        }

        return result;
    }

    tensorf32 predict(const tensorf32& x) {
        if (active_ != precision::float32) {
            throw py::value_error(
                "The model was not fitted using float32 tensors.");
        }

        return model32_.predict(x);
    }

    tensorf64 predict(const tensorf64& x) {
        if (active_ != precision::float64) {
            throw py::value_error(
                "The model was not fitted using float64 tensors.");
        }

        return model64_.predict(x);
    }

    py::object coef() const {
        if (active_ == precision::float32) {
            return py::cast(model32_.coef());
        }

        if (active_ == precision::float64) {
            return py::cast(model64_.coef());
        }

        return py::none();
    }

    py::object fitted() const {
        if (active_ == precision::float32) {
            return py::cast(model32_.fitted());
        }

        if (active_ == precision::float64) {
            return py::cast(model64_.fitted());
        }

        return py::none();
    }

    bool is_fitted() const noexcept {
        return active_ == precision::float32
            ? model32_.is_fitted()
            : active_ == precision::float64
                ? model64_.is_fitted()
                : false;
    }

    bool fit_intercept() const noexcept {
        return active_ == precision::float32
            ? model32_.fit_intercept()
            : model64_.fit_intercept();
    }

    std::size_t n_features() const noexcept {
        return active_ == precision::float32
            ? model32_.n_features()
            : model64_.n_features();
    }

    lapack_int rank() const noexcept {
        return active_ == precision::float32
            ? model32_.rank()
            : model64_.rank();
    }

    lapack_int info() const noexcept {
        return active_ == precision::float32
            ? model32_.info()
            : model64_.info();
    }

    method_type method() const noexcept {
        return active_ == precision::float32
            ? model32_.method()
            : model64_.method();
    }

    std::size_t iterations() const noexcept {
        return active_ == precision::float32
            ? model32_.iterations()
            : model64_.iterations();
    }

    double gradient_error() const noexcept {
        return active_ == precision::float32
            ? model32_.gradient_error()
            : model64_.gradient_error();
    }

    const options_type& gradient_options() const noexcept {
        return active_ == precision::float32
            ? model32_.gradient_options()
            : model64_.gradient_options();
    }

private:
    enum class precision {
        none,
        float32,
        float64
    };

    model_f32 model32_;
    model_f64 model64_;

    precision active_ = precision::none;
};

} // namespace

void bind_linear_model(py::module_& module) {

    py::enum_<method_type>(module, "lm_method")
        .value("qr", method_type::qr)
        .value("lu", method_type::lu)
        .value("svd", method_type::svd)
        .value("gd", method_type::gd);

    py::enum_<variant_type>(module, "gd_variant")
        .value("fixed_step", variant_type::fixed_step)
        .value("backtracking", variant_type::backtracking);

    py::class_<options_type>(module, "gradient_descent_options")
        .def(py::init<>())
        .def_readwrite("variant", &options_type::variant)
        .def_readwrite("max_iterations", &options_type::max_iterations)
        .def_readwrite("tolerance", &options_type::tolerance)
        .def_readwrite("step_size", &options_type::step_size)
        .def_readwrite("initial_step", &options_type::initial_step)
        .def_readwrite(
            "backtracking_factor",
            &options_type::backtracking_factor)
        .def_readwrite(
            "armijo_constant",
            &options_type::armijo_constant)
        .def_readwrite(
            "max_line_search_iterations",
            &options_type::max_line_search_iterations);

    py::class_<python_linear_model>(module, "linear_model")
        .def(
            py::init<method_type, bool, options_type>(),
            py::arg("method") = method_type::qr,
            py::arg("fit_intercept") = true,
            py::arg("gd_options") = options_type{})

        .def(
            "fit",
            py::overload_cast<
                tensorf32&,
                const tensorf32&,
                bool>(&python_linear_model::fit),
            py::arg("x"),
            py::arg("y"),
            py::arg("fitted") = true)

        .def(
            "fit",
            py::overload_cast<
                tensorf64&,
                const tensorf64&,
                bool>(&python_linear_model::fit),
            py::arg("x"),
            py::arg("y"),
            py::arg("fitted") = true)

        .def(
            "predict",
            py::overload_cast<const tensorf32&>(
                &python_linear_model::predict))

        .def(
            "predict",
            py::overload_cast<const tensorf64&>(
                &python_linear_model::predict))

        .def("coef", &python_linear_model::coef)
        .def("fitted", &python_linear_model::fitted)

        .def_property_readonly(
            "is_fitted",
            &python_linear_model::is_fitted)

        .def_property_readonly(
            "fit_intercept",
            &python_linear_model::fit_intercept)

        .def_property_readonly(
            "n_features",
            &python_linear_model::n_features)

        .def_property_readonly(
            "rank",
            &python_linear_model::rank)

        .def_property_readonly(
            "info",
            &python_linear_model::info)

        .def_property_readonly(
            "method",
            &python_linear_model::method)

        .def_property_readonly(
            "iterations",
            &python_linear_model::iterations)

        .def_property_readonly(
            "gradient_error",
            &python_linear_model::gradient_error)

        .def_property_readonly(
            "gradient_options",
            &python_linear_model::gradient_options,
            py::return_value_policy::reference_internal);
}

} // namespace ten::python
