#include <ten/bindings/module.hxx>
#include <ten/functional.hxx>

namespace ten::python {

void bind_functions(py::module_& module) {

    module.def(
        "sqrt",
        [](ten::tensor<double>& x) {
            return ten::sqrt(x).eval();
        }
    );

    module.def(
        "sqr",
        [](ten::tensor<double>& x) {
            return ten::sqr(x).eval();
        }
    );

    module.def(
        "abs",
        [](ten::tensor<double>& x) {
            return ten::abs(x).eval();
        }
    );

    module.def(
        "exp",
        [](ten::tensor<double>& x) {
            return ten::exp(x).eval();
        }
    );

    module.def(
        "log",
        [](ten::tensor<double>& x) {
            return ten::log(x).eval();
        }
    );

    module.def(
        "sin",
        [](ten::tensor<double>& x) {
            return ten::sin(x).eval();
        }
    );

    module.def(
        "cos",
        [](ten::tensor<double>& x) {
            return ten::cos(x).eval();
        }
    );

    module.def(
        "tan",
        [](ten::tensor<double>& x) {
            return ten::tan(x).eval();
        }
    );

    module.def(
        "sum",
        [](ten::tensor<double>& x) {
            return ten::sum(x).eval();
        }
    );

    module.def(
        "mean",
        [](ten::tensor<double>& x) {
            return ten::mean(x).eval();
        }
    );

    module.def(
        "min",
        [](ten::tensor<double>& x) {
            return ten::min(x).eval();
        }
    );

    module.def(
        "max",
        [](ten::tensor<double>& x) {
            return ten::max(x).eval();
        }
    );
}

}
