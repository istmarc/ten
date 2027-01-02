#include <ten/bindings/module.hxx>

#include <ten/images/image.hxx>
#include <ten/images/io.hxx>

namespace ten::python {

void bind_image(py::module_& module) {

    auto images = module.def_submodule(
        "images",
        "Image containers and image I/O"
    );

    py::enum_<ten::image_format>(
        images,
        "format"
    )
        .value("grayscale", ten::image_format::grayscale)
        .value("grayscale_alpha", ten::image_format::grayscale_alpha)
        .value("rgb", ten::image_format::rgb)
        .value("rgba", ten::image_format::rgba);

    py::enum_<ten::image_layout>(
        images,
        "layout"
    )
        .value("interleaved", ten::image_layout::interleaved)
        .value("planar", ten::image_layout::planar);

    py::class_<ten::image_u8>(
        images,
        "image_u8"
    )
        .def(
            py::init<
                std::size_t,
                std::size_t,
                ten::image_format,
                ten::image_layout
            >(),
            py::arg("width"),
            py::arg("height"),
            py::arg("format") = ten::image_format::rgb,
            py::arg("layout") =
                ten::image_layout::interleaved
        )

        .def_property_readonly(
            "width",
            &ten::image_u8::width
        )

        .def_property_readonly(
            "height",
            &ten::image_u8::height
        )

        .def_property_readonly(
            "channels",
            &ten::image_u8::channels
        )

        .def_property_readonly(
            "empty",
            &ten::image_u8::empty
        );
}

}
