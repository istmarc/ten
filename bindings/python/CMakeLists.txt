cmake_minimum_required(VERSION 3.25)

project(ten_python LANGUAGES CXX)

find_package(Python3 REQUIRED COMPONENTS
    Interpreter
    Development.Module
    NumPy
)

find_package(pybind11 CONFIG REQUIRED)

if(NOT TARGET ten::ten)
    add_subdirectory(
        "${CMAKE_CURRENT_LIST_DIR}/../.."
        "${CMAKE_BINARY_DIR}/ten"
    )
endif()

# BLAS
find_package(BLAS REQUIRED)
message("BLAS linker flags : ${BLAS_LINKER_FLAGS}")
message("BLAS libraries : ${BLAS_LIBRARIES}")
message("BLAS vendor : ${BLA_VENDOR}")

set(LAPACKE -llapacke)

find_path(STB_INCLUDE_DIR
    NAMES stb_image.h
    PATH_SUFFIXES stb
    REQUIRED
)

pybind11_add_module(tenlib
    src/module.cxx
    src/tensor.cxx
    src/functions.cxx
    src/linalg.cxx
    src/learning.cxx
    src/linear_model.cxx
    src/neural.cxx
    src/image.cxx
)

target_compile_features(tenlib PRIVATE cxx_std_26)

target_include_directories(tenlib PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../.."
    ${STB_INCLUDE_DIR}
)

target_link_libraries(tenlib PRIVATE
    ten::ten
    Python3::NumPy
    BLAS::BLAS
    ${LAPACKE}
)

set_target_properties(tenlib PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY
        "${CMAKE_CURRENT_BINARY_DIR}"
)

set_target_properties(tenlib PROPERTIES
    PREFIX ""
    OUTPUT_NAME "ten"
)

# Install into the active Python installation.
install(TARGETS tenlib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION lib
)
