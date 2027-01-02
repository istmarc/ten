# Google tests
include(FetchContent)
FetchContent_Declare(
   googletest
   URL https://github.com/google/googletest/archive/refs/tags/v1.13.0.tar.gz
)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

# BLAS
find_package(BLAS REQUIRED)
message("BLAS linker flags : ${BLAS_LINKER_FLAGS}")
message("BLAS libraries : ${BLAS_LIBRARIES}")
message("BLAS vendor : ${BLA_VENDOR}")

set(LAPACKE -llapacke)

# Tests
add_subdirectory(Tensor)
add_subdirectory(Distributions)
add_subdirectory(Expr)
add_subdirectory(LinearAlgebra)
add_subdirectory(FFT)
add_subdirectory(Learning)
add_subdirectory(KDE)
add_subdirectory(Math)
add_subdirectory(Dataframe)
add_subdirectory(Blas)
add_subdirectory(Image)
add_subdirectory(Gradient)
add_subdirectory(Trees)
