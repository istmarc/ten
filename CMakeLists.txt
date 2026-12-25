cmake_minimum_required(VERSION 3.25)

project(ten VERSION 0.1.1
	DESCRIPTION "A header only C++ tensor and mathematical library."
	HOMEPAGE_URL "https://github.com/istmarc/ten"
	LANGUAGES CXX
)

include(GNUInstallDirs)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CMakePackageConfigHelpers)

# Compiler options
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Require at least C++26
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_CXX_COMPILER_VERSION VERSION_LESS 15)
  message(FATAL_ERROR "ten requires GCC 15 or newer.")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND
       CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19)
  message(FATAL_ERROR "ten requires Clang 19 or newer.")
elseif(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang|MSVC")
  message(FATAL_ERROR "${CMAKE_CXX_COMPILER_ID} not valid C++26 compiler.")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "AppleClang|MSVC")
  message(WARNING "C++26 pack-indexing support not tested for ${CMAKE_CXX_COMPILER_ID}; the smoke test will verify it.")
endif()

add_library(ten INTERFACE)
add_library(ten::ten ALIAS ten)
target_compile_features(ten INTERFACE cxx_std_26)

option(TEN_BLAS "Enable BLAS" ON)
if (TEN_BLAS)
	find_package(BLAS REQUIRED)
	if(NOT APPLE)
		find_path(CBLAS_INCLUDE_DIR NAMES cblas.h)
		if(NOT CBLAS_INCLUDE_DIR)
			message(FATAL_ERROR
				"ten requires the CBLAS development headers (cblas.h) in addition to BLAS.")
		endif()
	endif()
	target_link_libraries(ten INTERFACE BLAS::BLAS)
endif()

if(NOT APPLE)
	target_include_directories(ten INTERFACE
		$<BUILD_INTERFACE:${CBLAS_INCLUDE_DIR}>
	)
endif()

target_include_directories(ten INTERFACE
	$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
	$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

option(TEN_NATIVE_OPTIMIZATION "Enable -march=native" ON)
if(TEN_NATIVE_OPTIMIZATION AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-march=native)
endif()

# Smoke test
include(CTest)
if(BUILD_TESTING)
	add_executable(ten_smoke tests/smoke.cxx)
	target_link_libraries(ten_smoke PRIVATE ten::ten)
	add_test(NAME ten.smoke COMMAND ten_smoke)
endif()


# Target paths
install(TARGETS ten EXPORT ${PROJECT_NAME}_Targets
	ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
	LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
	RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

# Version
include(CMakePackageConfigHelpers)

# Targets to install
install(TARGETS ten EXPORT tenTargets)
install(DIRECTORY ten DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/tenConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tenConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/tenConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ten"
)

install(EXPORT tenTargets
  FILE tenTargets.cmake
  NAMESPACE ten::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ten"
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/tenConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/tenConfigVersion.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ten"
)

option(TEN_TESTS "Build the test suite" OFF)
option(TEN_EXAMPLES "Build the examples" OFF)
option(TEN_DOCS "Build the documentation" OFF)
option(TEN_PYTHON "Build the Python bindings" OFF)

# Build the tests
if (TEN_TESTS)
	enable_testing()
	add_subdirectory(tests)
endif()

# Build the examples
if (TEN_EXAMPLES)
	add_subdirectory(examples)
endif()

# Build the docs
if (TEN_DOCS)
	add_subdirectory(docs)
endif()

# Python bindings
if (TEN_PYTHON)
	add_subdirectory(bindings)
endif()

