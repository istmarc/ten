Installation
============

Ten is a header-only C++26 library for numerical and scientific computing. It can be installed from source using CMake.

This page covers:

* compiler and dependency requirements;
* building and installing Ten;
* configuring optional components;
* using Ten from another CMake project.

Requirements
------------

Compiler
~~~~~~~~

TEN requires a compiler with C++26 support.

The currently specified minimum compiler versions are:

* GCC 15 or newer;
* Clang 19 or newer.

CMake
~~~~~

CMake 3.25 or newer is required.

Numerical libraries
~~~~~~~~~~~~~~~~~~~

BLAS and CBLAS are enabled by default.

On Linux, install the BLAS development package and the CBLAS headers
provided by your distribution. On macOS, the system Accelerate framework
can provide the relevant numerical routines.

If BLAS integration is disabled, configure the project with
``-DTEN_BLAS=OFF``. BLAS-dependent functionality will then be unavailable.

Getting the source
------------------

Clone the repository:

.. code-block:: bash

   git clone https://github.com/istmarc/ten.git
   cd ten

Building TEN
------------

Configure the project:

.. code-block:: bash

   cmake -S . -B build

Build it:

.. code-block:: bash

   cmake --build build --parallel

Installing
----------

Install TEN using CMake:

.. code-block:: bash

   cmake --install build

To install into a custom directory:

.. code-block:: bash

   cmake --install build --prefix /usr/local

To select the installation prefix during configuration instead:

.. code-block:: bash

   cmake -S . -B build \
       -DCMAKE_INSTALL_PREFIX=/usr/local

   cmake --build build --parallel
   cmake --install build

The installation contains the TEN headers and CMake package configuration
files.

Using Ten in a CMake project
----------------------------

After installation, Ten can be consumed through its exported CMake target,
``ten::ten``.

For example, consider the following project structure:

.. code-block:: text

   my_application/
      CMakeLists.txt
      main.cxx

The application's ``CMakeLists.txt`` can contain:

.. code-block:: cmake

   cmake_minimum_required(VERSION 3.25)

   project(my_application LANGUAGES CXX)

   set(CMAKE_CXX_STANDARD 26)
   set(CMAKE_CXX_STANDARD_REQUIRED ON)
   set(CMAKE_CXX_EXTENSIONS OFF)

   find_package(BLAS REQUIRED)
   find_package(ten CONFIG REQUIRED)

   add_executable(my_application main.cxx)

   target_link_libraries(my_application
       PRIVATE ten::ten
   )

The ``find_package(BLAS REQUIRED)`` call makes the BLAS target available
when the installed Ten target references it.

Build options
-------------

TEN provides CMake options to control optional functionality.

+-----------------------------+----------------------------------+---------+
| Option                      | Description                      | Default |
+=============================+==================================+=========+
| ``TEN_BLAS``                | Enable BLAS integration          | ON      |
+-----------------------------+----------------------------------+---------+
| ``TEN_NATIVE_OPTIMIZATION`` | Enable ``-march=native``         | ON      |
+-----------------------------+----------------------------------+---------+
| ``TEN_TESTS``               | Build the test suite             | OFF     |
+-----------------------------+----------------------------------+---------+
| ``TEN_EXAMPLES``            | Build the examples               | OFF     |
+-----------------------------+----------------------------------+---------+
| ``TEN_DOCS``                | Build the documentation          | OFF     |
+-----------------------------+----------------------------------+---------+
| ``TEN_PYTHON``              | Build the Python bindings        | OFF     |
+-----------------------------+----------------------------------+---------+

For example, to build TEN with tests and examples enabled:

.. code-block:: bash

   cmake -S . -B build \
       -DTEN_TESTS=ON \
       -DTEN_EXAMPLES=ON

   cmake --build build --parallel

To disable native CPU-specific optimization:

.. code-block:: bash

   cmake -S . -B build \
       -DTEN_NATIVE_OPTIMIZATION=OFF

This is useful when building binaries intended to run on different
processor architectures or CPU generations.

Testing
-------

The project provides a smoke test through CTest and a separate test suite
controlled by ``TEN_TESTS``.

To enable the test suite:

.. code-block:: bash

   cmake -S . -B build -DTEN_TESTS=ON
   cmake --build build --parallel

Run the tests with:

.. code-block:: bash

   ctest --test-dir build --output-on-failure

Python bindings
---------------

Python bindings can be enabled with:

.. code-block:: bash

   cmake -S . -B build -DTEN_PYTHON=ON
   cmake --build build --parallel

The Python binding project is maintained separately in the
`tenpy repository <https://github.com/istmarc/tenpy>`_.

Documentation
-------------

To enable documentation building:

.. code-block:: bash

   cmake -S . -B build -DTEN_DOCS=ON
   cmake --build build --parallel

For additional information, see :doc:`getting_started` and the other
sections of the TEN documentation.

Troubleshooting
---------------

**CMake cannot find BLAS**

Make sure that a BLAS implementation and its development files are
installed. Alternatively, disable BLAS integration with
``-DTEN_BLAS=OFF``.

**The compiler does not support C++26**

Use GCC 15 or newer or Clang 19 or newer. The project uses C++26
language features and cannot be compiled as a C++20 or C++23 project.

**The application cannot find Ten headers**

Check that Ten was installed successfully and that the installation
include directory is available to the compiler.

**The application cannot find the Ten CMake package**

Make sure that the installation prefix is included in
``CMAKE_PREFIX_PATH`` or that CMake can otherwise locate the installed
``tenConfig.cmake`` file.

For example:

.. code-block:: bash

   cmake -S . -B build \
       -DCMAKE_PREFIX_PATH=/usr/local

