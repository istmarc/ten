Ten documentation
=================

**Ten** is a modern, header-only C++26 library for high-performance
scientific computing, numerical analysis, and machine learning.

It provides a unified interface for multidimensional tensors, mathematical
expressions, linear algebra, statistics, probability, optimization, and
scientific algorithms. Ten combines modern C++ abstractions with efficient
numerical kernels and BLAS/LAPACK integration.

Whether you are developing numerical applications, implementing scientific
algorithms, or experimenting with machine learning, Ten provides the
foundations for expressive and efficient computation.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   getting_started
   initialization
   random
   examples

.. toctree::
   :maxdepth: 2
   :caption: Core tensor programming

   operators
   functions
   broadcast
   reshape
   sort
   serialization
   dataframe
   image

.. toctree::
   :maxdepth: 2
   :caption: Mathematics, Numerical analysis and Statistics

   math
   linear_algebra
   linear_system
   least_squares
   multilinear_algebra
   optimization
   histogram
   statistics
   distributions

.. toctree::
   :maxdepth: 2
   :caption: Probability and stochastic processes

   probability
   mcmc
   process

.. toctree::
   :maxdepth: 2
   :caption: Time series

   time_series

.. toctree::
   :maxdepth: 2
   :caption: Differential equations

   odes
   pdes

.. toctree::
   :maxdepth: 2
   :caption: Machine learning

   machine_learning
   neural
   advanced
   benchmarks

.. toctree::
   :maxdepth: 2
   :caption: API and interoperability

   cpp_api
   python_api
   torch_numpy

.. toctree::
   :maxdepth: 2
   :caption: Documentation en français

   cpp_french
   python_french

A first Ten program
-------------------

The following example demonstrates several central features of TEN:

* Creating and initializing multidimensional tensors.
* Generating sequences and random data.
* Composing mathematical expressions.
* Performing matrix multiplication.
* Computing a QR factorization.
* Solving a linear system.

.. code-block:: cpp

   #include <iostream>

   #include <ten/tensor>
   #include <ten/io>
   #include <ten/random>
   #include <ten/linalg>

   int main() {
       // 1. Tensor creation
       auto x = ten::range<double>({5});
       auto A = ten::ones<double>({3, 3});

       A(0, 0) = 4.0;
       A(1, 1) = 5.0;
       A(2, 2) = 6.0;

       std::cout << "Vector x:\n" << x << '\n';
       std::cout << "Matrix A:\n" << A << '\n';

       // 2. Mathematical expressions
       auto expression = ten::sqrt(2.0 * x + 1.0);
       auto result = expression.eval();

       std::cout << "sqrt(2*x + 1):\n"
                 << result << '\n';

       // 3. Matrix multiplication
       auto B = ten::ones<double>({3, 3});
       auto C = A * B;

       std::cout << "A * B:\n" << C << '\n';

       // 4. QR factorization
       auto [Q, R] = ten::linalg::qr(A);

       std::cout << "Q:\n" << Q << '\n';
       std::cout << "R:\n" << R << '\n';

       // 5. Linear system
       ten::tensor<double> b({3}, {1.0, 2.0, 3.0});

       ten::linalg::linear_system<double> solver;

       if (solver.solve(A, b)) {
           std::cout << "Solution:\n"
                     << solver.solution() << '\n';
       }

       return 0;
   }

This example illustrates the high-level programming interface. Individual
documentation chapters explain the available algorithms, options, and
mathematical details.


Main capabilities
-----------------

Tensor programming
~~~~~~~~~~~~~~~~~~

Ten provides dynamically sized multidimensional tensors with support for
different storage layouts, indexing, slicing, views, and mathematical
operations.

Linear algebra
~~~~~~~~~~~~~~

The linear algebra module provides matrix and vector operations, matrix
factorizations, norms, and solvers. BLAS and LAPACK can be used to accelerate
numerical computations.

Numerical methods
~~~~~~~~~~~~~~~~~

Ten includes numerical tools for optimization, least-squares problems,
statistics, probability, and differential equations.

Machine learning
~~~~~~~~~~~~~~~~

The machine-learning module provides numerical algorithms and model
implementations built on top of Ten's tensor and linear algebra facilities.

Python interoperability
~~~~~~~~~~~~~~~~~~~~~~~

The `tenpy <https://github.com/istmarc/tenpy>`_ project provides Python
bindings to make TEN functionality available in Python workflows.


Installation and requirements
-----------------------------

Ten requires a C++26-compatible compiler and CMake.

Depending on the functionality used, BLAS and LAPACK development libraries
may also be required.

For installation instructions, compiler requirements, and build options,
see :doc:`installation`.

Using TEN in a CMake project
----------------------------

After installing TEN, use its CMake package:

.. code-block:: cmake

   find_package(ten CONFIG REQUIRED)

   add_executable(my_application main.cxx)

   target_link_libraries(
       my_application
       PRIVATE ten::ten
   )

TEN is distributed as a header-only interface library.


Documentation and resources
---------------------------

* `GitHub repository <https://github.com/istmarc/ten>`_
* `Python bindings — tenpy <https://github.com/istmarc/tenpy>`_
* `Issue tracker <https://github.com/istmarc/ten/issues>`_

Ten is actively developed. Consult the repository for the latest implementation
status, supported functionality, and contribution guidelines.

