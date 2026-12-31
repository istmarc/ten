Getting started
===============

This tutorial introduces the main features of Ten, a header-only C++26
library for multidimensional arrays and numerical computing.

It covers:

* creating and initializing tensors;
* accessing and modifying elements;
* understanding tensor dimensions and storage;
* copying tensors;
* composing mathematical expressions;
* performing matrix operations.

For installation and compiler requirements, see :doc:`installation`.

Your first Ten program
----------------------

The following program creates two matrices, performs an element-wise
addition, and prints the result.

.. code-block:: cpp

   #include <iostream>

   #include <ten/tensor>
   #include <ten/io>

   int main() {
       // Create a 3 x 3 matrix.
       ten::tensor<double> A({3, 3});

       // Initialize every element to 1.
       A = 1.0;

       // Modify the diagonal.
       A(0, 0) = 4.0;
       A(1, 1) = 5.0;
       A(2, 2) = 6.0;

       // Create a matrix filled with ones.
       auto B = ten::ones<double>({3, 3});

       // Perform element-wise addition.
       auto C = A + B;

       std::cout << "A:\n" << A << '\n';
       std::cout << "B:\n" << B << '\n';
       std::cout << "C:\n" << C << '\n';

       return 0;
   }

Compile the program using a C++26-compatible compiler and the Ten
include directory. If BLAS integration is enabled, link the appropriate
BLAS implementation as described in :doc:`installation`.

Tensor fundamentals
-------------------

The central abstraction in TEN is ``ten::tensor<T>``. It represents a
dynamically sized multidimensional array whose elements have type ``T``.

A tensor can represent:

* a scalar-like one-element tensor;
* a vector;
* a matrix;
* a higher-dimensional array.

Creating tensors
~~~~~~~~~~~~~~~~

A tensor is constructed by providing its dimensions as a shape.

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       // A vector with 10 elements.
       ten::tensor<double> x({10});

       // A 3 x 4 matrix.
       ten::tensor<double> A({3, 4});

       // A 2 x 3 x 4 tensor.
       ten::tensor<double> T({2, 3, 4});
   }

The shape determines the number of elements in the tensor. For example,
a tensor with shape ``{2, 3, 4}`` contains 24 elements.

TEN also provides convenient aliases for common tensor shapes:

.. code-block:: cpp

   ten::vector<double> x({10});
   ten::matrix<double> A({3, 4});

Initializing tensors
~~~~~~~~~~~~~~~~~~~~

A tensor can be initialized with a scalar value using assignment:

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       ten::tensor<double> A({3, 3});

       // Fill all elements with zero.
       A = 0.0;

       // Fill all elements with the same value.
       A = 2.5;
   }

Factory functions provide convenient ways to create initialized
tensors:

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       auto Z = ten::zeros<double>({3, 3});
       auto O = ten::ones<double>({3, 3});
       auto F = ten::fill<double>({3, 3}, 0.5);
   }

A tensor can also be constructed from an initializer list of values by default in column major order:

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       ten::tensor<double> A(
           {2, 3},
           {1.0, 2.0, 3.0,
            4.0, 5.0, 6.0});
   }

Indexing and element access
---------------------------

Multidimensional indexing
~~~~~~~~~~~~~~~~~~~~~~~~~

The ``operator()`` provides access to elements using one index per
dimension.

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       ten::tensor<double> A({2, 3});

       A(0, 0) = 1.0;
       A(0, 1) = 2.0;
       A(0, 2) = 3.0;

       A(1, 0) = 4.0;
       A(1, 1) = 5.0;
       A(1, 2) = 6.0;
   }

Linear indexing
~~~~~~~~~~~~~~~

The ``operator[]`` provides access to the underlying linear sequence
of elements.

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       ten::tensor<double> A({2, 3});

       for (std::size_t i = 0; i < A.size(); ++i) {
           A[i] = static_cast<double>(i);
       }
   }

For a multidimensional tensor, linear indexing follows its storage
layout.

Tensor properties
~~~~~~~~~~~~~~~~~

TEN provides member functions to inspect the dimensions and total
number of elements.

* ``rank()`` returns the number of dimensions.
* ``dim(n)`` returns the size of dimension ``n``.
* ``size()`` returns the total number of elements.

.. code-block:: cpp

   #include <iostream>

   #include <ten/tensor>

   int main() {
       ten::tensor<double> A({2, 3, 4});

       std::cout << "Rank: " << A.rank() << '\n';

       std::cout << "Dimension 0: " << A.dim(0) << '\n';
       std::cout << "Dimension 1: " << A.dim(1) << '\n';
       std::cout << "Dimension 2: " << A.dim(2) << '\n';

       std::cout << "Number of elements: " << A.size() << '\n';
   }

The expected rank is 3, and the tensor contains 24 elements.

Storage layout
--------------

Ten supports column-major and row-major storage layouts.

In column-major layout, elements belonging to the same column are
stored contiguously. This is the default layout described by the
current tensor interface.

Storage layout matters when interoperating with numerical libraries
such as BLAS and LAPACK, or when writing algorithms that traverse
tensor elements directly.

For more information about the available layout functionality,
consult the tensor API documentation.

Copying and sharing tensors
---------------------------

Tensor copies and explicit data copies should be distinguished.

In general, TEN operations avoid unnecessary data copies. To request
an independent copy of a tensor, use ``copy()``.

.. code-block:: cpp

   #include <iostream>

   #include <ten/tensor>
   #include <ten/io>

   int main() {
       ten::tensor<double> A({2, 3});

       for (std::size_t i = 0; i < A.size(); ++i) {
           A[i] = static_cast<double>(i);
       }

       // Explicitly create an independent copy.
       auto B = A.copy();

       std::cout << "Original:\n" << A << '\n';
       std::cout << "Copy:\n" << B << '\n';
   }

Use ``copy()`` when an algorithm requires an independent tensor
whose modifications must not affect the original data.

Rows and columns
----------------

For matrices, Ten provides row and column accessors.

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       ten::tensor<double> A({4, 4});

       A = 0.0;

       // Assign values to a row.
       A.row(0) = 2.0;

       // Assign values to a column.
       A.col(1) = 3.0;
   }

Mathematical expressions
------------------------

Ten provides mathematical operations that can be composed into
expressions. Instead of explicitly creating an intermediate tensor for every
operation, expressions can be chained and evaluated when needed.

Element-wise operations
~~~~~~~~~~~~~~~~~~~~~~~

Consider the following expression:

.. code-block:: cpp

   #include <iostream>

   #include <ten/tensor>
   #include <ten/io>

   int main() {
       auto x = ten::range<double>({10});

       // Compose a mathematical expression.
       auto expression = ten::sqrt(2.0 * x + 1.0);

       // Evaluate the expression.
       auto result = expression.eval();

       std::cout << result << '\n';
   }

Here, ``range`` creates a sequence, while ``sqrt`` applies the square
root operation to the expression.

The ``eval()`` member function evaluates the expression and produces
a tensor containing the result.

Matrix operations
-----------------

TEN distinguishes between element-wise operations and matrix
multiplication according to the operands.

For example, consider two matrices:

.. code-block:: cpp

   #include <iostream>

   #include <ten/tensor>
   #include <ten/io>

   int main() {
       auto A = ten::range<double>({2, 3});
       auto B = ten::range<double>({3, 4});
       auto C = ten::range<double>({2, 4});

       // Matrix multiplication followed by addition.
       C = A * B + C;

       std::cout << C << '\n';
   }

The product ``A * B`` is a matrix multiplication because the
dimensions are compatible:

* ``A`` has shape ``{2, 3}``;
* ``B`` has shape ``{3, 4}``;
* the product has shape ``{2, 4}``.

The result can therefore be added to ``C``, which also has shape
``{2, 4}``.

Random tensors
--------------

Ten provides random tensor generation functions.

For example, random tensors can be generated using uniform and normal
distributions:

.. code-block:: cpp

   #include <ten/tensor>
   #include <ten/random>

   int main() {
       // Uniformly distributed random values.
       auto U = ten::rand_unif<double>({100, 100});

       // Normally distributed random values.
       auto N = ten::rand_norm<double>({100, 100});
   }

Further reading
---------------

The following documentation pages introduce additional functionality:

* :doc:`initialization` — tensor initialization techniques.
* :doc:`operators` — arithmetic and tensor operators.
* :doc:`functions` — mathematical functions.
* :doc:`reshape` — changing tensor shapes.
* :doc:`broadcast` — broadcasting operations.
* :doc:`serialization` — saving and loading tensor data.
* :doc:`linear_algebra` — matrix decompositions and linear algebra.
* :doc:`linear_system` — solving linear systems.
* :doc:`least_squares` — least-squares algorithms.
* :doc:`math` — additional mathematical functionality.
* :doc:`examples` — more complete examples.
* :doc:`cpp_api` — C++ API reference.

