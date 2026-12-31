Initialization
==============

Ten provides several ways to initialize tensors, from constant-valued
arrays to numerical sequences and randomly generated data.

This page describes the available initialization functions and illustrates
how to use them.

Constant initialization
-----------------------

Zeros
~~~~~

``ten::zeros<T>(shape)`` creates a tensor whose elements are initialized
to zero.

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       auto x = ten::zeros<double>({2, 3, 4});
   }

Ones
~~~~

``ten::ones<T>(shape)`` creates a tensor filled with ones.

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       auto x = ten::ones<float>({2, 3, 4});
   }

Fill
~~~~

``ten::fill<T>(shape, value)`` creates a tensor whose elements are
initialized to a specified value.

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       auto x = ten::fill<double>({2, 3, 4}, 1.5);
   }

These functions are useful when constructing initial states, masks,
constant matrices, and temporary arrays.

Sequence initialization
-----------------------

Range
~~~~~

``ten::range<T>(shape)`` creates a sequence of values.

.. code-block:: cpp

   #include <iostream>

   #include <ten/tensor>
   #include <ten/io>

   int main() {
       auto x = ten::range<double>({10});

       std::cout << x << '\n';
   }

A multidimensional shape can also be supplied:

.. code-block:: cpp

   auto A = ten::range<double>({2, 3, 4});

Linear
~~~~~~

``ten::linear<T>(shape, start, end)`` creates a linearly spaced tensor
over a specified interval.

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       auto x = ten::linear<double>({10}, 0.0, 10.0);
   }

A multidimensional shape can be used as well:

.. code-block:: cpp

   auto A = ten::linear<double>({2, 3, 4}, 0.0, 10.0);

Random initialization
---------------------

TEN provides functions for generating tensors with random values.
Include ``<ten/random>`` to use these functions.

Uniform distribution
~~~~~~~~~~~~~~~~~~~~

``ten::rand_unif<T>(shape, lower, upper)`` creates a tensor whose
elements are sampled from a uniform distribution between the specified
bounds.

The default interval is ``[0, 1]``.

.. code-block:: cpp

   #include <ten/tensor>
   #include <ten/random>

   int main() {
       // Uniform distribution on [0, 1].
       auto x = ten::rand_unif<double>({100});

       // Uniform distribution on [-1, 1].
       auto y = ten::rand_unif<double>({100}, -1.0, 1.0);

       // Random matrix.
       auto A = ten::rand_unif<double>({10, 10}, 0.0, 5.0);
   }

Normal distribution
~~~~~~~~~~~~~~~~~~~

``ten::rand_norm<T>(shape, mean, std)`` creates a tensor whose elements
are sampled from a normal distribution with the specified mean and
standard deviation.

The default parameters are mean 0 and standard deviation 1.

.. code-block:: cpp

   #include <ten/tensor>
   #include <ten/random>

   int main() {
       // Standard normal distribution.
       auto x = ten::rand_norm<double>({100});

       // Normal distribution with mean 5 and standard deviation 2.
       auto y = ten::rand_norm<double>({100}, 5.0, 2.0);

       // Random matrix.
       auto A = ten::rand_norm<double>({10, 10}, 0.0, 1.0);
   }

Initialization parameters
~~~~~~~~~~~~~~~~~~~~~~~~~

The random initialization functions also accept additional parameters:

.. code-block:: cpp

   auto x = ten::rand_unif<double>(
       {100},
       0.0,                         // Lower bound
       1.0,                         // Upper bound
       false,                       // requires_grad
       ten::storage_order::col_major
   );

   auto y = ten::rand_norm<double>(
       {100},
       0.0,                         // Mean
       1.0,                         // Standard deviation
       false,                       // requires_grad
       ten::storage_order::col_major
   );

The last two parameters specify whether the tensor requires gradients
and the requested storage order.

Tensor constructors
-------------------

Besides factory functions, tensors can be initialized directly through
their constructors.

Shape-only construction
~~~~~~~~~~~~~~~~~~~~~~~

A tensor can be constructed by specifying its dimensions:

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       ten::vector<double> x({10});
       ten::matrix<double> A({3, 4});
       ten::tensor<double> T({2, 3, 4});
   }

Construction from data
~~~~~~~~~~~~~~~~~~~~~~

A tensor can also be constructed from a shape and an initializer list
of values:

.. code-block:: cpp

   #include <ten/tensor>

   int main() {
       ten::tensor<double> A(
           {2, 3},
           {1.0, 2.0, 3.0,
            4.0, 5.0, 6.0}
       );
   }

The number of supplied values should match the number of elements
specified by the shape.

Combining initialization methods
--------------------------------

Initialization functions can be combined with tensor arithmetic to
construct more elaborate initial states.

For example, the following program constructs a matrix with a constant
offset and a linearly generated component.

.. code-block:: cpp

   #include <iostream>

   #include <ten/tensor>
   #include <ten/io>

   int main() {
       auto A = ten::range<double>({3, 3});
       auto B = ten::fill<double>({3, 3}, 10.0);

       auto C = A + B;

       std::cout << C << '\n';
   }

Choosing an initialization method
---------------------------------

The following table summarizes the available functions.

+----------------------+------------------------------------------+
| Function             | Purpose                                  |
+======================+==========================================+
| ``zeros<T>(shape)``  | Initialize all elements to zero          |
+----------------------+------------------------------------------+
| ``ones<T>(shape)``   | Initialize all elements to one           |
+----------------------+------------------------------------------+
| ``fill<T>(shape,v)`` | Initialize all elements to a value       |
+----------------------+------------------------------------------+
| ``range<T>(shape)``  | Generate a sequence                      |
+----------------------+------------------------------------------+
| ``linear<T>(...)``   | Generate linearly spaced values          |
+----------------------+------------------------------------------+
| ``rand_unif<T>(...)``| Generate uniformly distributed values    |
+----------------------+------------------------------------------+
| ``rand_norm<T>(...)``| Generate normally distributed values     |
+----------------------+------------------------------------------+

Further reading
---------------

* :doc:`getting_started` — tensor creation and basic operations.
* :doc:`operators` — tensor arithmetic.
* :doc:`functions` — mathematical functions.
* :doc:`distributions` — probability distributions.
* :doc:`random` — random number generation.

