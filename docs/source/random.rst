Random number generation
========================

Ten provides functions for generating tensors filled with random values. The
current API includes uniform and normal distributions.

Include the random-number header:

.. code-block:: cpp

   #include <ten/random>

Uniform random tensors
----------------------

Use :cpp:func:`ten::rand_unif` to generate values from a uniform real
distribution.

The scalar-type overload has the following form:

.. code-block:: cpp

   ten::rand_unif<T>(
       shape,
       lower_bound,
       upper_bound,
       requires_grad,
       order
   );

- ``T``: element type, either ``float`` or ``double`` (default: ``float``).
- ``shape``: tensor dimensions, supplied as a ``std::vector<std::size_t>``
  or an initializer list.
- ``lower_bound``: lower bound of the distribution (default: ``0``).
- ``upper_bound``: upper bound of the distribution (default: ``1``).
- ``requires_grad``: whether gradient tracking is enabled (default: ``false``).
- ``order``: storage order (default: ``ten::storage_order::col_major``).

For example, generate a 2-by-3 tensor with values drawn between -1 and 1:

.. code-block:: cpp

   auto x = ten::rand_unif<double>({2, 3}, -1.0, 1.0);

The default bounds can be used when values in the unit interval are desired:

.. code-block:: cpp

   auto u = ten::rand_unif<float>({100});

Normal random tensors
---------------------

Use :cpp:func:`ten::rand_norm` to generate values from a normal
(Gaussian) distribution.

The scalar-type overload has the following form:

.. code-block:: cpp

   ten::rand_norm<T>(
       shape,
       mean,
       std,
       requires_grad,
       order
   );

- ``T``: element type, either ``float`` or ``double`` (default: ``float``).
- ``shape``: tensor dimensions, supplied as a ``std::vector<std::size_t>``
  or an initializer list.
- ``mean``: distribution mean (default: ``0``).
- ``std``: distribution standard deviation (default: ``1``).
- ``requires_grad``: whether gradient tracking is enabled (default: ``false``).
- ``order``: storage order (default: ``ten::storage_order::col_major``).

For example, generate a 3-by-3 tensor from a standard normal distribution:

.. code-block:: cpp

   auto z = ten::rand_norm<double>({3, 3});

To use a different mean and standard deviation:

.. code-block:: cpp

   auto samples = ten::rand_norm<double>({1000}, 2.0, 0.5);

Using a custom tensor type
--------------------------

Both generators also provide overloads that accept a tensor type as the
template argument. This allows the generated values to be stored in a
compatible tensor type:

.. code-block:: cpp

   using tensor_type = ten::tensor<double>;

   auto x = ten::rand_unif<tensor_type>({4, 4}, 0.0, 1.0);
   auto y = ten::rand_norm<tensor_type>({4, 4}, 0.0, 1.0);

Reproducibility
---------------

Ten uses a shared random-number engine. Set its seed with
:cpp:func:`ten::set_seed` to make a sequence of random draws reproducible:

.. code-block:: cpp

   ten::set_seed(12345);

   auto first = ten::rand_unif<double>({2, 3});

   ten::set_seed(12345);

   auto second = ten::rand_unif<double>({2, 3});

The two tensors are generated from the same seed and sequence of calls, so
they contain the same values when run with the same implementation.

Complete example
----------------

.. code-block:: cpp

   #include <iostream>
   #include <ten/random>

   int main() {
       ten::set_seed(42);

       auto uniform_samples = ten::rand_unif<double>({2, 3}, -1.0, 1.0);
       auto normal_samples = ten::rand_norm<double>({2, 3}, 0.0, 1.0);

       std::cout << "Uniform samples:\n" << uniform_samples << '\n';
       std::cout << "Normal samples:\n" << normal_samples << '\n';

       return 0;
   }

Notes
-----

- The scalar-type overloads currently support ``float`` and ``double``.
- Both generators fill the tensor by drawing one sample per element.
- The default storage order is column-major.
- The random engine is shared by Ten's distribution utilities. Calling
  :cpp:func:`ten::set_seed` resets that engine and therefore affects
  subsequent random draws.

