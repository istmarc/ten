Tensor and expression functions
================================

Ten provides mathematical functions and reduction operations that can be
applied to tensors and tensor expressions. Most functions are defined in
``ten/tensor.hxx`` and use operation implementations from
``ten/functional.hxx``.

Include the tensor interface:

.. code-block:: cpp

   #include <ten/tensor>

The functions in this page are available in the ``ten`` namespace.

Expressions and evaluation
--------------------------

Most elementwise mathematical functions construct an expression rather than
immediately computing a new tensor. This allows several operations to be
combined before evaluation.

Use ``eval()`` to evaluate an expression and obtain its result:

.. code-block:: cpp

   ten::tensor<double> x({3});

   auto expression = ten::sin(x) + ten::cos(x);
   auto result = expression.eval();

Expressions can also be composed with arithmetic operators. See
:doc:`operators` for details.

Reduction functions
-------------------

Reduction functions compute a scalar result from the elements of a tensor
or expression.

.. list-table:: Reduction functions
   :widths: 35 65
   :header-rows: 1

   * - Function
     - Description
   * - ``ten::min(expr)``
     - Minimum element.
   * - ``ten::max(expr)``
     - Maximum element.
   * - ``ten::sum(expr)``
     - Sum of all elements.
   * - ``ten::prod(expr)``
     - Product of all elements.
   * - ``ten::mean(expr)``
     - Arithmetic mean of all elements.

Example:

.. code-block:: cpp

   ten::tensor<double> x({4});

   auto minimum = ten::min(x).eval();
   auto maximum = ten::max(x).eval();
   auto total = ten::sum(x).eval();
   auto product = ten::prod(x).eval();
   auto average = ten::mean(x).eval();

Cumulative sum
--------------

Use ``ten::cum_sum(expr)`` to compute the cumulative sum of a vector.

Each output element is the sum of the input elements up to and including
the corresponding position.

.. code-block:: cpp

   ten::tensor<double> x({4});

   auto cumulative = ten::cum_sum(x).eval();

Elementwise mathematical functions
----------------------------------

The following functions apply an operation independently to each element
of a tensor or expression.

.. list-table:: Elementwise functions
   :widths: 25 75
   :header-rows: 1

   * - Function
     - Description
   * - ``ten::abs(expr)``
     - Absolute value.
   * - ``ten::sqrt(expr)``
     - Square root.
   * - ``ten::sqr(expr)``
     - Square of each element.
   * - ``ten::pow(expr, n)``
     - Raise each element to the power ``n``.
   * - ``ten::exp(expr)``
     - Exponential function.
   * - ``ten::log(expr)``
     - Natural logarithm.
   * - ``ten::log10(expr)``
     - Base-10 logarithm.
   * - ``ten::floor(expr)``
     - Round each element down to the nearest integer value.
   * - ``ten::ceil(expr)``
     - Round each element up to the nearest integer value.

Example:

.. code-block:: cpp

   ten::tensor<double> x({4});

   auto absolute = ten::abs(x).eval();
   auto squared = ten::sqr(x).eval();
   auto square_root = ten::sqrt(x).eval();
   auto exponential = ten::exp(x).eval();
   auto logarithm = ten::log(x).eval();
   auto powers = ten::pow(x, 3.0).eval();

Trigonometric functions
-----------------------

Ten provides the following trigonometric functions:

.. list-table:: Trigonometric functions
   :widths: 30 70
   :header-rows: 1

   * - Function
     - Description
   * - ``ten::sin(expr)``
     - Sine.
   * - ``ten::cos(expr)``
     - Cosine.
   * - ``ten::tan(expr)``
     - Tangent.
   * - ``ten::asin(expr)``
     - Inverse sine.
   * - ``ten::acos(expr)``
     - Inverse cosine.
   * - ``ten::atan(expr)``
     - Inverse tangent.

Hyperbolic functions
--------------------

The following hyperbolic functions are available:

.. list-table:: Hyperbolic functions
   :widths: 30 70
   :header-rows: 1

   * - Function
     - Description
   * - ``ten::sinh(expr)``
     - Hyperbolic sine.
   * - ``ten::cosh(expr)``
     - Hyperbolic cosine.
   * - ``ten::tanh(expr)``
     - Hyperbolic tangent.

Example:

.. code-block:: cpp

   ten::tensor<double> x({4});

   auto sine = ten::sin(x).eval();
   auto cosine = ten::cos(x).eval();
   auto tangent = ten::tan(x).eval();

   auto hyperbolic_sine = ten::sinh(x).eval();
   auto hyperbolic_cosine = ten::cosh(x).eval();
   auto hyperbolic_tangent = ten::tanh(x).eval();

Axis reductions
---------------

Ten provides overloads of ``sum`` and ``mean`` that accept an axis:

.. code-block:: cpp

   ten::sum(expr, axis);
   ten::mean(expr, axis);

For a rank-two tensor, the axis selects the dimension along which the
reduction is performed.

.. code-block:: cpp

   ten::tensor<double> A({2, 3});

   auto row_oriented_sum = ten::sum(A, 0).eval();
   auto column_oriented_sum = ten::sum(A, 1).eval();

   auto row_oriented_mean = ten::mean(A, 0).eval();
   auto column_oriented_mean = ten::mean(A, 1).eval();

The current implementation supports rank-two tensors and axes ``0`` and
``1``. Other ranks and unsupported axes are not currently implemented.

Tensor comparison utility
-------------------------

``ten::all_close(tensor, eps)`` checks whether every element of a tensor is
close to zero within the specified tolerance.

It returns a Boolean value:

.. code-block:: cpp

   ten::tensor<double> x({3});

   bool is_near_zero = ten::all_close(x, 1e-10);

The test is based on the absolute value of each element being strictly
smaller than ``eps``. This function does not compare two tensors.

Implementation notes
--------------------

- Elementwise functions can be composed into larger expressions.
- Call ``eval()`` is not needed, you can also evaluate and expression by assigning it to a tensor with ``ten::tensor<float> c = a + b;``.
- Reduction functions produce scalar results.
- The available function overloads and supported value types depend on
  their individual implementations.

TODO
----

The following functions and capabilities are planned for future development.

Statistical functions
~~~~~~~~~~~~~~~~~~~~~

- ``ten::stddev(expr)``: standard deviation.
- ``ten::stddev(expr, axis)``: standard deviation along an axis.
- Variance and variance along an axis.
- Median and quantile functions.
- Minimum and maximum indices.
- Argmin and argmax.
- Additional statistical moments.

Additional reductions
~~~~~~~~~~~~~~~~~~~~~

- Generalized reductions along arbitrary axes.
- Reduction over multiple axes.
- Product along an axis.
- Cumulative sum along arbitrary axes.
- Cumulative product.
- Reduction over selected dimensions while preserving dimensions.

Matrix functions
~~~~~~~~~~~~~~~~

- ``ten::matrix_exp(expr)``: matrix exponential.
- ``ten::matrix_pow(expr, n)``: matrix power.
- ``ten::matrix_cos(expr)``: matrix cosine.
- ``ten::matrix_sin(expr)``: matrix sine.
- Additional matrix functions based on matrix decompositions.

Additional mathematical functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Elementwise reciprocal.
- Elementwise sign.
- Elementwise remainder and modulus.
- Inverse hyperbolic functions.
- Additional special functions.

Tensor comparison utilities
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Comparison of two tensors within a tolerance.
- Elementwise equality and inequality.
- Elementwise ordering comparisons.
- Boolean reductions such as ``all`` and ``any``.

