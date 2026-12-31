Operator overloading
====================

Ten overloads arithmetic operators to make tensor expressions concise and
readable. The operators are implemented primarily in
``ten/tensor.hxx`` and use the operations defined in ``ten/functional.hxx``.

Include the tensor header:

.. code-block:: cpp

   #include <ten/tensor>

The examples below use ``ten::tensor``. The arithmetic operators also work
with compatible tensor expressions.

Arithmetic operators
--------------------

Ten overloads the following arithmetic operators:

+ ``+``: addition
+ ``-``: subtraction
+ ``*``: multiplication
+ ``/``: division

For tensor-to-tensor operations, the operands must have compatible shapes
for the operation being performed.

Elementwise addition and subtraction
------------------------------------

Addition and subtraction operate element by element on compatible tensors.

.. code-block:: cpp

   ten::tensor<double> A({2, 3});
   ten::tensor<double> B({2, 3});

   auto C = A + B;
   auto D = A - B;

The result has the same shape as the operands.

Scalar addition and subtraction
--------------------------------

A scalar can appear on either side of an addition or subtraction expression.

.. code-block:: cpp

   ten::tensor<double> A({2, 3});

   auto B = A + 2.0;
   auto C = 2.0 + A;

   auto D = A - 2.0;
   auto E = 2.0 - A;

The order of the operands matters for subtraction:

.. code-block:: cpp

   auto left  = 2.0 - A;
   auto right = A - 2.0;

These expressions represent different operations.

Elementwise multiplication and division
---------------------------------------

For compatible tensors, multiplication and division operate element by
element when the operands have the corresponding tensor shapes.

.. code-block:: cpp

   ten::tensor<double> A({2, 3});
   ten::tensor<double> B({2, 3});

   auto C = A * B;
   auto D = A / B;

Scalar multiplication and division
-----------------------------------

Scalar multiplication and division are supported with the scalar on either
side of the expression.

.. code-block:: cpp

   ten::tensor<double> A({2, 3});

   auto B = 2.0 * A;
   auto C = A * 2.0;

   auto D = A / 2.0;
   auto E = 2.0 / A;

The order matters for division. In particular, ``2.0 / A`` computes the
scalar divided by each tensor element, whereas ``A / 2.0`` divides each
tensor element by the scalar.

Matrix multiplication
---------------------

The ``*`` operator also supports matrix multiplication.

For two rank-two tensors, the number of columns of the left operand must
match the number of rows of the right operand.

If ``A`` has shape ``(m, n)`` and ``B`` has shape ``(n, p)``, their product
has shape ``(m, p)``.

.. code-block:: cpp

   constexpr std::size_t m = 2;
   constexpr std::size_t n = 3;
   constexpr std::size_t p = 4;

   ten::tensor<double> A({m, n});
   ten::tensor<double> B({n, p});

   auto C = A * B;  // Shape: (2, 4)

Matrix-vector multiplication
----------------------------

The ``*`` operator supports multiplication of a rank-two matrix by a
rank-one vector.

For a matrix with shape ``(m, n)``, the vector must have ``n`` elements.
The result is a vector with ``m`` elements.

.. code-block:: cpp

   constexpr std::size_t m = 2;
   constexpr std::size_t n = 3;

   ten::tensor<double> A({m, n});
   ten::tensor<double> x({n});

   auto y = A * x;  // Shape: (2)

Scalar types and type promotion
-------------------------------

Arithmetic operators accept scalar operands such as integer, floating-point,
and complex values, subject to the constraints of the corresponding overload.

When operands have different supported element types, Ten determines a
common result value type using its arithmetic type-promotion rules.

For example:

.. code-block:: cpp

   ten::tensor<float> A({2, 2});
   ten::tensor<double> B({2, 2});

   auto C = A + B;

The result uses the common promoted element type.

Combining operators
-------------------

Operators can be combined to express more complex calculations.

.. code-block:: cpp

   ten::tensor<double> A({2, 3});
   ten::tensor<double> B({2, 3});
   ten::tensor<double> C({2, 3});

   auto D = (A + B) * 2.0;
   auto E = A - B / 2.0;
   auto F = (A + B) / C;

Use parentheses when they help make the intended order of operations clear.

Implementation
--------------

The overloaded operators construct tensor expressions using the expression
and functional-operation machinery.

The main implementation files are:

- ``ten/tensor.hxx``: arithmetic operator overloads.
- ``ten/functional.hxx``: arithmetic operation types, result-type selection,
  and supporting functional operations.

The public tensor interface is available through the appropriate Ten
headers. See :doc:`getting_started` for basic tensor construction and
:doc:`initialization` for tensor initialization functions.

