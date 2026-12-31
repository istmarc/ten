Serialization
=============

Ten provides binary serialization for tensors and several other types.
Serialization is implemented in ``ten/serialization.hxx`` and uses standard
C++ input and output streams.

The API is stream-based: you can serialize objects to files, memory buffers,
or other stream implementations.

Including serialization
-----------------------

Include the serialization header explicitly or the io header:

.. code-block:: cpp

   #include <ten/tensor>
   #include <ten/io>

Supported types
---------------

The serialization interface supports the following value types:

- ``float`` and ``double``;
- ``std::int32_t`` and ``std::int64_t``;
- ``std::uint32_t`` and ``std::uint64_t``;
- ``bool``;
- ``std::complex<float>`` and ``std::complex<double>``;
- ``std::string``;
- ``ten::date``.

A tensor can be serialized when its element type is serializable.

Serializing a tensor
--------------------

Use ``ten::serialize`` to write a tensor to an output stream.

.. code-block:: cpp

   #include <fstream>
   #include <ten/tensor>
   #include <ten/serialization.hxx>

   int main() {
       ten::tensor<double> x({2, 3});
       x = 1.0;

       std::ofstream output(
           "tensor.ten",
           std::ios::binary
       );

       if (!output)
           return 1;

       if (!ten::serialize(output, x))
           return 1;

       return 0;
   }

The serialization function returns ``true`` when the operation succeeds
and ``false`` when writing fails.

Tensor metadata
---------------

Tensor serialization stores more than the element values. It also stores:

- the tensor rank;
- the dimensions of its shape;
- the storage format;
- the storage order;
- the ``requires_grad`` flag;
- the underlying tensor data.

Consequently, deserialization can reconstruct the tensor's shape and
associated metadata.

Deserializing a tensor
----------------------

Use ``ten::deserialize<Tensor>`` to reconstruct a tensor from an input
stream. The template argument specifies the destination tensor type.

.. code-block:: cpp

   #include <fstream>
   #include <ten/tensor>
   #include <ten/serialization.hxx>

   int main() {
       std::ifstream input(
           "tensor.ten",
           std::ios::binary
       );

       if (!input)
           return 1;

       auto x = ten::deserialize<ten::tensor<double>>(input);

       if (!input)
           return 1;

       return 0;
   }

If deserialization fails, the function returns a default tensor. Check the
stream state after deserialization to detect read failures.


File serialization with ``ten::io::save`` and ``ten::io::load``
---------------------------------------------------------------

TEN provides a convenient file-based interface through ``ten::io::save``
and ``ten::io::load``. These functions are defined in ``ten/ios/serialization.hxx``
and are exposed by the ``<ten/io>`` header.

Unlike ``ten::serialize`` and ``ten::deserialize``, which operate on C++
streams, these functions directly handle file creation and reading.

Saving a tensor
~~~~~~~~~~~~~~~

Use ``ten::io::save`` to write a tensor to a file.

.. code-block:: cpp

   #include <ten/tensor>
   #include <ten/io>

   int main() {
       ten::tensor<double> A({3, 3});
       A = 1.0;

       if (!ten::io::save(A, "matrix.ten"))
           return 1;

       return 0;
   }

The function accepts:

- a tensor to save;
- a filename.

The function returns a boolean indicating whether the file-writing
operation succeeded.

The current implementation supports the ``.ten`` file extension.
Specify this extension explicitly when saving a tensor.

Loading a tensor
~~~~~~~~~~~~~~~~

Use ``ten::io::load<Tensor>`` to load a tensor from a file.

The destination tensor type must be specified as a template argument.

.. code-block:: cpp

   #include <iostream>
   #include <ten/tensor>
   #include <ten/io>

   int main() {
       auto A = ten::io::load<ten::tensor<double>>("matrix.ten");

       if (!A.has_value())
           return 1;

       std::cout << *A << '\n';

       return 0;
   }

The return type is ``std::optional<Tensor>``.

The loaded tensor retains its serialized shape, storage format,
storage order and ``requires_grad`` property.

Complete save and load example
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following example demonstrates saving a tensor and loading it
back into another tensor.

.. code-block:: cpp

   #include <iostream>
   #include <ten/tensor>
   #include <ten/io>

   int main() {
       // Create and initialize a tensor.
       ten::tensor<double> A({2, 3});

       A(0, 0) = 1.0;
       A(0, 1) = 2.0;
       A(0, 2) = 3.0;
       A(1, 0) = 4.0;
       A(1, 1) = 5.0;
       A(1, 2) = 6.0;

       // Save the tensor.
       if (!ten::io::save(A, "matrix.ten")) {
           std::cerr << "Unable to save tensor\n";
           return 1;
       }

       // Load the tensor.
       auto B = ten::io::load<ten::tensor<double>>("matrix.ten");

       if (!B.has_value()) {
           std::cerr << "Unable to load tensor\n";
           return 1;
       }

       // Display the restored tensor.
       std::cout << "Original tensor:\n" << A << '\n';
       std::cout << "Loaded tensor:\n" << *B << '\n';

       return 0;
   }

Supported tensor types
~~~~~~~~~~~~~~~~~~~~~~

The file-based interface uses the serialization traits described above.
Consequently, the tensor element type must satisfy the ``ten::serializable``
concept.

The currently supported element types include:

- ``float`` and ``double``;
- signed and unsigned 32-bit and 64-bit integers;
- ``bool``;
- ``std::complex<float>`` and ``std::complex<double>``.

File format
~~~~~~~~~~~

The ``.ten`` format is Ten's binary tensor serialization format.

It stores tensor metadata and the underlying tensor data. The file format
is intended for storing and restoring tensors using TEN.

Serializing to an in-memory stream
----------------------------------

Serialization is not restricted to files. Standard C++ streams allow
objects to be serialized and deserialized in memory.

For example, ``std::stringstream`` can be used as a temporary binary
buffer:

.. code-block:: cpp

   #include <sstream>
   #include <ten/tensor>
   #include <ten/serialization.hxx>

   int main() {
       ten::tensor<double> original({2, 2});
       original = 1.0;

       std::stringstream buffer(
           std::ios::in | std::ios::out | std::ios::binary
       );

       if (!ten::serialize(buffer, original))
           return 1;

       buffer.seekg(0);

       auto restored =
           ten::deserialize<ten::tensor<double>>(buffer);

       if (!buffer)
           return 1;

       return 0;
   }

Custom serialization
--------------------

The serialization system is based on ``ten::serialization_traits<T>``.

To support an additional type, provide a specialization with two static
functions:

- ``write(std::ostream&, const T&)``;
- ``read(std::istream&, T&)``.

Both functions must return a boolean indicating whether the operation
succeeded.

A type satisfying this interface also satisfies the ``ten::serializable``
concept and can be used with ``serialize_value`` and
``deserialize_value``.

Binary format considerations
----------------------------

The binary representation is intended for efficient storage and retrieval.
It is not a portable interchange format.

In particular, arithmetic values are written using their native
in-memory representation. Files should therefore not be assumed to be
interchangeable across platforms with different byte orders or
representations.

For long-term storage or interchange between unrelated systems, consider
using a portable format with an explicitly specified representation.

API summary
-----------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Function
     - Description
   * - ``ten::serialize(os, tensor)``
     - Serializes a tensor to an output stream.
   * - ``ten::deserialize<Tensor>(is)``
     - Reconstructs a tensor from an input stream.
   * - ``ten::serialize_value(os, value)``
     - Serializes an individual value.
   * - ``ten::deserialize_value(is, value)``
     - Reads an individual value.
   * - ``ten::serialize(os, storage)``
     - Serializes dense storage.
   * - ``ten::deserialize<Storage>(is)``
     - Reconstructs dense storage.

Further reading
---------------

- :doc:`initialization`
- :doc:`random`
- :doc:`getting_started`

