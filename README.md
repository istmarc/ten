# Ten — High-Performance C++ Tensor & Numerical Computing Library

**Ten** is a header-only C++26 library for high-performance numerical computing. It provides multidimensional tensors, mathematical expressions, linear algebra, and numerical algorithms through a modern C++ interface. It is built around efficient tensor storage and optimized computational kernels.

\<p align="center">
&#x20; \<strong>Modern C++ · Multidimensional Tensors · Lazy Expressions · Numerical Linear Algebra · Machine Learning \</strong>
\</p>

---

## Highlights

- **Modern C++26:** templates, concepts, and compile-time abstractions
- **Dynamic multidimensional tensors:** vectors, matrices, and higher-dimensional arrays
- **Efficient storage:** column-major and row-major layouts
- **Expression API:** compose unary and binary operations with lazy evaluation
- **Linear algebra:** matrix products, factorizations, linear systems, and least-squares solvers
- **BLAS/LAPACK integration:** for optimized numerical libraries
- **Numerical utilities:** random number generation, probability distributions, sorting, and more
- **Machine learning components:** linear models and related numerical algorithms
- **Python integration:** bindings through [tenpy](https://github.com/istmarc/ten)

## Quick start

A simple example illustrating tensor creation, manipulation, and arithmetic:

```cpp
#include <iostream>

#include <ten/tensor>
#include <ten/io>

int main() {
    // Create a 3 × 3 tensor.
    ten::matrix<double> A({3, 3});

    // Initialize it.
    A = 1.0;

    // Modify individual elements.
    A(0, 0) = 4.0;
    A(1, 1) = 5.0;
    A(2, 2) = 6.0;

    // Create another matrix.
    auto B = ten::ones<double>({3, 3});

    // Perform arithmetic.
    auto C = A + B;

    std::cout << "A:\n" << A << '\n';
    std::cout << "B:\n" << B << '\n';
    std::cout << "C:\n" << C << '\n';
}
```

## Tensor computing

The central abstraction is `ten::tensor<T>`, a dynamically sized multidimensional array.
The library provides also convenient tensor types and specialized structures.

```cpp
#include <ten/tensor>
#include <ten/random>

int main() {
    // Dynamic tensors.
    ten::tensor<double> A({100, 100});
    ten::tensor<float> B({100, 100, 10});

    // Factory functions.
    auto Z = ten::zeros<double>({100, 100});
    auto O = ten::ones<double>({100, 100});
    auto F = ten::fill<double>({100, 100}, 0.5);

    // Sequences.
    auto R = ten::range<double>({100});

    // Random tensors.
    auto U = ten::rand_unif<double>({100, 100});
    auto N = ten::rand_norm<double>({100, 100});
}
```

### Storage and indexing

The library supports column-major and row-major storage layouts. Rows and columns 
can be accessed using `row` and `col`:

```cpp
#include <ten/tensor>

int main() {
    ten::matrix<double> A({4, 4});

    // Multidimensional indexing
    A(1, 2) = 3.14;

    // Linear indexing
    A[0] = 1.0;

    // Rows and columns
    A.row(0) = 2.0;
    A.col(1) = 3.0;
}
```

### Slicing and views

Tensor sections can be accessed through sequences and multidimensional indexing.

```cpp
#include <ten/tensor>

int main() {
    using ten::seq;
    using ten::last;

    ten::matrix<double> A({5, 5});
    A = 1.0;

    // Select a submatrix.
    auto block = A(seq(1, 4), seq(1, 4));

    block = 2.0;

    // Select a column.
    auto column = A[ten::mdseq(seq(0, last), seq(2))];
}
```

---

## Mathematical expressions

Unary and binary expression objects allow mathematical operations to be composed before evaluation.
Instead of manually creating intermediate tensors for every operation, expressions can be chained:

```cpp
#include <ten/tensor>
#include <ten/io>

int main() {
    auto x = ten::range<ten::vector<double>>({10});

    // Compose unary and binary expressions
    auto expression = ten::sqrt(2.0 * x + 1.0);

    // Evaluate the expression.
    auto result = expression.eval();

    std::cout << result << '\n';
}
```

### Matrix expressions

Matrix multiplication and element-wise operations are expressed using familiar operators

```cpp
#include <ten/tensor>
#include <ten/io>

int main() {
    auto A = ten::range<ten::matrix<double>>({2, 3});
    auto B = ten::range<ten::matrix<double>>({3, 4});
    auto C = ten::range<ten::matrix<double>>({2, 4});

    // Matrix multiplication followed by addition
    C = A * B + C;

    std::cout << C << '\n';
}
```

TEN distinguishes matrix multiplication, matrix-vector multiplication, and element-wise operations according to operand types and dimensions.

---

## Linear algebra

A linear algebra interface backed by BLAS and LAPACK is available.

The library includes routines for:

- Matrix and vector operations
- Matrix norms and vector norms
- Linear system solving
- LU, QR, Cholesky and SVD factorization
- Linear and nonlinear least-squares problems

### Solve a linear system

Solve [Ax=b] using a QR-based solver:

```cpp
#include <iostream>

#include <ten/tensor>
#include <ten/linalg>

int main() {
    ten::matrix<double> A(
        {3, 3},
        {3.0, 2.0, -1.0,
         2.0, -2.0, 0.5,
         -1.0, 4.0, -1.0});

    ten::vector<double> b(
        {3}, {1.0, -2.0, 0.0});

    ten::linalg::linear_system<double> solver(
        ten::linalg::ls_options{ten::linalg::ls_method::qr});

    solver.solve(A, b);

    auto x = solver.solution();

    std::cout << "Solution:\n" << x << '\n';
}
```

### QR factorization

```cpp
#include <iostream>

#include <ten/tensor>
#include <ten/linalg>

int main() {
    auto A = ten::range<ten::matrix<double>>({4, 4});

    auto [Q, R] = ten::linalg::qr(A);

    std::cout << "Q:\n" << Q << '\n';
    std::cout << "R:\n" << R << '\n';
}
```

### Least-squares problems

Ten supports several approaches to linear least-squares problems, including QR, LU, and SVD-based solvers.

---

## Machine learning

Ten includes machine learning algorithms (linear regression and polynomial regression)

### Linear regression

```cpp
#include <iostream>

#include <ten/tensor>
#include <ten/ml>

int main() {
    ten::vector<double> x({4}, {0.0, 1.0, 2.0, 3.0});

    ten::vector<double> y({4}, {1.0, 3.0, 5.0, 7.0});

    ten::ml::linear_model<double> model;

    if (model.fit(x, y)) {
        std::cout << "Coefficients:\n";
        std::cout << model.coef() << '\n';

        std::cout << "Predictions:\n";
        std::cout << model.fitted() << '\n';
    }
}
```

The linear model supports QR, LU, SVD, and gradient-descent solver choices. Gradient descent provides fixed-step and backtracking variants.

---

## Additional mathematical tools

Ten also provides components for a broader range of numerical and mathematical applications.

| Area               | Components                                    |
| ------------------ | --------------------------------------------- |
| Tensor operations  | Sorting, slicing, views, and reductions       |
| Random numbers     | Random tensor generation                      |
| Probability        | Probability distributions                     |
| Statistics         | Histogram and statistical operations          |
| Graphs             | Graph representations and data structures     |
| Machine learning   | Linear and polynomial regression              |
| Numerical analysis | Linear and nonlinear least-squares            |
| Python             | Python bindings through tenpy                 |

---

## Installation

### Requirements

- C++26-compatible compiler (GCC 15 or newer, Clang 19 or newer)
- CMake 3.25 or newer
- BLAS and CBLAS development headers
- LAPACK for the corresponding linear algebra functionality

### Build and install

```bash
git clone https://github.com/istmarc/ten.git
cd ten

cmake -S . -B build \
    -DCMAKE_CXX_COMPILER=clang++

cmake --build build -j
cmake --install build
```

### Use Ten in a CMake project

```cmake
find_package(ten CONFIG REQUIRED)

add_executable(my_application main.cxx)

target_link_libraries(my_application
    PRIVATE ten::ten
)
```

TEN is distributed as a header-only interface library.

### Build options

| Option                    | Description                    | Default |
| ------------------------- | ------------------------------ | ------- |
| `TEN_BLAS`                | Enable BLAS integration        | `ON`    |
| `TEN_NATIVE_OPTIMIZATION` | Enable native CPU optimization | `ON`    |
| `TEN_TESTS`               | Build the test suite           | `OFF`   |
| `TEN_EXAMPLES`            | Build examples                 | `OFF`   |
| `TEN_DOCS`                | Build documentation            | `OFF`   |
| `TEN_PYTHON`              | Build Python bindings          | `OFF`   |

For example:

```bash
cmake -S . -B build \
    -DCMAKE_CXX_COMPILER=clang++ \
    -DTEN_TESTS=ON

cmake --build build -j
```

---

## Python bindings

Ten provides a Python binding project:

[**tenpy — Python bindings for TEN**](https://github.com/istmarc/tenpy)

The bindings aim to make Ten's numerical functionality accessible from Python while retaining its C++ implementation

---

## Project direction

Areas of ongoing development include:

- More advanced tensor operations and broadcasting
- Expression optimization and operation fusion
- Automatic differentiation
- Sparse tensors
- Expanded statistical and machine-learning algorithms
- Numerical optimization
- Differential-equation solvers
- Expanded documentation and examples

See the repository for the current implementation and development status.

---

## Contributing

Contributions, bug reports, performance improvements, and suggestions are welcome.

- Report bugs through [GitHub Issues](https://github.com/istmarc/ten/issues).
- Explore the source code and examples.
- Submit improvements through pull requests.

## License

See the repository's license file for licensing terms.

