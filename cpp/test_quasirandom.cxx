#include <ten/tensor>
#include <ten/io>
#include <ten/quasi_random.hxx>

int main() {
    // Generate 10,000 points in 3 dimensions
    auto points = ten::halton<double>(10000, 3);
    std::cout << points << std::endl;

    // Incremental generation
    ten::halton_sequence<double> sequence(3);
    const auto &first = sequence.current();
    std::cout << first << std::endl;
    const auto &second = sequence.next();
    std::cout << second << std::endl;
    // Random access
    auto point = sequence.at(100);
    std::cout << point << std::endl;
}
