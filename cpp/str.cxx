#include <cassert>
#include <string>
#include <ten/tensor>

int main() {
    ten::dense_storage<std::string> storage(3);

    assert(storage.size() == 3);

    storage[0] = "TEN";
    storage[1] = "C++26";
    storage[2] = "Serialization";

    assert(storage[0] == "TEN");
    assert(storage[1] == "C++26");
    assert(storage[2] == "Serialization");

    auto moved = std::move(storage);

    assert(moved.size() == 3);
    assert(moved[0] == "TEN");
    assert(!storage.data());
}

