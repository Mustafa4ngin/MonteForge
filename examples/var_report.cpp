#include "monteforge/rng.hpp"
#include <iostream>

int main() {
    using namespace monteforge::rng;
    auto* r = make_rng("pcg", 2025);
    double loss = 0;
    for (int i=0; i<50000; ++i) loss += r->next_f64() - 0.5;
    std::cout << "toy var report mean loss " << loss / 50000 << "\n";
    delete r;
    return 0;
}
