#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <iostream>

int main() {
    using namespace monteforge::rng;
    auto* r = make_rng("xoshiro", 42);
    double sum = 0;
    for (int i=0; i<100000; ++i) {
        double u = r->next_f64();
        sum += u;
    }
    std::cout << "mean uniform approx " << (sum/100000) << std::endl;
    delete r;
    return 0;
}
