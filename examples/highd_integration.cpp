#include "monteforge/rng.hpp"
#include <iostream>
#include <cmath>

int main() {
    using namespace monteforge::rng;
    auto* r = make_rng("philox", 12345);
    long N = 200000;
    double s = 0.0;
    for (long i=0; i<N; ++i) {
        double x = r->next_f64() * 2 - 1;
        s += std::exp(-x*x);
    }
    std::cout << "integral approx " << (s * 2.0 / N) << " (truth ~1.4936 for erf range)\n";
    delete r;
    return 0;
}
