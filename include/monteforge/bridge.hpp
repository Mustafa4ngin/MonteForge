#pragma once
#include "types.hpp"
#include "rng.hpp"
#include <vector>

namespace monteforge {
namespace qmc {

// Brownian Bridge for constructing Brownian paths with QMC points (low discrepancy at fixed times)
class BrownianBridge {
public:
    BrownianBridge(int n_steps, f64 T);
    std::vector<f64> build_path(rng::Rng& rng, bool use_qmc = false); // fills with bridge
private:
    int n_;
    f64 T_;
    std::vector<f64> times_;
    std::vector<int> left_, right_, bridge_index_;
    void initialize();
};

} // namespace qmc
} // namespace monteforge
