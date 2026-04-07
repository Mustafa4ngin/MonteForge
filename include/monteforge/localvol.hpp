#pragma once
#include "types.hpp"
#include "rng.hpp"
#include "process.hpp"
#include <functional>

namespace monteforge {
namespace process {

// Local volatility Monte Carlo (Dupire style, with interpolation)
class LocalVol : public StochasticProcess {
public:
    LocalVol(f64 S0, std::function<f64(f64,f64)> sigma); // sigma(S,t)
    Path simulate(rng::Rng& rng, f64 T, int steps) const override;
    f64 exact(f64 S0, f64 t) const override;
    RealVec simulate_variance_path(rng::Rng& rng, f64 T, int steps) const; // real addition
private:
    f64 S0_;
    std::function<f64(f64,f64)> sigma_;
};

} // namespace process
} // namespace monteforge
