#pragma once
#include "types.hpp"
#include "rng.hpp"
#include "process.hpp"

namespace monteforge {
namespace process {

// Rough volatility (simple fractional Brownian driven vol)
class RoughVol : public StochasticProcess {
public:
    RoughVol(f64 S0, f64 H = 0.1, f64 eta = 1.0);
    Path simulate(rng::Rng& rng, f64 T, int steps) const override;
    f64 exact(f64 S0, f64 t) const override;
    RealVec variance_path(rng::Rng& rng, f64 T, int steps) const;

private:
    f64 S0_, H_, eta_;
};

} // namespace process
} // namespace monteforge
