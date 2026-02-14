#pragma once
#include "types.hpp"
#include "rng.hpp"
#include "process.hpp"

namespace monteforge {
namespace process {

// Full Heston with QE (Andersen) scheme for better variance simulation
class HestonQE : public StochasticProcess {
public:
    HestonQE(f64 S0, f64 v0, f64 kappa, f64 theta, f64 sigma, f64 rho);
    Path simulate(rng::Rng& rng, f64 T, int steps) const override;
    f64 exact(f64 S0, f64 t) const override { return 0; }
private:
    f64 S0_, v0_, kappa_, theta_, sigma_, rho_;
};

} // namespace process
} // namespace monteforge
