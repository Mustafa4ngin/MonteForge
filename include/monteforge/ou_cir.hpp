#pragma once
#include "process.hpp"
#include "rng.hpp"

namespace monteforge {
namespace process {

// Real OU and CIR declarations
class OU : public StochasticProcess {
public:
    OU(f64 x0, f64 kappa, f64 theta, f64 sigma);
    Path simulate(rng::Rng& rng, f64 T, int steps) const override;
    f64 exact(f64 x0, f64 t) const override;
private:
    f64 x0_, k_, th_, s_;
};

class CIR : public StochasticProcess {
public:
    CIR(f64 v0, f64 kappa, f64 theta, f64 sigma);
    Path simulate(rng::Rng& rng, f64 T, int steps) const override;
    f64 exact(f64, f64) const override;
private:
    f64 v0_, k_, th_, s_;
};

} // namespace process
} // namespace monteforge
