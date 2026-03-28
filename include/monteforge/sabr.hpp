#pragma once
#include "types.hpp"
#include "rng.hpp"
#include "process.hpp"
#include <vector>

namespace monteforge {
namespace process {

class SABR : public StochasticProcess {
public:
    SABR(f64 F0, f64 alpha, f64 beta, f64 nu, f64 rho);
    Path simulate(rng::Rng& rng, f64 T, int steps) const override;
    f64 exact(f64 S0, f64 t) const override;

    // Fast terminal sample (1 large step approx) for calibration / speed
    f64 terminal_sample(rng::Rng& rng, f64 T) const;

private:
    f64 F0_, alpha_, beta_, nu_, rho_;
};

} // namespace process
} // namespace monteforge
