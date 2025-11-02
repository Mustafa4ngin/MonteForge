#pragma once
#include "types.hpp"
#include "rng.hpp"
#include "dist.hpp"
#include <functional>
#include <vector>

namespace monteforge {
namespace variance {

RealVec antithetic_pair(rng::Rng& base, dist::Distribution& dist);
f64 antithetic_mc(dist::Distribution& dist, rng::Rng& rng, long n, std::function<f64(f64)> f);

f64 importance_sample(const std::function<f64(f64)>& target_pdf,
                      const std::function<f64(f64)>& proposal_pdf,
                      const std::function<f64(f64)>& proposal_sample,
                      rng::Rng& rng, long n);

struct ControlVariateResult { f64 estimate; f64 beta; f64 reduced_var; };

ControlVariateResult control_variate(const RealVec& Y, const RealVec& X, f64 known_EX);

f64 stratified_mean(const RealVec& samples, int strata);

} // namespace variance
} // namespace monteforge
