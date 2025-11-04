#pragma once
#include "types.hpp"

namespace monteforge {
namespace analysis {

f64 convergence_rate(const RealVec& estimates);
f64 effective_sample_size(const RealVec& chain);

} // namespace analysis
} // namespace monteforge
