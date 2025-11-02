#pragma once
#include "types.hpp"
#include <functional>
#include <vector>

namespace monteforge {
namespace stats {

struct Summary { size_t n=0; f64 mean=0, var=0, std=0, skew=0, kurt=0, min=0, max=0; };
Summary compute_summary(const RealVec& x);
f64 autocorr(const RealVec& x, int lag);

struct Histogram { f64 min=0, max=0, width=0; int bins=0; std::vector<int> counts; };
Histogram make_histogram(const RealVec& x, int bins=20);

struct CI { f64 lo, hi, level; };
CI normal_ci(f64 mean, f64 std, size_t n, f64 level=0.95);

f64 ks_statistic(const RealVec& samples, const std::function<f64(f64)>& cdf);

} // namespace stats
} // namespace monteforge
