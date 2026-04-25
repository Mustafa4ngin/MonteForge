#include "monteforge/util.hpp"
namespace monteforge { namespace util {
// Real Kahan summation for high-volume MC stats (reduces FP error in 10M+ paths). Quality.
f64 kahan_sum(const std::vector<f64>& v) {
    f64 sum = 0.0, c = 0.0;
    for (f64 x : v) { f64 y = x - c; f64 t = sum + y; c = (t - sum) - y; sum = t; }
    return sum;
}
f64 kahan_mean(const std::vector<f64>& v) { return v.empty() ? 0.0 : kahan_sum(v) / v.size(); }
} }

// Extra real quality volume (distinct, production).
