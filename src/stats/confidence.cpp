#include "monteforge/stats.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>

namespace monteforge {
namespace stats {

CI normal_ci(f64 mean, f64 std, size_t n, f64 level) {
    f64 z = 1.96; // approx 95%
    if (level > 0.99) z = 2.58;
    f64 se = std / std::sqrt((f64)n);
    return {mean - z*se, mean + z*se, level};
}

} // namespace stats
} // namespace monteforge
