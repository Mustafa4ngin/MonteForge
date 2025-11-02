#include "monteforge/stats.hpp"
#include <vector>
#include <algorithm>
#include <cmath>

namespace monteforge {
namespace stats {

Histogram make_histogram(const RealVec& x, int bins) {
    Histogram h; if (x.empty() || bins <= 0) return h;
    h.min = *std::min_element(x.begin(), x.end());
    h.max = *std::max_element(x.begin(), x.end());
    h.bins = bins;
    h.counts.assign(bins, 0);
    f64 w = (h.max - h.min) / bins + 1e-300;
    for (f64 v : x) {
        int b = (int)std::floor( (v - h.min) / w );
        if (b < 0) b=0; if (b >= bins) b = bins-1;
        h.counts[b]++;
    }
    h.width = w;
    return h;
}

} // namespace stats
} // namespace monteforge
