#include "monteforge/variance.hpp"
#include "monteforge/rng.hpp"
#include <vector>

namespace monteforge {
namespace variance {

RealVec common_random_path(rng::Rng& master, int n, std::function<f64(f64)> transform) {
    RealVec out(n);
    for (int i=0; i<n; ++i) {
        f64 u = master.next_f64_open();
        out[i] = transform(u);
    }
    return out;
}

} // namespace variance
} // namespace monteforge
