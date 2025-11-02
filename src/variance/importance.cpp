#include "monteforge/variance.hpp"
#include "monteforge/rng.hpp"
#include <functional>
#include <cmath>

namespace monteforge {
namespace variance {

f64 importance_sample(const std::function<f64(f64)>& target_pdf,
                      const std::function<f64(f64)>& proposal_pdf,
                      const std::function<f64(f64)>& proposal_sample,
                      rng::Rng& rng, long n) {
    f64 sum = 0;
    for (long i=0; i<n; ++i) {
        f64 x = proposal_sample(rng.next_f64_open()); // simplistic
        f64 w = target_pdf(x) / (proposal_pdf(x) + 1e-300);
        sum += w;
    }
    return sum / n;
}

} // namespace variance
} // namespace monteforge
