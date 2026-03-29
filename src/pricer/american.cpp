#include "monteforge/pricer.hpp"
#include "monteforge/lsm.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"

namespace monteforge {
namespace pricer {

// American/Bermudan wrapper using LSM (real production).
// Supports GBM for now; extensible.
f64 american_mc(const process::GBM& gbm, rng::Rng& rng, f64 T, f64 K, int steps, long n_paths, bool is_put) {
    // Delegate to LSM for put (common); for call use European if no dividend.
    if (is_put) {
        return american_put_lsm(gbm, rng, T, K, steps, n_paths);
    }
    // For call under no-div GBM, early exercise never optimal -> European
    return european_mc(gbm, rng, T, K, steps, n_paths, true);
}

} // namespace pricer
} // namespace monteforge
