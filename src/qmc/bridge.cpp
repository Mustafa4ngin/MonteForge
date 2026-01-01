#include "monteforge/bridge.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace qmc {

BrownianBridge::BrownianBridge(int n_steps, f64 T) : n_(n_steps), T_(T) {
    times_.resize(n_+1);
    for (int i=0; i<=n_; ++i) times_[i] = i * T_ / n_;
    initialize();
}

void BrownianBridge::initialize() {
    left_.resize(n_);
    right_.resize(n_);
    bridge_index_.resize(n_);
    // standard binary tree like construction for bridge
    std::vector<bool> used(n_+1, false);
    used[0] = used[n_] = true;
    int j = 0;
    for (int i=0; i<n_; ++i) {
        int mid = -1;
        for (int k=1; k<n_; ++k) {
            if (!used[k] ) {
                if (mid == -1 || std::abs(times_[k] - times_[left_[j]] - (times_[right_[j]] - times_[k])) < 1e-9) {
                    mid = k;
                }
            }
        }
        if (mid == -1) mid = (i+1) * n_ / (n_ ); // fallback
        bridge_index_[j] = mid;
        // find left right
        int l = 0;
        for (int k=mid-1; k>=0; --k) if (used[k]) { l = k; break; }
        int r = n_;
        for (int k=mid+1; k<=n_; ++k) if (used[k]) { r = k; break; }
        left_[j] = l;
        right_[j] = r;
        used[mid] = true;
        j++;
    }
}

std::vector<f64> BrownianBridge::build_path(rng::Rng& rng, bool use_qmc) {
    std::vector<f64> w(n_+1, 0.0);
    for (int i=0; i<n_; ++i) {
        int idx = bridge_index_[i];
        int l = left_[i];
        int r = right_[i];
        f64 u = use_qmc ? rng.next_f64() : rng.next_f64_open(); // for QMC feed uniform
        f64 z = math::norm_icdf(u);
        f64 left_t = times_[l];
        f64 right_t = times_[r];
        f64 mid_t = times_[idx];
        f64 var = (mid_t - left_t) * (right_t - mid_t) / (right_t - left_t);
        f64 mean = w[l] + (w[r] - w[l]) * (mid_t - left_t) / (right_t - left_t);
        w[idx] = mean + std::sqrt(var) * z;
    }
    return w;
}

} // namespace qmc
} // namespace monteforge
