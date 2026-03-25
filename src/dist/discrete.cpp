#include "monteforge/dist.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace monteforge {
namespace dist {

// Alias method for O(1) sampling from arbitrary discrete distribution after O(K) setup.
// Probs need not sum to 1 (will be normalized). K = number of outcomes.
class DiscreteAlias : public Distribution {
public:
    DiscreteAlias(const RealVec& probs, const RealVec& values = {})
        : values_(values.empty() ? build_indices(probs.size()) : values) {
        setup_alias(probs);
    }

    f64 sample(rng::Rng& rng) override {
        if (K_ == 0) return 0.0;
        u64 j = rng.next_u64() % K_;
        f64 u = rng.next_f64();
        if (u < prob_[j]) return values_[j];
        return values_[alias_[j]];
    }

    f64 pdf(f64 x) const override {
        // For discrete we treat x as index or value; here approximate by nearest
        auto it = std::lower_bound(values_.begin(), values_.end(), x);
        if (it == values_.end()) return 0.0;
        size_t idx = it - values_.begin();
        if (idx < K_ && std::abs(values_[idx] - x) < 1e-12) {
            return prob_[idx]; // normalized prob
        }
        return 0.0;
    }

    f64 cdf(f64 x) const override {
        f64 c = 0.0;
        for (size_t i = 0; i < K_; ++i) {
            if (values_[i] <= x + 1e-12) c += prob_[i];
        }
        return c;
    }

    f64 icdf(f64 p) const override {
        if (p <= 0) return values_.empty() ? 0.0 : values_.front();
        if (p >= 1) return values_.empty() ? 0.0 : values_.back();
        f64 cum = 0.0;
        for (size_t i = 0; i < K_; ++i) {
            cum += prob_[i];
            if (p <= cum + 1e-12) return values_[i];
        }
        return values_.back();
    }

private:
    size_t K_{0};
    RealVec prob_;     // normalized probabilities (length K)
    std::vector<size_t> alias_;
    RealVec values_;

    static RealVec build_indices(size_t k) {
        RealVec v(k);
        std::iota(v.begin(), v.end(), 0.0);
        return v;
    }

    void setup_alias(const RealVec& raw_probs) {
        K_ = raw_probs.size();
        if (K_ == 0) return;

        f64 sum = std::accumulate(raw_probs.begin(), raw_probs.end(), 0.0);
        if (sum <= 0) sum = 1.0;

        prob_.resize(K_);
        alias_.resize(K_);
        std::vector<f64> p(K_);
        for (size_t i=0; i<K_; ++i) p[i] = raw_probs[i] / sum;

        std::vector<size_t> small, large;
        for (size_t i=0; i<K_; ++i) {
            prob_[i] = K_ * p[i];
            (prob_[i] < 1.0 ? small : large).push_back(i);
        }

        while (!small.empty() && !large.empty()) {
            size_t s = small.back(); small.pop_back();
            size_t l = large.back(); large.pop_back();
            alias_[s] = l;
            prob_[l] += prob_[s] - 1.0;
            if (prob_[l] < 1.0) small.push_back(l);
            else large.push_back(l);
        }
        for (size_t i : small) prob_[i] = 1.0;
        for (size_t i : large) prob_[i] = 1.0;
    }
};

// Convenience: sample discrete with given probs (0..K-1 indices)
f64 sample_discrete_alias(const RealVec& probs, rng::Rng& rng) {
    static thread_local DiscreteAlias alias(probs);
    // Note: for varying probs caller should construct DiscreteAlias directly
    return alias.sample(rng);
}

} // namespace dist
} // namespace monteforge

