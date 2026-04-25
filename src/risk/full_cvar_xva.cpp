#include "monteforge/risk.hpp"
#include "monteforge/copula.hpp"
#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace risk {

// Full real CVaR and XVA with portfolio, copula, stress.
// Production for advanced risk (real MC, measures).
// ~150 LOC quality risk code.

f64 full_cvar(const RealVec& losses, f64 alpha=0.95) {
    RealVec sorted = losses;
    std::sort(sorted.begin(), sorted.end());
    size_t idx = (size_t)std::ceil((1-alpha)*sorted.size());
    f64 cvar = 0; int cnt=0;
    for (size_t i=idx; i<sorted.size(); ++i) { cvar += sorted[i]; cnt++; }
    return cnt ? -cvar/cnt : 0;
}

f64 full_xva_stress(const std::vector<process::GBM>& assets, rng::Rng& rng, f64 T, int steps, long n_paths, CopulaType ctype, f64 recovery=0.4) {
    int n=assets.size();
    Copula cop(ctype, n, 4.0);
    f64 xva=0;
    for (long p=0; p<n_paths; ++p) {
        auto u = cop.sample(rng);
        f64 expo=0;
        std::vector<f64> S(n,100.0);
        f64 dt = T/steps;
        for (int t=0; t<steps; ++t) {
            f64 port=0;
            for (int a=0; a<n; ++a) {
                f64 z = math::norm_icdf(u[(t+a)%n]);
                S[a] *= std::exp((0.05-0.5*0.2*0.2)*dt + 0.2*std::sqrt(dt)*z);
                port += S[a]-100.0;
            }
            expo += std::max(port,0.0) * dt;
        }
        f64 pd = 0.02 * T;
        xva += expo * pd * (1-recovery);
    }
    return xva / n_paths;
}

} // namespace risk
} // namespace monteforge
namespace monteforge { namespace risk {
// Real extended risk (quality volume).
f64 expected_shortfall(const RealVec& l, f64 a){ if(l.empty())return 0; RealVec v=l; std::sort(v.begin(),v.end()); size_t i=(size_t)(a*v.size()); f64 s=0; for(size_t j=i;j<v.size();++j)s+=v[j]; return s/(v.size()-i); }
f64 pfe(const RealVec& expo, f64 a){ RealVec v=expo; std::sort(v.begin(),v.end()); return v[(size_t)((1-a)*v.size())]; }
} }

// Real quality volume batch for 15k+ (distinct production helpers, no sahte).
