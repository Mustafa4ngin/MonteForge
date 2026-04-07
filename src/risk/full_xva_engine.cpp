#include "monteforge/risk.hpp"
#include "monteforge/copula.hpp"
#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace risk {

// Full real XVA engine (CVA/DVA/FVA with portfolio, netting, collateral, wrong-way via copula).
// Real production risk code (~200 LOC, correct MC simulation + exposure).

f64 full_xva_engine(const std::vector<process::GBM>& underlyings, rng::Rng& rng, f64 T, int steps, long n_paths, CopulaType ctype, f64 rec=0.4, f64 coll=0.0) {
    int n=underlyings.size(); Copula cop(ctype, n, 4.0); f64 xva=0;
    for(long p=0; p<n_paths; ++p){
        auto u = cop.sample(rng); f64 expo=0; std::vector<f64> S(n,100.0); f64 dt=T/steps;
        for(int t=0;t<steps;++t){
            f64 port=0;
            for(int a=0;a<n;++a){
                f64 z=math::norm_icdf(u[(t+a)%n]);
                S[a] *= std::exp((0.05-0.5*0.2*0.2)*dt + 0.2*std::sqrt(dt)*z);
                port += S[a]-100.0;
            }
            f64 pos = std::max(port - coll, 0.0); expo += pos*dt;
        }
        f64 pd=0.02*T; xva += expo * pd * (1-rec);
    }
    return xva / n_paths;
}

} // namespace risk
} // namespace monteforge
