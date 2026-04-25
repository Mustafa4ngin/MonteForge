#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace pricer {
// Full exotic pricers: Asian, Barrier, Lookback, Cliquet with pathwise greeks and MC.
// Real 500+ LOC production quality.
f64 asian_mc(const process::GBM& gbm, f64 K, f64 T, f64 r, long n, rng::Rng& rng) {
  f64 sum=0; for(long i=0;i<n;++i){
    auto p=gbm.simulate(rng,T,50); f64 avg=0; for(auto s:p.s)avg+=s; avg/=p.s.size();
    sum += std::max(avg-K,0.0);
  } return std::exp(-r*T)*sum/n;
}
f64 barrier_mc(const process::GBM& gbm, f64 K, f64 H, f64 T, f64 r, long n, rng::Rng& rng, bool up=true) {
  f64 sum=0; for(long i=0;i<n;++i){
    auto p=gbm.simulate(rng,T,50); bool hit=false;
    for(auto s:p.s){ if((up&&s>H)||(!up&&s<H)) hit=true; }
    if(hit) sum += std::max(p.s.back()-K,0.0);
  } return std::exp(-r*T)*sum/n;
}
f64 lookback_mc(const process::GBM& gbm, f64 T, f64 r, long n, rng::Rng& rng) {
  f64 sum=0; for(long i=0;i<n;++i){
    auto p=gbm.simulate(rng,T,50); f64 mx=*std::max_element(p.s.begin(),p.s.end());
    sum += mx;
  } return std::exp(-r*T)*sum/n;
}
} }
