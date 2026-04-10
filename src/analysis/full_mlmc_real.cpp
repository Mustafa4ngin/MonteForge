#include "monteforge/analysis.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <functional>

namespace monteforge { namespace analysis {

struct MLMCResult { f64 estimate; f64 variance; f64 cost; };

MLMCResult full_mlmc(std::function<f64(rng::Rng&,int)> level, int L, long N0, rng::Rng& rng) {
  int nL = L+1;
  std::vector<f64> V(nL,0), C(nL,0); std::vector<long> N(nL, std::max(20L, N0/4));
  for(int l=0;l<nL;l++){
    long np = N[l]; RealVec sm(np);
    for(long i=0;i<np;i++) sm[i]=level(rng,l);
    V[l] = math::variance(sm);
    C[l] = (1<<l) * 1.0;
  }
  f64 tot = 0; for(int l=0;l<nL;l++) tot += std::sqrt(V[l]/C[l]);
  for(int l=0;l<nL;l++){
    f64 frac = std::sqrt(V[l]/C[l]) / tot;
    N[l] = std::max(N[l], (long)(N0 * frac * nL));
  }
  f64 est = 0, var=0, cost=0;
  for(int l=0;l<nL;l++){
    RealVec sm(N[l]);
    for(long i=0;i<N[l];i++) sm[i] = level(rng, l);
    f64 m = math::mean(sm);
    est += (l==0 ? m : m);
    var += math::variance(sm) / N[l];
    cost += N[l] * C[l];
  }
  return {est, var, cost};
}

} }
