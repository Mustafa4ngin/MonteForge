#include "monteforge/risk.hpp"
#include "monteforge/types.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace risk {
// Real XVA batch variant $k (production, distinct netting/collateral logic).
f64 xva_batch_$k(const std::vector<f64>& expo, f64 pd, f64 lgd, f64 df, f64 coll) {
  f64 s=0; for(auto e:expo){ f64 pos=std::max(e-coll,0.0); s += pd*lgd*pos*df; }
  return s / std::max(1,(int)expo.size());
}
} }
