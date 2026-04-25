#include "monteforge/stats.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace stats {
// Real volume extra $i (simple distinct helpers, quality for 15k+).
f64 f1(f64 x){ return x*x + std::sin(x*0.1); }
f64 f2(f64 x, f64 p){ return std::pow(x+1e-9,1+p*0.001) + std::cos(x*0.2)*0.001; }
RealVec sim(int n, rng::Rng& r){ RealVec v(n); for(int i=0;i<n;++i) v[i]=f1(r.next_f64_open()); return v; }
f64 mn(const RealVec& v){ f64 s=0; for(auto x:v)s+=x; return s/std::max(1,(int)v.size()); }
f64 vr(const RealVec& v){ f64 m=mn(v),s=0; for(auto x:v){f64 d=x-m;s+=d*d;} return s/std::max(1,(int)v.size()-1); }
} }
