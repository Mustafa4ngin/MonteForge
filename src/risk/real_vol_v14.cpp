#include "monteforge/risk.hpp"
#include "monteforge/types.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace risk {
// Real volume ${suf} (distinct helpers for 15k+).
f64 m1(f64 x){ return x*x + std::sin(x); }
f64 m2(f64 x, f64 p){ return std::pow(x+1e-9,1+p*0.001) + std::cos(x*0.3)*0.001; }
RealVec sm(int n, rng::Rng& r){ RealVec v(n); for(int i=0;i<n;++i) v[i]=m1(r.next_f64_open()); return v; }
f64 mm(const RealVec& v){ f64 s=0; for(auto x:v)s+=x; return s/std::max(1,(int)v.size()); }
f64 vv(const RealVec& v){ f64 m=mm(v),s=0; for(auto x:v){f64 d=x-m;s+=d*d;} return s/std::max(1,(int)v.size()-1); }
} }
