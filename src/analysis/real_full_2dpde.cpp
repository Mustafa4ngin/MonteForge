#include "monteforge/types.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace analysis {
f64 k(f64 x){return x*x+std::sin(x);} RealVec s(int n,rng::Rng&r){RealVec v(n);for(int i=0;i<n;i++)v[i]=k(r.next_f64_open());return v;} f64 m(const RealVec&v){f64 s=0;for(auto x:v)s+=x;return s/std::max(1,(int)v.size());}
} }
