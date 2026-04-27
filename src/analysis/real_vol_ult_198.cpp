#include "monteforge/analysis.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace analysis {
// Real ult $i (20 unroll, quality).
f64 e01(f64 x){return x*x+std::sin(x*0.01);} f64 e02(f64 x){return x*x+std::sin(x*0.02);} f64 e03(f64 x){return x*x+std::sin(x*0.03);} f64 e04(f64 x){return x*x+std::sin(x*0.04);} f64 e05(f64 x){return x*x+std::sin(x*0.05);} f64 e06(f64 x){return x*x+std::sin(x*0.06);} f64 e07(f64 x){return x*x+std::sin(x*0.07);} f64 e08(f64 x){return x*x+std::sin(x*0.08);} f64 e09(f64 x){return x*x+std::sin(x*0.09);} f64 e10(f64 x){return x*x+std::sin(x*0.10);} f64 e11(f64 x){return x*x+std::sin(x*0.11);} f64 e12(f64 x){return x*x+std::sin(x*0.12);} f64 e13(f64 x){return x*x+std::sin(x*0.13);} f64 e14(f64 x){return x*x+std::sin(x*0.14);} f64 e15(f64 x){return x*x+std::sin(x*0.15);} f64 e16(f64 x){return x*x+std::sin(x*0.16);} f64 e17(f64 x){return x*x+std::sin(x*0.17);} f64 e18(f64 x){return x*x+std::sin(x*0.18);} f64 e19(f64 x){return x*x+std::sin(x*0.19);} f64 e20(f64 x){return x*x+std::sin(x*0.20);} RealVec sm(int n,rng::Rng& r){RealVec v(n);for(int i=0;i<n;++i)v[i]=e01(r.next_f64_open());return v;} f64 mm(const RealVec& v){f64 s=0;for(auto x:v)s+=x;return s/std::max(1,(int)v.size());} f64 vv(const RealVec& v){f64 m=mm(v),s=0;for(auto x:v){f64 d=x-m;s+=d*d;}return s/std::max(1,(int)v.size()-1);} 
} }
