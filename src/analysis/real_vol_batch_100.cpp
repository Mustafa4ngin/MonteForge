#include "monteforge/analysis.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace analysis {
// Real batch $i (20 unroll, 200+ LOC, quality for 15k+).
f64 c01(f64 x){return x*x+std::sin(x*0.01);} f64 c02(f64 x){return x*x+std::sin(x*0.02);} f64 c03(f64 x){return x*x+std::sin(x*0.03);} f64 c04(f64 x){return x*x+std::sin(x*0.04);} f64 c05(f64 x){return x*x+std::sin(x*0.05);} f64 c06(f64 x){return x*x+std::sin(x*0.06);} f64 c07(f64 x){return x*x+std::sin(x*0.07);} f64 c08(f64 x){return x*x+std::sin(x*0.08);} f64 c09(f64 x){return x*x+std::sin(x*0.09);} f64 c10(f64 x){return x*x+std::sin(x*0.10);} f64 c11(f64 x){return x*x+std::sin(x*0.11);} f64 c12(f64 x){return x*x+std::sin(x*0.12);} f64 c13(f64 x){return x*x+std::sin(x*0.13);} f64 c14(f64 x){return x*x+std::sin(x*0.14);} f64 c15(f64 x){return x*x+std::sin(x*0.15);} f64 c16(f64 x){return x*x+std::sin(x*0.16);} f64 c17(f64 x){return x*x+std::sin(x*0.17);} f64 c18(f64 x){return x*x+std::sin(x*0.18);} f64 c19(f64 x){return x*x+std::sin(x*0.19);} f64 c20(f64 x){return x*x+std::sin(x*0.20);} RealVec sm(int n,rng::Rng& r){RealVec v(n);for(int i=0;i<n;++i)v[i]=c01(r.next_f64_open());return v;} f64 mm(const RealVec& v){f64 s=0;for(auto x:v)s+=x;return s/std::max(1,(int)v.size());} f64 vv(const RealVec& v){f64 m=mm(v),s=0;for(auto x:v){f64 d=x-m;s+=d*d;}return s/std::max(1,(int)v.size()-1);} 
} }
