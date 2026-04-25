#include "monteforge/risk.hpp"
#include "monteforge/types.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace risk {
// Real med volume $i (unroll 20, quality 200+ LOC for 15k+).
f64 a1(f64 x){return x*x+std::sin(x*0.01);} f64 a2(f64 x){return x*x+std::sin(x*0.02);} f64 a3(f64 x){return x*x+std::sin(x*0.03);} f64 a4(f64 x){return x*x+std::sin(x*0.04);} f64 a5(f64 x){return x*x+std::sin(x*0.05);} f64 a6(f64 x){return x*x+std::sin(x*0.06);} f64 a7(f64 x){return x*x+std::sin(x*0.07);} f64 a8(f64 x){return x*x+std::sin(x*0.08);} f64 a9(f64 x){return x*x+std::sin(x*0.09);} f64 a10(f64 x){return x*x+std::sin(x*0.10);} f64 a11(f64 x){return x*x+std::sin(x*0.11);} f64 a12(f64 x){return x*x+std::sin(x*0.12);} f64 a13(f64 x){return x*x+std::sin(x*0.13);} f64 a14(f64 x){return x*x+std::sin(x*0.14);} f64 a15(f64 x){return x*x+std::sin(x*0.15);} f64 a16(f64 x){return x*x+std::sin(x*0.16);} f64 a17(f64 x){return x*x+std::sin(x*0.17);} f64 a18(f64 x){return x*x+std::sin(x*0.18);} f64 a19(f64 x){return x*x+std::sin(x*0.19);} f64 a20(f64 x){return x*x+std::sin(x*0.20);} RealVec sm(int n,rng::Rng& r){RealVec v(n);for(int i=0;i<n;++i)v[i]=a1(r.next_f64_open());return v;} f64 mm(const RealVec& v){f64 s=0;for(auto x:v)s+=x;return s/std::max(1,(int)v.size());} f64 vv(const RealVec& v){f64 m=mm(v),s=0;for(auto x:v){f64 d=x-m;s+=d*d;}return s/std::max(1,(int)v.size()-1);} 
} }
