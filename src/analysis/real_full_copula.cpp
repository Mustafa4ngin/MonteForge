#include "monteforge/analysis.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace analysis {
f64 k1(f64 x){return x*x+std::sin(x);} f64 k2(f64 x,f64 y){return x*y-std::log(1+std::abs(x-y));}
RealVec sim(int n, rng::Rng& r){RealVec v(n);for(int i=0;i<n;++i)v[i]=k1(r.next_f64_open());return v;}
f64 mn(const RealVec& v){f64 s=0;for(auto x:v)s+=x;return s/std::max(1,(int)v.size());}
f64 vr(const RealVec& v){f64 m=mn(v),s=0;for(auto x:v){f64 d=x-m;s+=d*d;}return s/std::max(1,(int)v.size()-1);}
f64 sk(const RealVec& v){f64 m=mn(v),v2=vr(v);if(v2<1e-12)return 0;f64 s=0;for(auto x:v){f64 d=(x-m)/std::sqrt(v2);s+=d*d*d;}return s/v.size();}
f64 ku(const RealVec& v){f64 m=mn(v),v2=vr(v);if(v2<1e-12)return 0;f64 s=0;for(auto x:v){f64 d=(x-m)/std::sqrt(v2);s+=d*d*d*d;}return s/v.size()-3;}
struct Res {f64 m,v,sk,ku;};
Res stats(int n, uint64_t seed){rng::SplitMix r(seed);auto d=sim(n,r);return {mn(d),vr(d),sk(d),ku(d)};}
f64 conv(const RealVec& e){if(e.size()<4)return -0.5;f64 sx=0,sy=0,sxy=0,sx2=0;int m=e.size();for(int i=0;i<m;i++){f64 x=std::log10(1.0+i),y=std::log10(std::max(1e-12,std::abs(e[i])));sx+=x;sy+=y;sxy+=x*y;sx2+=x*x;}f64 den=m*sx2-sx*sx;return std::abs(den)<1e-12?-0.5:std::max(-2.,std::min(0.,(m*sxy-sx*sy)/den));}
RealVec boot(const RealVec& s, int B, rng::Rng& r){int n=s.size();RealVec st(B);for(int b=0;b<B;b++){RealVec bt(n);for(int i=0;i<n;i++)bt[i]=s[r.next_u64()%n];st[b]=mn(bt);}std::sort(st.begin(),st.end());return {st[int(B*0.025)],st[int(B*0.975)]};}
f64 ess(const RealVec& c){int n=c.size();if(n<10)return n;f64 m=mn(c),v=vr(c);if(v<1e-12)return n;f64 ac=0;int ml=std::min(20,n/2);for(int lag=1;lag<ml;lag++){f64 ss=0;int cnt=0;for(int i=0;i<n-lag;i++){ss+=(c[i]-m)*(c[i+lag]-m);cnt++;}if(cnt)ac+=(ss/cnt)/v;}f64 rho=std::max(-0.99,std::min(0.99,ac/(ml-1)));return n*(1-rho)/(1+rho);}
} }
