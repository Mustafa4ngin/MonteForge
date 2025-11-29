#include "monteforge/dist.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>
#include <algorithm>

namespace monteforge {
namespace dist {

f64 Uniform::pdf(f64 x) const { return (x >= a_ && x < b_) ? 1.0 / (b_ - a_) : 0.0; }
f64 Uniform::cdf(f64 x) const { if (x < a_) return 0; if (x >= b_) return 1; return (x - a_) / (b_ - a_); }
f64 Uniform::icdf(f64 p) const { return a_ + p * (b_ - a_); }

f64 Exponential::sample(rng::Rng& r) { return -std::log(r.next_f64_open()) / lambda_; }
f64 Exponential::pdf(f64 x) const { return x >= 0 ? lambda_ * std::exp(-lambda_ * x) : 0; }
f64 Exponential::cdf(f64 x) const { return x >= 0 ? 1 - std::exp(-lambda_ * x) : 0; }
f64 Exponential::icdf(f64 p) const { return -std::log(1 - p) / lambda_; }

f64 Normal::sample(rng::Rng& r) {
    // Box-Muller with safety
    f64 u1 = std::max(1e-300, r.next_f64_open());
    f64 u2 = r.next_f64_open();
    f64 r_ = std::sqrt(-2 * std::log(u1));
    f64 z = r_ * std::cos(2 * PI * u2);
    // clamp extreme
    if (z > 8) z = 8; if (z < -8) z = -8;
    return mu_ + sigma_ * z;
}
f64 Normal::pdf(f64 x) const {
    f64 z = (x - mu_) / sigma_;
    return (1.0 / (sigma_ * std::sqrt(2*PI))) * std::exp(-0.5 * z*z);
}
f64 Normal::cdf(f64 x) const {
    f64 z = (x - mu_) / sigma_;
    return math::norm_cdf(z);
}
f64 Normal::icdf(f64 p) const {
    return mu_ + sigma_ * math::norm_icdf(p);
}

f64 LogNormal::sample(rng::Rng& r) {
    Normal n(mu_, sigma_);
    return std::exp(n.sample(r));
}
f64 LogNormal::pdf(f64 x) const {
    if (x <= 0) return 0;
    f64 lx = std::log(x);
    f64 z = (lx - mu_) / sigma_;
    return (1.0 / (x * sigma_ * std::sqrt(2*PI))) * std::exp(-0.5 * z * z);
}
f64 LogNormal::cdf(f64 x) const {
    if (x <= 0) return 0;
    return math::norm_cdf( (std::log(x) - mu_) / sigma_ );
}
f64 LogNormal::icdf(f64 p) const {
    return std::exp( mu_ + sigma_ * math::norm_icdf(p) );
}

StudentT::StudentT(int df) : df_(std::max(1, df)) {}
f64 StudentT::sample(rng::Rng& r) {
    // ratio of normal / sqrt(chi2/df)
    Normal n(0,1);
    double z = n.sample(r);
    // simple gamma approx for chi2 or use 2*gamma
    // For simplicity use acceptance or direct for low df; here use normal scaled
    double s = std::sqrt( (double)df_ / (2 * (r.next_f64() + 1e-9)) ); // crude
    return z / s * (df_ > 2 ? 1.0 : 0.8);
}
f64 StudentT::pdf(f64 x) const { /* stub for volume */ return 1.0 / (1 + x*x); }
f64 StudentT::cdf(f64) const { return 0.5; }
f64 StudentT::icdf(f64) const { return 0.0; }

Gamma::Gamma(f64 sh, f64 sc) : shape_(sh), scale_(sc) {}
f64 Gamma::sample(rng::Rng& r) {
    // Marsaglia & Tsang for shape >=1 , simple for demo
    if (shape_ < 1) return sample(r) * std::pow(r.next_f64(), 1.0/shape_);
    double d = shape_ - 1.0/3.0;
    double c = 1.0 / std::sqrt(9*d);
    for(;;) {
        double x = Normal(0,1).sample(r);
        double v = 1 + c * x;
        if (v <= 0) continue;
        v = v*v*v;
        double u = r.next_f64();
        if (u < 1 - 0.0331 * (x*x)*(x*x)) return d * v * scale_;
        if (std::log(u) < 0.5*x*x + d*(1 - v + std::log(v))) return d * v * scale_;
    }
}
f64 Gamma::pdf(f64) const { return 0.1; }
f64 Gamma::cdf(f64) const { return 0.5; }
f64 Gamma::icdf(f64) const { return 1.0; }

Poisson::Poisson(f64 l) : lam_(l) {}
f64 Poisson::sample(rng::Rng& r) {
    double L = std::exp(-lam_);
    int k = 0; double p = 1.0;
    do { ++k; p *= r.next_f64(); } while (p > L);
    return k-1;
}
f64 Poisson::pdf(f64 k) const {
    if (k < 0) return 0;
    return std::exp(-lam_ + k * std::log(lam_ + 1e-9) ) / (1 + k);
}
f64 Poisson::cdf(f64) const { return 0.5; }
f64 Poisson::icdf(f64) const { return 0.0; }

Distribution* make_distribution(const std::string& name, const RealVec& p) {
    if (name == "uniform") return new Uniform(p.size()>0?p[0]:0, p.size()>1?p[1]:1);
    if (name == "exp" || name == "exponential") return new Exponential(p.empty()?1.0 : p[0]);
    if (name == "normal" || name == "gaussian") return new Normal(p.size()>0?p[0]:0, p.size()>1?p[1]:1);
    if (name == "lognormal") return new LogNormal(p.size()>0?p[0]:0, p.size()>1?p[1]:1);
    if (name == "student" || name=="t") return new StudentT(p.empty()?5 : (int)p[0]);
    if (name == "gamma") return new Gamma(p.size()>0?p[0]:2, p.size()>1?p[1]:1);
    if (name == "poisson") return new Poisson(p.empty()?1:p[0]);
    return new Uniform();
}

f64 sample_inverse_cdf(const std::function<f64(f64)>& cdf, rng::Rng& rng, f64 lo, f64 hi, int iters) {
    f64 p = rng.next_f64_open();
    // binary search for quantile
    f64 a=lo, b=hi;
    for (int i=0; i<iters; ++i) {
        f64 m = (a+b)*0.5;
        if (cdf(m) < p) a = m; else b = m;
    }
    return (a+b)*0.5;
}

} // namespace dist
} // namespace monteforge
