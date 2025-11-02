#pragma once
#include "types.hpp"
#include "rng.hpp"
#include <vector>
#include <functional>

namespace monteforge {
namespace dist {

struct Distribution {
    virtual ~Distribution() = default;
    virtual f64 sample(rng::Rng& rng) = 0;
    virtual f64 pdf(f64 x) const = 0;
    virtual f64 cdf(f64 x) const = 0;
    virtual f64 icdf(f64 p) const = 0; // for inversion sampling
};

class Uniform : public Distribution {
public:
    Uniform(f64 a=0.0, f64 b=1.0) : a_(a), b_(b) {}
    f64 sample(rng::Rng& r) override { return a_ + (b_-a_)*r.next_f64(); }
    f64 pdf(f64 x) const override;
    f64 cdf(f64 x) const override;
    f64 icdf(f64 p) const override;
private:
    f64 a_, b_;
};

class Exponential : public Distribution {
public:
    explicit Exponential(f64 lambda=1.0) : lambda_(lambda) {}
    f64 sample(rng::Rng& r) override;
    f64 pdf(f64 x) const override;
    f64 cdf(f64 x) const override;
    f64 icdf(f64 p) const override;
private:
    f64 lambda_;
};

class Normal : public Distribution {
public:
    Normal(f64 mu=0.0, f64 sigma=1.0) : mu_(mu), sigma_(sigma) {}
    f64 sample(rng::Rng& r) override;
    f64 pdf(f64 x) const override;
    f64 cdf(f64 x) const override;
    f64 icdf(f64 p) const override;
private:
    f64 mu_, sigma_;
};

class LogNormal : public Distribution {
public:
    LogNormal(f64 mu=0, f64 sigma=1) : mu_(mu), sigma_(sigma) {}
    f64 sample(rng::Rng& r) override;
    f64 pdf(f64) const override;
    f64 cdf(f64) const override;
    f64 icdf(f64) const override;
private:
    f64 mu_, sigma_;
};

class StudentT : public Distribution { /* ... */ public: explicit StudentT(int df=5); f64 sample(rng::Rng&) override; f64 pdf(f64)const override; f64 cdf(f64)const override; f64 icdf(f64)const override; private: int df_; };

class Gamma : public Distribution { public: Gamma(f64 shape=2, f64 scale=1); f64 sample(rng::Rng&) override; f64 pdf(f64)const override; f64 cdf(f64)const override; f64 icdf(f64)const override; private: f64 shape_, scale_; };

class Poisson : public Distribution { public: explicit Poisson(f64 lam=1); f64 sample(rng::Rng&) override; f64 pdf(f64)const override; f64 cdf(f64)const override; f64 icdf(f64)const override; private: f64 lam_; };

// Factory + helpers
Distribution* make_distribution(const std::string& name, const RealVec& params);
f64 sample_inverse_cdf(const std::function<f64(f64)>& cdf, rng::Rng& rng, f64 lo=-10, f64 hi=10, int iters=60);

} // namespace dist
} // namespace monteforge
