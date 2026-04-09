#pragma once
#include "types.hpp"
#include "rng.hpp"
#include <vector>

namespace monteforge {
namespace process {

struct Path { RealVec t; RealVec s; };

class StochasticProcess {
public:
    virtual ~StochasticProcess() = default;
    virtual Path simulate(rng::Rng& rng, f64 T, int steps) const = 0;
    virtual f64 exact(f64 S0, f64 t) const = 0; // mean or expectation if available
};

class GBM : public StochasticProcess {
public:
    GBM(f64 S0, f64 mu, f64 sigma) : S0_(S0), mu_(mu), sigma_(sigma) {}
    Path simulate(rng::Rng& rng, f64 T, int steps) const override;
    f64 exact(f64 S0, f64 t) const override;
private:
    f64 S0_, mu_, sigma_;
};

class Heston : public StochasticProcess { /* stochastic vol */ public: Heston(f64 S0, f64 v0, f64 kappa, f64 theta, f64 sigma, f64 rho); Path simulate(rng::Rng&, f64 T, int steps) const override; f64 exact(f64, f64) const override; RealVec simulate_variance_path(rng::Rng&, f64, int) const; private: f64 S0_,v0_,k_,th_,s_,r_; };

class MertonJD : public StochasticProcess { public: MertonJD(f64 S0, f64 mu, f64 sigma, f64 lambda, f64 jump_mu, f64 jump_sig); Path simulate(rng::Rng&, f64 T, int steps) const override; f64 exact(f64,f64)const override; f64 expected_jumps(f64 t) const; private: f64 S0_,mu_,sig_,lam_,jmu_,jsig_; };

} // namespace process
} // namespace monteforge
class Bates : public StochasticProcess { public: Bates(double S0, double v0, double kappa, double theta, double sigma, double rho, double lam, double jmu, double jsig); Path simulate(rng::Rng&, double T, int steps) const override; double exact(double,double) const override; RealVec simulate_variance_path(rng::Rng&, double, int) const; private: double S0_,v0_,k_,th_,s_,r_,lam_,jmu_,jsig_; };
