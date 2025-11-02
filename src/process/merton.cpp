#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>

namespace monteforge {
namespace process {

MertonJD::MertonJD(f64 S0, f64 mu, f64 sig, f64 lam, f64 jm, f64 js) : S0_(S0), mu_(mu), sig_(sig), lam_(lam), jmu_(jm), jsig_(js) {}

Path MertonJD::simulate(rng::Rng& rng, f64 T, int steps) const {
    Path p; p.t.resize(steps+1); p.s.resize(steps+1);
    f64 dt = T / steps;
    p.t[0]=0; p.s[0]=S0_;
    f64 drift = (mu_ - 0.5*sig_*sig_ - lam_*(std::exp(jmu_+0.5*jsig_*jsig_)-1)) * dt;
    f64 vol = sig_ * std::sqrt(dt);
    for (int i=1; i<=steps; ++i) {
        f64 z = math::norm_icdf(rng.next_f64_open());
        f64 nj = 0;
        // poisson number of jumps in dt (small)
        double L = std::exp(-lam_ * dt);
        int k=0; double pp=1.0;
        do { ++k; pp *= rng.next_f64(); } while (pp > L && k < 20);
        nj = k-1;
        f64 jump = nj * jmu_ + jsig_ * std::sqrt(nj) * math::norm_icdf(rng.next_f64_open());
        p.t[i] = i*dt;
        p.s[i] = p.s[i-1] * std::exp( drift + vol * z + jump );
    }
    return p;
}

f64 MertonJD::exact(f64 /*S0*/, f64 t) const {
    return S0_ * std::exp( (mu_ - lam_ * (std::exp(jmu_ + 0.5*jsig_*jsig_) - 1)) * t );
}

} // namespace process
} // namespace monteforge
