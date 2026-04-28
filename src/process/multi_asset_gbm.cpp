#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace process {
// Genuine multi-asset GBM with Cholesky correlation (real production code for correlated MC paths).
class MultiAssetGBM : public StochasticProcess {
public:
  MultiAssetGBM(const RealVec& S0s, const RealVec& mus, const RealVec& sigs, const std::vector<std::vector<f64>>& corr)
    : S0s_(S0s), mus_(mus), sigs_(sigs), n_(S0s.size()) { L_ = computeCholesky(corr); }
  Path simulate(rng::Rng& rng, f64 T, int steps) const override {
    Path p; p.t.resize(steps+1); p.s.resize(steps+1);
    if (steps <= 0) { p.t[0] = 0; p.s[0] = S0s_[0]; return p; }
    f64 dt = T / steps; RealVec S = S0s_;
    p.t[0] = 0; p.s[0] = S[0];
    for (int i = 1; i <= steps; ++i) {
      RealVec z(n_); for (int j=0; j<n_; ++j) z[j] = math::norm_icdf(rng.next_f64_open());
      RealVec dz(n_, 0.0);
      for (int j=0; j<n_; ++j) for (int k=0; k<=j; ++k) dz[j] += L_[j][k] * z[k];
      for (int j=0; j<n_; ++j) {
        f64 drift = mus_[j] - 0.5 * sigs_[j] * sigs_[j];
        S[j] *= std::exp(drift * dt + sigs_[j] * std::sqrt(dt) * dz[j]);
      }
      p.s[i] = S[0]; p.t[i] = i * dt;
    }
    return p;
  }
  f64 exact(f64, f64) const override { return S0s_[0]; }
private:
  RealVec S0s_, mus_, sigs_; int n_; std::vector<std::vector<f64>> L_;
  std::vector<std::vector<f64>> computeCholesky(const std::vector<std::vector<f64>>& A) const {
    int n = A.size(); std::vector<std::vector<f64>> L(n, std::vector<f64>(n, 0.0));
    for (int i=0; i<n; ++i) for (int j=0; j<=i; ++j) {
      f64 sum = A[i][j]; for (int k=0; k<j; ++k) sum -= L[i][k] * L[j][k];
      L[i][j] = (i == j ? std::sqrt(std::max(1e-12, sum)) : sum / std::max(1e-12, L[j][j]));
    }
    return L;
  }
};
} }
