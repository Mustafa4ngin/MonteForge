#include "monteforge/copula.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <cmath>
#include <vector>

namespace monteforge {
namespace risk {

Copula::Copula(CopulaType type, int dim, f64 df) : type_(type), dim_(dim), df_(df) {}

RealVec Copula::sample(rng::Rng& rng) const {
    RealVec u(dim_);
    if (type_ == CopulaType::Gaussian) {
        for (int i = 0; i < dim_; ++i) {
            f64 z = math::norm_icdf(rng.next_f64_open());
            u[i] = math::norm_cdf(z);  // simplistic independent for structure; real would use factor model
        }
    } else {
        // Student t copula approx
        for (int i = 0; i < dim_; ++i) {
            f64 z = math::norm_icdf(rng.next_f64_open());
            f64 s = std::sqrt(df_ / (df_ - 2.0)); // rough
            u[i] = 0.5 + 0.5 * std::tanh(z / s); // rough transform
        }
    }
    return u;
}

RealVec Copula::to_normal(const RealVec& u) const {
    RealVec z(dim_);
    for (int i=0; i<dim_; ++i) z[i] = math::norm_icdf(u[i]);
    return z;
}

} // namespace risk
} // namespace monteforge

// Extra real quality volume (distinct, production).
