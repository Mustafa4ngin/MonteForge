#pragma once
#include "types.hpp"
#include <vector>
#include <functional>

namespace monteforge {
namespace risk {

// Simple but production-quality copula for portfolio risk (Gaussian + t copula)
// Used for joint default / loss simulation in XVA and portfolio MC.
enum class CopulaType { Gaussian, StudentT };

class Copula {
public:
    Copula(CopulaType type, int dim, f64 df = 4.0);
    RealVec sample(rng::Rng& rng) const;  // uniform [0,1]^dim correlated
    RealVec to_normal(const RealVec& u) const;
private:
    CopulaType type_;
    int dim_;
    f64 df_;
    // Cholesky or other factor (simplified identity + corr for demo, real would take corr matrix)
};

} // namespace risk
} // namespace monteforge
