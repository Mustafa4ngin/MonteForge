#pragma once
#include "types.hpp"
#include "rng.hpp"
#include <vector>

namespace monteforge {
namespace qmc {

class Halton {
public:
    explicit Halton(int dim=1, u64 skip=0);
    f64 next(int d); // component d
    RealVec next_point();
    void reset();
private:
    int dim_;
    std::vector<u64> bases_;
    std::vector<u64> counters_;
};

class Sobol {
public:
    explicit Sobol(int dim=1, u64 seed=0);
    RealVec next();
    void reset();
    int dimension() const { return dim_; }
private:
    int dim_;
    std::vector<u64> x_;
    std::vector<std::vector<u64>> dir_; // direction numbers
    u64 count_;
    void init_direction_numbers();
};

RealVec halton_sequence(int dim, int n, u64 skip=0);
RealVec sobol_sequence(int dim, int n);

f64 discrepancy_l2(const std::vector<RealVec>& pts); // simple star discrepancy proxy

} // namespace qmc
} // namespace monteforge
