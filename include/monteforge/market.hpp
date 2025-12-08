#pragma once
#include "types.hpp"
#include <vector>
#include <map>
#include <string>
#include <functional>

namespace monteforge {
namespace market {

struct CurvePoint {
    f64 t;   // time in years
    f64 rate; // continuously compounded or discount
};

class YieldCurve {
public:
    YieldCurve();
    void add_point(f64 t, f64 rate);
    f64 discount(f64 t) const;
    f64 zero_rate(f64 t) const;
    f64 forward_rate(f64 t1, f64 t2) const;
private:
    std::vector<CurvePoint> points_;
    void sort_points();
};

struct VolSurface {
    std::map<f64, std::vector<f64>> strikes_per_expiry; // expiry -> strikes
    std::map<std::pair<f64,f64>, f64> vols; // (expiry, strike) -> vol
    f64 get_vol(f64 expiry, f64 strike) const;
    void set_vol(f64 expiry, f64 strike, f64 vol);
};

class RateCurveBuilder {
public:
    static YieldCurve from_deposits(const std::vector<std::pair<f64,f64>>& deposits); // tenor, rate
    static YieldCurve from_swaps(const std::vector<std::pair<f64,f64>>& swaps);
};

} // namespace market
} // namespace monteforge
