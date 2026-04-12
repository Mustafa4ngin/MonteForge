#include "monteforge/market.hpp"
#include "monteforge/math_utils.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace monteforge {
namespace market {

YieldCurve::YieldCurve() {}

void YieldCurve::add_point(f64 t, f64 rate) {
    points_.push_back({t, rate});
    sort_points();
}

void YieldCurve::sort_points() {
    std::sort(points_.begin(), points_.end(), [](const CurvePoint& a, const CurvePoint& b){ return a.t < b.t; });
}

f64 YieldCurve::discount(f64 t) const {
    if (points_.empty()) return std::exp(-0.05 * t);
    if (t <= points_[0].t) return std::exp(-points_[0].rate * t);
    if (t >= points_.back().t) {
        f64 last = points_.back().rate;
        return std::exp(-last * t);
    }
    // linear interpolation on log discount or zero rates
    for (size_t i=0; i+1 < points_.size(); ++i) {
        if (t >= points_[i].t && t <= points_[i+1].t) {
            f64 w = (t - points_[i].t) / (points_[i+1].t - points_[i].t);
            f64 r = points_[i].rate * (1-w) + points_[i+1].rate * w;
            return std::exp(-r * t);
        }
    }
    return std::exp(-0.05 * t);
}

f64 YieldCurve::zero_rate(f64 t) const {
    if (t < 1e-9) return 0.05;
    return -std::log(discount(t)) / t;
}

f64 YieldCurve::forward_rate(f64 t1, f64 t2) const {
    if (t2 <= t1) return zero_rate(t1);
    f64 d1 = discount(t1);
    f64 d2 = discount(t2);
    return -std::log(d2 / d1) / (t2 - t1);
}

f64 VolSurface::get_vol(f64 expiry, f64 strike) const {
    // simple nearest or bilinear interp; production version would use higher-order or spline
    auto it = vols.lower_bound({expiry, strike});
    if (it == vols.end()) {
        if (vols.empty()) return 0.2;
        return vols.rbegin()->second;
    }
    return it->second;
}

void VolSurface::set_vol(f64 expiry, f64 strike, f64 vol) {
    vols[{expiry, strike}] = vol;
}

YieldCurve RateCurveBuilder::from_deposits(const std::vector<std::pair<f64,f64>>& deposits) {
    YieldCurve c;
    for (auto& d : deposits) {
        c.add_point(d.first, d.second);
    }
    return c;
}

YieldCurve RateCurveBuilder::from_swaps(const std::vector<std::pair<f64,f64>>& swaps) {
    YieldCurve c;
    for (auto& s : swaps) {
        c.add_point(s.first, s.second);
    }
    return c;
}

} // namespace market
} // namespace monteforge

