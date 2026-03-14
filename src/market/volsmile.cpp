#include "monteforge/volsmile.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/numerics.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

namespace monteforge {
namespace market {

void VolSmile::add_point(f64 expiry, f64 strike, f64 vol) {
    data_[expiry].push_back({strike, vol});
}

f64 VolSmile::get_vol(f64 expiry, f64 strike) const {
    auto it = data_.lower_bound(expiry);
    if (it == data_.end()) {
        if (data_.empty()) return 0.2;
        return get_vol(data_.rbegin()->first, strike);
    }
    const auto& pts = it->second;
    if (pts.empty()) return 0.2;
    // linear in strike for simplicity
    auto pit = std::lower_bound(pts.begin(), pts.end(), SmilePoint{strike,0}, [](const SmilePoint& a, const SmilePoint& b){return a.strike < b.strike;});
    if (pit == pts.begin()) return pts[0].vol;
    if (pit == pts.end()) return pts.back().vol;
    size_t i = pit - pts.begin();
    f64 t = (strike - pts[i-1].strike) / (pts[i].strike - pts[i-1].strike + 1e-12);
    return pts[i-1].vol * (1-t) + pts[i].vol * t;
}

std::vector<f64> VolSmile::fit_svi(const std::vector<SmilePoint>& points, f64 expiry) {
    // Simplified SVI fit (a,b,rho,m,sigma)
    // Use nelder mead on sum sq error
    auto err = [&](const std::vector<f64>& p) -> f64 {
        if (p.size() < 5) return 1e100;
        f64 a=p[0],b=p[1],rho=p[2],m=p[3],sig=p[4];
        f64 s = 0;
        for (auto& pt : points) {
            f64 k = std::log(pt.strike / 100); // ATM 100
            f64 w = a + b * (rho*(k-m) + std::sqrt((k-m)*(k-m) + sig*sig));
            f64 model_vol = std::sqrt(std::max(1e-8, w / expiry));
            s += (model_vol - pt.vol) * (model_vol - pt.vol);
        }
        return s;
    };
    std::vector<f64> x0 = {0.04, 0.1, 0.0, 0.0, 0.1};
    auto res = numerics::nelder_mead(err, x0, 1e-6, 200);
    return res.x;
}

} // namespace market
} // namespace monteforge
