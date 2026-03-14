#pragma once
#include "types.hpp"
#include <vector>
#include <map>

namespace monteforge {
namespace market {

struct SmilePoint { f64 strike; f64 vol; };

class VolSmile {
public:
    void add_point(f64 expiry, f64 strike, f64 vol);
    f64 get_vol(f64 expiry, f64 strike) const;
    std::vector<f64> fit_svi(const std::vector<SmilePoint>& points, f64 expiry);
private:
    std::map<f64, std::vector<SmilePoint>> data_; // expiry -> points
};

} // namespace market
} // namespace monteforge
