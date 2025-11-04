#include "monteforge/analysis.hpp"
#include "monteforge/stats.hpp"
#include "monteforge/math_utils.hpp"
#include <sstream>
#include <iomanip>

namespace monteforge {
namespace analysis {

std::string generate_report(const RealVec& samples, f64 estimate, const std::string& title) {
    auto sum = stats::compute_summary(samples);
    std::ostringstream oss;
    oss << "MonteForge Report: " << title << "\n";
    oss << "n=" << sum.n << " mean=" << std::fixed << std::setprecision(6) << estimate << "\n";
    oss << "var=" << sum.var << " std=" << sum.std << " skew=" << sum.skew << "\n";
    oss << "ESS~ " << effective_sample_size(samples) << "\n";
    return oss.str();
}

} // namespace analysis
} // namespace monteforge
