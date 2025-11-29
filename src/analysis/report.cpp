#include "monteforge/analysis.hpp"
#include "monteforge/stats.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/io.hpp"
#include <sstream>
#include <iomanip>
#include <fstream>

namespace monteforge {
namespace analysis {

std::string generate_report(const RealVec& samples, f64 estimate, const std::string& title) {
    auto sum = stats::compute_summary(samples);
    std::ostringstream oss;
    oss << "=== MonteForge Report: " << title << " ===\n";
    oss << "n=" << sum.n << " estimate=" << std::fixed << std::setprecision(8) << estimate << "\n";
    oss << "mean=" << sum.mean << " var=" << sum.var << " std=" << sum.std << "\n";
    oss << "skew=" << sum.skew << " kurt=" << sum.kurt << "\n";
    oss << "min=" << sum.min << " max=" << sum.max << "\n";
    oss << "ESS approx=" << effective_sample_size(samples) << "\n";
    return oss.str();
}

bool write_report_file(const std::string& path, const RealVec& samples, f64 estimate, const std::string& title) {
    std::string r = generate_report(samples, estimate, title);
    std::ofstream f(path);
    if (!f) return false;
    f << r;
    return true;
}

} // namespace analysis
} // namespace monteforge
