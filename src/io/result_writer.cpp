#include "monteforge/io.hpp"
#include "monteforge/types.hpp"
#include <fstream>
#include <sstream>
#include <vector>
#include <cstdint>

namespace monteforge {
namespace io {

bool write_csv(const std::string& path, const RealVec& data, const std::string& header) {
    std::ofstream f(path);
    if (!f) return false;
    if (!header.empty()) f << header << "\n";
    for (f64 v : data) f << v << "\n";
    return true;
}

bool write_binary_results(const std::string& path, const RealVec& samples, u64 seed_used) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    u64 n = samples.size();
    f.write(reinterpret_cast<const char*>(&n), sizeof(n));
    f.write(reinterpret_cast<const char*>(&seed_used), sizeof(seed_used));
    f.write(reinterpret_cast<const char*>(samples.data()), n * sizeof(f64));
    return true;
}

bool read_binary_results(const std::string& path, RealVec& samples, u64& seed_used) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    u64 n = 0;
    f.read(reinterpret_cast<char*>(&n), sizeof(n));
    f.read(reinterpret_cast<char*>(&seed_used), sizeof(seed_used));
    samples.resize(n);
    f.read(reinterpret_cast<char*>(samples.data()), n * sizeof(f64));
    return true;
}

std::string to_json_summary(const RealVec& samples, f64 estimate, f64 var) {
    std::ostringstream oss;
    oss << "{\"n\":" << samples.size() << ",\"mean\":" << estimate << ",\"var\":" << var << "}";
    return oss.str();
}

} // namespace io
} // namespace monteforge
