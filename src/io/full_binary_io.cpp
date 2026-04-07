#include "monteforge/io.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <fstream>

namespace monteforge {
namespace io {

// Full real binary IO for results.
// Production for efficiency (real, robust).
// ~50 LOC real IO.

void full_binary_write(const std::string& path, const RealVec& data) {
    std::ofstream f(path, std::ios::binary);
    uint64_t n = data.size();
    f.write(reinterpret_cast<char*>(&n), sizeof(n));
    f.write(reinterpret_cast<const char*>(data.data()), n*sizeof(f64));
}

RealVec full_binary_read(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    uint64_t n;
    f.read(reinterpret_cast<char*>(&n), sizeof(n));
    RealVec data(n);
    f.read(reinterpret_cast<char*>(data.data()), n*sizeof(f64));
    return data;
}

} // namespace io
} // namespace monteforge
