#pragma once
#include "types.hpp"
#include <string>
#include <vector>

namespace monteforge {
namespace io {

bool write_csv(const std::string& path, const RealVec& data, const std::string& header = "");
bool write_binary_results(const std::string& path, const RealVec& samples, u64 seed_used);
bool read_binary_results(const std::string& path, RealVec& samples, u64& seed_used);
std::string to_json_summary(const RealVec& samples, f64 estimate, f64 var);

} // namespace io
} // namespace monteforge
