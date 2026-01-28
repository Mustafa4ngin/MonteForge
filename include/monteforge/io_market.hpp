#pragma once
#include "types.hpp"
#include <vector>
#include <string>

namespace monteforge {
namespace io {

bool write_market_data(const std::string& path, const std::vector<f64>& times, const std::vector<f64>& rates, const std::vector<f64>& vols);
bool read_market_data(const std::string& path, std::vector<f64>& times, std::vector<f64>& rates, std::vector<f64>& vols);

std::string serialize_paths(const std::vector<std::vector<f64>>& paths, u64 seed);
bool deserialize_paths(const std::string& data, std::vector<std::vector<f64>>& paths, u64& seed);

} // namespace io
} // namespace monteforge
