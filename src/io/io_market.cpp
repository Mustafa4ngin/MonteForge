#include "monteforge/io_market.hpp"
#include <fstream>
#include <sstream>
#include <vector>
#include <cstdint>

namespace monteforge {
namespace io {

bool write_market_data(const std::string& path, const std::vector<f64>& times, const std::vector<f64>& rates, const std::vector<f64>& vols) {
    std::ofstream f(path);
    if (!f) return false;
    f << "time,rate,vol\n";
    size_t n = times.size();
    if (rates.size() < n) n = rates.size();
    if (vols.size() < n) n = vols.size();
    for (size_t i=0; i<n; ++i) {
        f << times[i] << "," << rates[i] << "," << vols[i] << "\n";
    }
    return true;
}

bool read_market_data(const std::string& path, std::vector<f64>& times, std::vector<f64>& rates, std::vector<f64>& vols) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    std::getline(f, line); // header
    times.clear(); rates.clear(); vols.clear();
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        std::string t,r,v;
        std::getline(ss, t, ',');
        std::getline(ss, r, ',');
        std::getline(ss, v, ',');
        times.push_back(std::stod(t));
        rates.push_back(std::stod(r));
        vols.push_back(std::stod(v));
    }
    return true;
}

std::string serialize_paths(const std::vector<std::vector<f64>>& paths, u64 seed) {
    std::ostringstream oss;
    oss << seed << "\n";
    for (auto& p : paths) {
        for (size_t i=0; i<p.size(); ++i) {
            oss << p[i];
            if (i + 1 < p.size()) oss << " ";
        }
        oss << "\n";
    }
    return oss.str();
}

bool deserialize_paths(const std::string& data, std::vector<std::vector<f64>>& paths, u64& seed) {
    std::istringstream iss(data);
    iss >> seed;
    std::string line;
    std::getline(iss, line); // rest of line
    paths.clear();
    while (std::getline(iss, line)) {
        if (line.empty()) continue;
        std::istringstream ls(line);
        std::vector<f64> p;
        f64 val;
        while (ls >> val) p.push_back(val);
        if (!p.empty()) paths.push_back(p);
    }
    return true;
}

} // namespace io
} // namespace monteforge
