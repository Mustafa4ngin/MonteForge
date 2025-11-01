#pragma once
#include "types.hpp"
#include <chrono>
#include <string>

namespace monteforge {

struct Timer {
    void start();
    double elapsed() const;
private:
    std::chrono::time_point<std::chrono::steady_clock> t0_;
};

Config make_default_config();
Config load_from_env();

std::string format_si(double v, int prec = 3);

} // namespace monteforge
