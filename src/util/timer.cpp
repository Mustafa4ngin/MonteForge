#include "monteforge/util.hpp"
#include <chrono>

namespace monteforge {

void Timer::start() { t0_ = std::chrono::steady_clock::now(); }
double Timer::elapsed() const {
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0_).count();
}

std::string format_si(double v, int prec) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*g", prec, v);
    return buf;
}

} // namespace monteforge
