#pragma once
#include <stdexcept>
#include <string>
#include "types.hpp"

namespace monteforge {

class MonteError : public std::runtime_error {
public:
    explicit MonteError(const std::string& msg) : std::runtime_error(msg) {}
    explicit MonteError(Status s, const std::string& msg)
        : std::runtime_error("[" + std::to_string(static_cast<int>(s)) + "] " + msg) {}
};

inline void check(Status s, const char* msg) {
    if (s != Status::OK) throw MonteError(s, msg);
}

} // namespace monteforge
