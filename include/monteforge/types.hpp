#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <limits>

namespace monteforge {

using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;
using f64 = double;
using f32 = float;

constexpr f64 INF = std::numeric_limits<f64>::infinity();
constexpr f64 EPS = 1e-12;
constexpr f64 PI = 3.14159265358979323846;

struct Vec2 { f64 x, y; };
struct Vec3 { f64 x, y, z; };

using RealVec = std::vector<f64>;
using UIntVec = std::vector<u64>;

struct Config {
    u64 seed = 0xC0FFEE1234567890ULL;
    int threads = 0;           // 0 = hardware concurrency
    int batch_size = 65536;
    bool use_qmc = false;
    f64 tol = 1e-8;
    int max_iters = 100000000;
};

enum class Status { OK = 0, BAD_INPUT, NUMERIC, IO_ERROR, TIMEOUT };

} // namespace monteforge
