#include "monteforge/config.hpp"
#include "monteforge/types.hpp"
#include <thread>
#include <cstdlib>
#include <cstring>

namespace monteforge {

Config make_default_config() {
    Config c;
    c.seed = 0x123456789ABCDEF0ULL;
    c.threads = std::thread::hardware_concurrency();
    if (c.threads <= 0) c.threads = 4;
    c.batch_size = 1 << 16;
    c.use_qmc = false;
    c.tol = 1e-9;
    c.max_iters = 200000000;
    return c;
}

Config load_from_env() {
    Config c = make_default_config();
    if (const char* s = std::getenv("MONTE_SEED")) c.seed = std::strtoull(s, nullptr, 0);
    if (const char* t = std::getenv("MONTE_THREADS")) c.threads = std::atoi(t);
    if (const char* b = std::getenv("MONTE_BATCH")) c.batch_size = std::atoi(b);
    return c;
}

} // namespace monteforge
