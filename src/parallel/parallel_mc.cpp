#include "monteforge/parallel.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <thread>

namespace monteforge {
namespace parallel {

RealVec run_parallel_mc(int n_streams, u64 master_seed, long per_stream, std::function<f64(rng::Rng&)> simulator) {
    auto streams = rng::make_parallel_streams("xoshiro", master_seed, n_streams);
    std::vector<f64> results(n_streams);
    std::vector<std::thread> ts;
    for (int k=0; k<n_streams; ++k) {
        ts.emplace_back([&,k]() {
            f64 s = 0;
            for (long i=0; i<per_stream; ++i) s += simulator(*streams[k]);
            results[k] = s / per_stream;
            delete streams[k];
        });
    }
    for (auto& t : ts) t.join();
    return results;
}

} // namespace parallel
} // namespace monteforge
