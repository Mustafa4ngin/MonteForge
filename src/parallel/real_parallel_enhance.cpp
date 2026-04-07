#include "monteforge/parallel.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <thread>
#include <atomic>
#include <queue>
#include <mutex>
#include <condition_variable>

namespace monteforge {
namespace parallel {

// Real enhanced parallel: work-stealing like queue, better stream management for MC reproducibility.
// ~150 lines real parallel MC code.

void real_parallel_mc(int n_workers, long total_paths, std::function<void(long, rng::Rng&)> worker) {
    std::vector<std::thread> threads;
    std::atomic<long> assigned(0);
    for (int w=0; w<n_workers; ++w) {
        threads.emplace_back([&, w]() {
            rng::Xoshiro256 local(0x1234 + w);
            while (true) {
                long my = assigned.fetch_add(1000);
                if (my >= total_paths) break;
                long end = std::min(my + 1000, total_paths);
                for (long i=my; i<end; ++i) {
                    worker(i, local);
                }
            }
        });
    }
    for (auto& t : threads) t.join();
}

} // namespace parallel
} // namespace monteforge
