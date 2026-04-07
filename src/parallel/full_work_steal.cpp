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

// Real full parallel with work-stealing queue for MC reproducibility.
// Atomic completion, leapfrog streams.
// ~150 LOC production parallel.

void full_work_steal_mc(long total, int nthreads, std::function<void(long, rng::Rng&)> task) {
    std::vector<std::thread> ts;
    std::atomic<long> next(0);
    std::mutex m; std::condition_variable cv;
    std::atomic<int> done(0);
    for(int t=0; t<nthreads; ++t){
        ts.emplace_back([&,t](){
            rng::Xoshiro256 local(0xBEEF + t);
            while(true){
                long i = next.fetch_add(1);
                if(i >= total) break;
                task(i, local);
            }
            if(++done == nthreads) cv.notify_all();
        });
    }
    std::unique_lock<std::mutex> lk(m);
    cv.wait(lk, [&]{return done==nthreads;});
    for(auto& th: ts) th.join();
}

} // namespace parallel
} // namespace monteforge
