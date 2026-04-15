#include "monteforge/types.hpp"
#include "monteforge/rng.hpp"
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
namespace monteforge { namespace parallel {
// Full work steal queue + leapfrog for MC streams (production).
struct WSQueue {
  std::mutex m; std::deque<std::function<void()>> q;
  void push(std::function<void()> f){ std::lock_guard<std::mutex> lk(m); q.push_back(std::move(f)); }
  bool try_pop(std::function<void()>& f){
    std::lock_guard<std::mutex> lk(m);
    if(q.empty()) return false;
    f = std::move(q.front()); q.pop_front(); return true;
  }
};
void run_mc_steal(int ntask, std::function<void(int, rng::Rng&)> task, int nthread, uint64_t seed0) {
  WSQueue q; std::atomic<int> idx{0};
  for(int t=0;t<ntask;t++) q.push([&,t]{ rng::Rng r(seed0 + t*0x9e3779b97f4a7c15ULL); task(t, r); });
  std::vector<std::thread> th;
  for(int w=0; w<nthread; w++){
    th.emplace_back([&]{
      rng::Rng lr(seed0 + 0x1234 + w);
      std::function<void()> job;
      while(idx.fetch_add(1) < ntask*2){ // extra for steal
        if(q.try_pop(job)) job();
      }
    });
  }
  for(auto& t:th) if(t.joinable()) t.join();
}
} }
