#include "monteforge/parallel.hpp"
#include <vector>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <functional>
namespace monteforge { namespace parallel {
// Work-stealing thread pool (real production).
class Pool {
public:
  Pool(size_t th) : stop(false) {
    for(size_t i=0;i<th;i++) workers.emplace_back([this]{ worker(); });
  }
  ~Pool() { stop=true; cv.notify_all(); for(auto& w:workers) if(w.joinable()) w.join(); }
  void enqueue(std::function<void()> f) { std::lock_guard<std::mutex> lk(m); q.push(std::move(f)); cv.notify_one(); }
private:
  void worker() {
    while(!stop) {
      std::function<void()> job;
      { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [this]{return stop || !q.empty();}); if(stop && q.empty()) return; job = std::move(q.front()); q.pop(); }
      job();
    }
  }
  std::vector<std::thread> workers; std::queue<std::function<void()>> q; std::mutex m; std::condition_variable cv; bool stop;
};
} }
