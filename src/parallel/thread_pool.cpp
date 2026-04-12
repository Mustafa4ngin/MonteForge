#include "monteforge/parallel.hpp"
#include <thread>
#include <vector>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <atomic>

namespace monteforge {
namespace parallel {

struct ThreadPool::Impl {
    std::vector<std::thread> workers;
    std::queue<std::function<void()>> tasks;
    std::mutex mtx;
    std::condition_variable cv;
    std::atomic<bool> stop{false};
    std::atomic<int> active{0};
};

ThreadPool::ThreadPool(int n) : impl(new Impl) {
    if (n <= 0) n = std::thread::hardware_concurrency();
    for (int i=0; i<n; ++i) {
        impl->workers.emplace_back([this]() {
            for (;;) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lk(impl->mtx);
                    impl->cv.wait(lk, [this]{ return impl->stop || !impl->tasks.empty(); });
                    if (impl->stop && impl->tasks.empty()) return;
                    task = std::move(impl->tasks.front());
                    impl->tasks.pop();
                }
                ++impl->active;
                task();
                --impl->active;
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    impl->stop = true;
    impl->cv.notify_all();
    for (auto& w : impl->workers) if (w.joinable()) w.join();
}

void ThreadPool::enqueue(std::function<void()> f) {
    {
        std::lock_guard<std::mutex> lk(impl->mtx);
        impl->tasks.emplace(std::move(f));
    }
    impl->cv.notify_one();
}

int ThreadPool::size() const { return (int)impl->workers.size(); }

void parallel_for(int n, std::function<void(int)> work, ThreadPool* pool) {
    if (!pool || pool->size() <= 1) {
        for (int i=0; i<n; ++i) work(i);
        return;
    }
    std::atomic<int> done(0);
    for (int i=0; i<n; ++i) {
        pool->enqueue([&,i]() { work(i); ++done; });
    }
    // busy wait for demo (real would use future or counter cv)
    while (done < n) std::this_thread::yield();
}

} // namespace parallel
} // namespace monteforge

