#pragma once
#include <functional>
#include <memory>

namespace monteforge {
namespace parallel {

class ThreadPool {
public:
    explicit ThreadPool(int n = 0);
    ~ThreadPool();
    void enqueue(std::function<void()> f);
    int size() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

void parallel_for(int n, std::function<void(int)> work, ThreadPool* pool = nullptr);

} // namespace parallel
} // namespace monteforge
