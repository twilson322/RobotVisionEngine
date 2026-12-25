#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace rve {

/* Threads that share the rows of a step. The thread that asks for the work also does some of it. */
class Team {
public:
    using Job = std::function<void(int index, int worker)>;

    explicit Team(int size) {
        for (int worker = 1; worker < size; worker++) helpers_.emplace_back([this, worker] { help(worker); });
    }
    ~Team() {
        {
            const std::lock_guard lock(mutex_);
            closing_ = true;
            round_.fetch_add(1);
        }
        start_.notify_all();
        for (std::thread& helper : helpers_) helper.join();
    }
    Team(const Team&) = delete;

    int size() const { return static_cast<int>(helpers_.size()) + 1; }

    void each(int count, const Job& job) {
        if (helpers_.empty() || count == 1) {
            for (int index = 0; index < count; index++) job(index, 0);
            return;
        }
        job_ = &job;
        count_ = count;
        next_.store(0);
        busy_.store(static_cast<int>(helpers_.size()));
        {
            const std::lock_guard lock(mutex_);
            round_.fetch_add(1);
        }
        start_.notify_all();
        work(0);
        while (busy_.load(std::memory_order_acquire) > 0) std::this_thread::yield();
    }

private:
    static constexpr int kPatience = 20000;  // looks before a helper goes to sleep

    void work(int worker) {
        for (int index; (index = next_.fetch_add(1)) < count_;) (*job_)(index, worker);
    }

    void help(int worker) {
        for (unsigned seen = 0;;) {
            for (int look = 0; look < kPatience && round_.load(std::memory_order_acquire) == seen; look++) pause();
            if (round_.load(std::memory_order_acquire) == seen) {
                std::unique_lock lock(mutex_);
                start_.wait(lock, [&] { return round_.load() != seen; });
            }
            seen = round_.load(std::memory_order_acquire);
            if (closing_) return;
            work(worker);
            busy_.fetch_sub(1, std::memory_order_release);
        }
    }

    static void pause() {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }

    std::vector<std::thread> helpers_;
    std::mutex mutex_;
    std::condition_variable start_;
    std::atomic<unsigned> round_{0};
    std::atomic<int> next_{0}, busy_{0};
    const Job* job_ = nullptr;
    int count_ = 0;
    bool closing_ = false;
};

}  // namespace rve
