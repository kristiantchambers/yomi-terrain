#pragma once
// Shared deterministic math, hashing, separable filters, and thread-capped parallel_for (`<= 6` threads)
// for the Yomi-Terrain Native C++17 Gameplay Runtime (`runtime/native/`).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace yomi::rt {

constexpr double PI = 3.14159265358979323846;

inline double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline double smoothstep(double a, double b, double x) {
    if (b <= a) return x >= a ? 1.0 : 0.0;
    double t = clampd((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

inline double smax_poly(double a, double b, double k) {
    double kk = std::max(k, 1e-6);
    double h = std::max(kk - std::abs(a - b), 0.0) / kk;
    return std::max(a, b) + 0.25 * kk * h * h;
}

inline double smin_poly(double a, double b, double k) {
    return -smax_poly(-a, -b, k);
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline double hash2_signed(int64_t ix, int64_t iy, uint64_t seed) {
    uint64_t h = (uint64_t(ix) * 0x9E3779B97F4A7C15ULL) ^
                 (uint64_t(iy) * 0xBF58476D1CE4E5B9ULL) ^ seed;
    h = splitmix64(h);
    return double(h >> 40) * (1.0 / 8388608.0) - 1.0;
}

inline double vnoise2_quintic(double x, double y, uint64_t seed) {
    int64_t ix = int64_t(std::floor(x));
    int64_t iy = int64_t(std::floor(y));
    double fx = x - double(ix);
    double fy = y - double(iy);
    double ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    double uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    double v00 = hash2_signed(ix, iy, seed);
    double v10 = hash2_signed(ix + 1, iy, seed);
    double v01 = hash2_signed(ix, iy + 1, seed);
    double v11 = hash2_signed(ix + 1, iy + 1, seed);
    double a = v00 + ux * (v10 - v00);
    double b = v01 + ux * (v11 - v01);
    return a + uy * (b - a);
}

// Cap worker threads at <= 6 so macOS WindowServer / Metal / Godot render threads always stay uncontended.
inline int runtime_threads() {
    if (const char* env = std::getenv("YOMI_MAX_THREADS")) {
        int v = std::atoi(env);
        if (v >= 1) return std::min(6, v);
    }
    if (const char* env = std::getenv("OMP_NUM_THREADS")) {
        int v = std::atoi(env);
        if (v >= 1) return std::min(6, v);
    }
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) return 4;
    return int(std::min<unsigned>(6u, std::max<unsigned>(2u, hc / 2u)));
}

inline bool& in_worker_flag() {
    thread_local bool flag = false;
    return flag;
}

class WorkerPool {
public:
    static WorkerPool& instance() {
        static WorkerPool pool;
        return pool;
    }

    int max_threads() const { return total_threads_; }

    void run(int n_items, int nt_req, const std::function<void(int, int, int)>& fn) {
        int nt = std::min({nt_req, total_threads_, n_items});
        if (nt <= 1 || in_worker_flag()) {
            fn(0, n_items, 0);
            return;
        }
        std::unique_lock<std::mutex> dispatch_guard(dispatch_mtx_);
        int chunk = (n_items + nt - 1) / nt;
        int n_workers = 0;
        for (int t = 1; t < nt; ++t) {
            if (t * chunk < n_items) ++n_workers;
        }
        if (n_workers == 0) {
            fn(0, n_items, 0);
            return;
        }

        {
            std::lock_guard<std::mutex> lk(mtx_);
            cur_fn_ = &fn;
            cur_items_ = n_items;
            cur_chunk_ = chunk;
            cur_active_workers_ = n_workers;
            remaining_.store(n_workers, std::memory_order_release);
            ++epoch_;
        }
        cv_start_.notify_all();

        bool prev = in_worker_flag();
        in_worker_flag() = true;
        int c0 = std::min(n_items, chunk);
        if (c0 > 0) fn(0, c0, 0);
        in_worker_flag() = prev;

        if (remaining_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
    }

private:
    WorkerPool() {
        total_threads_ = runtime_threads();
        int nw = std::max(0, total_threads_ - 1);
        workers_.reserve(static_cast<size_t>(nw));
        for (int w = 0; w < nw; ++w) {
            int tid = w + 1;
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++epoch_;
        }
        cv_start_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    void worker_loop(int tid) {
        uint64_t seen_epoch = 0;
        in_worker_flag() = true;
        for (;;) {
            const std::function<void(int, int, int)>* fn_ptr = nullptr;
            int i0 = 0, i1 = 0;
            bool participate = false;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_start_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                if (tid <= cur_active_workers_) {
                    participate = true;
                    fn_ptr = cur_fn_;
                    i0 = tid * cur_chunk_;
                    i1 = std::min(cur_items_, i0 + cur_chunk_);
                }
            }
            if (participate) {
                if (fn_ptr && i0 < i1) (*fn_ptr)(i0, i1, tid);
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mtx_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    int total_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    bool stop_ = false;
    const std::function<void(int, int, int)>* cur_fn_ = nullptr;
    int cur_items_ = 0;
    int cur_chunk_ = 0;
    int cur_active_workers_ = 0;
    std::atomic<int> remaining_{0};
};

template <typename Fn>
inline void parallel_for(int n_items, Fn&& fn, int max_t = -1) {
    if (n_items <= 0) return;
    int nt = (max_t > 0) ? std::min(6, max_t) : WorkerPool::instance().max_threads();
    if (nt <= 1 || n_items <= 1) {
        fn(0, n_items, 0);
        return;
    }
    std::function<void(int, int, int)> wrapped(std::forward<Fn>(fn));
    WorkerPool::instance().run(n_items, nt, wrapped);
}

inline std::vector<double> make_gauss_kernel_1d(double sigma, double truncate = 3.0) {
    if (sigma <= 1e-4) return {1.0};
    int rad = std::max(1, int(std::floor(sigma * truncate + 0.5)));
    std::vector<double> k(size_t(2 * rad + 1));
    double sum = 0.0;
    for (int d = -rad; d <= rad; ++d) {
        double v = std::exp(-0.5 * (double(d) / sigma) * (double(d) / sigma));
        k[size_t(d + rad)] = v;
        sum += v;
    }
    for (double& v : k) v /= sum;
    return k;
}

inline void gauss_blur_2d(const double* src, double* dst, int H, int W, double sigma) {
    if (sigma <= 1e-4 || H <= 1 || W <= 1) {
        if (src != dst) std::memcpy(dst, src, size_t(H) * size_t(W) * sizeof(double));
        return;
    }
    std::vector<double> k = make_gauss_kernel_1d(sigma, 3.0);
    int rad = int(k.size()) / 2;
    std::vector<double> tmp(size_t(H) * size_t(W));
    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            const double* row = src + size_t(r) * size_t(W);
            double* trow = tmp.data() + size_t(r) * size_t(W);
            for (int c = 0; c < W; ++c) {
                double acc = 0.0;
                for (int d = -rad; d <= rad; ++d) {
                    int cc = clampi(c + d, 0, W - 1);
                    acc += k[size_t(d + rad)] * row[cc];
                }
                trow[c] = acc;
            }
        }
    });
    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            double* drow = dst + size_t(r) * size_t(W);
            for (int c = 0; c < W; ++c) {
                double acc = 0.0;
                for (int d = -rad; d <= rad; ++d) {
                    int rr = clampi(r + d, 0, H - 1);
                    acc += k[size_t(d + rad)] * tmp[size_t(rr) * size_t(W) + size_t(c)];
                }
                drow[c] = acc;
            }
        }
    });
}

inline void box_minmax_2d(const double* src, double* out_min, double* out_max, int H, int W, int win) {
    int r_half = std::max(1, win / 2);
    std::vector<double> tmin(size_t(H) * size_t(W));
    std::vector<double> tmax(size_t(H) * size_t(W));
    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            const double* row = src + size_t(r) * size_t(W);
            for (int c = 0; c < W; ++c) {
                double lo = 1e30, hi = -1e30;
                int c0 = std::max(0, c - r_half), c1 = std::min(W - 1, c + r_half);
                for (int cc = c0; cc <= c1; ++cc) {
                    double v = row[cc];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                tmin[size_t(r) * W + c] = lo;
                tmax[size_t(r) * W + c] = hi;
            }
        }
    });
    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            int rr0 = std::max(0, r - r_half), rr1 = std::min(H - 1, r + r_half);
            for (int c = 0; c < W; ++c) {
                double lo = 1e30, hi = -1e30;
                for (int rr = rr0; rr <= rr1; ++rr) {
                    double vlo = tmin[size_t(rr) * W + c];
                    double vhi = tmax[size_t(rr) * W + c];
                    if (vlo < lo) lo = vlo;
                    if (vhi > hi) hi = vhi;
                }
                if (out_min) out_min[size_t(r) * W + c] = lo;
                if (out_max) out_max[size_t(r) * W + c] = hi;
            }
        }
    });
}

}  // namespace yomi::rt
