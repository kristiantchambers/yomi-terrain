#pragma once
// Shared math, deterministic world-coordinate hashing/noise, and 18-core parallel_for utilities
// for Yomi-Terrain's 2026 SOTA Physical World-Building Engine (`physics/native/`).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace yomi::phys {

constexpr double PI = 3.14159265358979323846;

inline double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
inline double smoothstep(double e0, double e1, double x) {
    double t = clampd((x - e0) / std::max(e1 - e0, 1e-12), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
inline double quintic(double t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// SplitMix64 stateless deterministic hashing
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(splitmix64(seed)) {}
    inline uint64_t next_u64() { return splitmix64(s += 0x9E3779B97F4A7C15ULL); }
    inline double u01() { return double(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    inline double uniform(double a, double b) { return a + (b - a) * u01(); }
};

inline double hash2_signed(int64_t ix, int64_t iy, uint64_t seed) {
    uint64_t h = uint64_t(ix) * 0x9E3779B97F4A7C15ULL ^
                 uint64_t(iy) * 0xBF58476D1CE4E5B9ULL ^ seed;
    h = splitmix64(h);
    return double(h >> 40) * (1.0 / 8388608.0) - 1.0;
}

inline double hash3_signed(int64_t ix, int64_t iy, int64_t iz, uint64_t seed) {
    uint64_t h = uint64_t(ix) * 0x9E3779B97F4A7C15ULL ^
                 uint64_t(iy) * 0xBF58476D1CE4E5B9ULL ^
                 uint64_t(iz) * 0x94D049BB133111EBULL ^ seed;
    h = splitmix64(h);
    return double(h >> 40) * (1.0 / 8388608.0) - 1.0;
}

inline double vnoise2(double x, double y, uint64_t seed) {
    const int64_t ix = int64_t(std::floor(x));
    const int64_t iy = int64_t(std::floor(y));
    const double fx = quintic(x - double(ix));
    const double fy = quintic(y - double(iy));
    const double v00 = hash2_signed(ix, iy, seed);
    const double v10 = hash2_signed(ix + 1, iy, seed);
    const double v01 = hash2_signed(ix, iy + 1, seed);
    const double v11 = hash2_signed(ix + 1, iy + 1, seed);
    const double v0 = v00 + (v10 - v00) * fx;
    const double v1 = v01 + (v11 - v01) * fx;
    return v0 + (v1 - v0) * fy;
}

inline double vnoise3(double x, double y, double z, uint64_t seed) {
    const int64_t ix = int64_t(std::floor(x));
    const int64_t iy = int64_t(std::floor(y));
    const int64_t iz = int64_t(std::floor(z));
    const double fx = quintic(x - double(ix));
    const double fy = quintic(y - double(iy));
    const double fz = quintic(z - double(iz));
    const double c000 = hash3_signed(ix, iy, iz, seed);
    const double c100 = hash3_signed(ix + 1, iy, iz, seed);
    const double c010 = hash3_signed(ix, iy + 1, iz, seed);
    const double c110 = hash3_signed(ix + 1, iy + 1, iz, seed);
    const double c001 = hash3_signed(ix, iy, iz + 1, seed);
    const double c101 = hash3_signed(ix + 1, iy, iz + 1, seed);
    const double c011 = hash3_signed(ix, iy + 1, iz + 1, seed);
    const double c111 = hash3_signed(ix + 1, iy + 1, iz + 1, seed);
    const double x00 = c000 + (c100 - c000) * fx;
    const double x10 = c010 + (c110 - c010) * fx;
    const double x01 = c001 + (c101 - c001) * fx;
    const double x11 = c011 + (c111 - c011) * fx;
    const double y0 = x00 + (x10 - x00) * fy;
    const double y1 = x01 + (x11 - x01) * fy;
    return y0 + (y1 - y0) * fz;
}

inline double fbm2(double x, double y, double wl, int octaves, uint64_t seed) {
    double acc = 0.0, amp = 1.0, norm = 0.0;
    double inv = 1.0 / std::max(wl, 1e-6);
    for (int oc = 0; oc < octaves; ++oc) {
        acc += amp * vnoise2(x * inv, y * inv, seed ^ (uint64_t(oc + 1) * 0x517CC1B727220A95ULL));
        norm += amp;
        amp *= 0.5;
        inv *= 2.02;
    }
    return acc / std::max(norm * 0.44, 1e-6);
}

inline double fbm3(double x, double y, double z, double wl, int octaves, uint64_t seed) {
    double acc = 0.0, amp = 1.0, norm = 0.0;
    double inv = 1.0 / std::max(wl, 1e-6);
    for (int oc = 0; oc < octaves; ++oc) {
        acc += amp * vnoise3(x * inv, y * inv, z * inv, seed ^ (uint64_t(oc + 1) * 0x9E3779B97F4A7C15ULL));
        norm += amp;
        amp *= 0.5;
        inv *= 2.03;
    }
    return acc / std::max(norm * 0.40, 1e-6);
}

// Fast portable parallel_for using std::thread — strictly capped at <= 6 cores (half the machine by default,
// or YOMI_MAX_THREADS clamped to [1, 6]) so macOS WindowServer/Metal stays cool & responsive.
inline int default_threads() {
    if (const char* env = std::getenv("YOMI_MAX_THREADS")) {
        int v = std::atoi(env);
        if (v >= 1) return std::min(6, v);
    }
    unsigned n = std::thread::hardware_concurrency();
    if (n == 0) return 4;
    return int(std::min(6u, std::max(1u, n / 2u)));
}

template <typename Fn>
inline void parallel_for(int n, Fn&& fn, int min_per_thread = 16) {
    if (n <= 0) return;
    int nt = default_threads();
    int max_t = std::max(1, n / std::max(1, min_per_thread));
    nt = std::min(nt, max_t);
    if (nt <= 1) {
        fn(0, n, 0);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(size_t(nt - 1));
    int chunk = (n + nt - 1) / nt;
    for (int t = 1; t < nt; ++t) {
        int a = t * chunk;
        int b = std::min(n, a + chunk);
        if (a < b) {
            pool.emplace_back([&, a, b, t]() { fn(a, b, t); });
        }
    }
    fn(0, std::min(n, chunk), 0);
    for (auto& th : pool) th.join();
}

// Bilinear grid sampling with clamped edges (row-major [y * W + x])
inline double sample_bilinear(const double* grid, int H, int W, double fx, double fy) {
    fx = clampd(fx, 0.0, double(W - 1) - 1e-9);
    fy = clampd(fy, 0.0, double(H - 1) - 1e-9);
    int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
    int x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
    double tx = fx - double(x0), ty = fy - double(y0);
    double a = grid[y0 * W + x0] * (1.0 - tx) + grid[y0 * W + x1] * tx;
    double b = grid[y1 * W + x0] * (1.0 - tx) + grid[y1 * W + x1] * tx;
    return a * (1.0 - ty) + b * ty;
}

inline void sample_bilinear_grad(const double* grid, int H, int W, double fx, double fy,
                                 double inv_dx, double& val, double& gx, double& gy) {
    fx = clampd(fx, 0.0, double(W - 1) - 1e-9);
    fy = clampd(fy, 0.0, double(H - 1) - 1e-9);
    int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
    int x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
    double tx = fx - double(x0), ty = fy - double(y0);
    double v00 = grid[y0 * W + x0], v10 = grid[y0 * W + x1];
    double v01 = grid[y1 * W + x0], v11 = grid[y1 * W + x1];
    double a = v00 * (1.0 - tx) + v10 * tx;
    double b = v01 * (1.0 - tx) + v11 * tx;
    val = a * (1.0 - ty) + b * ty;
    gx = ((v10 - v00) * (1.0 - ty) + (v11 - v01) * ty) * inv_dx;
    gy = ((v01 - v00) * (1.0 - tx) + (v11 - v10) * tx) * inv_dx;
}

inline void splat_bilinear(double* grid, int H, int W, double fx, double fy, double delta) {
    if (fx < 0.0 || fy < 0.0 || fx > double(W - 1) || fy > double(H - 1)) return;
    int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
    int x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
    double tx = fx - double(x0), ty = fy - double(y0);
    grid[y0 * W + x0] += delta * (1.0 - tx) * (1.0 - ty);
    grid[y0 * W + x1] += delta * tx * (1.0 - ty);
    grid[y1 * W + x0] += delta * (1.0 - tx) * ty;
    grid[y1 * W + x1] += delta * tx * ty;
}

// Fast 1D/2D separable Gaussian blur (exact reflect/clamp boundary)
inline void gaussian_blur_2d(const double* src, double* dst, int H, int W, double sigma) {
    if (sigma <= 0.1) {
        if (src != dst) std::memcpy(dst, src, size_t(H) * size_t(W) * sizeof(double));
        return;
    }
    int rad = std::max(1, int(std::ceil(3.0 * sigma)));
    std::vector<double> k(size_t(2 * rad + 1));
    double ksum = 0.0;
    for (int i = -rad; i <= rad; ++i) {
        k[size_t(i + rad)] = std::exp(-0.5 * double(i * i) / (sigma * sigma));
        ksum += k[size_t(i + rad)];
    }
    for (auto& v : k) v /= ksum;

    std::vector<double> tmp(size_t(H) * size_t(W), 0.0);
    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            const double* srow = src + size_t(r) * W;
            double* trow = tmp.data() + size_t(r) * W;
            for (int c = 0; c < W; ++c) {
                double acc = 0.0;
                for (int d = -rad; d <= rad; ++d) {
                    int cc = std::min(std::max(c + d, 0), W - 1);
                    acc += srow[cc] * k[size_t(d + rad)];
                }
                trow[c] = acc;
            }
        }
    });
    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            double* drow = dst + size_t(r) * W;
            for (int c = 0; c < W; ++c) {
                double acc = 0.0;
                for (int d = -rad; d <= rad; ++d) {
                    int rr = std::min(std::max(r + d, 0), H - 1);
                    acc += tmp[size_t(rr) * W + c] * k[size_t(d + rad)];
                }
                drow[c] = acc;
            }
        }
    });
}

}  // namespace yomi::phys
