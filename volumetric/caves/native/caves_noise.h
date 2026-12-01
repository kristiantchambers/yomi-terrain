// Deterministic, platform-independent noise for the caves (integer hashes and IEEE operations only: the same field on
// every machine), shared by the carve (carve_native.cpp) and the passage step (passages_native.cpp).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "caves_rng.h"

namespace caves {

enum Kind { PHREATIC = 0, VADOSE = 1, KEYHOLE = 2, CHAMBER = 3, RECESS = 4 };

inline double hash3(int64_t ix, int64_t iy, int64_t iz, uint64_t seed) {   // in [-1, 1]
    uint64_t x = seed ^ (uint64_t(ix) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t(iy) * 0xC2B2AE3D27D4EB4FULL) ^
                 (uint64_t(iz) * 0x165667B19E3779F9ULL);
    uint64_t h = caves::splitmix64(x);
    return double(h >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

inline double smooth01(double t) { return t * t * (3.0 - 2.0 * t); }

inline double vnoise2(double x, double y, uint64_t seed) {
    double fx = std::floor(x), fy = std::floor(y);
    int64_t ix = int64_t(fx), iy = int64_t(fy);
    double ux = smooth01(x - fx), uy = smooth01(y - fy);
    double a = hash3(ix, iy, 0, seed), b = hash3(ix + 1, iy, 0, seed), c = hash3(ix, iy + 1, 0, seed), d = hash3(ix + 1, iy + 1, 0, seed);
    return (a + (b - a) * ux) * (1 - uy) + (c + (d - c) * ux) * uy;
}

inline double vnoise3(double x, double y, double z, uint64_t seed) {
    double fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
    int64_t ix = int64_t(fx), iy = int64_t(fy), iz = int64_t(fz);
    double ux = smooth01(x - fx), uy = smooth01(y - fy), uz = smooth01(z - fz);
    double out = 0;
    for (int dz = 0; dz < 2; ++dz) for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx) {
        double w = (dx ? ux : 1 - ux) * (dy ? uy : 1 - uy) * (dz ? uz : 1 - uz);
        out += w * hash3(ix + dx, iy + dy, iz + dz, seed);
    }
    return out;
}

inline double fbm2(double x, double y, double wl, uint64_t seed, int oct = 3) {
    double out = 0, amp = 1, f = 1.0 / wl, norm = 0;
    for (int k = 0; k < oct; ++k) { out += amp * vnoise2(x * f + 17.3 * k, y * f - 5.1 * k, seed + uint64_t(k)); norm += amp; amp *= 0.5; f *= 2.1; }
    return out / norm;
}

inline double fbm3(double x, double y, double z, double wl, uint64_t seed, int oct = 3) {
    double out = 0, amp = 1, f = 1.0 / wl, norm = 0;
    for (int k = 0; k < oct; ++k) {
        out += amp * vnoise3(x * f + 17.3 * k, y * f - 5.1 * k, z * f * 1.6 + 3.7 * k, seed + uint64_t(k));
        norm += amp; amp *= 0.5; f *= 2.1;
    }
    return out / norm;
}

inline double smin(double a, double b, double k) {
    double h = std::max(k - std::fabs(a - b), 0.0) / k;
    return std::min(a, b) - h * h * k * 0.25;
}

inline double clamp(double v, double lo, double hi) { return std::min(std::max(v, lo), hi); }

// THE NOISE A GRID CAN HOLD. A wave sampled at fewer than two points a wavelength is not that wave but noise of its own
// (on a mesh: single-sample bumps, plates and pinholes). So for a grid of step h an octave is whole from four samples a
// wavelength and gone at two; the octaves that stay keep the weight they had, so the field a fine block makes is the
// coarse block's with detail added, never a different one.
inline double band(double wl, double h) { return clamp(wl / (2.0 * h) - 1.0, 0.0, 1.0); }

inline double fbm2s(double x, double y, double wl, uint64_t seed, double h, int oct = 3) {
    double out = 0, amp = 1, f = 1.0 / wl, norm = 0;
    for (int k = 0; k < oct; ++k) {
        double w = band(1.0 / f, h);
        if (w > 0) out += amp * w * vnoise2(x * f + 17.3 * k, y * f - 5.1 * k, seed + uint64_t(k));
        norm += amp; amp *= 0.5; f *= 2.1;
    }
    return out / norm;
}

inline double fbm3s(double x, double y, double z, double wl, uint64_t seed, double h, int oct = 3) {
    double out = 0, amp = 1, f = 1.0 / wl, norm = 0;
    for (int k = 0; k < oct; ++k) {
        double w = band(1.0 / (f * 1.6), h);   // (the noise runs 1.6 times finer in the upright)
        if (w > 0) out += amp * w * vnoise3(x * f + 17.3 * k, y * f - 5.1 * k, z * f * 1.6 + 3.7 * k, seed + uint64_t(k));
        norm += amp; amp *= 0.5; f *= 2.1;
    }
    return out / norm;
}

}  // namespace caves
