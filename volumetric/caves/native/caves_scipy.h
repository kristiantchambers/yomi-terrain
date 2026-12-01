// numpy's and scipy's arithmetic the caves' native stages share (post_native.cpp, stope_native.cpp): numpy's pairwise
// sum, scipy's Gaussian kernel and its 'reflect' mode. One copy: cavegen_native.cpp compiles every stage in one unit.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

// numpy's sum of a contiguous float64 array: its pairwise summation
inline double np_sum(const double* a, int64_t n) {
    if (n < 8) {
        double r = 0.0;
        for (int64_t i = 0; i < n; ++i) r += a[i];
        return r;
    }
    if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; ++k) r[k] = a[k];
        int64_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int k = 0; k < 8; ++k) r[k] += a[i + k];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    return np_sum(a, n2) + np_sum(a + n2, n - n2);
}

// scipy's Gaussian kernel (gaussian_filter1d: truncate 4, the weights normalised by numpy's sum)
struct Gauss {
    int rad = 0;
    std::vector<double> w;   // w[rad + k], k in -rad..rad
    explicit Gauss(double sigma, double truncate = 4.0) {
        rad = int(truncate * sigma + 0.5);
        std::vector<double> phi(2 * rad + 1);
        const double c = -0.5 / (sigma * sigma);
        for (int k = -rad; k <= rad; ++k) phi[k + rad] = std::exp(c * double(k * k));
        const double s = np_sum(phi.data(), 2 * rad + 1);
        w.resize(phi.size());
        for (size_t k = 0; k < phi.size(); ++k) w[k] = phi[k] / s;
    }
};

inline int64_t reflect(int64_t i, int64_t n) {   // scipy's 'reflect': d c b a | a b c d | d c b a
    const int64_t period = 2 * n;
    int64_t r = i % period;
    if (r < 0) r += period;
    return r < n ? r : period - 1 - r;
}

}  // namespace
