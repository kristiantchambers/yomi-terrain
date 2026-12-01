// The passage step after the passages are built, native (the owner, 27 Oct: everything on the game's generation path in
// C++, the same on every platform, and fast): what sections.passages does once sections.build has made the passages.
// - the river's course (land.river_course: steepest descent on the filled ground from the river's heads) and its
//   meander cut-off (land.meander_necks; sections.add_piracy: the tunnel through the neck);
// - the ground seated: the sinks' blind valleys and dolines (land.seat_sinks), the river's channel
//   (sections.river_channel);
// - the openings: every mouth with its passage's width, the pocket valleys at today's springs and the cut-off's mouth,
//   the collapse windows over big trunks under thin cover, the trenches over every open stretch;
// - the giant chambers' places and sizes (giants.sites) and the shaft in the ground (giants.pit);
// - the trunks' clearance (sections.trunk_clearance) and one drivable way into each chamber
//   (sections.vehicle_routes, on explore.graph's graph).
// One C function a stage, so each can be checked alone; post_native.py calls them in order (passages(), a drop-in for
// sections.passages).
//
// Random streams (caves_rng.h, region_seed(seed, 0, 0, stream); 1-6, 100-102 and 200 are taken):
//   300 the cut-off tunnel's meanders, 301 its height (ar1), 302 the collapse windows' lengths,
//   303 the giant chambers' plans, seeds, chasms and pillars.
// (sections.py drew the first two from one numpy stream, the windows' from seed + 101, and the chambers' from a fixed
// seed 7, the same in every region; here a region's chambers follow from its own seed.)
//
// Arithmetic: numpy's and scipy's, step by step, so a stage given the same inputs gives the same numbers:
// - no fused multiply-adds (FP_CONTRACT OFF below) but where scipy's or numpy's compiled code fuses them, and there an
//   explicit std::fma, which is exact IEEE everywhere: numpy.interp (slope * (x - xp) + fp), cKDTree's distances (the
//   squares summed by fused multiply-adds from zero), and ndimage's symmetric correlation (the Gaussian);
// - map_coordinates(order=1): the weights 1 - f and 1 - (1 - f), the four taps summed row-major; mode 'nearest' clamps
//   the taps (not the coordinate), mode 'constant' is 0 off the grid's samples;
// - uniform_filter1d: a running sum, divided at each point; numpy's sum: its pairwise sum;
// - distance_transform_edt thresholds: disks stamped round each seed cell, each offset tested as scipy tests it
//   (sqrt of the exact integer sum, times dx); cKDTree's nearest and ball queries: buckets of the points' plan;
// - sqrt of an exact sum where numpy calls hypot (a libm call that differs from it in the last bit on 5 % of
//   inputs): the same on every platform; atan2, sin, cos, exp and tan remain the platform's libm, as in the shared
//   headers.
// Where numpy or scipy leave an order to their implementation, this takes the lowest index: argsort's ties (the
// collapse windows by width, the chambers by score: numpy's quicksort is not stable), cKDTree's equally near points,
// and Dijkstra's equally short paths (a binary heap here, a Fibonacci heap in scipy).
//
// Standard library only, no state between calls; built by post_native.py with native_libs.build (clang++ -O3; clang
// honours the pragma below, GCC needs -ffp-contract=off, its default under -std=c++17).
#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <utility>
#include <vector>

#include "caves_rng.h"
#include "caves_scipy.h"
#include "caves_noise.h"
#include "caves_giant.h"
#include "caves_passages.h"

namespace {

using caves::GiantRow;
using caves::Vec;

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double PI = 3.141592653589793;   // numpy's pi

enum Stream : uint64_t { S_TUNNEL_MEANDER = 300, S_TUNNEL_HEIGHT = 301, S_WINDOWS = 302, S_GIANTS = 303 };

inline caves::Rng stream(uint64_t seed, uint64_t s) { return caves::Rng(caves::region_seed(seed, 0, 0, s)); }

inline double clip(double v, double lo, double hi) { return std::min(std::max(v, lo), hi); }   // numpy.clip
inline int64_t clampi(int64_t i, int64_t n) { return i < 0 ? 0 : (i > n - 1 ? n - 1 : i); }

// ---- numpy's and scipy's arithmetic ------------------------------------------------------------------------------

// map_coordinates(G, [[r], [c]], order=1, mode='nearest'): the weights from the coordinate as given, the taps clamped
inline double mc_nearest(const double* G, int64_t ny, int64_t nx, double r, double c) {
    const double fr = std::floor(r), fc = std::floor(c);
    const double xr = r - fr, xc = c - fc;
    const double wr0 = 1.0 - xr, wr1 = 1.0 - wr0, wc0 = 1.0 - xc, wc1 = 1.0 - wc0;
    const int64_t r0 = int64_t(fr), c0 = int64_t(fc);
    const int64_t ra = clampi(r0, ny), rb = clampi(r0 + 1, ny), ca = clampi(c0, nx), cb = clampi(c0 + 1, nx);
    double t = 0.0;
    t += G[ra * nx + ca] * wr0 * wc0;
    t += G[ra * nx + cb] * wr0 * wc1;
    t += G[rb * nx + ca] * wr1 * wc0;
    t += G[rb * nx + cb] * wr1 * wc1;
    return t;
}

// map_coordinates(..., order=1) in its default mode 'constant' (cval 0): 0 off the grid's samples
inline double mc_constant(const double* G, int64_t ny, int64_t nx, double r, double c) {
    if (!(r >= 0.0 && r <= double(ny - 1) && c >= 0.0 && c <= double(nx - 1))) return 0.0;
    return mc_nearest(G, ny, nx, r, c);
}

// a grid sampled at plan point (x, y) as the caves sample the ground: cell centres at (i + 0.5) dx
inline double at_xy(const double* G, int64_t ny, int64_t nx, double dx, double x, double y) {
    return mc_nearest(G, ny, nx, y / dx - 0.5, x / dx - 0.5);
}

// numpy.interp at one point (its slope * (x - xp[j]) + fp[j] is a fused multiply-add)
inline double np_interp(double v, const double* xp, const double* fp, int64_t m) {
    if (v < xp[0]) return fp[0];
    if (v > xp[m - 1]) return fp[m - 1];
    const int64_t j = int64_t(std::upper_bound(xp, xp + m, v) - xp) - 1;
    if (j >= m - 1) return fp[m - 1];
    if (xp[j] == v) return fp[j];
    const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    return std::fma(slope, v - xp[j], fp[j]);
}

// cKDTree's squared distances: the squares summed by fused multiply-adds from zero
inline double kd_d2(double ex, double ey) { return std::fma(ey, ey, ex * ex); }
inline double kd_d3(double ex, double ey, double ez) { return std::fma(ez, ez, std::fma(ey, ey, ex * ex)); }

// numpy's norms (the squares summed in order) and the plan distance where numpy calls hypot
inline double norm2(double ex, double ey) { return std::sqrt(ex * ex + ey * ey); }
inline double norm3(double ex, double ey, double ez) { return std::sqrt((ex * ex + ey * ey) + ez * ez); }

// gaussian_filter(G, sigma) (mode 'reflect') at one cell: axis 0 then axis 1, each NI_Correlate1D's symmetric sum (the
// centre's product, then each pair's sum times its weight from the outside in, fused)
double gauss_cell(const double* G, int64_t ny, int64_t nx, const Gauss& g, int64_t r, int64_t c) {
    const int rad = g.rad;
    const double* w = g.w.data() + rad;
    std::vector<double> g0(2 * rad + 1);
    for (int j = -rad; j <= rad; ++j) {
        const int64_t col = reflect(c + j, nx);
        auto X = [&](int64_t i) { return G[reflect(i, ny) * nx + col]; };
        double acc = X(r) * w[0];
        for (int k = -rad; k < 0; ++k) acc = std::fma(X(r + k) + X(r - k), w[k], acc);
        g0[j + rad] = acc;
    }
    double acc = g0[rad] * w[0];
    for (int k = -rad; k < 0; ++k) acc = std::fma(g0[rad + k] + g0[rad - k], w[k], acc);
    return acc;
}

// uniform_filter1d(x, size) (mode 'reflect'): scipy's running sum, divided at each point
Vec uniform1d(const double* x, int64_t n, int size) {
    Vec out(n);
    if (n == 0) return out;
    const int64_t s1 = size / 2;
    auto X = [&](int64_t i) { return x[reflect(i, n)]; };
    double tmp = 0.0;
    for (int64_t k = 0; k < size; ++k) tmp += X(k - s1);
    out[0] = tmp / size;
    for (int64_t i = 1; i < n; ++i) {
        tmp += X(i + size - 1 - s1) - X(i - 1 - s1);
        out[i] = tmp / size;
    }
    return out;
}

// numpy.linspace(a, b, n)
Vec linspace(double a, double b, int64_t n) {
    Vec t(std::max<int64_t>(n, 0));
    if (n == 1) t[0] = a;   // (numpy: 0 * (b - a) + a)
    if (n < 2) return t;
    const double step = (b - a) / double(n - 1);
    for (int64_t i = 0; i < n; ++i) t[i] = double(i) * step + a;
    t[n - 1] = b;
    return t;
}

// The cells within `reach` of any seed cell: distance_transform_edt(~seed) * dx <= reach (each offset of a disk tested
// as scipy tests the distance: the square root of the exact integer sum, times dx; the test grows with the distance, so
// the union of the disks is the same set)
std::vector<uint8_t> near_cells(int64_t ny, int64_t nx, const std::vector<int64_t>& seeds, double dx, double reach) {
    std::vector<uint8_t> near(size_t(ny * nx), 0);
    std::vector<std::pair<int64_t, int64_t>> off;
    const int64_t R = int64_t(std::max(reach, 0.0) / dx) + 2;
    for (int64_t dr = -R; dr <= R; ++dr)
        for (int64_t dc = -R; dc <= R; ++dc)
            if (std::sqrt(double(dr * dr + dc * dc)) * dx <= reach) off.push_back({dr, dc});
    for (int64_t s : seeds) {
        const int64_t r = s / nx, c = s % nx;
        for (const auto& o : off) {
            const int64_t rr = r + o.first, cc = c + o.second;
            if (rr >= 0 && rr < ny && cc >= 0 && cc < nx) near[size_t(rr * nx + cc)] = 1;
        }
    }
    return near;
}

// The points' plan in square buckets (a counting sort), for the queries cKDTree answers: the nearest point in the plan
// or in space, and the points within a radius, with its distances; among equally near points the lowest index.
struct PlanGrid {
    const double* P = nullptr;
    int stride = 3;
    double x0 = 0, y0 = 0, h = 16.0;
    int64_t nbx = 1, nby = 1;
    std::vector<int64_t> head{0, 0}, ids;

    void build(const double* pts, int str, const std::vector<int64_t>& sel, double cell) {
        P = pts; stride = str; h = cell;
        if (sel.empty()) { nbx = nby = 1; head.assign(2, 0); ids.clear(); return; }
        double xa = INF, xb = -INF, ya = INF, yb = -INF;
        for (int64_t i : sel) {
            xa = std::min(xa, P[i * stride]); xb = std::max(xb, P[i * stride]);
            ya = std::min(ya, P[i * stride + 1]); yb = std::max(yb, P[i * stride + 1]);
        }
        x0 = xa; y0 = ya;
        h = std::max(h, std::max(xb - xa, yb - ya) / 2048.0);   // (never over 2048 buckets a side)
        nbx = int64_t((xb - xa) / h) + 1; nby = int64_t((yb - ya) / h) + 1;
        head.assign(size_t(nbx * nby + 1), 0);
        for (int64_t i : sel) ++head[size_t(bucket(P[i * stride], P[i * stride + 1]) + 1)];
        for (size_t b = 1; b < head.size(); ++b) head[b] += head[b - 1];
        ids.assign(sel.size(), 0);
        std::vector<int64_t> fill(head.begin(), head.end() - 1);
        for (int64_t i : sel) ids[size_t(fill[size_t(bucket(P[i * stride], P[i * stride + 1]))]++)] = i;
    }
    int64_t bx(double x) const {
        const double f = std::floor((x - x0) / h);
        return f < 0 ? 0 : (f >= double(nbx) ? nbx - 1 : int64_t(f));
    }
    int64_t by(double y) const {
        const double f = std::floor((y - y0) / h);
        return f < 0 ? 0 : (f >= double(nby) ? nby - 1 : int64_t(f));
    }
    int64_t bucket(double x, double y) const { return by(y) * nbx + bx(x); }

    // the nearest point to q (dims 2: in the plan; 3: in space) and its squared distance; -1 if there are none
    int64_t nearest(double qx, double qy, double qz, int dims, double& d2_out) const {
        d2_out = INF;
        if (ids.empty()) return -1;
        const int64_t cx = bx(qx), cy = by(qy);
        double best = INF;
        int64_t bi = -1;
        auto visit = [&](int64_t ix, int64_t iy) {
            if (ix < 0 || iy < 0 || ix >= nbx || iy >= nby) return;
            const int64_t b = iy * nbx + ix;
            for (int64_t q = head[size_t(b)]; q < head[size_t(b + 1)]; ++q) {
                const int64_t i = ids[size_t(q)];
                const double* p = P + i * stride;
                const double d2 = dims == 3 ? kd_d3(qx - p[0], qy - p[1], qz - p[2]) : kd_d2(qx - p[0], qy - p[1]);
                if (d2 < best || (d2 == best && i < bi)) { best = d2; bi = i; }
            }
        };
        for (int64_t ring = 0;; ++ring) {
            if (ring == 0) visit(cx, cy);
            else {
                for (int64_t ix = cx - ring; ix <= cx + ring; ++ix) { visit(ix, cy - ring); visit(ix, cy + ring); }
                for (int64_t iy = cy - ring + 1; iy <= cy + ring - 1; ++iy) { visit(cx - ring, iy); visit(cx + ring, iy); }
            }
            const bool covered = cx - ring <= 0 && cy - ring <= 0 && cx + ring >= nbx - 1 && cy + ring >= nby - 1;
            if (covered) break;
            // (no point outside the square visited is nearer in the plan than its nearest side within the grid)
            double lo = INF;
            if (cx - ring > 0) lo = std::min(lo, qx - (x0 + double(cx - ring) * h));
            if (cx + ring < nbx - 1) lo = std::min(lo, (x0 + double(cx + ring + 1) * h) - qx);
            if (cy - ring > 0) lo = std::min(lo, qy - (y0 + double(cy - ring) * h));
            if (cy + ring < nby - 1) lo = std::min(lo, (y0 + double(cy + ring + 1) * h) - qy);
            if (bi >= 0 && lo > 0 && lo * lo > best * (1.0 + 1e-9)) break;
        }
        d2_out = best;
        return bi;
    }

    // every point within r of q in space (cKDTree.query_ball_point: squared distance <= r * r), ascending
    void ball3(double qx, double qy, double qz, double r, std::vector<int64_t>& out) const {
        out.clear();
        if (ids.empty()) return;
        const double r2 = r * r;
        const int64_t ix0 = bx(qx - r), ix1 = bx(qx + r), iy0 = by(qy - r), iy1 = by(qy + r);
        for (int64_t iy = iy0; iy <= iy1; ++iy)
            for (int64_t ix = ix0; ix <= ix1; ++ix) {
                const int64_t b = iy * nbx + ix;
                for (int64_t q = head[size_t(b)]; q < head[size_t(b + 1)]; ++q) {
                    const int64_t i = ids[size_t(q)];
                    const double* p = P + i * stride;
                    if (kd_d3(qx - p[0], qy - p[1], qz - p[2]) <= r2) out.push_back(i);
                }
            }
        std::sort(out.begin(), out.end());
    }
};

std::vector<int64_t> iota(int64_t n) {
    std::vector<int64_t> v(size_t(std::max<int64_t>(n, 0)));
    std::iota(v.begin(), v.end(), int64_t(0));
    return v;
}

// The points of each branch in order (res["branch"]: a branch's points by index, as sections.passages' `starts`)
struct Branches {
    std::vector<int64_t> order, first, last;   // order: indices by (branch, index); per point its branch's span in it
    std::vector<int64_t> pos;                          // per point its place in its branch
    Branches(int64_t n, const int64_t* branch) : order(iota(n)), first(static_cast<size_t>(n)), last(static_cast<size_t>(n)), pos(static_cast<size_t>(n)) {
        std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return branch[a] < branch[b]; });
        int64_t s = 0;
        for (int64_t k = 1; k <= n; ++k)
            if (k == n || branch[order[size_t(k)]] != branch[order[size_t(s)]]) {
                for (int64_t q = s; q < k; ++q) {
                    const int64_t i = order[size_t(q)];
                    first[size_t(i)] = s; last[size_t(i)] = k; pos[size_t(i)] = q - s;
                }
                s = k;
            }
    }
};

// land.d8 at one cell: the steepest descent's receiver (flat index, -1 for none), the eight neighbours in land.D8's
// order, the first of equal slopes kept
int64_t d8_one(const double* Z, int64_t ny, int64_t nx, int64_t k) {
    static const int DR[8] = {-1, -1, -1, 0, 0, 1, 1, 1}, DC[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const double sqrt2 = std::sqrt(2.0);   // (numpy's hypot(1, 1))
    const int64_t r = k / nx, c = k % nx;
    double best = 0.0;
    int64_t to = -1;
    for (int i = 0; i < 8; ++i) {
        const int64_t rr = r + DR[i], cc = c + DC[i];
        if (rr < 0 || rr >= ny || cc < 0 || cc >= nx) continue;
        const int64_t q = rr * nx + cc;
        const double s = (Z[k] - Z[q]) / (DR[i] != 0 && DC[i] != 0 ? sqrt2 : 1.0);
        if (s > best) { best = s; to = q; }
    }
    return to;
}

// sections.ar1: a unit-variance Gaussian sequence, exponentially correlated over `corr` along the passage
Vec ar1(int64_t n, double step, double corr, caves::Rng& rng) {
    Vec x(size_t(std::max<int64_t>(n, 0)));
    if (n <= 0) return x;
    const double rho = std::exp(-step / corr);
    x[0] = rng.normal();
    const double sd = std::sqrt(1 - rho * rho);
    Vec e(static_cast<size_t>(n));
    for (double& v : e) v = rng.normal() * sd;
    for (int64_t i = 1; i < n; ++i) x[size_t(i)] = rho * x[size_t(i - 1)] + e[size_t(i)];
    return x;
}

inline GiantRow giant_row(const double* g) {
    GiantRow r;
    static_assert(sizeof(GiantRow) % sizeof(double) == 0, "GiantRow: doubles only");
    std::memcpy(&r, g, sizeof(GiantRow));
    return r;
}

}  // namespace

extern "C" {

// The giant chambers' row length (caves_giant.h's GiantRow), for the caller's check against giants.FIELDS.
int post_giant_fields() { return int(sizeof(GiantRow) / sizeof(double)); }

// ---- the river and its cut-off -----------------------------------------------------------------------------------

// land.river_course: the river's cells (catchment >= min_km2) in downstream order (flat indices), each river followed
// by steepest descent on the filled ground (land.d8) from its head, the largest catchment's head first (ties in raster
// order, as Python's stable sort keeps them). Writes at most `cap`; returns how many there are.
int64_t post_river_course(int ny, int nx, const double* filled, const double* area, double min_km2, int64_t cap,
                          int64_t* out) {
    const int64_t N = int64_t(ny) * nx;
    std::vector<int64_t> riv;
    for (int64_t k = 0; k < N; ++k)
        if (area[k] >= min_km2) riv.push_back(k);
    std::vector<int64_t> rec(riv.size());
    std::vector<uint8_t> has_up(size_t(N), 0);
    for (size_t i = 0; i < riv.size(); ++i) {
        rec[i] = d8_one(filled, ny, nx, riv[i]);
        if (rec[i] >= 0) has_up[size_t(rec[i])] = 1;
    }
    std::vector<int64_t> heads;
    for (int64_t k : riv)
        if (!has_up[size_t(k)]) heads.push_back(k);
    std::stable_sort(heads.begin(), heads.end(), [&](int64_t a, int64_t b) { return area[a] > area[b]; });
    std::vector<uint8_t> seen(size_t(N), 0);
    int64_t m = 0;
    for (int64_t h : heads) {
        int64_t k = h;
        while (k >= 0 && area[k] >= min_km2 && !seen[size_t(k)]) {
            seen[size_t(k)] = 1;
            if (m < cap) out[m] = k;
            ++m;
            k = d8_one(filled, ny, nx, k);
        }
    }
    return m;
}

// land.meander_necks on the river's course: a point upstream and one downstream (every third cell) at least min_along
// apart along the river but under max_neck apart across the neck, the river lower downstream by min_drop, both on
// soluble rock (base, top), rock 12 m thick or more over the line between them; the best is the longest loop for the
// shortest neck. Out (12): a (x, y, z - 1), b (x, y, z - 1), the flood flow (m3/s), the cover (m), the catchment
// (km2), the neck and the loop (m) and the score. Returns 1 if there is one.
int post_meander_neck(int ny, int nx, double dx, const double* H, const double* area, int64_t n, const int64_t* course,
                      double base, double top, double min_along, double max_neck, double min_drop, double recharge,
                      double flood, double* out) {
    Vec x(static_cast<size_t>(n)), y(static_cast<size_t>(n)), z(static_cast<size_t>(n)), along(size_t(n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        x[size_t(i)] = (double(course[i] % nx) + 0.5) * dx;
        y[size_t(i)] = (double(course[i] / nx) + 0.5) * dx;
        z[size_t(i)] = H[course[i]];
        if (i) along[size_t(i)] = along[size_t(i - 1)] + norm2(x[size_t(i)] - x[size_t(i - 1)], y[size_t(i)] - y[size_t(i - 1)]);
    }
    const Vec t = linspace(0.0, 1.0, 40);
    bool found = false;
    double best = 0.0;
    for (int64_t i = 0; i < n; i += 3) {
        for (int64_t j = i + 1; j < n; j += 3) {
            const double al = along[size_t(j)] - along[size_t(i)];
            if (al < min_along) continue;
            if (al > 4000.0) break;   // (along only grows)
            const double neck = norm2(x[size_t(j)] - x[size_t(i)], y[size_t(j)] - y[size_t(i)]);
            if (neck > max_neck || z[size_t(i)] - z[size_t(j)] < min_drop) continue;
            if (!(base <= z[size_t(j)] - 5 && z[size_t(i)] <= top)) continue;
            double cover = INF;
            for (int k = 5; k < 35; ++k) {
                const double gx = x[size_t(i)] + t[size_t(k)] * (x[size_t(j)] - x[size_t(i)]);
                const double gy = y[size_t(i)] + t[size_t(k)] * (y[size_t(j)] - y[size_t(i)]);
                const double g = at_xy(H, ny, nx, dx, gx, gy);
                cover = std::min(cover, g - (z[size_t(i)] + t[size_t(k)] * (z[size_t(j)] - z[size_t(i)])));
            }
            if (cover < 12.0) continue;   // (a thinner neck is simply cut through at the surface)
            const double score = al / neck;
            if (!found || score > best) {
                found = true;
                best = score;
                const double km2 = area[course[i]];
                out[0] = x[size_t(i)]; out[1] = y[size_t(i)]; out[2] = z[size_t(i)] - 1.0;
                out[3] = x[size_t(j)]; out[4] = y[size_t(j)]; out[5] = z[size_t(j)] - 1.0;
                out[6] = km2 * 1e6 * recharge / 3.15576e7 * flood;
                out[7] = cover; out[8] = km2; out[9] = neck; out[10] = al; out[11] = score;
            }
        }
    }
    return found ? 1 : 0;
}

// sections.add_piracy's tunnel through the neck (a and b as meander_neck gives them, and the river's flood flow): a
// straight line a point a metre, meandering gently (6 widths a wave, 6 % of a wave across), as wide as the river's
// channel enlarged a quarter, 0.7 of that tall (varying 12 % over 25 m), its gravel floor at the river's bed. Out: the
// points (xyz), W and H; returns their count (negative: cap too small).
int64_t post_piracy(const double* a, const double* b, double flood, double enlarge, double river_width, uint64_t seed,
                    int64_t cap, double* o_p, double* o_W, double* o_H) {
    const int64_t n = int64_t(norm3(b[0] - a[0], b[1] - a[1], b[2] - a[2])) + 1;
    if (n > cap) return -n;
    const Vec t = linspace(0.0, 1.0, n);
    caves::Path C;
    for (int64_t i = 0; i < n; ++i) {
        C.x.push_back(a[0] + t[size_t(i)] * (b[0] - a[0]));
        C.y.push_back(a[1] + t[size_t(i)] * (b[1] - a[1]));
        C.z.push_back(a[2] + t[size_t(i)] * (b[2] - a[2]));
    }
    const Vec W(size_t(n), enlarge * river_width * std::sqrt(flood));
    caves::Rng r_m = stream(seed, S_TUNNEL_MEANDER), r_h = stream(seed, S_TUNNEL_HEIGHT);
    const double scales[3] = {6.0, 0.06, 20.0};
    caves::meander(C, W.data(), nullptr, r_m, scales, 1);
    const Vec x = ar1(n, 1.0, 25.0, r_h);
    for (int64_t i = 0; i < n; ++i) {
        const double Hi = 0.7 * W[size_t(i)] * std::exp(0.12 * x[size_t(i)]);
        // (its gravel floor at the river's bed, 1.2 m under the valley floor; the neck's ends are 1 m under it)
        const double zr = (a[2] + 1.0) + t[size_t(i)] * (b[2] - a[2]);
        o_p[3 * i] = C.x[size_t(i)]; o_p[3 * i + 1] = C.y[size_t(i)]; o_p[3 * i + 2] = zr - 1.2 + 0.3 - 0.08 * Hi;
        o_W[i] = W[size_t(i)]; o_H[i] = Hi;
    }
    return n;
}

// ---- the ground --------------------------------------------------------------------------------------------------

// land.seat_sinks: the ground at each sink shaped by the water going in: a blind valley's head where a stream sinks (a
// hollow long on its upstream side, ending at a steep wall over the swallet: the ground's fall, smoothed over 2 cells,
// gives the stream's way), a doline where a hollow was; 18-50 m across and 4-14 m deep by the catchment. Sinks as rows
// (x, y, km2, hollow 0/1). Out: the ground (ny x nx).
void post_seat_sinks(int ny, int nx, double dx, const double* H, int64_t n, const double* sinks, double* out) {
    const int64_t N = int64_t(ny) * nx;
    std::copy(H, H + N, out);
    if (n <= 0) return;
    const Gauss G(2.0);
    auto f = [&](int64_t r, int64_t c) { return gauss_cell(H, ny, nx, G, r, c); };
    for (int64_t s = 0; s < n; ++s) {
        const double x = sinks[4 * s], y = sinks[4 * s + 1], km2 = sinks[4 * s + 2];
        const bool hollow = sinks[4 * s + 3] != 0.0;
        const double r = clip(15 + 18 * std::sqrt(km2), 18, 50), depth = clip(4 + 5 * std::sqrt(km2), 4, 14);
        const int64_t rr = int64_t(y / dx - 0.5), cc = int64_t(x / dx - 0.5);
        // (numpy.gradient of the smoothed ground at the sink's cell: central inside, one-sided at the edges)
        const int64_t R = clampi(rr, ny), Cc = clampi(cc, nx);
        double gy = 0.0, gx = 0.0;
        if (ny > 1) {
            if (R == 0) gy = (f(1, Cc) - f(0, Cc)) / dx;
            else if (R == ny - 1) gy = (f(ny - 1, Cc) - f(ny - 2, Cc)) / dx;
            else gy = (f(R + 1, Cc) - f(R - 1, Cc)) / (2. * dx);
        }
        if (nx > 1) {
            if (Cc == 0) gx = (f(R, 1) - f(R, 0)) / dx;
            else if (Cc == nx - 1) gx = (f(R, nx - 1) - f(R, nx - 2)) / dx;
            else gx = (f(R, Cc + 1) - f(R, Cc - 1)) / (2. * dx);
        }
        double d0 = -gx, d1 = -gy;
        const double m = std::max(std::sqrt(d0 * d0 + d1 * d1), 1e-6);
        d0 = d0 / m; d1 = d1 / m;
        if (hollow) d0 = d1 = 0.0;
        const bool any = d0 != 0.0 || d1 != 0.0;
        const int64_t k = int64_t(std::ceil(3.5 * r / dx));
        const int64_t r0 = std::max<int64_t>(0, rr - k), r1 = std::min<int64_t>(ny, rr + k + 1);
        const int64_t c0 = std::max<int64_t>(0, cc - k), c1 = std::min<int64_t>(nx, cc + k + 1);
        for (int64_t Y = r0; Y < r1; ++Y)
            for (int64_t X = c0; X < c1; ++X) {
                const double px = (double(X) + 0.5) * dx - x, py = (double(Y) + 0.5) * dx - y;
                const double s_ = px * d0 + py * d1;            // + downstream, - upstream
                const double n_ = -px * d1 + py * d0;
                const double L = any ? (s_ < 0 ? 3.0 * r : 0.35 * r) : r;   // (the headwall: steep, over the swallet)
                const double u = s_ / L, v = n_ / (0.9 * r);
                // (a hollow's doline round: with no downhill direction both axes were zero and every cell of the 7 r
                // window took the full depth, a square pit 140 m across)
                const double rho2 = any ? u * u + v * v : (px * px + py * py) / (r * r);
                double bump = clip(1 - rho2, 0, 1);
                bump = bump * bump;
                const int64_t q = Y * nx + X;
                out[q] = std::min(out[q], H[q] - depth * bump);
            }
    }
}

// sections.river_channel: the river's course (a point a cell: x, y and the site's ground; written to `river`) and the
// ground with its channel: `depth` under the valley floor across its bankfull width w (the cut-off's flood, else 10 m),
// the banks rising over a cell; the course resampled every 2 m within each run (a run ends where the next cell is not
// a neighbour), each cell near the river taking the nearest resampled point's level. Returns the river's point count.
int64_t post_river_channel(int ny, int nx, double dx, const double* H_site, const double* H_in, int64_t n,
                           const int64_t* course, double w, double depth, double* H_out, double* river) {
    const int64_t N = int64_t(ny) * nx;
    std::copy(H_in, H_in + N, H_out);
    if (n <= 0) return 0;
    for (int64_t i = 0; i < n; ++i) {
        river[3 * i] = (double(course[i] % nx) + 0.5) * dx;
        river[3 * i + 1] = (double(course[i] / nx) + 0.5) * dx;
        river[3 * i + 2] = H_site[course[i]];
    }
    const double jump = 1.5 * dx * std::sqrt(2.0);
    std::vector<double> D;   // the resampled course: x, y, z
    int64_t s0 = 0;
    for (int64_t i = 1; i <= n; ++i) {
        bool cut = i == n;
        if (!cut) cut = norm2(river[3 * i] - river[3 * i - 3], river[3 * i + 1] - river[3 * i - 2]) > jump;
        if (!cut) continue;
        const int64_t m = i - s0;
        if (m >= 2) {
            Vec s(size_t(m), 0.0), qx(static_cast<size_t>(m)), qy(static_cast<size_t>(m)), qz(static_cast<size_t>(m));
            for (int64_t k = 0; k < m; ++k) {
                qx[size_t(k)] = river[3 * (s0 + k)]; qy[size_t(k)] = river[3 * (s0 + k) + 1]; qz[size_t(k)] = river[3 * (s0 + k) + 2];
                if (k) s[size_t(k)] = s[size_t(k - 1)] + norm2(qx[size_t(k)] - qx[size_t(k - 1)], qy[size_t(k)] - qy[size_t(k - 1)]);
            }
            const double L = s.back();
            const int64_t cnt = L > 0 ? int64_t(std::ceil(L / 2.0)) : 0;   // numpy.arange(0, L, 2.0)
            for (int64_t q = 0; q < cnt; ++q) {
                const double tt = double(q) * 2.0;
                D.push_back(np_interp(tt, s.data(), qx.data(), m));
                D.push_back(np_interp(tt, s.data(), qy.data(), m));
                D.push_back(np_interp(tt, s.data(), qz.data(), m));
            }
        }
        s0 = i;
    }
    if (D.empty()) return n;
    std::vector<int64_t> seeds(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) seeds[size_t(i)] = course[i];
    const std::vector<uint8_t> near = near_cells(ny, nx, seeds, dx, 0.5 * w + 2 * dx);
    PlanGrid grid;
    grid.build(D.data(), 3, iota(int64_t(D.size() / 3)), 16.0);
    for (int64_t q = 0; q < N; ++q) {
        if (!near[size_t(q)]) continue;
        const double cx = (double(q % nx) + 0.5) * dx, cy = (double(q / nx) + 0.5) * dx;
        double d2;
        const int64_t j = grid.nearest(cx, cy, 0.0, 2, d2);
        const double d = std::sqrt(d2);
        const double prof = clip((0.5 * w + dx - d) / dx, 0, 1);
        H_out[q] = std::min(H_in[q], prof * (D[size_t(3 * j + 2)] - depth) + (1.0 - prof) * H_in[q]);
    }
    return n;
}

// ---- the openings ------------------------------------------------------------------------------------------------

// The nearest point (in space, cKDTree.query's distance) to each query point: index and distance.
void post_nearest(int64_t n, const double* p, int64_t nq, const double* q, int64_t* idx, double* dist) {
    PlanGrid grid;
    grid.build(p, 3, iota(n), 16.0);
    for (int64_t i = 0; i < nq; ++i) {
        double d2;
        idx[i] = grid.nearest(q[3 * i], q[3 * i + 1], q[3 * i + 2], 3, d2);
        dist[i] = std::sqrt(d2);
    }
}

// sections.passages' openings. In: the points (p, W, H, floor, branch), the ground (ny x nx: sinks seated, the river's
// channel cut), every stage's springs as rows (x, y, z, today 0/1), the cut-off's row of 9 (a, b, flood, width, cover)
// or null. Out:
// - mouths: per spring (x, y, z, the nearest point's width), then the cut-off's two (its width);
// - open (0/1 per point): the pocket valleys (the last 40-110 m of each of today's springs' passages, by the passage's
//   width, and 30 m at the cut-off's downstream mouth) and the collapse windows (over a trunk 8 m wide or more under
//   3-40 m of rock, 15-30 points unroofed, 700 m or more from the last; the widest first);
// - win_at, win_half: each window's centre point and how many points either side of it are open;
// - the ground with the trenches: within half the passage's width and a metre of an open point down to its floor, then
//   rising at 3:1.
// Returns the windows' count (negative: cap_win too small).
int64_t post_openings(int64_t n, const double* p, const double* W, const double* Hh, const double* floor,
                      const int64_t* branch, int ny, int nx, double dx, const double* ground, int64_t n_springs,
                      const double* springs, const double* piracy, uint64_t seed, double* mouths, float* open,
                      int64_t cap_win, int64_t* win_at, int64_t* win_half, double* ground_out) {
    const int64_t N = int64_t(ny) * nx;
    std::copy(ground, ground + N, ground_out);
    std::fill(open, open + n, 0.0f);
    PlanGrid all;
    all.build(p, 3, iota(n), 16.0);
    auto nearest3 = [&](const double* q) { double d2; return all.nearest(q[0], q[1], q[2], 3, d2); };
    // every mouth with its passage's width
    int64_t nm = 0;
    for (int64_t s = 0; s < n_springs; ++s, ++nm) {
        const double* q = springs + 4 * s;
        const int64_t k = nearest3(q);
        mouths[4 * nm] = q[0]; mouths[4 * nm + 1] = q[1]; mouths[4 * nm + 2] = q[2];
        mouths[4 * nm + 3] = k >= 0 ? W[k] : 0.0;
    }
    if (piracy) {
        for (int e = 0; e < 2; ++e, ++nm) {
            mouths[4 * nm] = piracy[3 * e]; mouths[4 * nm + 1] = piracy[3 * e + 1]; mouths[4 * nm + 2] = piracy[3 * e + 2];
            mouths[4 * nm + 3] = piracy[7];
        }
    }
    if (n == 0) return 0;
    const Branches br(n, branch);
    // pocket valleys: today's springs, and the cut-off's downstream mouth (the tunnel keeps its roof: a short pocket)
    std::vector<std::pair<const double*, double>> ends;
    for (int64_t s = 0; s < n_springs; ++s)
        if (springs[4 * s + 3] != 0.0) ends.push_back({springs + 4 * s, 0.0});
    if (piracy) ends.push_back({piracy + 3, 30.0});
    for (const auto& e : ends) {
        const int64_t k0 = nearest3(e.first);
        if (k0 < 0) continue;
        const int64_t g0 = br.first[size_t(k0)], g1 = br.last[size_t(k0)], pos = br.pos[size_t(k0)];
        const double Lopen = e.second > 0 ? e.second : clip(40 + 25 * std::sqrt(W[k0]), 40, 110);
        Vec cum(size_t(g1 - g0), 0.0);
        for (int64_t q = 1; q < g1 - g0; ++q) {
            const int64_t i = br.order[size_t(g0 + q)], h = br.order[size_t(g0 + q - 1)];
            cum[size_t(q)] = cum[size_t(q - 1)] + norm3(p[3 * i] - p[3 * h], p[3 * i + 1] - p[3 * h + 1], p[3 * i + 2] - p[3 * h + 2]);
        }
        for (int64_t q = 0; q < g1 - g0; ++q)
            if (std::fabs(cum[size_t(q)] - cum[size_t(pos)]) <= Lopen) open[br.order[size_t(g0 + q)]] = 1.0f;
    }
    // collapse windows: the widest trunks first (ties by index), each 700 m or more from the last
    std::vector<int64_t> cand;
    for (int64_t k = 0; k < n; ++k)
        if (W[k] >= 8.0) cand.push_back(k);
    std::stable_sort(cand.begin(), cand.end(), [&](int64_t a, int64_t b) { return W[a] > W[b]; });
    caves::Rng rng = stream(seed, S_WINDOWS);
    int64_t nw = 0;
    std::vector<std::pair<double, double>> wins;
    for (int64_t k : cand) {
        const double gz = at_xy(ground, ny, nx, dx, p[3 * k], p[3 * k + 1]);
        const double cover = gz - (p[3 * k + 2] + Hh[k]);
        if (cover > 40.0 || cover < 3.0) continue;
        bool crowd = false;
        for (const auto& w : wins)
            if (norm2(p[3 * k] - w.first, p[3 * k + 1] - w.second) < 700) { crowd = true; break; }
        if (crowd) continue;
        const int64_t half = 7 + int64_t(rng.below(8));
        const int64_t g0 = br.first[size_t(k)], g1 = br.last[size_t(k)], pos = br.pos[size_t(k)];
        for (int64_t q = std::max<int64_t>(0, pos - half); q <= std::min(g1 - g0 - 1, pos + half); ++q)
            open[br.order[size_t(g0 + q)]] = 1.0f;
        wins.push_back({p[3 * k], p[3 * k + 1]});
        if (nw < cap_win) { win_at[nw] = k; win_half[nw] = half; }
        ++nw;
    }
    // the trenches over the open stretches
    std::vector<int64_t> ko;
    double wmax = -INF;
    for (int64_t k = 0; k < n; ++k)
        if (open[k] > 0) { ko.push_back(k); wmax = std::max(wmax, W[k]); }
    if (!ko.empty()) {
        const double reach = 0.5 * wmax + 1.0 + 40.0;
        std::vector<int64_t> seeds;
        for (int64_t k : ko) {
            const int64_t r = clampi(int64_t(p[3 * k + 1] / dx - 0.5), ny), c = clampi(int64_t(p[3 * k] / dx - 0.5), nx);
            seeds.push_back(r * nx + c);
        }
        const std::vector<uint8_t> near = near_cells(ny, nx, seeds, dx, reach);
        PlanGrid og;
        og.build(p, 3, ko, 16.0);
        for (int64_t q = 0; q < N; ++q) {
            if (!near[size_t(q)]) continue;
            double d2;
            const int64_t k = og.nearest((double(q % nx) + 0.5) * dx, (double(q / nx) + 0.5) * dx, 0.0, 2, d2);
            const double d = std::sqrt(d2);
            const double fz = p[3 * k + 2] - 0.3 + floor[k] * Hh[k];
            const double lim = fz + 3.0 * std::max(d - 0.5 * W[k] - 1.0, 0.0);
            ground_out[q] = std::min(ground_out[q], lim);
        }
    }
    return nw <= cap_win ? nw : -nw;
}

// ---- the giant chambers ------------------------------------------------------------------------------------------

// giants.sites: the chambers' places and sizes (rows of caves::GiantRow) and each one's trunk point. On the biggest
// trunks (min_w wide or more) with the most room over them (the ground less `roof` over the passage's floor, 90 m or
// more; the score its width times that room up to 260 m), spacing apart at least; the first inside the close-up box
// (x0, y0, x1, y1; or null) first. Each 80-260 m tall by its room, 160-450 m long by its height and the trunk's width,
// its long axis along the trunk. The one with the least rock over its top breaks through (a collapse dome, round, its
// shaft), the widest trunk's of the others is a river hall (with a chasm down to today's water table, `wt_now` on the
// ground's grid or null, where that lies 30 m or more under it), the rest halls of pillars along the nearer joint set
// (joints: azimuths in degrees). Returns the count (at most n_max).
int64_t post_giant_sites(int64_t n, const double* p, const double* W, const double* Hh, const double* floor,
                         const int64_t* stage, const int64_t* branch, int ny, int nx, double dx, const double* ground,
                         const double* wt_now, int n_joints, const double* joints_deg, const double* prefer, int n_max,
                         double spacing, double min_w, double roof, uint64_t seed, double* rows, int64_t* at) {
    const size_t NF = sizeof(GiantRow) / sizeof(double);
    Vec gz(static_cast<size_t>(n)), fz(static_cast<size_t>(n)), room(static_cast<size_t>(n)), score(static_cast<size_t>(n));
    std::vector<int64_t> order;
    for (int64_t k = 0; k < n; ++k) {
        gz[size_t(k)] = at_xy(ground, ny, nx, dx, p[3 * k], p[3 * k + 1]);
        fz[size_t(k)] = p[3 * k + 2] - 0.3 + floor[k] * Hh[k];
        room[size_t(k)] = gz[size_t(k)] - roof - fz[size_t(k)];
        const bool ok = W[k] >= min_w && room[size_t(k)] >= 90.0;
        score[size_t(k)] = ok ? W[k] * std::min(room[size_t(k)], 260.0) : -1.0;
        if (score[size_t(k)] > 0) order.push_back(k);
    }
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return score[size_t(a)] > score[size_t(b)]; });
    if (prefer) {   // (the first in the close-up, so its plan and section show one)
        for (int64_t k : order) {
            const double x = p[3 * k], y = p[3 * k + 1];
            if (prefer[0] + 150 < x && x < prefer[2] - 150 && prefer[1] + 100 < y && y < prefer[3] - 100) {
                order.insert(order.begin(), k);
                break;
            }
        }
    }
    caves::Rng rng = stream(seed, S_GIANTS);
    std::vector<GiantRow> G;
    std::vector<int64_t> G_at;
    for (int64_t k : order) {
        if (int64_t(G.size()) >= n_max) break;
        bool crowd = false;
        for (const GiantRow& q : G)
            if (norm2(p[3 * k] - q.x, p[3 * k + 1] - q.y) < spacing) { crowd = true; break; }
        if (crowd) continue;
        int64_t j0 = std::max<int64_t>(k - 6, 0), j1 = std::min<int64_t>(k + 6, n - 1);
        while (branch[j0] != branch[k]) ++j0;
        while (branch[j1] != branch[k]) --j1;
        const double ddx = p[3 * j1] - p[3 * j0], ddy = p[3 * j1 + 1] - p[3 * j0 + 1];
        const double theta = norm2(ddx, ddy) > 1e-6 ? std::atan2(ddy, ddx) : 0.0;
        const double height = clip(room[size_t(k)] - 2.0, 80.0, 260.0);
        const double a = clip(1.5 * height + 6.0 * W[k], 160.0, 450.0);
        const double b = a * rng.uniform(0.55, 0.75);
        const double sd = double(1 + rng.below(999));
        GiantRow g{};
        g.x = p[3 * k]; g.y = p[3 * k + 1]; g.zb = fz[size_t(k)]; g.a = a; g.b = b; g.th = theta; g.H = height;
        g.mound = 0.22 * height; g.cap = 1e4; g.seed = sd; g.stage = double(stage[k]); g.form = 0.0; g.gtop = gz[size_t(k)];
        // (the roof is kept `roof` under the ground where the ground is low by the field itself, caves_giant.h)
        G.push_back(g);
        G_at.push_back(k);
    }
    if (!G.empty()) {   // the shaft: through the chamber with the least rock over its top
        size_t i_sh = 0;
        double best = INF;
        for (size_t i = 0; i < G.size(); ++i) {
            const double top = mc_constant(ground, ny, nx, G[i].y / dx - 0.5, G[i].x / dx - 0.5) - (G[i].zb + G[i].H);
            if (top < best) { best = top; i_sh = i; }
        }
        // three forms, so no two read alike: the shaft's a collapse dome; of the others, the widest trunk's a river
        // hall, the rest halls of pillars along the nearer joint set
        int64_t widest = -1;
        for (size_t i = 0; i < G.size(); ++i)
            if (i != i_sh && (widest < 0 || W[G_at[i]] > W[G_at[size_t(widest)]])) widest = int64_t(i);
        Vec jt;
        for (int j = 0; j < n_joints; ++j) jt.push_back((90.0 - joints_deg[j]) * (PI / 180.0));
        for (size_t i = 0; i < G.size(); ++i) {
            GiantRow& g = G[i];
            if (i == i_sh) {
                g.form = 1.0; g.b = g.a / 1.15;
                g.sr = clip(0.35 * g.b, 25.0, 70.0);
                const double off = 0.2 * g.a;
                g.sx = g.x + off * std::cos(g.th); g.sy = g.y + off * std::sin(g.th);
                g.gtop = mc_constant(ground, ny, nx, g.sy / dx - 0.5, g.sx / dx - 0.5);
            } else if (int64_t(i) == widest) {
                // a river hall; on an older level, the chasm the river cut down to today's (18-30 m wide)
                g.form = 2.0; g.b = g.a / 2.6; g.mound = 0.12 * g.H;
                if (wt_now) {
                    const double w0 = at_xy(wt_now, ny, nx, dx, g.x, g.y);
                    if (g.zb - (w0 - 2.0) >= 30.0) { g.chasm_z = w0 - 2.0; g.chasm_w = rng.uniform(18.0, 30.0); }
                }
            } else {
                // a hall of pillars along a joint: wide enough for two rows, its floor nearly level
                g.form = 0.0; g.b = g.a / 2.2; g.mound = 0.08 * g.H;
                g.pillar_d = rng.uniform(55.0, 80.0);
                if (!jt.empty()) {   // (the long axis along the joint set nearest the trunk's bearing)
                    double bd = INF, th = g.th;
                    for (double aj : jt) {
                        const double d = std::fabs(std::atan2(std::sin(aj - g.th), std::cos(aj - g.th)));
                        if (d < bd) { bd = d; th = aj; }
                    }
                    g.th = th;
                }
            }
        }
        for (GiantRow& g : G)
            if (int(g.form) == 0) g.pillar_r = clip(0.085 * g.H, 7.0, 16.0);
    }
    for (size_t i = 0; i < G.size(); ++i) {
        std::memcpy(rows + i * NF, &G[i], sizeof(GiantRow));
        at[i] = G_at[i];
    }
    return int64_t(G.size());
}

// giants.pit: the ground with each chamber's shaft cut into it, down to the debris cone under it (the chamber's floor,
// caves_giant.h), its rim worn back into a funnel over 1.6 shaft radii. Out: the ground (ny x nx).
void post_pit(int ny, int nx, double dx, const double* H, int64_t n_giants, const double* giants, double* out) {
    const int64_t N = int64_t(ny) * nx;
    std::copy(H, H + N, out);
    for (int64_t k = 0; k < n_giants; ++k) {
        const GiantRow g = giant_row(giants + k * int64_t(sizeof(GiantRow) / sizeof(double)));
        if (g.sr <= 0) continue;
        const double rad = 1.6 * g.sr;
        const int64_t r = int64_t(std::ceil(rad / dx)) + 2;
        const int64_t r0 = int64_t(g.sy / dx - 0.5), c0 = int64_t(g.sx / dx - 0.5);
        for (int64_t rr = std::max<int64_t>(r0 - r, 0); rr < std::min<int64_t>(r0 + r + 1, ny); ++rr)
            for (int64_t cc = std::max<int64_t>(c0 - r, 0); cc < std::min<int64_t>(c0 + r + 1, nx); ++cc) {
                const double x = (double(cc) + 0.5) * dx, y = (double(rr) + 0.5) * dx;
                const double ds = norm2(x - g.sx, y - g.sy);
                const double fl = caves::giant_floor(g, x, y);
                const double w = clip((1.6 * g.sr - ds) / (0.6 * g.sr), 0.0, 1.0);   // (1 inside the shaft, 0 at its rim's edge)
                const int64_t q = rr * nx + cc;
                out[q] = std::min(out[q], w * fl + (1 - w) * H[q]);
            }
    }
}

// sections.passages' springs at the surface: a spring opens a pocket valley only within 30 m of the seated ground over
// it (map_coordinates order 1, mode 'nearest', at its cell centre's coordinate). keep[i] is 1 for those.
void post_surface_springs(int ny, int nx, double dx, const double* H, int64_t n, const double* q, int8_t* keep) {
    for (int64_t i = 0; i < n; ++i) {
        const double x = q[3 * i], y = q[3 * i + 1], z = q[3 * i + 2];
        keep[i] = mc_nearest(H, ny, nx, y / dx - 0.5, x / dx - 0.5) - z < 30.0 ? 1 : 0;
    }
}

// sections.passages' doline over a grown chamber: each cell over it to the mean of the pile's tops under it (np.add.at
// in the pile's order), its rim softened (the ground with the cut, gaussian_filter sigma 1, mode 'reflect', taken where
// lower within two cells of the cut: binary_dilation with the cross, twice), then the cut itself where lower. d: the
// pile's (x, y, top) rows. In place on H (ny x nx).
void post_doline_cut(int ny, int nx, double dx, double* H, int64_t n, const double* d) {
    if (n <= 0) return;
    const int64_t N = int64_t(ny) * nx;
    std::vector<double> sm(N, 0.0), cnt(N, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        // (numpy's astype(int) truncates toward zero, then the clip)
        const int64_t r = std::clamp<int64_t>(int64_t(d[3 * i + 1] / dx), 0, ny - 1);
        const int64_t c = std::clamp<int64_t>(int64_t(d[3 * i] / dx), 0, nx - 1);
        sm[r * nx + c] += d[3 * i + 2];
        cnt[r * nx + c] += 1.0;
    }
    std::vector<double> cut(H, H + N);   // where(hit, cut, H): the ground the rim is softened from
    std::vector<uint8_t> ring(N, 0);
    for (int64_t q = 0; q < N; ++q) {
        if (cnt[q] <= 0) continue;
        cut[q] = sm[q] / std::max(cnt[q], 1.0);
        const int64_t r = q / nx, c = q % nx;
        for (int64_t dr = -2; dr <= 2; ++dr)
            for (int64_t dc = -(2 - std::abs(dr)); dc <= 2 - std::abs(dr); ++dc) {
                const int64_t rr = r + dr, cc = c + dc;
                if (rr >= 0 && rr < ny && cc >= 0 && cc < nx) ring[rr * nx + cc] = 1;
            }
    }
    const Gauss G(1.0);
    std::vector<double> soft(N, 0.0);
    for (int64_t q = 0; q < N; ++q)
        if (ring[q]) soft[q] = gauss_cell(cut.data(), ny, nx, G, q / nx, q % nx);
    for (int64_t q = 0; q < N; ++q)
        if (ring[q]) H[q] = std::min(H[q], soft[q]);
    for (int64_t q = 0; q < N; ++q)
        if (cnt[q] > 0) H[q] = std::min(H[q], cut[q]);
}

// ---- the trunks and the routes -----------------------------------------------------------------------------------

// sections.trunk_clearance: where a passage runs min_w wide or more (its width over `window` points), it keeps 80 % of
// that width everywhere, headroom of three quarters of its width over its floor, and at most a fifth of its height in
// sediment. In place on W, H and floor; returns how many points changed.
int64_t post_trunk_clearance(int64_t n, double* W, double* H, double* floor, const int64_t* branch, double min_w,
                             int window) {
    if (n <= 0) return 0;
    const Branches br(n, branch);
    Vec Ws(static_cast<size_t>(n));
    for (int64_t s = 0; s < n;) {
        const int64_t e = br.last[size_t(br.order[size_t(s)])];
        Vec w(size_t(e - s));
        for (int64_t q = s; q < e; ++q) w[size_t(q - s)] = W[br.order[size_t(q)]];
        const Vec f = uniform1d(w.data(), e - s, window);
        for (int64_t q = s; q < e; ++q) Ws[size_t(br.order[size_t(q)])] = f[size_t(q - s)];
        s = e;
    }
    int64_t changed = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (!(Ws[size_t(i)] >= min_w)) continue;
        const double fl2 = std::min(floor[i], 0.2);
        const double W2 = std::max(W[i], 0.8 * Ws[size_t(i)]);
        const double H2 = std::max(H[i], 0.75 * W2 / (1.0 - fl2));
        if (W2 != W[i] || H2 != H[i] || fl2 != floor[i]) ++changed;
        W[i] = W2; H[i] = H2; floor[i] = fl2;
    }
    return changed;
}

}  // extern "C"

namespace {

// explore.graph's edges: consecutive points of a branch, then the branch ends 0.05 m or less apart joined (as pairs of
// the ends' list, ascending; cKDTree.query_pairs gives them as a set)
std::vector<std::pair<int64_t, int64_t>> graph_edges(int64_t n, const double* p, const int64_t* branch) {
    std::vector<std::pair<int64_t, int64_t>> E;
    std::vector<int64_t> starts, stops;
    if (n > 0) starts.push_back(0);
    for (int64_t i = 0; i + 1 < n; ++i) {
        if (branch[i] == branch[i + 1]) E.push_back({i, i + 1});
        else { stops.push_back(i); starts.push_back(i + 1); }
    }
    if (n > 0) stops.push_back(n - 1);
    std::vector<int64_t> ends(starts);
    ends.insert(ends.end(), stops.begin(), stops.end());
    std::vector<double> ep(ends.size() * 3);
    for (size_t a = 0; a < ends.size(); ++a)
        for (int d = 0; d < 3; ++d) ep[3 * a + size_t(d)] = p[3 * ends[a] + d];
    PlanGrid g;
    g.build(ep.data(), 3, iota(int64_t(ends.size())), 16.0);
    std::vector<int64_t> hit;
    for (size_t a = 0; a < ends.size(); ++a) {
        g.ball3(ep[3 * a], ep[3 * a + 1], ep[3 * a + 2], 0.05, hit);
        for (int64_t c : hit)
            if (c > int64_t(a)) E.push_back({ends[a], ends[size_t(c)]});
    }
    return E;
}

}  // namespace

extern "C" {

// explore.graph's edges (graph_edges). Writes at most `cap` (i, j); returns the count.
int64_t post_graph(int64_t n, const double* p, const int64_t* branch, int64_t cap, int64_t* edges) {
    const std::vector<std::pair<int64_t, int64_t>> E = graph_edges(n, p, branch);
    for (size_t k = 0; k < E.size() && int64_t(k) < cap; ++k) { edges[2 * k] = E[k].first; edges[2 * k + 1] = E[k].second; }
    return int64_t(E.size());
}

// sections.vehicle_routes: one drivable way into each giant chamber, on explore.graph's graph. From the chamber's floor
// points (within 2 m of its void, as explore finds them) the cheapest way out to an entrance (a step steeper than
// max_grade costs a hundred times its length), the cheapest entrance a ramp can join within the grade (of the 20
// cheapest), else the cheapest; widened to min_w, given `head` of headroom and at most a fifth of its height in
// sediment; a step steeper than max_grade graded into a ramp, every chamber's floor points and the entrance held:
// between two held points each point is kept within the grade of both, then graded from the first; a stretch too steep
// for one ramp is graded from its chamber's end. A route's points move with their junction twins (0.05 m). In place on
// p (z), W, H and floor. Chambers as rows (caves::GiantRow), the beds' partings for their void, the entrances' point
// indices (ascending). Out per chamber: the route's length and its steep metres (NaN: the chamber has no floor point)
// and its entrance point.
// (Dijkstra from all the chamber's floor points at once, on a binary heap ordered by (distance, point): points are
// settled in that order, which is the order the entrances are tried in (sections: numpy's argsort of their distances,
// whose ties are not ordered), so the search stops once the entrance is decided.)
int post_vehicle_routes(int64_t n, double* p, double* W, double* Hh, double* floor, const int64_t* branch,
                        int64_t n_giants, const double* giants, int64_t n_part, const double* partings, int64_t n_ent,
                        const int64_t* ent, double min_w, double head, double max_grade, double* route_m,
                        double* steep_m, int64_t* entrance) {
    // the graph: its edges, each one's length, slope and cost
    const std::vector<std::pair<int64_t, int64_t>> E = graph_edges(n, p, branch);
    const size_t ne = E.size();
    Vec L(ne), slope(ne), wgt(ne);
    for (size_t k = 0; k < ne; ++k) {
        const double* a = p + 3 * E[k].first;
        const double* b = p + 3 * E[k].second;
        const double ex = b[0] - a[0], ey = b[1] - a[1], ez = b[2] - a[2];
        L[k] = norm3(ex, ey, ez);
        slope[k] = std::atan2(std::fabs(ez), std::max(norm2(ex, ey), 1e-6)) * (180.0 / PI);
        wgt[k] = L[k] * (slope[k] > max_grade ? 100.0 : 1.0) + 1e-3;
    }
    // the matrix scipy builds (both directions, duplicates summed) as adjacency lists; each entry keeps its pair's last
    // edge (sections' eid)
    struct Adj { int64_t v; double w; int64_t k; };
    std::vector<int64_t> head_(size_t(n + 1), 0);
    for (const auto& e : E) { ++head_[size_t(e.first + 1)]; ++head_[size_t(e.second + 1)]; }
    for (int64_t i = 0; i < n; ++i) head_[size_t(i + 1)] += head_[size_t(i)];
    std::vector<Adj> adj(2 * ne);
    {
        std::vector<int64_t> fill(head_.begin(), head_.end() - 1);
        for (size_t k = 0; k < ne; ++k) {
            adj[size_t(fill[size_t(E[k].first)]++)] = {E[k].second, wgt[k], int64_t(k)};
            adj[size_t(fill[size_t(E[k].second)]++)] = {E[k].first, wgt[k], int64_t(k)};
        }
        std::vector<int64_t> h2(size_t(n + 1), 0);
        size_t m = 0;
        for (int64_t u = 0; u < n; ++u) {
            auto b = adj.begin() + head_[size_t(u)], e = adj.begin() + head_[size_t(u + 1)];
            std::sort(b, e, [](const Adj& x, const Adj& y) { return x.v != y.v ? x.v < y.v : (x.w != y.w ? x.w < y.w : x.k < y.k); });
            for (auto it = b; it != e;) {
                Adj a = *it;
                for (++it; it != e && it->v == a.v; ++it) { a.w += it->w; a.k = std::max(a.k, it->k); }
                adj[m++] = a;
            }
            h2[size_t(u + 1)] = int64_t(m);
        }
        adj.resize(m);
        head_.swap(h2);
    }
    auto edge_of = [&](int64_t u, int64_t v) {
        for (int64_t q = head_[size_t(u)]; q < head_[size_t(u + 1)]; ++q)
            if (adj[size_t(q)].v == v) return adj[size_t(q)].k;
        return int64_t(-1);
    };
    // each chamber's floor points (no route moves one)
    const size_t NF = sizeof(GiantRow) / sizeof(double);
    std::vector<std::vector<int64_t>> members(static_cast<size_t>(n_giants));
    std::vector<uint8_t> held_pts(size_t(n), 0), is_ent(size_t(n), 0);
    for (int64_t g = 0; g < n_giants; ++g) {
        const GiantRow G = giant_row(giants + size_t(g) * NF);
        const double r = 1.15 * std::max(G.a, G.b);
        const double bx0 = G.x - r, by0 = G.y - r, bx1 = G.x + r, by1 = G.y + r;
        for (int64_t i = 0; i < n; ++i) {
            const double x = p[3 * i], y = p[3 * i + 1];
            if (!(x >= bx0 && y >= by0 && x <= bx1 && y <= by1)) continue;
            const double f = std::min(1e9, caves::giant_sdf(G, x, y, p[3 * i + 2], partings, int(n_part), false));
            if (f < 2.0) { members[size_t(g)].push_back(i); held_pts[size_t(i)] = 1; }
        }
    }
    for (int64_t i = 0; i < n_ent; ++i) is_ent[size_t(ent[i])] = 1;
    const double mg = std::tan((max_grade - 0.5) * (PI / 180.0));
    PlanGrid twins_grid;
    twins_grid.build(p, 3, iota(n), 16.0);
    Vec D(size_t(n), INF);
    std::vector<int64_t> pred(size_t(n), -1), touched;
    std::vector<uint8_t> done(size_t(n), 0);
    auto route = [&](int64_t e) {
        std::vector<int64_t> path{e};
        while (pred[size_t(path.back())] >= 0) path.push_back(pred[size_t(path.back())]);
        return path;
    };
    auto rampable = [&](const std::vector<int64_t>& pth) {   // (the rise no more than the grade over its length)
        Vec hs(pth.size() - 1);
        for (size_t i = 1; i < pth.size(); ++i)
            hs[i - 1] = norm2(p[3 * pth[i]] - p[3 * pth[i - 1]], p[3 * pth[i] + 1] - p[3 * pth[i - 1] + 1]);
        return std::fabs(p[3 * pth.front() + 2] - p[3 * pth.back() + 2]) <= mg * np_sum(hs.data(), int64_t(hs.size()));
    };
    for (int64_t g = 0; g < n_giants; ++g) {
        route_m[g] = steep_m[g] = std::numeric_limits<double>::quiet_NaN();
        entrance[g] = -1;
        const auto& m = members[size_t(g)];
        if (m.empty() || n_ent <= 0) continue;
        for (int64_t i : touched) { D[size_t(i)] = INF; pred[size_t(i)] = -1; done[size_t(i)] = 0; }
        touched.clear();
        using QE = std::pair<double, int64_t>;
        std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
        for (int64_t s : m) { D[size_t(s)] = 0.0; touched.push_back(s); pq.push({0.0, s}); }
        std::vector<int64_t> path;
        int64_t first = -1;
        int tried = 0;
        while (!pq.empty()) {
            const QE top = pq.top();
            pq.pop();
            const int64_t u = top.second;
            if (done[size_t(u)] || top.first > D[size_t(u)]) continue;
            done[size_t(u)] = 1;
            if (is_ent[size_t(u)]) {   // (settled: its distance and its route are final)
                if (first < 0) first = u;
                std::vector<int64_t> pth = route(u);
                if (rampable(pth)) { path.swap(pth); break; }
                if (++tried >= 20) break;
            }
            for (int64_t q = head_[size_t(u)]; q < head_[size_t(u + 1)]; ++q) {
                const int64_t v = adj[size_t(q)].v;
                const double nd = D[size_t(u)] + adj[size_t(q)].w;
                if (nd < D[size_t(v)]) {
                    if (D[size_t(v)] == INF) touched.push_back(v);
                    D[size_t(v)] = nd; pred[size_t(v)] = u; pq.push({nd, v});
                }
            }
        }
        if (path.empty()) path = first >= 0 ? route(first) : std::vector<int64_t>{ent[0]};
        const int64_t e = path.front();
        const size_t np_ = path.size();
        std::vector<int64_t> ks;
        for (size_t i = 0; i + 1 < np_; ++i) ks.push_back(edge_of(path[i], path[i + 1]));
        // the steps steeper than max_grade graded into ramps, every chamber's floor point and the entrance held
        Vec zz(np_), dsh(np_, 0.0);
        for (size_t i = 0; i < np_; ++i) {
            zz[i] = p[3 * path[i] + 2];
            if (i) dsh[i] = norm2(p[3 * path[i]] - p[3 * path[i - 1]], p[3 * path[i] + 1] - p[3 * path[i - 1] + 1]);
        }
        std::vector<size_t> pins;
        for (size_t i = 0; i < np_; ++i)
            if (i == 0 || i + 1 == np_ || held_pts[size_t(path[i])]) pins.push_back(i);
        for (size_t q = 0; q + 1 < pins.size(); ++q) {
            const size_t a_ = pins[q], b_ = pins[q + 1];
            if (b_ - a_ < 2) continue;
            const size_t len = b_ - a_ + 1;
            Vec s_(len), e_(len), lo(len), hi(len);
            double cs = 0.0;
            for (size_t i = 0; i < len; ++i) { cs = i ? cs + dsh[a_ + i] : dsh[a_]; s_[i] = cs - dsh[a_]; }
            for (size_t i = 0; i < len; ++i) e_[i] = s_[len - 1] - s_[i];
            double* z = zz.data() + a_;
            bool one_ramp = true;
            for (size_t i = 0; i < len; ++i) {
                lo[i] = std::max(z[0] - mg * s_[i], z[len - 1] - mg * e_[i]);
                hi[i] = std::min(z[0] + mg * s_[i], z[len - 1] + mg * e_[i]);
                if (!(lo[i] <= hi[i] + 1e-9)) one_ramp = false;
            }
            if (one_ramp) {
                for (size_t i = 1; i + 1 < len; ++i) z[i] = clip(z[i], lo[i], hi[i]);
                for (size_t i = 1; i + 1 < len; ++i) z[i] = clip(z[i], z[i - 1] - mg * dsh[a_ + i], z[i - 1] + mg * dsh[a_ + i]);
            } else {
                for (size_t i = len - 2; i >= 1; --i) z[i] = clip(z[i], z[i + 1] - mg * dsh[a_ + i + 1], z[i + 1] + mg * dsh[a_ + i + 1]);
            }
        }
        // (a junction is a point in each branch meeting there: all of them change together, or the branches part)
        std::vector<std::vector<int64_t>> tw(np_);
        for (size_t i = 0; i < np_; ++i) twins_grid.ball3(p[3 * path[i]], p[3 * path[i] + 1], p[3 * path[i] + 2], 0.05, tw[i]);
        std::vector<int64_t> allp;
        for (size_t i = 0; i < np_; ++i)
            for (int64_t j : tw[i]) { p[3 * j + 2] = zz[i]; allp.push_back(j); }
        std::sort(allp.begin(), allp.end());
        allp.erase(std::unique(allp.begin(), allp.end()), allp.end());
        for (int64_t j : allp) {
            floor[j] = std::min(floor[j], 0.2);
            W[j] = std::max(W[j], min_w);
            Hh[j] = std::max(Hh[j], head / (1.0 - floor[j]));
        }
        Vec Lk, Ls;
        for (int64_t k : ks) {
            Lk.push_back(L[size_t(k)]);
            if (slope[size_t(k)] > max_grade) Ls.push_back(L[size_t(k)]);
        }
        route_m[g] = np_sum(Lk.data(), int64_t(Lk.size()));
        steep_m[g] = np_sum(Ls.data(), int64_t(Ls.size()));
        entrance[g] = e;
    }
    return 0;
}

}  // extern "C"
