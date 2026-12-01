// The land's inputs to one stage of the cave network, native (the owner, 27 Oct: everything on the game's generation
// path in C++, and fast): land.py's water_table, past_ground, sinks and springs, with its inputs and its results. The
// drainage (the ground with its hollows filled, every cell's catchment in km2) comes in from the terrain model, as land.py
// reads it precomputed; the steepest-descent receivers are found here, from the filled ground.
//
// Bit for bit what land.py computes with numpy 2.5 and scipy 1.18:
// - the river's nearest cell: scipy's exact Euclidean feature transform (Maurer, Qi and Raghavan 2003), as scipy's
//   _ComputeFT and _VoronoiFT run it in two dimensions: down each column, then along each row, the same candidates
//   dropped and the earlier one kept where two are equally near. With no river cell at all scipy leaves (-1, 0), which
//   numpy reads as the last row's first cell; so does this.
// - the coarse water table back on the cells: scipy's zoom, order 1, mode 'constant', as NI_ZoomShift does it (output k
//   samples the input at k (n_in - 1) / (n_out - 1); a sample past the last input row or column, by rounding, is 0;
//   weights 1 - t and 1 - (1 - t); the four taps summed row-major).
// - the closed hollows: 4-connected, numbered in raster order, as ndimage.label numbers them.
// - every expression in numpy's order and no fused multiply-adds (FP_CONTRACT OFF below; without it clang fuses 51 of
//   them); distances as the square root of an exact sum, which is the same on every platform (numpy's hypot, a libm
//   call, agrees with it on every cell offset up to 400 cells on a 7.5 m grid: the 150 m and 700 m tests decide alike),
//   and the springs' nearest wall cell by exact squared cell offsets.
// Three things land.py leaves to its libraries are made the same on every platform here:
// - a hollow's lowest cell, where several are equally low: the first in raster order (ndimage.minimum_position takes
//   whichever numpy's unstable argsort of the whole ground happens to put first);
// - the river's cells by catchment, where two are equal: raster order (numpy's argsort again);
// - the springs' starting place along the river: drawn from caves_rng.h, seeded as land.py seeds it (land.py draws it
//   from numpy's default_rng, which nothing else reproduces); a caller can pass the offset instead.
//
// No dependencies beyond the standard library and caves_rng.h; no state between calls. Built by land_native.py:
// clang++ -O3 -std=c++17 -shared -fPIC.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <tuple>
#include <vector>

#include "caves_rng.h"

// No fused multiply-adds: numpy rounds every product and every sum.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF   // (clang; GCC ignores it and needs -ffp-contract=off)
#endif

namespace {

constexpr double RIVER_KM2 = 5.0;   // land.river_cells: a cell draining over 5 km2 is the river (the base level)

// numpy's maximum and minimum (a NaN in either wins).
inline double np_maximum(double a, double b) { return (a >= b || std::isnan(a)) ? a : b; }
inline double np_minimum(double a, double b) { return (a <= b || std::isnan(a)) ? a : b; }

// A Python index on an axis of n: -1 is the last.
inline int64_t py_index(int64_t i, int64_t n) { return i < 0 ? i + n : i; }

// ---- the nearest river cell ------------------------------------------------------------------------------------------

// One line of the feature transform (scipy's _VoronoiFT): `len` cells `stride` apart from `at`, each holding a candidate
// feature (row, col), row -1 for none. Each cell gets the candidate nearest it in the plane, the earlier one where two
// are equal. d: the axis the line runs along (0 down a column, 1 along a row); coor: the line's place on the other axis.
// scipy's doubles here hold exact integers, so the same tests in int64 decide the same way.
void voronoi_line(int32_t* fr, int32_t* fc, int64_t at, int64_t stride, int64_t len, int d, int64_t coor,
                  std::vector<int64_t>& g, std::vector<int32_t>& lr, std::vector<int32_t>& lc) {
    for (int64_t i = 0; i < len; ++i) {
        lr[i] = fr[at + i * stride];
        lc[i] = fc[at + i * stride];
    }
    const int32_t* along = d == 0 ? lr.data() : lc.data();
    const int32_t* across = d == 0 ? lc.data() : lr.data();
    int64_t l = -1;
    for (int64_t i = 0; i < len; ++i) {
        if (lr[i] < 0) continue;
        const int64_t fd = along[i];
        const int64_t tw = across[i] - coor;
        const int64_t wR = tw * tw;
        while (l >= 1) {
            const int64_t i1 = g[l], i2 = g[l - 1];
            const int64_t f1 = along[i1];
            const int64_t a = f1 - along[i2], b = fd - f1, c = a + b;
            const int64_t tu = across[i2] - coor, tv = across[i1] - coor;
            if (c * (tv * tv) - b * (tu * tu) - a * wR - a * b * c <= 0) break;
            --l;
        }
        g[++l] = i;
    }
    const int64_t maxl = l;
    if (maxl < 0) return;
    l = 0;
    for (int64_t i = 0; i < len; ++i) {
        int64_t t = along[g[l]] - i, u = across[g[l]] - coor;
        int64_t delta1 = t * t + u * u;
        while (l < maxl) {
            t = along[g[l + 1]] - i;
            u = across[g[l + 1]] - coor;
            const int64_t delta2 = t * t + u * u;
            if (delta1 <= delta2) break;
            delta1 = delta2;
            ++l;
        }
        fr[at + i * stride] = lr[g[l]];
        fc[at + i * stride] = lc[g[l]];
    }
}

// Every cell's nearest river cell (scipy.ndimage.distance_transform_edt(~river, return_indices=True)'s indices). Only
// the rows flagged in `rows` (all when null) get their second pass: a coarse grid needs no more.
struct Nearest {
    std::vector<int32_t> r, c;
    int64_t ny = 0, nx = 0;
    // the distance in cells, as scipy takes it from the indices: sqrt of the exact sum of squares
    double dist(int64_t row, int64_t col) const {
        const int64_t k = row * nx + col;
        const double dr = double(r[k] - row), dc = double(c[k] - col);
        return std::sqrt(dr * dr + dc * dc);
    }
    // the ground at the nearest river cell, indexed as numpy indexes (a -1 is the last)
    double ground(const double* H, int64_t row, int64_t col) const {
        const int64_t k = row * nx + col;
        return H[py_index(r[k], ny) * nx + py_index(c[k], nx)];
    }
};

void nearest_river(int64_t ny, int64_t nx, const double* area, Nearest& f, const std::vector<uint8_t>* rows) {
    const int64_t n = ny * nx;
    f.ny = ny;
    f.nx = nx;
    f.r.assign(n, -1);
    f.c.assign(n, 0);
    for (int64_t k = 0; k < n; ++k)
        if (area[k] >= RIVER_KM2) {
            f.r[k] = int32_t(k / nx);
            f.c[k] = int32_t(k % nx);
        }
    const int64_t m = std::max(ny, nx);
    std::vector<int64_t> g(m);
    std::vector<int32_t> lr(m), lc(m);
    for (int64_t c = 0; c < nx; ++c) voronoi_line(f.r.data(), f.c.data(), c, nx, ny, 0, c, g, lr, lc);
    for (int64_t r = 0; r < ny; ++r)
        if (!rows || (*rows)[r]) voronoi_line(f.r.data(), f.c.data(), r * nx, 1, nx, 1, r, g, lr, lc);
}

// land.past_ground at one cell (a stage over today's river): max(H, H[nearest] + rise + 3 + 0.01 d dx), in numpy's order.
inline double past_cell(double h, double hn, double d, double rise, double dx) {
    double base = hn + rise;
    base = base + 3.0;
    double climb = 0.01 * d;
    climb = climb * dx;
    base = base + climb;
    return np_maximum(h, base);
}

// ---- the coarse water table back on the cells ------------------------------------------------------------------------

// scipy's map_coordinate, mode 'mirror' (the spline boundary of mode 'constant'), for a tap past the last sample. The
// taps start at floor of a coordinate >= 0, so none falls before the first.
inline int64_t mirror_above(int64_t i, int64_t len) {
    if (i <= len - 1) return i;
    if (len <= 1) return 0;
    const int64_t sz2 = 2 * len - 2;
    i -= sz2 * (i / sz2);
    return i >= len ? sz2 - i : i;
}

struct ZoomAxis {
    std::vector<int64_t> i0, i1;
    std::vector<double> w0, w1;
    std::vector<uint8_t> zero;   // past the input (mode 'constant'): the output is 0
};

ZoomAxis zoom_axis(int64_t n_in, int64_t n_out, int64_t n_keep) {
    ZoomAxis a;
    a.i0.assign(n_keep, 0);
    a.i1.assign(n_keep, 0);
    a.w0.assign(n_keep, 0.0);
    a.w1.assign(n_keep, 0.0);
    a.zero.assign(n_keep, 0);
    const double zoom = n_out - 1 != 0 ? double(n_in - 1) / double(n_out - 1) : 1.0;
    for (int64_t k = 0; k < n_keep; ++k) {
        double cc = double(k);
        cc *= zoom;
        if (cc < 0.0 || cc > double(n_in - 1)) {   // map_coordinate gives -1, and -1 is not > -1
            a.zero[k] = 1;
            continue;
        }
        const double fl = std::floor(cc);
        const double x = cc - fl;
        const double w0 = 1.0 - x;
        double w1 = 1.0;
        w1 -= w0;
        a.i0[k] = mirror_above(int64_t(fl), n_in);
        a.i1[k] = mirror_above(int64_t(fl) + 1, n_in);
        a.w0[k] = w0;
        a.w1[k] = w1;
    }
    return a;
}

// ndimage.zoom(coarse, (ny / cny, nx / cnx), order=1)[:ny, :nx], one cell at a time.
struct Zoom {
    const double* in = nullptr;
    int64_t cny = 0, cnx = 0;
    bool copy = false;   // both factors exactly 1: scipy returns the input itself
    ZoomAxis ar, ac;

    bool init(int64_t cny_, int64_t cnx_, const double* coarse, int64_t ny, int64_t nx) {
        in = coarse;
        cny = cny_;
        cnx = cnx_;
        if (cny < 1 || cnx < 1) return false;
        const double zr = double(ny) / double(cny), zc = double(nx) / double(cnx);
        const int64_t oy = int64_t(std::nearbyint(double(cny) * zr)), ox = int64_t(std::nearbyint(double(cnx) * zc));
        if (oy < ny || ox < nx) return false;
        copy = zr == 1.0 && zc == 1.0;
        if (!copy) {
            ar = zoom_axis(cny, oy, ny);
            ac = zoom_axis(cnx, ox, nx);
        }
        return true;
    }
    double at(int64_t r, int64_t c) const {
        if (copy) return in[r * cnx + c];
        if (ar.zero[r] || ac.zero[c]) return 0.0;
        const double* row0 = in + ar.i0[r] * cnx;
        const double* row1 = in + ar.i1[r] * cnx;
        double t = 0.0;
        t += (row0[ac.i0[c]] * ar.w0[r]) * ac.w0[c];
        t += (row0[ac.i1[c]] * ar.w0[r]) * ac.w1[c];
        t += (row1[ac.i0[c]] * ar.w1[r]) * ac.w0[c];
        t += (row1[ac.i1[c]] * ar.w1[r]) * ac.w1[c];
        return t;
    }
};

// ---- drainage and hollows ------------------------------------------------------------------------------------------

// land.d8: each cell's steepest-descent receiver (flat index, -1 for none), the first of the eight in land.D8's order on
// a tie; a drop over a diagonal step divided by np.hypot(1, 1) (sqrt 2, the same double).
void d8(int64_t ny, int64_t nx, const double* Z, int64_t* rec) {
    static constexpr int DR[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static constexpr int DC[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const double sqrt2 = std::sqrt(2.0);
    for (int64_t r = 0; r < ny; ++r)
        for (int64_t c = 0; c < nx; ++c) {
            const int64_t k = r * nx + c;
            double best = 0.0;
            int64_t to = -1;
            for (int i = 0; i < 8; ++i) {
                const int64_t rr = r + DR[i], cc = c + DC[i];
                if (rr < 0 || rr >= ny || cc < 0 || cc >= nx) continue;   // (land.py's -1 never beats 0)
                const int64_t q = rr * nx + cc;
                const double s = (Z[k] - Z[q]) / (DR[i] != 0 && DC[i] != 0 ? sqrt2 : 1.0);
                if (s > best) {
                    best = s;
                    to = q;
                }
            }
            rec[k] = to;
        }
}

// land.py's priority_flood (Barnes et al. 2014): the border cells first, then the lowest open cell's eight neighbours,
// each raised to 1e-4 m over the cell it was reached from where it lies lower. The heap pops the smallest (height, row,
// column), as heapq pops land.py's tuples: the same order, so the same filled ground to the bit.
void priority_flood(int64_t ny, int64_t nx, const double* H, double* filled) {
    using E = std::tuple<double, int64_t, int64_t>;
    std::priority_queue<E, std::vector<E>, std::greater<E>> pq;
    std::vector<uint8_t> closed(size_t(ny * nx), 0);
    std::copy(H, H + ny * nx, filled);
    for (int64_t r = 0; r < ny; ++r)
        for (int64_t c : {int64_t(0), nx - 1}) { pq.emplace(H[r * nx + c], r, c); closed[size_t(r * nx + c)] = 1; }
    for (int64_t c = 1; c < nx - 1; ++c)
        for (int64_t r : {int64_t(0), ny - 1}) { pq.emplace(H[r * nx + c], r, c); closed[size_t(r * nx + c)] = 1; }
    static constexpr int DR[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static constexpr int DC[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    while (!pq.empty()) {
        const auto [z, r, c] = pq.top();
        pq.pop();
        for (int i = 0; i < 8; ++i) {
            const int64_t rr = r + DR[i], cc = c + DC[i];
            if (rr < 0 || rr >= ny || cc < 0 || cc >= nx || closed[size_t(rr * nx + cc)]) continue;
            closed[size_t(rr * nx + cc)] = 1;
            const double nz = std::max(H[rr * nx + cc], z + 1e-4);
            filled[rr * nx + cc] = nz;
            pq.emplace(nz, rr, cc);
        }
    }
}

// land.py's accumulate: each cell's count added to its receiver's, highest first. Every receiver lies strictly lower
// (d8 takes a positive drop), so the order among equal heights changes nothing, and sums of whole counts are exact.
void accumulate(int64_t ny, int64_t nx, const double* Z, const int64_t* rec, double* acc) {
    std::vector<int64_t> order(size_t(ny * nx));
    std::iota(order.begin(), order.end(), int64_t(0));
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return Z[a] > Z[b]; });
    std::fill(acc, acc + ny * nx, 1.0);
    for (int64_t k : order)
        if (rec[k] >= 0) acc[rec[k]] += acc[k];
}

// ndimage.label(mask): 4-connected regions numbered 1.. in the raster order of their first cells. Returns the count.
int64_t label4(int64_t ny, int64_t nx, const uint8_t* mask, int32_t* lab) {
    const int64_t n = ny * nx;
    std::fill(lab, lab + n, 0);
    std::vector<int64_t> stack;
    int32_t count = 0;
    for (int64_t k = 0; k < n; ++k) {
        if (!mask[k] || lab[k]) continue;
        lab[k] = ++count;
        stack.push_back(k);
        while (!stack.empty()) {
            const int64_t q = stack.back();
            stack.pop_back();
            const int64_t r = q / nx, c = q % nx;
            const int64_t nb[4] = {r > 0 ? q - nx : -1, c > 0 ? q - 1 : -1, c + 1 < nx ? q + 1 : -1, r + 1 < ny ? q + nx : -1};
            for (int64_t v : nb)
                if (v >= 0 && mask[v] && !lab[v]) {
                    lab[v] = count;
                    stack.push_back(v);
                }
        }
    }
    return count;
}

// ---- sinks -----------------------------------------------------------------------------------------------------------

enum Kind : int32_t { CONTACT = 0, HORIZON = 1, HOLLOW = 2, HEAD = 3 };

struct Cand {
    int64_t j;
    int32_t kind;
};

struct SinkInputs {
    int64_t ny, nx;
    const double *H, *filled, *area;
    double top, base;
    int n_hz;
    const double* hz;
    double min_km2, min_above_wt;
};

// land.sinks before its choice: every place water goes underground, in land.py's order (streams leaving the cap or
// crossing a horizon, by upstream cell; stream heads, by cell; closed hollows, by label).
std::vector<Cand> sink_candidates(const SinkInputs& s, const Zoom& wt) {
    const int64_t ny = s.ny, nx = s.nx, n = ny * nx;
    const double *A = s.area, *Z = s.H;
    std::vector<int64_t> rec(n);
    d8(ny, nx, s.filled, rec.data());
    std::vector<Cand> out;
    auto wt_at = [&](int64_t j) { return wt.at(j / nx, j % nx); };
    // a stream leaving the cap for the limestone, or crossing a horizon well above the water table
    for (int64_t k = 0; k < n; ++k) {
        if (!(A[k] >= s.min_km2) || rec[k] < 0) continue;
        const int64_t j = rec[k];
        if (!(A[j] < RIVER_KM2)) continue;
        const double a_ = Z[k], b_ = Z[j];
        if (a_ > s.top && s.top >= b_) {
            out.push_back({j, CONTACT});
        } else if (s.base <= b_ && b_ < s.top && b_ - wt_at(j) >= s.min_above_wt && A[j] >= 0.3) {
            for (int h = 0; h < s.n_hz; ++h)
                if (s.hz[h] < a_ && s.hz[h] >= b_) {
                    out.push_back({j, HORIZON});
                    break;
                }
        }
    }
    // stream heads on the limestone, well above the water table
    std::vector<uint8_t> fed(n, 0);
    for (int64_t k = 0; k < n; ++k)
        if (A[k] >= s.min_km2 && rec[k] >= 0) fed[rec[k]] = 1;
    for (int64_t j = 0; j < n; ++j)
        if (A[j] >= s.min_km2 && !fed[j] && s.base <= Z[j] && Z[j] < s.top && Z[j] - wt_at(j) >= s.min_above_wt)
            out.push_back({j, HEAD});
    // closed hollows on the limestone, deeper than 1.5 m: each at its lowest cell
    std::vector<uint8_t> mask(n);
    for (int64_t k = 0; k < n; ++k) mask[k] = (s.filled[k] - s.H[k]) > 0.5;
    std::vector<int32_t> lab(n);
    const int64_t nl = label4(ny, nx, mask.data(), lab.data());
    if (nl) {
        std::vector<double> depth(nl + 1, -std::numeric_limits<double>::infinity());
        std::vector<double> low(nl + 1, std::numeric_limits<double>::infinity());
        std::vector<int64_t> at(nl + 1, -1);
        for (int64_t k = 0; k < n; ++k) {
            const int32_t L = lab[k];
            if (!L) continue;
            const double dep = s.filled[k] - s.H[k];
            if (dep > depth[L]) depth[L] = dep;
            // strictly lower: the first of equally low cells in raster order (a NaN, as numpy sorts it, is never lowest)
            if (at[L] < 0 || Z[k] < low[L] || (std::isnan(low[L]) && !std::isnan(Z[k]))) {
                low[L] = Z[k];
                at[L] = k;
            }
        }
        for (int64_t L = 1; L <= nl; ++L) {
            const int64_t j = at[L];
            if (depth[L] >= 1.5 && s.base <= Z[j] && Z[j] < s.top && A[j] < RIVER_KM2) out.push_back({j, HOLLOW});
        }
    }
    return out;
}

struct Sink {
    double x, y, z, km2;
    int32_t kind;
    int64_t r, c;
};

// land.sinks' choice: one sink a cell, the biggest catchments first (a stable sort, as Python's), none within 150 m of
// one already kept, at most `limit` (land.py stops once it has kept `limit`, so a limit under 1 keeps one).
std::vector<Sink> choose_sinks(const SinkInputs& s, const std::vector<Cand>& cand0, double dx, int64_t limit) {
    std::vector<Cand> cand = cand0;
    const double* A = s.area;
    std::stable_sort(cand.begin(), cand.end(), [&](const Cand& p, const Cand& q) { return -A[p.j] < -A[q.j]; });
    std::vector<uint8_t> seen(s.ny * s.nx, 0);
    std::vector<Sink> kept;
    for (const Cand& cd : cand) {
        if (seen[cd.j]) continue;
        seen[cd.j] = 1;
        const int64_t r = cd.j / s.nx, c = cd.j % s.nx;
        const double x = (double(c) + 0.5) * dx, y = (double(r) + 0.5) * dx;
        bool near = false;
        for (const Sink& k : kept) {
            const double ex = x - k.x, ey = y - k.y;
            if (std::sqrt(ex * ex + ey * ey) < 150.0) {
                near = true;
                break;
            }
        }
        if (near) continue;
        kept.push_back({x, y, s.H[cd.j] - 3.0, A[cd.j], cd.kind, r, c});
        if (int64_t(kept.size()) >= limit) break;
    }
    return kept;
}

// ---- springs ---------------------------------------------------------------------------------------------------------

struct Pick {
    double x, y, z;
    int64_t r, c;
};

}  // namespace

extern "C" {

// land.py's drain: the ground's hollows filled (priority_flood) and each cell's catchment in km2 (d8, accumulate), the
// drainage a site's caves are grown from.
void land_drain(int ny, int nx, double dx, const double* H, double* filled, double* area) {
    priority_flood(ny, nx, H, filled);
    std::vector<int64_t> rec(size_t(ny) * nx);
    d8(ny, nx, filled, rec.data());
    accumulate(ny, nx, filled, rec.data(), area);
    for (int64_t k = 0; k < int64_t(ny) * nx; ++k) area[k] = area[k] * (dx * dx) / 1e6;
}

// land.py's joints_from_streams: the two directions the streams run most, the joint families (azimuths, degrees from
// north, folded to [0, 180)). Each stream cell's direction is taken to the cell 8 steps down its flow path (a single D8
// step knows 8 directions); a histogram of `bins` over [0, 180) as numpy.histogram bins it (edges at exact multiples of
// 180 / bins), smoothed by a wrapping 3-bin mean (sums of whole counts, exact); the first peak, then the highest bin a
// quarter turn or more from it, the first where equal; each reported at its bin's middle, rounded half to even as
// Python's round does.
void land_joints(int ny, int nx, const double* filled, const double* area, double min_km2, int bins, double* out) {
    const int64_t n = int64_t(ny) * nx;
    std::vector<int64_t> rec(static_cast<size_t>(n));
    d8(ny, nx, filled, rec.data());
    std::vector<double> h(size_t(bins), 0.0);
    const double width = 180.0 / bins;
    for (int64_t k = 0; k < n; ++k) {
        if (!(area[k] >= min_km2) || rec[k] < 0) continue;
        int64_t cur = rec[k];
        for (int i = 0; i < 7; ++i) {
            const int64_t nxt = rec[cur];
            if (nxt >= 0) cur = nxt;
        }
        const double dc = double(cur % nx - k % nx), dr = double(cur / nx - k / nx);
        double az = std::fmod(std::atan2(dc, dr) * (180.0 / M_PI), 180.0);   // (numpy's degrees, then Python's %)
        if (az < 0) az += 180.0;
        int b = int(az * (bins / 180.0));
        if (b >= bins) b = bins - 1;
        if (az < b * width) --b;
        else if (b + 1 < bins && az >= (b + 1) * width) ++b;
        h[size_t(b)] += 1.0;
    }
    std::vector<double> sm(static_cast<size_t>(bins));
    for (int i = 0; i < bins; ++i) sm[size_t(i)] = (h[size_t((i + bins - 1) % bins)] + h[size_t(i)] + h[size_t((i + 1) % bins)]) / 3.0;
    int first = 0;
    for (int i = 1; i < bins; ++i) if (sm[size_t(i)] > sm[size_t(first)]) first = i;
    int second = -1;
    for (int i = 0; i < bins; ++i) {
        const int d = std::abs(i - first);
        if (std::min(d, bins - d) < bins / 4) continue;
        if (second < 0 || sm[size_t(i)] > sm[size_t(second)]) second = i;
    }
    out[0] = std::nearbyint((first * width + (first + 1) * width) / 2);
    out[1] = std::nearbyint((second * width + (second + 1) * width) / 2);
}

// The river's nearest cell to every cell (row, col) and the distance to it in cells: scipy.ndimage.
// distance_transform_edt(~(area >= 5), return_indices=True).
void land_river_nearest(int ny, int nx, const double* area, int32_t* ri, int32_t* ci, double* dist) {
    Nearest f;
    nearest_river(ny, nx, area, f, nullptr);
    const int64_t n = int64_t(ny) * nx;
    std::copy(f.r.begin(), f.r.end(), ri);
    std::copy(f.c.begin(), f.c.end(), ci);
    for (int64_t k = 0; k < n; ++k) dist[k] = f.dist(k / nx, k % nx);
}

// land.past_ground (ny x nx). For a stage at or under today's river it is the ground itself (land_native.py returns
// site.H then without calling this).
void land_past_ground(int ny, int nx, double dx, const double* H, const double* area, double stage_rise, double* out) {
    const int64_t n = int64_t(ny) * nx;
    if (stage_rise <= 0) {
        std::copy(H, H + n, out);
        return;
    }
    Nearest f;
    nearest_river(ny, nx, area, f, nullptr);
    for (int64_t r = 0; r < ny; ++r)
        for (int64_t c = 0; c < nx; ++c) {
            const int64_t k = r * nx + c;
            out[k] = past_cell(H[k], f.ground(H, r, c), f.dist(r, c), stage_rise, dx);
        }
}

// land.water_table's coarse grid (ceil(ny / step) x ceil(nx / step)): the nearest river cell's level plus the stage's
// rise, climbing inland at `gradient`, never above 2 m under the stage's ground. Returns -1 for a step under 1.
int land_water_table(int ny, int nx, double dx, const double* H, const double* area, double stage_rise, double gradient,
                     int step, double* out) {
    if (step < 1) return -1;
    const int64_t cny = (int64_t(ny) + step - 1) / step, cnx = (int64_t(nx) + step - 1) / step;
    std::vector<uint8_t> rows(ny, 0);
    for (int64_t r = 0; r < ny; r += step) rows[r] = 1;
    Nearest f;
    nearest_river(ny, nx, area, f, &rows);
    for (int64_t i = 0; i < cny; ++i)
        for (int64_t j = 0; j < cnx; ++j) {
            const int64_t r = i * step, c = j * step, k = r * nx + c;
            const double hn = f.ground(H, r, c), d = f.dist(r, c);
            double wt = hn + stage_rise;
            double climb = gradient * d;
            climb = climb * dx;
            wt = wt + climb;
            const double ground = stage_rise <= 0 ? H[k] : past_cell(H[k], hn, d, stage_rise, dx);
            out[i * cnx + j] = np_minimum(wt, ground - 2.0);
        }
    return 0;
}

// ndimage.zoom(coarse, (ny / cny, nx / cnx), order=1)[:ny, :nx] (ny x nx), as land.sinks brings the water table back
// onto the cells. Returns -1 when the zoomed grid would not cover ny x nx.
int land_zoom_linear(int cny, int cnx, const double* coarse, int ny, int nx, double* out) {
    Zoom z;
    if (!z.init(cny, cnx, coarse, ny, nx)) return -1;
    for (int64_t r = 0; r < ny; ++r)
        for (int64_t c = 0; c < nx; ++c) out[r * nx + c] = z.at(r, c);
    return 0;
}

// land.d8 (ny x nx receivers, flat indices).
void land_d8(int ny, int nx, const double* Z, int64_t* rec) { d8(ny, nx, Z, rec); }

// ndimage.label(mask) (4-connected): the labels (ny x nx); returns their count.
int land_label4(int ny, int nx, const uint8_t* mask, int32_t* lab) { return int(label4(ny, nx, mask, lab)); }

// land.sinks' candidates before its choice (flat cell, kind), in its order. Writes at most `cap`; returns how many there
// are (-1: the water table's grid cannot cover the site).
int64_t land_sink_candidates(int ny, int nx, const double* H, const double* filled, const double* area, int cny, int cnx,
                             const double* wt_coarse, double top, double base, int n_hz, const double* hz,
                             double min_km2, double min_above_wt, int64_t cap, int64_t* out_j, int32_t* out_kind) {
    Zoom wt;
    if (!wt.init(cny, cnx, wt_coarse, ny, nx)) return -1;
    const SinkInputs s{ny, nx, H, filled, area, top, base, n_hz, hz, min_km2, min_above_wt};
    const std::vector<Cand> cand = sink_candidates(s, wt);
    for (int64_t i = 0; i < int64_t(cand.size()) && i < cap; ++i) {
        out_j[i] = cand[i].j;
        out_kind[i] = cand[i].kind;
    }
    return int64_t(cand.size());
}

// land.sinks: rows of (x, y, z, km2) and (kind, row, col), kind 0 contact, 1 horizon, 2 hollow, 3 head. Writes at most
// `cap`; returns how many there are (-1: the water table's grid cannot cover the site).
int64_t land_sinks(int ny, int nx, double dx, const double* H, const double* filled, const double* area, int cny, int cnx,
                   const double* wt_coarse, double top, double base, int n_hz, const double* hz, double min_km2,
                   double min_above_wt, int64_t limit, int64_t cap, double* out_f, int32_t* out_i) {
    Zoom wt;
    if (!wt.init(cny, cnx, wt_coarse, ny, nx)) return -1;
    const SinkInputs s{ny, nx, H, filled, area, top, base, n_hz, hz, min_km2, min_above_wt};
    const std::vector<Sink> kept = choose_sinks(s, sink_candidates(s, wt), dx, limit);
    for (int64_t i = 0; i < int64_t(kept.size()) && i < cap; ++i) {
        const Sink& k = kept[i];
        out_f[4 * i] = k.x;
        out_f[4 * i + 1] = k.y;
        out_f[4 * i + 2] = k.z;
        out_f[4 * i + 3] = k.km2;
        out_i[3 * i] = k.kind;
        out_i[3 * i + 1] = int32_t(k.r);
        out_i[3 * i + 2] = int32_t(k.c);
    }
    return int64_t(kept.size());
}

// land.springs: rows of (x, y, z) and (row, col). The river's cells upstream first (by catchment), rolled by an offset so
// each stage starts its spacing at its own place: `offset` when it is >= 0, else drawn from caves_rng.h seeded by `seed`
// (has_seed) or int(7 rise + 11), in [0, max(cells / 3, 1)), as land.py draws it from numpy's default_rng; the offset
// used goes to *used_offset (-1: none). A limit under 0 cuts as Python's [:limit]. Writes at most `cap`; returns how
// many there are.
int64_t land_springs(int ny, int nx, double dx, const double* H, const double* area, double stage_rise, double spacing,
                     int64_t limit, int has_seed, int64_t seed, int64_t offset, int64_t cap, double* out_xyz,
                     int32_t* out_rc, int64_t* used_offset) {
    const int64_t n = int64_t(ny) * nx;
    std::vector<int64_t> riv;
    for (int64_t k = 0; k < n; ++k)
        if (area[k] >= RIVER_KM2) riv.push_back(k);
    const int64_t m = int64_t(riv.size());
    std::vector<int64_t> order(m);
    std::iota(order.begin(), order.end(), int64_t(0));
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return area[riv[a]] < area[riv[b]]; });
    int64_t shift = -1;
    if (has_seed || stage_rise > 0) {
        if (offset >= 0) {
            shift = offset;
        } else {
            const double v = stage_rise * 7.0 + 11.0;
            const int64_t s = has_seed ? seed : (std::isfinite(v) ? int64_t(v) : 0);
            caves::Rng rng{uint64_t(s)};
            shift = int64_t(rng.below(uint64_t(std::max<int64_t>(m / 3, 1))));
        }
        if (m > 0) {   // np.roll: the cell at i moves to (i + shift) % m
            std::vector<int64_t> rolled(m);
            for (int64_t i = 0; i < m; ++i) rolled[(i + shift) % m] = order[i];
            order.swap(rolled);
        }
    }
    if (used_offset) *used_offset = shift;
    std::vector<Pick> picked;
    // over today's river nothing re-sorts the picks, so the first `limit` are the answer
    const bool early = stage_rise > 0 && limit >= 0;
    constexpr int64_t W = 40;
    for (int64_t t = 0; t < m; ++t) {
        if (early && int64_t(picked.size()) >= limit) break;
        const int64_t k = riv[order[t]];
        const int64_t r = k / nx, c = k % nx;
        const double x = (double(c) + 0.5) * dx, y = (double(r) + 0.5) * dx;
        bool near = false;
        for (const Pick& p : picked) {
            const double ex = x - p.x, ey = y - p.y;
            if (std::sqrt(ex * ex + ey * ey) < spacing) {
                near = true;
                break;
            }
        }
        if (near) continue;
        const double level = H[k] + stage_rise;
        if (stage_rise <= 0) {
            picked.push_back({x, y, H[k] - 1.0, r, c});
            continue;
        }
        // the valley wall's cell nearest the river where the ground stands at the stage's level (within 2 m)
        const int64_t r0 = std::max<int64_t>(0, r - W), r1 = std::min<int64_t>(ny, r + W + 1);
        const int64_t c0 = std::max<int64_t>(0, c - W), c1 = std::min<int64_t>(nx, c + W + 1);
        int64_t best = std::numeric_limits<int64_t>::max(), R = -1, C = -1;
        for (int64_t rr = r0; rr < r1; ++rr)
            for (int64_t cc = c0; cc < c1; ++cc) {
                if (!(std::fabs(H[rr * nx + cc] - level) < 2.0)) continue;
                const int64_t d2 = (rr - r) * (rr - r) + (cc - c) * (cc - c);
                if (d2 < best) {
                    best = d2;
                    R = rr;
                    C = cc;
                }
            }
        if (R < 0) continue;
        picked.push_back({(double(C) + 0.5) * dx, (double(R) + 0.5) * dx, level - 2.0, R, C});
    }
    if (stage_rise <= 0)   // today's springs: the biggest river first
        std::stable_sort(picked.begin(), picked.end(), [&](const Pick& p, const Pick& q) {
            return -area[p.r * nx + p.c] < -area[q.r * nx + q.c];
        });
    const int64_t total = int64_t(picked.size());
    const int64_t keep = limit >= 0 ? std::min(total, limit) : std::max<int64_t>(total + limit, 0);
    for (int64_t i = 0; i < keep && i < cap; ++i) {
        const Pick& p = picked[i];
        out_xyz[3 * i] = p.x;
        out_xyz[3 * i + 1] = p.y;
        out_xyz[3 * i + 2] = p.z;
        out_rc[2 * i] = int32_t(p.r);
        out_rc[2 * i + 1] = int32_t(p.c);
    }
    return keep;
}

// A site whose base level lies outside it (an alpine plateau drained by a valley beyond its edge: no cell of the site
// drains 5 km2, so it has no river of its own): the water table climbs from the outlet (ox, oy, oz) at `gradient`, a
// stage's `stage_rise` over it, never above 2 m under the ground. Every `step`-th cell, as land_water_table.
int land_water_table_outlet(int ny, int nx, double dx, const double* H, double ox, double oy, double oz,
                            double stage_rise, double gradient, int step, double* out) {
    if (step < 1) return -1;
    const int64_t cny = (int64_t(ny) + step - 1) / step, cnx = (int64_t(nx) + step - 1) / step;
    for (int64_t i = 0; i < cny; ++i)
        for (int64_t j = 0; j < cnx; ++j) {
            const int64_t r = i * step, c = j * step;
            const double ex = (double(c) + 0.5) * dx - ox, ey = (double(r) + 0.5) * dx - oy;
            const double wt = oz + stage_rise + gradient * std::sqrt(ex * ex + ey * ey);
            out[i * cnx + j] = np_minimum(wt, H[r * nx + c] - 2.0);
        }
    return 0;
}

// Its springs: where the stage's water reaches the site's edge on its way to the outlet: edge cells nearest the outlet
// first, `spacing` apart, those within `reach` metres of the nearest; each at its water table (2 m under the ground where
// the water table meets it: a spring at the foot of the plateau). Returns how many (at most `limit` and `cap`).
int64_t land_springs_outlet(int ny, int nx, double dx, const double* H, double ox, double oy, double oz,
                            double stage_rise, double gradient, double spacing, double reach, int64_t limit, int64_t cap,
                            double* out_xyz, int32_t* out_rc) {
    std::vector<std::pair<double, int64_t>> edge;
    for (int64_t r = 0; r < ny; ++r)
        for (int64_t c = 0; c < nx; ++c) {
            if (r != 0 && r != ny - 1 && c != 0 && c != nx - 1) continue;
            const double ex = (double(c) + 0.5) * dx - ox, ey = (double(r) + 0.5) * dx - oy;
            edge.push_back({std::sqrt(ex * ex + ey * ey), r * nx + c});
        }
    std::stable_sort(edge.begin(), edge.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<Pick> picked;
    for (const auto& e : edge) {
        if (int64_t(picked.size()) >= limit || e.first > edge[0].first + reach) break;
        const int64_t r = e.second / nx, c = e.second % nx;
        const double x = (double(c) + 0.5) * dx, y = (double(r) + 0.5) * dx;
        bool near = false;
        for (const Pick& p : picked) {
            const double qx = x - p.x, qy = y - p.y;
            if (std::sqrt(qx * qx + qy * qy) < spacing) { near = true; break; }
        }
        if (near) continue;
        const double wt = np_minimum(oz + stage_rise + gradient * e.first, H[e.second] - 2.0);
        picked.push_back({x, y, wt, r, c});
    }
    const int64_t keep = std::min<int64_t>(int64_t(picked.size()), cap);
    for (int64_t i = 0; i < keep; ++i) {
        out_xyz[3 * i] = picked[i].x; out_xyz[3 * i + 1] = picked[i].y; out_xyz[3 * i + 2] = picked[i].z;
        out_rc[2 * i] = int32_t(picked[i].r); out_rc[2 * i + 1] = int32_t(picked[i].c);
    }
    return int64_t(picked.size());
}

}  // extern "C"
