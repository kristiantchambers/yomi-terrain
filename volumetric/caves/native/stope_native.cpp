// Giant chambers grown, not drawn (the owner, 27 Oct: "it needs to be generated", "so that it actually feels like a
// cave and not just some room you carved out"). At a chamber's site (giants.sites: the biggest trunks under the most
// rock), on a voxel grid of the passages' void:
// 1. the floodwater phase: each passage's walls dissolve back sideways by its share of the province's widening E, by
//    the river's size (E x clip(W / 20 m, 0, 1.5)), layer by layer (the roof stays where it was);
// 2. breakdown, pass after pass up the layers: a bed breaks at its supports, so over each open stretch wider than the
//    bed's critical span L = sqrt(sigma_t t / (0.75 rho g)) the whole span falls, but for the cantilever each joint
//    block of that bed keeps (0-1 of L_c = sqrt(sigma_t t / (3 rho g)), by a hash of the block and the bed): stepped,
//    overhanging, angular walls and corbelled domes; a bed strong enough for the span holds as a flat roof;
// 3. the fallen rock lands in its column bulked by `bulk`, slides at the angle of repose, the river clears its channel
//    and dissolves a share of the pile each pass, so the void climbs until a bed holds, the pile chokes it, or it
//    comes within `cover` of the ground.
// Prototyped in numpy (the advisor's go/no-go: without the floodwater phase nothing falls over a 16 m trunk; with it
// a hall 75 m wide and 120 m tall). Deterministic (integer hashes); standard library only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <atomic>
#include <chrono>
#include <thread>
#include <unordered_map>
#include <vector>

#include "caves_noise.h"
#include "caves_scipy.h"

using namespace caves;

namespace {

const double BIG = 1e30;   // (a large finite value; post_native.cpp's INF, an infinity, sits beside it in yomi_cavegen.cpp)

// Cap worker threads strictly at <= 6 (half the machine by default, or YOMI_MAX_THREADS clamped to [1, 6])
// so macOS WindowServer/Metal stays cool and never hits thermal/memory overload.
inline int stope_max_threads() {
    if (const char* env = std::getenv("YOMI_MAX_THREADS")) {
        int v = std::atoi(env);
        if (v >= 1) return std::min(6, v);
    }
    unsigned n = std::thread::hardware_concurrency();
    if (n == 0) return 4;
    return int(std::min(6u, std::max(1u, n / 2u)));
}

// f(i) for i in [0, n) on the machine's cores; each i writes only its own part of the output, so the result is the
// same whatever the threads' order.
template <class F> void parallel_for(int n, F f) {
    int T = std::min(stope_max_threads(), n);
    if (T <= 1) { for (int i = 0; i < n; ++i) f(i); return; }
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < T; ++t) th.emplace_back([&] { for (int i; (i = next++) < n;) f(i); });
    for (auto& x : th) x.join();
}

// Felzenszwalb and Huttenlocher's 1D squared distance transform with the nearest site's index: f[q] the cost at q
// (0 at a site, BIG elsewhere, or a previous pass's squared distances), out d[q] and the site k minimising
// f[k] + (q - k)^2.
void dt1(const double* f, int n, double* d, int* arg, std::vector<int>& v, std::vector<double>& z) {
    v.resize(n); z.resize(n + 1);
    int k = -1;
    for (int q = 0; q < n; ++q) {
        if (f[q] >= BIG) continue;
        if (k < 0) { k = 0; v[0] = q; z[0] = -BIG; z[1] = BIG; continue; }
        double s;
        while (true) {
            int p = v[k];
            s = ((f[q] + double(q) * q) - (f[p] + double(p) * p)) / (2.0 * q - 2.0 * p);
            if (s <= z[k] && k > 0) { --k; continue; }
            if (s <= z[k]) { k = -1; break; }
            break;
        }
        if (k < 0) { k = 0; v[0] = q; z[0] = -BIG; z[1] = BIG; continue; }
        ++k; v[k] = q; z[k] = s; z[k + 1] = BIG;
    }
    if (k < 0) { for (int q = 0; q < n; ++q) { d[q] = BIG; arg[q] = -1; } return; }
    int j = 0;
    for (int q = 0; q < n; ++q) {
        while (z[j + 1] < q) ++j;
        d[q] = double(q - v[j]) * (q - v[j]) + f[v[j]];
        arg[q] = v[j];
    }
}

// 2D squared EDT of an nx x ny grid (row-major, i * ny + j) to the nearest `site` cell, and that cell's index.
void edt2(int nx, int ny, const std::vector<uint8_t>& site, std::vector<double>& d2, std::vector<int>& near) {
    // (rows, then columns: each line on its own, so on all cores when the grid is large; the collapse ran a few
    // hundred of these a hall)
    std::vector<double> g(size_t(nx) * ny);
    std::vector<int> gj(size_t(nx) * ny);
    d2.assign(size_t(nx) * ny, BIG); near.assign(size_t(nx) * ny, -1);
    auto rows = [&](int i0, int i1) {
        std::vector<double> f(ny), d(ny), z; std::vector<int> arg(ny), v;
        for (int i = i0; i < i1; ++i) {
            for (int j = 0; j < ny; ++j) f[j] = site[size_t(i) * ny + j] ? 0.0 : BIG;
            dt1(f.data(), ny, d.data(), arg.data(), v, z);
            for (int j = 0; j < ny; ++j) { g[size_t(i) * ny + j] = d[j]; gj[size_t(i) * ny + j] = arg[j]; }
        }
    };
    auto cols = [&](int j0, int j1) {
        std::vector<double> f(nx), d(nx), z; std::vector<int> arg(nx), v;
        for (int j = j0; j < j1; ++j) {
            for (int i = 0; i < nx; ++i) f[i] = g[size_t(i) * ny + j];
            dt1(f.data(), nx, d.data(), arg.data(), v, z);
            for (int i = 0; i < nx; ++i) {
                if (arg[i] < 0 || d[i] >= BIG) continue;
                d2[size_t(i) * ny + j] = d[i];
                near[size_t(i) * ny + j] = arg[i] * ny + gj[size_t(arg[i]) * ny + j];
            }
        }
    };
    if (size_t(nx) * ny < 40000) { rows(0, nx); cols(0, ny); return; }
    const int B = 16;
    parallel_for((nx + B - 1) / B, [&](int b) { rows(b * B, std::min(nx, b * B + B)); });
    parallel_for((ny + B - 1) / B, [&](int b) { cols(b * B, std::min(ny, b * B + B)); });
}

// 4-connected labels of a mask (0: none); returns the count.
int label4(int nx, int ny, const std::vector<uint8_t>& m, std::vector<int>& lab) {
    lab.assign(size_t(nx) * ny, 0);
    std::vector<int> stack;
    int n = 0;
    for (int s = 0; s < nx * ny; ++s) {
        if (!m[s] || lab[s]) continue;
        lab[s] = ++n; stack.assign(1, s);
        while (!stack.empty()) {
            int c = stack.back(); stack.pop_back();
            int i = c / ny, j = c % ny;
            const int nb[4][2] = {{i - 1, j}, {i + 1, j}, {i, j - 1}, {i, j + 1}};
            for (auto& q : nb) {
                if (q[0] < 0 || q[0] >= nx || q[1] < 0 || q[1] >= ny) continue;
                int t = q[0] * ny + q[1];
                if (m[t] && !lab[t]) { lab[t] = n; stack.push_back(t); }
            }
        }
    }
    return n;
}

double hash01(int64_t a, int64_t b, int64_t c, uint64_t seed) { return 0.5 + 0.5 * hash3(a, b, c, seed); }


// edt2 and label4 over the rectangle [i0, i1] x [j0, j1] of an nx x ny mask: the open cells' squared distances to the
// nearest cell not open (cells outside the rectangle count as not open) and their 4-connected labels, written back
// at full-grid indices (the rest left alone). (The hall's open plan is a small part of the grid: on the whole grid,
// these took most of a chamber's time.)
void edt_label_rect(int /*nx*/, int ny, const std::vector<uint8_t>& m, int i0, int i1, int j0, int j1,
                    std::vector<double>& d2, std::vector<int>& lab, int& nl) {
    int bx = i1 - i0 + 1, by = j1 - j0 + 1;
    std::vector<uint8_t> sm(size_t(bx) * by), sup(size_t(bx) * by);
    for (int i = 0; i < bx; ++i) for (int j = 0; j < by; ++j) {
        uint8_t v = m[size_t(i + i0) * ny + (j + j0)];
        sm[size_t(i) * by + j] = v; sup[size_t(i) * by + j] = !v;
    }
    std::vector<double> sd2; std::vector<int> snear, slab;
    edt2(bx, by, sup, sd2, snear);
    nl = label4(bx, by, sm, slab);
    for (int i = 0; i < bx; ++i) for (int j = 0; j < by; ++j) {
        size_t c = size_t(i + i0) * ny + (j + j0), q = size_t(i) * by + j;
        d2[c] = sd2[q]; lab[c] = slab[q];
    }
}

// The pile slides at its angle of repose over the columns that have a floor (act: their indices, ascending), the
// river clearing its channel, until nothing moves (Jacobi steps in a fixed order: the same on every machine).
void settle(int nx, int ny, const std::vector<double>& floor0, std::vector<double>& deb, const uint8_t* river,
            double slope, int iters, const std::vector<int>& act, std::vector<double>& d) {
    for (int it = 0; it < iters; ++it) {
        double moved = 0.0;
        for (int c : act) d[c] = 0.0;
        for (int c : act) {
            if (deb[c] <= 0) continue;
            int i = c / ny, j = c % ny;
            double tc = floor0[c] + deb[c], give = 0.0, ex[4] = {0, 0, 0, 0};
            int tq[4] = {-1, -1, -1, -1};
            const int nb[4][2] = {{i - 1, j}, {i + 1, j}, {i, j - 1}, {i, j + 1}};
            for (int q = 0; q < 4; ++q) {
                int a = nb[q][0], b = nb[q][1];
                if (a < 0 || a >= nx || b < 0 || b >= ny) continue;
                int t = a * ny + b;
                if (floor0[t] >= BIG) continue;
                double e = (tc - (floor0[t] + deb[t])) - slope;
                if (e > 0) { ex[q] = 0.2 * e; give += ex[q]; tq[q] = t; }
            }
            if (give <= 0) continue;
            double sc = std::min(1.0, deb[c] / give);
            for (int q = 0; q < 4; ++q) if (tq[q] >= 0) { d[tq[q]] += sc * ex[q]; d[c] -= sc * ex[q]; moved += sc * ex[q]; }
        }
        for (int c : act) deb[c] += d[c];
        for (int c : act) if (river[c]) deb[c] = 0.0;
        if (moved < 1e-3) break;
    }
}

}  // namespace

extern "C" {

struct StopeParams {
    double h, ox, oy, oz;            // the voxel and the grid's origin (the first voxel's centre)
    double bulk, repose_deg;         // the fallen rock's bulking and its angle of repose
    double sigma_hard, sigma_soft, rho_g;
    double joint_spacing, remove, cover;   // the major joints' spacing; the pile's share dissolved a pass; the roof's
                                           // least cover under the ground
    double sx, sy, sr;               // the site: the floodwater ponds round it, its widening falling off as
                                     // exp(-(d / sr)^2) along the trunk (backed up behind a constriction)
    double jn[4];                    // the joint sets' plan normals (x, y each)
    int n_joints, max_passes;
    uint64_t seed;
    // massive beds (a province's knob, realism exaggerated): up to twelve (z0, z1, strength) bands that break as one unit
    // of their whole thickness at their own strength; a hall's breakdown stops under one and the hall widens under
    // its held roof, a hall a city could stand in, not a pit stoping to the sky
    double mz0[12], mz1[12], msig[12];
    int n_massive;
};

// The passages' void on the grid (voxel (i, j, k) at index (i * ny + j) * nz + k, numpy's C order of (nx, ny, nz)):
// each segment (A to B, its section W wide and H tall over its floor FL * H, as carve.segments makes them) as a tube
// with upright walls; Wv the widest passage covering each void voxel (for the floodwater phase).
void stope_seed(const StopeParams* P, int nx, int ny, int nz, int n_seg, const double* A, const double* B,
                const double* W, const double* H, const double* FL, uint8_t* vox, float* Wv) {
    const double h = P->h;
    for (int s = 0; s < n_seg; ++s) {
        const double* a = A + 3 * s; const double* b = B + 3 * s;
        double r = 0.5 * W[s];
        double lo[3] = {std::min(a[0], b[0]) - r, std::min(a[1], b[1]) - r, std::min(a[2], b[2]) - 0.3 + FL[s] * H[s]};
        double hi[3] = {std::max(a[0], b[0]) + r, std::max(a[1], b[1]) + r, std::max(a[2], b[2]) - 0.3 + H[s]};
        int i0 = std::max(0, int(std::floor((lo[0] - P->ox) / h))), i1 = std::min(nx - 1, int(std::ceil((hi[0] - P->ox) / h)));
        int j0 = std::max(0, int(std::floor((lo[1] - P->oy) / h))), j1 = std::min(ny - 1, int(std::ceil((hi[1] - P->oy) / h)));
        int k0 = std::max(0, int(std::floor((lo[2] - P->oz) / h))), k1 = std::min(nz - 1, int(std::ceil((hi[2] - P->oz) / h)));
        double dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy;
        // (the floodwater ponds along the trunks, behind their constrictions, not up the shafts: a steep segment's void
        // is seeded but takes no widening, or a shaft through the site widened into a tower 160 m wide and 500 m tall)
        const bool level = std::fabs(b[2] - a[2]) <= 0.6 * std::sqrt(L2) + 1e-9;
        for (int i = i0; i <= i1; ++i) for (int j = j0; j <= j1; ++j) {
            double x = P->ox + i * h - a[0], y = P->oy + j * h - a[1];
            double t = L2 > 1e-12 ? std::min(std::max((x * dx + y * dy) / L2, 0.0), 1.0) : 0.0;
            double px = x - t * dx, py = y - t * dy;
            double q2 = (px * px + py * py) / (r * r);
            if (q2 > 1.0) continue;
            double zf = a[2] + t * (b[2] - a[2]) - 0.3;
            // (an elliptical section over the floor's sediment, as the carve's tubes are: upright box sections left
            // rectangular windows where the passages met a hall)
            double half = 0.5 * H[s] * std::sqrt(std::max(1.0 - q2, 0.0)), zc = zf + 0.5 * H[s];
            double z0 = std::max(zf + FL[s] * H[s], zc - half), z1 = zc + half;
            for (int k = k0; k <= k1; ++k) {
                double zz = P->oz + k * h;
                if (zz < z0 || zz > z1) continue;
                size_t q = (size_t(i) * ny + j) * nz + k;
                vox[q] = 1; if (level) Wv[q] = std::max(Wv[q], float(W[s]));
            }
        }
    }
}

// The chamber grown on the seed void (in place: on return vox is the open void over the pile). ground: the ground's
// height over each column (nx * ny); river: today's river's columns (its channel kept clear); partings (np) and hard
// (np + 1) the beds; rock_top the limestone's top (the insoluble cap above it holds as one massive bed). floor_out:
// the pile's top over each column (-1e30 where the column has no void). stats: voxels fallen, passes, columns that
// reached the cover.
void stope_grow(const StopeParams* P, int nx, int ny, int nz, uint8_t* vox, const float* Wv, double E,
                const double* ground, const uint8_t* river, int np, const double* partings, const uint8_t* hard,
                int nhz, const double* horizons, double rock_top, float* floor_out, float* floor0_out, int32_t* stats) {
    const double h = P->h;
    const size_t N2 = size_t(nx) * ny;
    // the mechanical units: the beds (0.7-2.4 m) bonded into packages that break as one, 6-15 m thick, parted at the
    // inception horizons (their weak shale partings) or where a package is thick enough; each unit's strength the
    // thickness-weighted mean of its beds' (every bed alone broke the domes shut within 30 m)
    std::vector<double> u_lo, u_hi, u_sig;
    {
        double lo = partings[0] - 2.0, acc = 0.0, wsig = 0.0;
        int unit = 0;
        double target = 6.0 + 9.0 * hash01(unit, 0, 41, P->seed);
        for (int b = 0; b < np; ++b) {
            double z0 = b > 0 ? partings[b - 1] : lo, z1 = partings[b], t = z1 - z0;
            acc += t; wsig += t * (hard[b] ? P->sigma_hard : P->sigma_soft);
            bool horizon = false;
            for (int q = 0; q < nhz; ++q) horizon |= std::fabs(horizons[q] - z1) < 0.6;
            if (acc >= target || horizon || b == np - 1) {
                u_lo.push_back(u_lo.empty() ? lo : u_hi.back()); u_hi.push_back(z1); u_sig.push_back(wsig / std::max(acc, 1e-6));
                acc = 0.0; wsig = 0.0; ++unit; target = 6.0 + 9.0 * hash01(unit, 0, 41, P->seed);
            }
        }
    }
    const int nu = int(u_hi.size());
    // each layer's unit: its critical span and cantilever (no more than a joint block: a span breaks at its supports,
    // leaving only what a joint short of the wall holds out)
    std::vector<double> d_span(nz), L_cant(nz); std::vector<int> bed(nz);
    for (int k = 0; k < nz; ++k) {
        double zz = P->oz + k * h;
        int u = int(std::upper_bound(u_hi.begin(), u_hi.end(), zz) - u_hi.begin());
        double t, sig;
        if (zz > rock_top || u >= nu) {   // (the cap: sandstone units of ~12 m, strong; not one bed that never broke,
            u = nu + 1 + int((zz - rock_top) / 12.0);   // a flat lid over every hall that reached it)
            t = 12.0; sig = 1.3 * P->sigma_hard;
        }
        else { t = std::max(u_hi[u] - u_lo[u], 0.3); sig = u_sig[u]; }
        for (int q = 0; q < std::min(P->n_massive, 12); ++q)
            if (zz >= P->mz0[q] && zz < P->mz1[q]) { u = 1000000 + q; t = P->mz1[q] - P->mz0[q]; sig = P->msig[q]; }
        d_span[k] = std::sqrt(sig * t / (0.75 * P->rho_g));
        L_cant[k] = std::min(std::sqrt(sig * t / (3.0 * P->rho_g)), P->joint_spacing);
        bed[k] = u;
    }
    // the joint blocks of each column (a hash places each major joint plane), for the cantilevers
    std::vector<int64_t> blk0(N2, 0), blk1(N2, 0);
    for (int i = 0; i < nx; ++i) for (int j = 0; j < ny; ++j) {
        double x = P->ox + i * h, y = P->oy + j * h;
        for (int s = 0; s < std::min(P->n_joints, 2); ++s) {
            // (each plane wavy, +-6 m at ~120 m, and the planes unevenly spaced: two straight even sets cut the hall's
            // walls into a grid of square prisms)
            double t = x * P->jn[2 * s] + y * P->jn[2 * s + 1] + 6.0 * fbm2(x, y, 120.0, P->seed + 61 + s, 2);
            int64_t i0 = int64_t(std::floor(t / P->joint_spacing));
            auto plane = [&](int64_t m) { return (m + 0.45 * hash3(m, s, 17, P->seed)) * P->joint_spacing; };
            int64_t b = i0;
            if (t < plane(i0)) b = i0 - 1; else if (t >= plane(i0 + 1)) b = i0 + 1;
            (s == 0 ? blk0 : blk1)[size_t(i) * ny + j] = b;
        }
    }
    // the limit: `cover` under the ground, thicker or thinner by up to 45 % over ~60 m (where the cover's beds hold);
    // nothing above it falls. (One cover everywhere under a flat plateau was a flat plane: a hall that reached it had a
    // ruled lid; now its roof stops at different units across it, in terraces)
    std::vector<int> ktop(N2);
    for (size_t c = 0; c < N2; ++c) {
        double xw = P->ox + double(c / ny) * h, yw = P->oy + double(c % ny) * h;
        double cv = P->cover * (1.0 + 0.45 * clamp(fbm2(xw, yw, 60.0, P->seed + 5113, 3), -1.0, 1.0));
        ktop[c] = int(std::floor((ground[c] - cv - P->oz) / h));
    }
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return int32_t(std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count()); };
    auto t_start = now();
    // 1. the floodwater phase, layer by layer
    std::vector<uint8_t> m(N2); std::vector<double> d2; std::vector<int> near;
    if (E > 0) {
        // (the layers are independent: all cores; each over its void's box grown by the greatest reach)
        const int pad = int(std::ceil(1.5 * E / h)) + 1;
        parallel_for(nz, [&](int k) {
            int i0 = nx, i1 = -1, j0 = ny, j1 = -1;
            for (int i = 0; i < nx; ++i) for (int j = 0; j < ny; ++j)
                if (vox[(size_t(i) * ny + j) * nz + k]) { i0 = std::min(i0, i); i1 = std::max(i1, i); j0 = std::min(j0, j); j1 = std::max(j1, j); }
            if (i1 < 0) return;
            i0 = std::max(0, i0 - pad); i1 = std::min(nx - 1, i1 + pad); j0 = std::max(0, j0 - pad); j1 = std::min(ny - 1, j1 + pad);
            int bx = i1 - i0 + 1, by = j1 - j0 + 1;
            std::vector<uint8_t> lm(size_t(bx) * by);
            for (int i = 0; i < bx; ++i) for (int j = 0; j < by; ++j) lm[size_t(i) * by + j] = vox[(size_t(i + i0) * ny + j + j0) * nz + k];
            std::vector<double> ld2; std::vector<int> lnear;
            edt2(bx, by, lm, ld2, lnear);
            std::vector<size_t> grow;
            for (int i = 0; i < bx; ++i) for (int j = 0; j < by; ++j) {
                size_t q = size_t(i) * by + j, c = size_t(i + i0) * ny + (j + j0);
                if (lm[q] || lnear[q] < 0 || k > ktop[c]) continue;
                int ni = lnear[q] / by + i0, nj = lnear[q] % by + j0;
                double ddx = P->ox + (c / ny) * h - P->sx, ddy = P->oy + (c % ny) * h - P->sy;
                double fall = P->sr > 0 ? std::exp(-(ddx * ddx + ddy * ddy) / (P->sr * P->sr)) : 1.0;
                double reach = E * fall * std::min(std::max(double(Wv[(size_t(ni) * ny + nj) * nz + k]) / 20.0, 0.0), 1.5);
                if (std::sqrt(ld2[q]) * h <= reach) grow.push_back(c);
            }
            for (size_t c : grow) vox[c * nz + k] = 1;
        });
    }
    auto t_flood = now();
    // the floor under each column: the base of its run of void at the trunk's level, or the first run over it (a
    // passage on a lower level under the hall is not its floor: the pile filled it and cut today's river off); the pile
    // on it. (The base of the column's highest run was the rule: on three levels the same; on nine, every column's
    // floor lay on a passage hundreds of metres over the trunk and the hall grown at the trunk was buried as pile.)
    // The trunk's layer: the grid starts 24 m under it (chambers.grow).
    const int ks = int(std::lround(24.0 / h));
    std::vector<double> floor0(N2, BIG), deb(N2, 0.0);
    for (size_t c = 0; c < N2; ++c) {
        int fb = -1, top_b = -1;
        for (int k = 0; k < nz; ++k) {
            if (!vox[c * nz + k] || (k > 0 && vox[c * nz + k - 1])) continue;   // (k: the base of a run)
            int t = k; while (t + 1 < nz && vox[c * nz + t + 1]) ++t;
            top_b = k;
            if (fb < 0 && t >= ks - 2) fb = k;
        }
        if (top_b < 0) continue;
        floor0[c] = P->oz + ((fb >= 0 ? fb : top_b) - 0.5) * h;
    }
    std::vector<int> act;   // (the columns with a floor: the pile settles over these alone)
    for (size_t c = 0; c < N2; ++c) if (floor0[c] < BIG) act.push_back(int(c));
    std::vector<double> dsc(N2, 0.0);
    // 2-3. breakdown and the pile, pass after pass
    int64_t fell = 0; int pass = 0;
    std::vector<int> lab; std::vector<double> regmax;
    const double slope = std::tan(P->repose_deg * M_PI / 180.0) * h;
    // (a bed breaks as one: its footprint is decided over the open void under its lowest layer and holds for all its
    // layers; deciding layer by layer stepped a 5 m bed in two or three times at 2 m and once at 4 m)
    std::vector<int> foot_list, m_set;
    std::vector<double> foot_ex;   // (each footprint cell's distance past its break line)
    int k_unit = 0; double cot_unit = 0.5;
    std::fill(m.begin(), m.end(), 0);
    d2.assign(N2, 0.0); lab.assign(N2, 0);
    std::unordered_map<int, uint64_t> unit_sig;   // (each unit boundary's open plan, hashed, at the last pass)
    int32_t t_settle = 0;
    for (pass = 0; pass < P->max_passes; ++pass) {
        int64_t fresh = 0;
        for (int k = 1; k < nz; ++k) {
            if (bed[k] != bed[k - 1]) {   // a new bed: its footprint from the open void under it
                bool any = false;
                // (the unit breaks on a fracture leaning in at 58-75 degrees, its own in each unit: its footprint
                // narrows with height through it, so the units stack into an arch, not a ziggurat of upright steps)
                k_unit = k;
                cot_unit = 1.0 / std::tan((58.0 + 17.0 * hash01(int64_t(bed[k]), 0, 53, P->seed + 4441ULL)) * M_PI / 180.0);
                int i0 = nx, i1 = -1, j0 = ny, j1 = -1;
                uint64_t sig = 1469598103934665603ULL;
                double zz = P->oz + (k - 1) * h;
                // (only a column with a floor can be open: the open plan over those, not the whole grid)
                for (int c_ : m_set) m[c_] = 0;
                m_set.clear();
                for (int c_ : act) {
                    size_t c = size_t(c_);
                    if (!(vox[c * nz + k - 1] && zz > floor0[c] + deb[c])) continue;
                    m[c] = 1; m_set.push_back(c_);
                    {
                        any = true; int i = int(c / ny), j = int(c % ny);
                        i0 = std::min(i0, i); i1 = std::max(i1, i); j0 = std::min(j0, j); j1 = std::max(j1, j);
                        sig = (sig ^ uint64_t(c)) * 1099511628211ULL;
                    }
                }
                foot_list.clear(); foot_ex.clear();
                // (nothing changed under this unit since the last pass: it has nothing more to drop)
                auto seen = unit_sig.find(k);
                bool same = seen != unit_sig.end() && seen->second == sig;
                unit_sig[k] = sig;
                if (any && !same) {
                    // the distance of each open cell to the nearest support (a cell not open), each stretch's width,
                    // over the open plan's box and a cell round it (the rest of the grid is support)
                    i0 = std::max(0, i0 - 1); i1 = std::min(nx - 1, i1 + 1); j0 = std::max(0, j0 - 1); j1 = std::min(ny - 1, j1 + 1);
                    int nl = 0;
                    edt_label_rect(nx, ny, m, i0, i1, j0, j1, d2, lab, nl);
                    regmax.assign(nl + 1, 0.0);
                    for (int i = i0; i <= i1; ++i) for (int j = j0; j <= j1; ++j) {
                        size_t c = size_t(i) * ny + j;
                        if (lab[c]) regmax[lab[c]] = std::max(regmax[lab[c]], std::sqrt(d2[c]) * h);
                    }
                    for (int i = i0; i <= i1; ++i) for (int j = j0; j <= j1; ++j) {
                        size_t c = size_t(i) * ny + j;
                        if (!lab[c] || 2.0 * regmax[lab[c]] <= d_span[k]) continue;
                        // (the break line runs coherently along a wall, wandering in and out over ~50 m, its own
                        // course in each unit; a margin of its own in every joint block hung the vault with a
                        // checkerboard of prisms and loose fragments)
                        double xw = P->ox + double(c / ny) * h, yw = P->oy + double(c % ny) * h;
                        double u_ = smooth01(clamp(0.5 + 0.9 * fbm2(xw, yw, 50.0, P->seed + 7919ULL * uint64_t(bed[k] + 3), 2), 0.0, 1.0));
                        // (and the bed breaks over the middle of its span, its ledge reaching in by a share of the
                        // opening, 4-16 % a side: the void narrows unit by unit into a stepped arch; falling whole to
                        // the walls made a chimney with upright walls under a flat lid, a box)
                        double margin = L_cant[k] * u_ * u_ + (0.04 + 0.12 * u_) * regmax[lab[c]];
                        if (std::sqrt(d2[c]) * h > margin) { foot_list.push_back(int(c)); foot_ex.push_back(std::sqrt(d2[c]) * h - margin); }
                    }
                }
            }
            // (the unit's footprint, a list: scanning the whole grid at every layer for it was most of the collapse's
            // time)
            const double lean = (k - k_unit) * h * cot_unit;
            for (size_t q = 0; q < foot_list.size(); ++q) {
                size_t c = size_t(foot_list[q]);
                if (vox[c * nz + k] || k > ktop[c] || foot_ex[q] < lean) continue;
                vox[c * nz + k] = 1; deb[c] += P->bulk * h; ++fresh;
            }
        }
        fell += fresh;
        // the pile slides and the river clears its channel
        auto t_s0 = now();
        settle(nx, ny, floor0, deb, river, slope, int(240.0 / h), act, dsc);
        t_settle += ms(t_s0, now());
        for (size_t c = 0; c < N2; ++c) deb[c] *= (1.0 - P->remove);
        if (!fresh && pass >= 6) break;
    }
    auto t_break = now();
    // the breakthrough: where the roof has climbed to `cover` under the ground over a stretch wider than the cover can
    // span as one massive bed, the cover falls in: a collapse doline open to the sky (a tiankeng: Xiaozhai's is 662 m
    // deep), its walls upright but for what the joints hold out, its rock bulked onto the pile below
    int broke = 0;
    {
        std::fill(m.begin(), m.end(), 0);
        bool any = false;
        for (size_t c = 0; c < N2; ++c) {
            int k = ktop[c];
            if (k >= 1 && k < nz && vox[c * nz + k] && P->oz + k * h > floor0[c] + deb[c]) { m[c] = 1; any = true; }
        }
        if (any) {
            std::vector<uint8_t> sup(N2);
            for (size_t c = 0; c < N2; ++c) sup[c] = !m[c];
            edt2(nx, ny, sup, d2, near);
            int nl = label4(nx, ny, m, lab);
            regmax.assign(nl + 1, 0.0);
            for (size_t c = 0; c < N2; ++c) if (lab[c]) regmax[lab[c]] = std::max(regmax[lab[c]], std::sqrt(d2[c]) * h);
            // (the cover near the surface weathered and opened along its joints: as weak as a soft bed; as strong as a
            // hard one, no hall here was wide enough, and their roofs followed the ground 50 m under it)
            double span = std::sqrt(P->sigma_soft * P->cover / (0.75 * P->rho_g));
            for (size_t c = 0; c < N2; ++c) {
                if (!lab[c] || 2.0 * regmax[lab[c]] <= span) continue;
                double u_ = smooth01(clamp(0.5 + 0.9 * fbm2(P->ox + double(c / ny) * h, P->oy + double(c % ny) * h, 50.0, P->seed + 977, 2), 0.0, 1.0));
                if (std::sqrt(d2[c]) * h <= std::min(span / 4.0, P->joint_spacing) * u_ * u_) continue;
                int kg = std::min(nz - 1, int(std::floor((ground[c] - P->oz) / h)));
                for (int k = std::max(ktop[c], 0); k <= kg; ++k)
                    if (!vox[c * nz + k]) { vox[c * nz + k] = 1; deb[c] += P->bulk * h; }
                ++broke;
            }
            // (the cover's rock slides off the cone at its angle of repose)
            settle(nx, ny, floor0, deb, river, slope, int(240.0 / h), act, dsc);
        }
    }
    // thin fins fall: rock thinner than two voxels standing between open voids in a layer (a 2-4 m fin between two
    // halls does not stand; left, the walls' relief twisted them into wax)
    // (over the box of the columns with a floor, a cell round it: outside, every column is rock; the layers on all
    // cores, each reading and writing only its own)
    int fi0 = nx, fi1 = -1, fj0 = ny, fj1 = -1;
    for (int c_ : act) { int i = c_ / ny, j = c_ % ny; fi0 = std::min(fi0, i); fi1 = std::max(fi1, i); fj0 = std::min(fj0, j); fj1 = std::max(fj1, j); }
    if (fi1 >= 0) {
        fi0 = std::max(0, fi0 - 1); fi1 = std::min(nx - 1, fi1 + 1); fj0 = std::max(0, fj0 - 1); fj1 = std::min(ny - 1, fj1 + 1);
        const int bx = fi1 - fi0 + 1, by = fj1 - fj0 + 1;
        parallel_for(nz, [&](int k) {
            std::vector<uint8_t> rk(size_t(bx) * by), er(size_t(bx) * by);
            bool any = false;
            for (int i = 0; i < bx; ++i) for (int j = 0; j < by; ++j) {
                uint8_t r = !vox[(size_t(i + fi0) * ny + j + fj0) * nz + k];
                rk[size_t(i) * by + j] = r; any |= !r;
            }
            if (!any) return;
            for (int i = 0; i < bx; ++i) for (int j = 0; j < by; ++j) {   // erode the rock by a voxel
                size_t c = size_t(i) * by + j;
                er[c] = rk[c] && (i == 0 || rk[c - by]) && (i == bx - 1 || rk[c + by]) && (j == 0 || rk[c - 1]) && (j == by - 1 || rk[c + 1]);
            }
            for (int i = 0; i < bx; ++i) for (int j = 0; j < by; ++j) {   // dilate it back: what is not reached was a fin
                size_t c = size_t(i) * by + j, g = size_t(i + fi0) * ny + (j + fj0);
                if (!rk[c] || er[c]) continue;
                bool near = (i > 0 && er[c - by]) || (i < bx - 1 && er[c + by]) || (j > 0 && er[c - 1]) || (j < by - 1 && er[c + 1]);
                if (!near && k <= ktop[g] && floor0[g] < BIG) vox[g * nz + k] = 1;
            }
        });
    }
    // the open void over the pile
    int at_cover = 0;
    for (size_t c = 0; c < N2; ++c) {
        double top = floor0[c] + deb[c];
        floor_out[c] = floor0[c] >= BIG ? -1e30f : float(top);
        floor0_out[c] = floor0[c] >= BIG ? -1e30f : float(floor0[c]);
        bool reached = false;
        for (int k = 0; k < nz; ++k) {
            if (!vox[c * nz + k]) continue;
            if (P->oz + k * h <= top) vox[c * nz + k] = 0;
            else if (k >= ktop[c]) reached = true;
        }
        at_cover += reached;
    }
    stats[0] = int32_t(std::min<int64_t>(fell, INT32_MAX)); stats[1] = pass + 1; stats[2] = at_cover; stats[3] = broke;
    // (each stage's milliseconds: the floodwater, the breakdown passes, the breakthrough, fins and the open void)
    stats[4] = ms(t_start, t_flood); stats[5] = ms(t_flood, t_break); stats[6] = ms(t_break, now()); stats[7] = t_settle;
}

// The beds' broad waves under a chamber (+-5 m at ~250 m, 1.5 m at ~60 m): the simulation's units are level, and a hall
// roofed by one held level for 700 m like a building's ceiling; its grid is sampled through these.
double stope_wav(double x, double y, uint64_t seed) {
    return 5.0 * fbm2(x, y, 250.0, seed + 4243, 2) + 1.5 * fbm2(x, y, 60.0, seed + 4247, 2);
}
void stope_wave(int n, const double* xy, uint64_t seed, double* out) {
    for (int i = 0; i < n; ++i) out[i] = stope_wav(xy[2 * i], xy[2 * i + 1], seed);
}

// The void's signed distance on its grid (+ in rock, metres): exact squared distances to the nearest void and the
// nearest rock voxel, three separable passes each; then each column moved down by the beds' waves (stope_wav).
void stope_sdf(int nx, int ny, int nz, double h, const uint8_t* vox, float* sdf, double ox, double oy, uint64_t seed) {
    const size_t N = size_t(nx) * ny * nz;
    std::vector<double> dr(N), dv(N);
    for (size_t q = 0; q < N; ++q) { dr[q] = vox[q] ? 0.0 : BIG; dv[q] = vox[q] ? BIG : 0.0; }
    int nmax = std::max(nx, std::max(ny, nz));
    // (each pass's lines are independent: all cores, each worker its own buffers)
    for (std::vector<double>* g : {&dr, &dv}) {
        std::vector<double>& G = *g;
        parallel_for(nx, [&](int i) {                                        // along z
            std::vector<double> f(nmax), d(nmax), z; std::vector<int> arg(nmax), v;
            for (int j = 0; j < ny; ++j) {
                size_t base = (size_t(i) * ny + j) * nz;
                for (int k = 0; k < nz; ++k) f[k] = G[base + k];
                dt1(f.data(), nz, d.data(), arg.data(), v, z);
                for (int k = 0; k < nz; ++k) G[base + k] = d[k];
            }
        });
        parallel_for(nx, [&](int i) {                                        // along y
            std::vector<double> f(nmax), d(nmax), z; std::vector<int> arg(nmax), v;
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) f[j] = G[(size_t(i) * ny + j) * nz + k];
                dt1(f.data(), ny, d.data(), arg.data(), v, z);
                for (int j = 0; j < ny; ++j) G[(size_t(i) * ny + j) * nz + k] = d[j];
            }
        });
        parallel_for(ny, [&](int j) {                                        // along x
            std::vector<double> f(nmax), d(nmax), z; std::vector<int> arg(nmax), v;
            for (int k = 0; k < nz; ++k) {
                for (int i = 0; i < nx; ++i) f[i] = G[(size_t(i) * ny + j) * nz + k];
                dt1(f.data(), nx, d.data(), arg.data(), v, z);
                for (int i = 0; i < nx; ++i) G[(size_t(i) * ny + j) * nz + k] = d[i];
            }
        });
    }
    for (size_t q = 0; q < N; ++q) {
        double a = dr[q] >= BIG ? 1e4 : std::sqrt(dr[q]), b = dv[q] >= BIG ? 1e4 : std::sqrt(dv[q]);
        sdf[q] = float(vox[q] ? -(b - 0.5) * h : (a - 0.5) * h);
    }
    parallel_for(nx, [&](int i) {
      std::vector<float> col(nz);
      for (int j = 0; j < ny; ++j) {
        float* C = sdf + (size_t(i) * ny + j) * nz;
        double w = stope_wav(ox + i * h, oy + j * h, seed) / h;
        for (int k = 0; k < nz; ++k) {
            double f = std::min(std::max(k + w, 0.0), double(nz - 1));
            int k0 = std::min(int(f), nz - 2); double t = f - k0;
            col[k] = float((1 - t) * C[k0] + t * C[k0 + 1]);
        }
        std::copy(col.begin(), col.end(), C);
      }
    });
}

// The hall: of the voids (joined through faces) that reach the site's columns (ci +- r, cj +- r), the largest, and its
// box (i0, j0, k0, i1, j1, k1); the number of its voxels. (scipy labelling the whole 30-million-voxel grid was a tenth
// of a chamber's time; every void reaching the site would take in a passage merely passing under the hall.)
int64_t stope_body(int nx, int ny, int nz, const uint8_t* vox, int ci, int cj, int r, uint8_t* body, int32_t* box) {
    const size_t N = size_t(nx) * ny * nz;
    std::vector<uint8_t> seen(N, 0);
    std::vector<size_t> stack, comp, best;
    for (int i = std::max(0, ci - r); i <= std::min(nx - 1, ci + r); ++i)
        for (int j = std::max(0, cj - r); j <= std::min(ny - 1, cj + r); ++j)
            for (int k = 0; k < nz; ++k) {
                size_t q0 = (size_t(i) * ny + j) * nz + k;
                if (!vox[q0] || seen[q0]) continue;
                comp.clear(); seen[q0] = 1; stack.assign(1, q0);
                while (!stack.empty()) {
                    size_t q = stack.back(); stack.pop_back(); comp.push_back(q);
                    int kk = int(q % nz), jj = int((q / nz) % ny), ii = int(q / (size_t(nz) * ny));
                    const int nb[6][3] = {{ii - 1, jj, kk}, {ii + 1, jj, kk}, {ii, jj - 1, kk}, {ii, jj + 1, kk}, {ii, jj, kk - 1}, {ii, jj, kk + 1}};
                    for (auto& t : nb) {
                        if (t[0] < 0 || t[0] >= nx || t[1] < 0 || t[1] >= ny || t[2] < 0 || t[2] >= nz) continue;
                        size_t u = (size_t(t[0]) * ny + t[1]) * nz + t[2];
                        if (vox[u] && !seen[u]) { seen[u] = 1; stack.push_back(u); }
                    }
                }
                if (comp.size() > best.size()) best.swap(comp);
            }
    std::fill(body, body + N, 0);
    int b[6] = {nx, ny, nz, -1, -1, -1};
    for (size_t q : best) {
        body[q] = 1;
        int k = int(q % nz), j = int((q / nz) % ny), i = int(q / (size_t(nz) * ny));
        b[0] = std::min(b[0], i); b[1] = std::min(b[1], j); b[2] = std::min(b[2], k);
        b[3] = std::max(b[3], i); b[4] = std::max(b[4], j); b[5] = std::max(b[5], k);
    }
    for (int e = 0; e < 6; ++e) box[e] = b[e];
    return int64_t(best.size());
}

// gaussian_filter(a, sigma) on float32 (mode 'reflect', truncate 4) as scipy computes it, in place: the three axes in
// order, each line read into doubles, NI_Correlate1D's symmetric sum (the centre's product, then each pair's sum times
// its weight from the outside in, fused, as scipy's build fuses; caves_scipy.h's kernel), stored back as float32 before
// the next axis. (The hall's distance field, chambers.grow: its steps at every voxel layer blurred away.)
void stope_blur(int nx, int ny, int nz, double sigma, float* a) {
    if (nx <= 0 || ny <= 0 || nz <= 0) return;
    const Gauss g(sigma);
    const int rad = g.rad;
    const double* w = g.w.data() + rad;
    const int dims[3] = {nx, ny, nz};
    const size_t stride[3] = {size_t(ny) * nz, size_t(nz), 1};
    for (int ax = 0; ax < 3; ++ax) {
        const int n = dims[ax];
        const int o1 = ax == 0 ? 1 : 0, o2 = ax == 2 ? 1 : 2;   // (the lines along ax, by the other two coordinates)
        parallel_for(dims[o1], [&](int i1) {
            std::vector<double> line(size_t(n) + 2 * rad), out(n);
            for (int i2 = 0; i2 < dims[o2]; ++i2) {
                float* base = a + size_t(i1) * stride[o1] + size_t(i2) * stride[o2];
                for (int k = -rad; k < n + rad; ++k) line[k + rad] = double(base[size_t(reflect(k, n)) * stride[ax]]);
                const double* L = line.data() + rad;
                for (int q = 0; q < n; ++q) {
                    double acc = L[q] * w[0];
                    for (int k = -rad; k < 0; ++k) acc = std::fma(L[q + k] + L[q - k], w[k], acc);
                    out[q] = acc;
                }
                for (int q = 0; q < n; ++q) base[size_t(q) * stride[ax]] = float(out[q]);
            }
        });
    }
}

// chambers.grow's ground on the hall's grid: map_coordinates(ground, [Y / dx - 0.5, X / dx - 0.5], order=1,
// mode='nearest') at the grid's columns X = ox + i h, Y = oy + j h (numpy's arange times h, plus the origin); the taps
// clamped to the ground's edges, the weights 1 - f and 1 - (1 - f) summed row-major, as scipy does (post_native.cpp's
// mc_nearest). out (nx, ny), i major.
void stope_ground(int nx, int ny, double ox, double oy, double h, const double* G, int gny, int gnx, double dx,
                  double* out) {
    auto clampi = [](int64_t i, int64_t n) { return i < 0 ? 0 : (i > n - 1 ? n - 1 : i); };
    for (int i = 0; i < nx; ++i) {
        const double c = (ox + double(i) * h) / dx - 0.5;
        for (int j = 0; j < ny; ++j) {
            const double r = (oy + double(j) * h) / dx - 0.5;
            const double fr = std::floor(r), fc = std::floor(c);
            const double xr = r - fr, xc = c - fc;
            const double wr0 = 1.0 - xr, wr1 = 1.0 - wr0, wc0 = 1.0 - xc, wc1 = 1.0 - wc0;
            const int64_t r0 = int64_t(fr), c0 = int64_t(fc);
            const int64_t ra = clampi(r0, gny), rb = clampi(r0 + 1, gny), ca = clampi(c0, gnx), cb = clampi(c0 + 1, gnx);
            double t = 0.0;
            t += G[ra * gnx + ca] * wr0 * wc0;
            t += G[ra * gnx + cb] * wr0 * wc1;
            t += G[rb * gnx + ca] * wr1 * wc0;
            t += G[rb * gnx + cb] * wr1 * wc1;
            out[size_t(i) * ny + j] = t;
        }
    }
}

// chambers.grow's river columns: each active passage point inside the grid's box (o <= p <= o + n h on every axis) marks
// its column (np.round's half to even of (p - o) / h, clipped), then scipy's binary_dilation with the cross, `iters`
// times (the border outside 0). riv (nx, ny), i major, written whole.
void stope_river(int n, const double* p, const uint8_t* active, double ox, double oy, double oz, double h, int nx,
                 int ny, int nz, int iters, uint8_t* riv) {
    const double o[3] = {ox, oy, oz}, top[3] = {ox + double(nx) * h, oy + double(ny) * h, oz + double(nz) * h};
    std::fill(riv, riv + size_t(nx) * ny, 0);
    for (int q = 0; q < n; ++q) {
        if (!active[q]) continue;
        const double* v = p + 3 * size_t(q);
        bool in = true;
        for (int d = 0; d < 3; ++d) in = in && v[d] >= o[d] && v[d] <= top[d];
        if (!in) continue;
        const int64_t i = std::min<int64_t>(std::max<int64_t>(int64_t(std::nearbyint((v[0] - ox) / h)), 0), nx - 1);
        const int64_t j = std::min<int64_t>(std::max<int64_t>(int64_t(std::nearbyint((v[1] - oy) / h)), 0), ny - 1);
        riv[size_t(i) * ny + j] = 1;
    }
    std::vector<uint8_t> prev(size_t(nx) * ny);
    for (int it = 0; it < iters; ++it) {
        std::copy(riv, riv + prev.size(), prev.begin());
        for (int i = 0; i < nx; ++i)
            for (int j = 0; j < ny; ++j) {
                const size_t q = size_t(i) * ny + j;
                riv[q] = prev[q] || (i > 0 && prev[q - ny]) || (i + 1 < nx && prev[q + ny]) || (j > 0 && prev[q - 1])
                         || (j + 1 < ny && prev[q + 1]);
            }
    }
}

}  // extern "C"
