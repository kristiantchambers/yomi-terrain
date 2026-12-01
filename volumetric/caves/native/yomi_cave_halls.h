#pragma once
// The caves' grown halls (docs/systems/caves.md step 2): each hall grown where the passage step put its site, by
// stope_native.cpp's process (the floodwater's widening, then breakdown up the beds), not drawn. This is chambers.py's
// grow() and pack() and carve.py's sparse_grids() in C++, step for step, so a grown tile's halls are the offline
// pipeline's for the same passages, ground and seed (check.py 2 compares them to the Python's grids).
//
// Compiled inside yomi_caves.cpp's unit, after cavegen_native.cpp (stope_native.cpp's calls and carve_native.cpp's
// GRID_ROW and GRID_CLAMP come from it).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace yomi { namespace caves { namespace grower {

// What a hall is grown from: the passage step's points (before the trunks' clearance, as post_native.passages calls
// chambers.grow), the seated ground, the rock and its beds.
struct HallSource {
    size_t n = 0;
    const double *p = nullptr, *W = nullptr, *H = nullptr, *floor = nullptr, *tube = nullptr;
    const int32_t *kind = nullptr, *branch = nullptr;
    const uint8_t* active = nullptr;
    const double* ground = nullptr;   // ny x nx, the openings' ground
    int ny = 0, nx = 0;
    double dx = 7.5;
    double top = 0;                   // the limestone's top
    const std::vector<double>* horizons = nullptr;
    const double* joints_deg = nullptr;   // two
    const std::vector<double>* part = nullptr;
    const std::vector<uint8_t>* hard = nullptr;
    uint64_t seed = 0;
};

// One grown hall (chambers.grow's dict): its cropped distance grid (+ in rock, i major over (sx, sy, sz)), the pile's
// top and bottom over each column (-1e30 where none), the doline rows (x, y, the pile's top) where its roof broke
// through, and the judgment's numbers.
struct Hall {
    double origin[3] = {0, 0, 0}, h = 2.0;
    int sx = 0, sy = 0, sz = 0;
    std::vector<float> sdf, floor, pile_lo;
    std::vector<double> doline;
    double void_m3 = 0, tallest_m = 0, plan_m[2] = {0, 0}, fell_m3 = 0;
};

// chambers.grow's defaults (post_native.passages passes the province's; the grower's tiles are the karst site's size 1):
// a 2 m voxel, the floodwater's widening E = 200 m, 60 % of the pile dissolved a pass, a grid 840 m square, the roof
// held 50 m under the ground, major joints 18 m apart, the floodwater ponding 300 m along the trunks.
struct HallParams { double h = 2.0, E = 200.0, remove = 0.6, half = 420.0, cover = 50.0, joint_spacing = 18.0, site_r = 300.0; };

// chambers.grow: hall g (a GiantRow's x, y, zb) grown on a grid round its site; false where nothing grew.
inline bool grow_hall(const HallSource& src, const double* g, const HallParams& hp, Hall& out) {
    const double h = hp.h, dx = src.dx, half = hp.half;
    const double x0 = g[0], y0 = g[1], zb = g[2];
    // (Python's int() truncates toward zero; the slice's ends clipped as numpy clips them)
    const int c0 = int((x0 - half) / dx), c1 = int((x0 + half) / dx) + 1;
    const int r0 = int((y0 - half) / dx), r1 = int((y0 + half) / dx) + 1;
    double gtop = -1e300;
    for (int r = std::max(r0, 0); r < std::min(r1, src.ny); ++r)
        for (int c = std::max(c0, 0); c < std::min(c1, src.nx); ++c) gtop = std::max(gtop, src.ground[size_t(r) * src.nx + c]);
    if (gtop < -1e299) return false;
    const double org[3] = {x0 - half, y0 - half, zb - 24.0};
    const int nx = int(2 * half / h) + 1, ny = nx;
    const int nz = int((gtop + 6.0 - org[2]) / h) + 1;   // (up to the ground: a roof that breaks through opens to the sky)
    if (nz < 2) return false;
    // the passages' segments (carve.segments with no mouths, the junction chambers off) whose box meets the grid's
    std::vector<float> open(src.n, 0.0f);
    const cavegen::Segments seg = cavegen::segments(src.n, src.p, src.W, src.H, src.floor, src.tube, src.kind, src.branch,
                                                    src.active, open.data(), src.ny, src.nx, src.ground, dx, 0, nullptr);
    const double lo[3] = {org[0] - 30.0, org[1] - 30.0, org[2] - 30.0};
    const double hi[3] = {org[0] + nx * h + 30.0, org[1] + ny * h + 30.0, org[2] + nz * h + 30.0};
    std::vector<double> A, B, W, H, FL;
    for (size_t s = 0; s < seg.size(); ++s) {
        bool in = true;
        for (int d = 0; d < 3; ++d)
            in = in && std::max(seg.A[3 * s + d], seg.B[3 * s + d]) >= lo[d] && std::min(seg.A[3 * s + d], seg.B[3 * s + d]) <= hi[d];
        if (!in) continue;
        A.insert(A.end(), &seg.A[3 * s], &seg.A[3 * s] + 3); B.insert(B.end(), &seg.B[3 * s], &seg.B[3 * s] + 3);
        W.push_back(seg.W[s]); H.push_back(seg.H[s]); FL.push_back(seg.FL[s]);
    }
    StopeParams P{};
    P.h = h; P.ox = org[0]; P.oy = org[1]; P.oz = org[2]; P.bulk = 1.3; P.repose_deg = 35.0; P.sigma_hard = 6e6;
    P.sigma_soft = 2.5e6; P.rho_g = 26000.0; P.joint_spacing = hp.joint_spacing; P.remove = hp.remove; P.cover = hp.cover;
    P.sx = x0; P.sy = y0; P.sr = hp.site_r; P.max_passes = 24; P.seed = src.seed;
    for (int k = 0; k < 2; ++k) {   // (a joint's strike is its azimuth; its plan normal is across it, as carve.py's)
        const double a = cavegen::deg2rad(src.joints_deg[k]);
        P.jn[2 * k] = std::cos(a); P.jn[2 * k + 1] = -std::sin(a);
    }
    P.n_joints = 2; P.n_massive = 0;   // (the world's rock map gives no massive beds)
    const size_t NV = size_t(nx) * ny * nz, N2 = size_t(nx) * ny;
    std::vector<uint8_t> vox(NV, 0);
    std::vector<float> Wv(NV, 0.0f);
    stope_seed(&P, nx, ny, nz, int(W.size()), A.data(), B.data(), W.data(), H.data(), FL.data(), vox.data(), Wv.data());
    std::vector<double> gz(N2);
    stope_ground(nx, ny, org[0], org[1], h, src.ground, src.ny, src.nx, dx, gz.data());
    std::vector<uint8_t> riv(N2);
    stope_river(int(src.n), src.p, src.active, org[0], org[1], org[2], h, nx, ny, nz, std::max(1, int(6.0 / h)), riv.data());
    std::vector<float> fl(N2, 0.0f), fl0(N2, 0.0f);
    int32_t stats[8] = {0};
    stope_grow(&P, nx, ny, nz, vox.data(), Wv.data(), hp.E, gz.data(), riv.data(), int(src.part->size()), src.part->data(),
               src.hard->data(), int(src.horizons->size()), src.horizons->data(), src.top, fl.data(), fl0.data(), stats);
    if (std::none_of(vox.begin(), vox.end(), [](uint8_t v) { return v != 0; })) return false;
    // the hall: the void joined to the void in the site's columns, cropped with a margin
    const int ci = int((x0 - org[0]) / h), cj = int((y0 - org[1]) / h);
    std::vector<uint8_t> body(NV);
    int32_t box[6];
    if (stope_body(nx, ny, nz, vox.data(), ci, cj, 10, body.data(), box) <= 0) return false;
    const int n3[3] = {nx, ny, nz};
    int b0[3], b1[3];
    for (int d = 0; d < 3; ++d) { b0[d] = std::max(box[d] - 3, 0); b1[d] = std::min(box[3 + d] + 4, n3[d]); }
    // (closed by rock at the grid's edges and floor; two layers of rock under a hall whose floor reached the grid's foot)
    const int pad = b0[2] == 0 ? 2 : 0;
    const int sx = b1[0] - b0[0], sy = b1[1] - b0[1], sz = b1[2] - b0[2] + pad;
    std::vector<uint8_t> sub(size_t(sx) * sy * sz, 0);
    for (int i = 1; i + 1 < sx; ++i)
        for (int j = 1; j + 1 < sy; ++j)
            for (int k = 1 + pad; k < sz; ++k)
                sub[(size_t(i) * sy + j) * sz + k] = body[(size_t(i + b0[0]) * ny + (j + b0[1])) * nz + (k - pad + b0[2])];
    b0[2] -= pad;
    const double o2[3] = {org[0] + b0[0] * h, org[1] + b0[1] * h, org[2] + b0[2] * h};
    out.sdf.assign(sub.size(), 0.0f);
    stope_sdf(sx, sy, sz, h, sub.data(), out.sdf.data(), o2[0], o2[1], src.seed);
    // (the distance field of a block-voxel grid steps at every layer: blurred over a voxel and a half)
    stope_blur(sx, sy, sz, 1.5, out.sdf.data());
    // the pile's band moved with the grid's columns (the beds' waves); the doline where the roof fell in to the sky
    out.floor.resize(size_t(sx) * sy); out.pile_lo.resize(size_t(sx) * sy);
    out.doline.clear();
    int tallest = 0;
    size_t vol = 0;
    for (int i = 0; i < sx; ++i)
        for (int j = 0; j < sy; ++j) {
            const size_t q = size_t(i) * sy + j, src_q = size_t(i + b0[0]) * ny + (j + b0[1]);
            const double xy[2] = {o2[0] + i * h, o2[1] + j * h};
            double w = 0;
            stope_wave(1, xy, src.seed, &w);
            const float wav = float(w), f = fl[src_q], f0 = fl0[src_q];
            out.floor[q] = f < -1e29f ? f : f - wav;
            out.pile_lo[q] = f0 < -1e29f ? f0 : f0 - wav;
            const uint8_t* col = &sub[q * sz];
            int top = -1, cnt = 0;
            for (int k = 0; k < sz; ++k) if (col[k]) { top = k; ++cnt; }
            vol += size_t(cnt); tallest = std::max(tallest, cnt);
            if (top >= 0 && o2[2] + top * h >= gz[src_q] - 3.0)
                out.doline.insert(out.doline.end(), {xy[0], xy[1], double(float(f - wav))});
        }
    for (int d = 0; d < 3; ++d) out.origin[d] = o2[d];
    out.h = h; out.sx = sx; out.sy = sy; out.sz = sz;
    out.void_m3 = double(vol) * h * h * h; out.tallest_m = tallest * h;
    out.plan_m[0] = sx * h; out.plan_m[1] = sy * h; out.fell_m3 = stats[0] * h * h * h;
    return true;
}

// chambers.pack then carve.sparse_grids: the halls as carve_block reads them, a row of GRID_ROW per hall (origin,
// voxel, its size, its offset, the brick's side) and the data: the pile's two planes (its bottom, 1e9 where none; its
// top, -1e9 where none), one index per brick^3 brick (-1 all rock, -2 all open, else the brick's number) and the bricks
// kept, the distances clamped to +-GRID_CLAMP (a deep site's halls: 18 % of their bricks).
constexpr int HALL_BRICK = 8;
inline void pack_halls(const std::vector<Hall>& halls, std::vector<double>& meta, std::vector<float>& data) {
    meta.clear(); data.clear();
    const int bs = HALL_BRICK;
    const float clamp = float(GRID_CLAMP);
    for (const Hall& G : halls) {
        const int n[3] = {G.sx, G.sy, G.sz};
        const size_t plane = size_t(n[0]) * n[1];
        meta.insert(meta.end(), {G.origin[0], G.origin[1], G.origin[2], G.h, double(n[0]), double(n[1]), double(n[2]),
                                 double(data.size()), double(bs)});
        for (size_t q = 0; q < plane; ++q) data.push_back(G.pile_lo[q] < -1e29f ? 1e9f : G.pile_lo[q]);
        for (size_t q = 0; q < plane; ++q) data.push_back(G.floor[q] < -1e29f ? -1e9f : G.floor[q]);
        int nb[3];
        for (int d = 0; d < 3; ++d) nb[d] = (n[d] + bs - 1) / bs;
        const size_t index_at = data.size(), nbricks = size_t(nb[0]) * nb[1] * nb[2];
        data.resize(index_at + nbricks);
        std::vector<float> brick(size_t(bs) * bs * bs), pool;
        float kept = 0;
        for (int a = 0; a < nb[0]; ++a)
            for (int b = 0; b < nb[1]; ++b)
                for (int c = 0; c < nb[2]; ++c) {
                    bool rock = true, air = true;
                    for (int i = 0; i < bs; ++i)
                        for (int j = 0; j < bs; ++j)
                            for (int k = 0; k < bs; ++k) {   // (numpy.pad's 'edge': the last voxel repeated)
                                const int ii = std::min(a * bs + i, n[0] - 1), jj = std::min(b * bs + j, n[1] - 1),
                                          kk = std::min(c * bs + k, n[2] - 1);
                                const float v = std::min(std::max(G.sdf[(size_t(ii) * n[1] + jj) * n[2] + kk], -clamp), clamp);
                                brick[(size_t(i) * bs + j) * bs + k] = v;
                                rock = rock && v >= clamp; air = air && v <= -clamp;
                            }
                    float& ix = data[index_at + (size_t(a) * nb[1] + b) * nb[2] + c];
                    if (rock) ix = -1.0f;
                    else if (air) ix = -2.0f;
                    else { ix = kept; kept += 1.0f; pool.insert(pool.end(), brick.begin(), brick.end()); }
                }
        data.insert(data.end(), pool.begin(), pool.end());
    }
}

}}}  // namespace yomi::caves::grower
