#pragma once
// The caves' other kinds (docs/systems/caves.md step 5): lava tubes in volcanic rock and sea caves and arches at the
// shore, grown for a tile beside the karst (yomi_cave_grower.h) and carved by the same carve (carve_native's
// carve_block, from the same Site arrays). Each kind's rule and its sources are in caves.md's step 5.
//
// Every choice is anchored in the world, not the tile (a jittered grid of heads by world cell, hashed by its world
// index), and every passage is shorter than a tile's margin, so two tiles that both reach a passage grow it alike.
//
// Compiled inside yomi_caves.cpp's unit, after cavegen_native.cpp and yomi_cave_grower.h's Site.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace yomi { namespace caves { namespace grower {

constexpr int ROCK_VOLCANIC = 5;   // (npr_profile.json's rock_strata.rocks order, as ROCK_LIMESTONE)
constexpr int ROCK_SAND = 6;       // unconsolidated: holds no roof, so no sea cave

// The rock a tile's caves grow in, from its rock samples: limestone (karst) or volcanic (lava tubes) where it is the
// rock of at least half of them (its passages are then that rock's); else -1, no rock-made caves (the shore's sea caves
// still grow in any rock but sand).
inline int tile_rock(const int* rocks, int n) {
    int lime = 0, volc = 0;
    for (int i = 0; i < n; ++i) { lime += rocks[i] == ROCK_LIMESTONE; volc += rocks[i] == ROCK_VOLCANIC; }
    if (n > 0 && 2 * lime >= n) return ROCK_LIMESTONE;
    if (n > 0 && 2 * volc >= n) return ROCK_VOLCANIC;
    return -1;
}
// The tile's rock for the shore (the most common of its samples; sand's coast grows no sea cave).
inline int shore_rock(const int* rocks, int n) {
    int count[8] = {0};
    for (int i = 0; i < n; ++i) if (rocks[i] >= 0 && rocks[i] < 8) ++count[rocks[i]];
    return int(std::max_element(count, count + 8) - count);
}

// A kind's passages before the carve: points along each passage (branch), its section and its openings.
struct Passages2 {
    std::vector<double> p, W, H, floor, tube;
    std::vector<int32_t> kind, branch;
    std::vector<uint8_t> active;
    std::vector<float> open;
    std::vector<double> openings;   // x, y, z, width (site frame), as Site::openings
    double length_m = 0, joined_m = 0;   // (joined: in a passage with an opening in the tile)
    int passages = 0, arches = 0;
    double run_m = 0; bool run_open = false;   // (the passage being added)
    void close() { if (run_open) joined_m += run_m; run_m = 0; run_open = false; }
    void add(double x, double y, double z, double w, double h, double fl, int32_t br, bool opn) {
        p.insert(p.end(), {x, y, z}); W.push_back(w); H.push_back(h); floor.push_back(fl); tube.push_back(1.0);
        kind.push_back(PHREATIC); branch.push_back(br); active.push_back(0); open.push_back(opn ? 1.0f : 0.0f);
    }
};

inline double hash01(int64_t a, int64_t b, int64_t c, uint64_t seed) { return 0.5 + 0.5 * ::caves::hash3(a, b, c, seed); }

// The window's ground smoothed (a 2-cell gaussian): the 7.5 m grid's own steps would turn the flow lines at every cell.
inline std::vector<double> smooth_window(const Input& in) {
    std::vector<double> H(in.H, in.H + size_t(in.nyw) * in.nxw);
    return gaussian(H, in.nyw, in.nxw, 2.0);
}

// ---- lava tubes ---------------------------------------------------------------------------------------------------
// A tube is a pahoehoe flow's channel roofed over: it runs down the flow's path, the line of steepest descent from its
// vent, a few metres under the ground, for as long as the lava kept flowing in it. The rule (caves.md step 5):
constexpr double TUBE_HEAD_SPACING = 700.0;   // a jittered head a 700 m world cell, half of them kept (CHOICE)
constexpr double TUBE_W[2] = {4.0, 14.0};     // its width, m (Greeley 1987: Hawaii's 1-15 m; Kazumura to 21 m)
constexpr double TUBE_HW[2] = {0.55, 0.85};   // its height to its width (a flat floor under an arched roof)
constexpr double TUBE_ROOF[2] = {3.0, 7.0};   // its roof's rock, m (Kempe: a few metres, rarely over 10)
constexpr double TUBE_LEN[2] = {300.0, 900.0};   // a stretch between two breakdown chokes (under the 960 m margin)
constexpr double TUBE_FLAT = 0.005;           // it ends where the ground is flatter than 0.3 deg over 150 m: the flow spread
constexpr int TUBE_FLAT_STEPS = 20;           // (150 m of the drainage's steps: a filled hollow's flat is crossed)
constexpr double SKY_GAP[2] = {120.0, 400.0};   // the skylights' spacing along it, m (roof collapses)

inline Passages2 lava_tubes(const Input& in, double sea) {
    Passages2 T;
    const int nyw = in.nyw, nxw = in.nxw, m = in.margin;
    const double dx = in.dx, tile = in.n * dx;
    const std::vector<double> G = smooth_window(in);
    auto at = [&](int r, int c) { return G[size_t(r) * nxw + c]; };
    // the flow's path: down the drainage (each cell to its neighbour of the largest catchment, which a flow line over
    // the hollows filled reaches: lava crosses a small hollow as water does, and its roof falls in over it)
    std::vector<double> fw(size_t(nyw) * nxw), aw(fw.size());
    land_drain(nyw, nxw, dx, in.H, fw.data(), aw.data());
    auto fill = [&](int r, int c) { return fw[size_t(r) * nxw + c]; };
    auto area = [&](int r, int c) { return aw[size_t(r) * nxw + c]; };
    // the world's heads within the window (the tile's corner is at world (tx, ty) * tile)
    const double wx0 = double(in.tx) * tile - m * dx, wy0 = double(in.ty) * tile - m * dx;
    const int64_t I0 = int64_t(std::floor(wx0 / TUBE_HEAD_SPACING)), I1 = int64_t(std::floor((wx0 + nxw * dx) / TUBE_HEAD_SPACING));
    const int64_t J0 = int64_t(std::floor(wy0 / TUBE_HEAD_SPACING)), J1 = int64_t(std::floor((wy0 + nyw * dx) / TUBE_HEAD_SPACING));
    const uint64_t seed = 0x7A7EULL + WORLD_SEED;
    int32_t br = 0;
    for (int64_t J = J0; J <= J1; ++J)
        for (int64_t I = I0; I <= I1; ++I) {
            if (hash01(I, J, 1, seed) >= 0.5) continue;
            const double hx = (double(I) + hash01(I, J, 2, seed)) * TUBE_HEAD_SPACING - wx0;
            const double hy = (double(J) + hash01(I, J, 3, seed)) * TUBE_HEAD_SPACING - wy0;
            int c = int(hx / dx), r = int(hy / dx);
            if (r < 1 || c < 1 || r >= nyw - 1 || c >= nxw - 1) continue;
            const double W = TUBE_W[0] + (TUBE_W[1] - TUBE_W[0]) * hash01(I, J, 4, seed);
            const double Hh = W * (TUBE_HW[0] + (TUBE_HW[1] - TUBE_HW[0]) * hash01(I, J, 5, seed));
            const double R = TUBE_ROOF[0] + (TUBE_ROOF[1] - TUBE_ROOF[0]) * hash01(I, J, 6, seed);
            const double L = TUBE_LEN[0] + (TUBE_LEN[1] - TUBE_LEN[0]) * hash01(I, J, 7, seed);
            // the path: down the drainage until the window's edge, the flat, the sea or its length
            std::vector<double> px, py, gz, fz;
            double run = 0;
            for (;;) {
                px.push_back((c + 0.5) * dx); py.push_back((r + 0.5) * dx); gz.push_back(at(r, c)); fz.push_back(fill(r, c));
                if (!std::isnan(sea) && at(r, c) <= sea + 1.0) break;
                int br_ = -1, bc = -1;
                double best = area(r, c);
                for (int dr = -1; dr <= 1; ++dr)
                    for (int dc = -1; dc <= 1; ++dc) {
                        if ((!dr && !dc) || r + dr < 0 || c + dc < 0 || r + dr >= nyw || c + dc >= nxw) continue;
                        const double v = area(r + dr, c + dc);
                        if (v > best) { best = v; br_ = r + dr; bc = c + dc; }
                    }
                if (br_ < 0) break;   // (the window's edge: the drainage leaves it)
                run += dx * std::hypot(double(br_ - r), double(bc - c));
                r = br_; c = bc;
                const size_t k = fz.size();
                if (run > L) break;
                if (k >= TUBE_FLAT_STEPS && (fz[k - TUBE_FLAT_STEPS] - fill(r, c)) < TUBE_FLAT * 150.0) break;   // (spread)
            }
            if (px.size() < 4) continue;
            // the line eased (five points' mean), then meandering by a third of its width; its floor never rising
            const size_t n = px.size();
            std::vector<double> sx(n), sy(n);
            for (size_t i = 0; i < n; ++i) {
                double ax = 0, ay = 0; int k = 0;
                for (size_t j = (i >= 2 ? i - 2 : 0); j <= std::min(n - 1, i + 2); ++j) { ax += px[j]; ay += py[j]; ++k; }
                sx[i] = ax / k; sy[i] = ay / k;
            }
            double zf = 1e300, d = 0, next_sky = SKY_GAP[0] + (SKY_GAP[1] - SKY_GAP[0]) * hash01(I, J, 8, seed);
            int sky_k = 0;
            const int32_t id = 2000000 + br++;
            bool any = false;
            for (size_t i = 0; i < n; ++i) {
                if (i) d += std::hypot(sx[i] - sx[i - 1], sy[i] - sy[i - 1]);
                const size_t a = i ? i - 1 : 0, b = std::min(n - 1, i + 1);
                double tx = sx[b] - sx[a], ty = sy[b] - sy[a];
                const double tl = std::max(std::hypot(tx, ty), 1e-9);
                tx /= tl; ty /= tl;
                const double off = 0.33 * W * ::caves::fbm2(sx[i] + wx0, sy[i] + wy0, 60.0, seed + 11, 2);
                const double x = sx[i] - ty * off, y = sy[i] + tx * off;
                zf = std::min(zf, std::max(gz[i], fz[i]) - R - Hh);
                // (the head, where the channel roofed over; and over a hollow, where the roof is under a metre thick)
                bool opn = d < 15.0 || gz[i] - (zf - 0.3 + Hh) < 1.0;
                if (d >= next_sky) {
                    opn = true;
                    if (d >= next_sky + W) next_sky += SKY_GAP[0] + (SKY_GAP[1] - SKY_GAP[0]) * hash01(I, J, 9 + ++sky_k, seed);
                }
                // the tube's points in the tile (one cell over its edge, so two tiles' carves meet)
                const double sxl = x - m * dx, syl = y - m * dx;
                if (sxl < -2 * dx || syl < -2 * dx || sxl > tile + 2 * dx || syl > tile + 2 * dx) continue;
                T.add(sxl, syl, zf, W, Hh, 0.12, id, opn);
                if (opn && (T.openings.empty() || T.openings.size() < 4 || std::hypot(T.openings[T.openings.size() - 4] - sxl,
                                                                                    T.openings[T.openings.size() - 3] - syl) > W))
                    T.openings.insert(T.openings.end(), {sxl, syl, gz[i], W});
                if (any) { const double l = std::hypot(sxl - T.p[T.p.size() - 6], syl - T.p[T.p.size() - 5]); T.length_m += l; T.run_m += l; }
                T.run_open = T.run_open || opn;
                any = true;
            }
            if (any) ++T.passages;
            T.close();
        }
    return T;
}

// ---- sea caves and arches -----------------------------------------------------------------------------------------
// The waves quarry a cliff's foot at the sea's level where a joint or a fault weakens it: a sea cave runs in along the
// joint, taller than wide, its floor at the waterline; where a headland is narrow enough, caves cut from both sides meet
// and the headland is an arch (caves.md step 5's rule and sources).
constexpr double SEA_SPACING = 150.0;          // a jittered candidate a 150 m world cell of coast, 60 % kept (CHOICE)
constexpr double SEA_CLIFF = 10.0;             // a cliff: the land 10 m over the sea within 3 cells (no cave in a beach)
constexpr double SEA_W[2] = {3.0, 10.0};       // its width, m
constexpr double SEA_HW[2] = {1.2, 2.0};       // its height to its width (quarried up the joint)
constexpr double SEA_LEN[2] = {25.0, 120.0};   // its length, m (most sea caves are under 100 m)
constexpr double ARCH_NECK = 80.0;             // a headland this narrow along the cave's line is cut through: an arch
constexpr double SEA_ROOF = 4.0;               // the least rock over it, m (a thinner roof falls: the cave unroofs)

inline Passages2 sea_caves(const Input& in, double sea, const double* joints_deg) {
    Passages2 T;
    const int nyw = in.nyw, nxw = in.nxw, m = in.margin;
    const double dx = in.dx, tile = in.n * dx;
    auto g = [&](int r, int c) { return in.H[size_t(std::clamp(r, 0, nyw - 1)) * nxw + std::clamp(c, 0, nxw - 1)]; };
    auto wet = [&](int r, int c) { return g(r, c) <= sea + 1.5; };   // (a coastal model's sea: its surface within 1.5 m)
    const double wx0 = double(in.tx) * tile - m * dx, wy0 = double(in.ty) * tile - m * dx;
    const uint64_t seed = 0x5EAC4EULL + WORLD_SEED;
    const int cells = int(SEA_SPACING / dx);
    const int64_t I0 = int64_t(std::floor(wx0 / SEA_SPACING)), I1 = int64_t(std::floor((wx0 + nxw * dx) / SEA_SPACING));
    const int64_t J0 = int64_t(std::floor(wy0 / SEA_SPACING)), J1 = int64_t(std::floor((wy0 + nyw * dx) / SEA_SPACING));
    int32_t br = 0;
    for (int64_t J = J0; J <= J1; ++J)
        for (int64_t I = I0; I <= I1; ++I) {
            if (hash01(I, J, 1, seed) >= 0.6) continue;
            // the cliff-foot cell in this world cell nearest its jittered point
            const double jx = (double(I) + hash01(I, J, 2, seed)) * SEA_SPACING - wx0, jy = (double(J) + hash01(I, J, 3, seed)) * SEA_SPACING - wy0;
            const int c0 = int(std::floor((double(I) * SEA_SPACING - wx0) / dx)), r0 = int(std::floor((double(J) * SEA_SPACING - wy0) / dx));
            int fr = -1, fc = -1;
            double fd = 1e300, ox = 0, oy = 0;
            for (int r = std::max(r0, 3); r < std::min(r0 + cells + 1, nyw - 3); ++r)
                for (int c = std::max(c0, 3); c < std::min(c0 + cells + 1, nxw - 3); ++c) {
                    if (wet(r, c)) continue;
                    double vx = 0, vy = 0; int nw = 0;   // (the way to the sea: the mean of the wet neighbours)
                    for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc)
                        if (wet(r + dr, c + dc)) { vx += dc; vy += dr; ++nw; }
                    if (!nw || (vx == 0 && vy == 0)) continue;
                    const double vl = std::hypot(vx, vy);
                    vx /= vl; vy /= vl;
                    if (g(int(std::lround(r - 3 * vy)), int(std::lround(c - 3 * vx))) < sea + SEA_CLIFF) continue;
                    const double dd = std::hypot((c + 0.5) * dx - jx, (r + 0.5) * dx - jy);
                    if (dd < fd) { fd = dd; fr = r; fc = c; ox = -vx; oy = -vy; }
                }
            if (fr < 0) continue;
            // inland along the joint set nearest the cliff's normal (Moore 1954: along the joints and faults)
            double best = -2, ux = ox, uy = oy;
            for (int k = 0; k < 2; ++k)
                for (int s = -1; s <= 1; s += 2) {
                    const double a = cavegen::deg2rad(joints_deg[k]);   // (azimuth clockwise from north: x = sin, y = cos)
                    const double jx2 = s * std::sin(a), jy2 = s * std::cos(a), dot = jx2 * ox + jy2 * oy;
                    if (dot > best) { best = dot; ux = jx2; uy = jy2; }
                }
            if (best < std::cos(cavegen::deg2rad(35.0))) { ux = ox; uy = oy; }
            const double W = SEA_W[0] + (SEA_W[1] - SEA_W[0]) * hash01(I, J, 4, seed);
            const double Hh = W * (SEA_HW[0] + (SEA_HW[1] - SEA_HW[0]) * hash01(I, J, 5, seed));
            const double L = SEA_LEN[0] + (SEA_LEN[1] - SEA_LEN[0]) * hash01(I, J, 6, seed);
            const double x0 = (fc + 0.5) * dx - 2.0 * ux * dx, y0 = (fr + 0.5) * dx - 2.0 * uy * dx;   // (from the water)
            auto ground = [&](double x, double y) { return g(int(std::floor(y / dx)), int(std::floor(x / dx))); };
            // how far it runs: its length, or through a narrow headland to the sea beyond (an arch), or until the
            // roof would be thinner than SEA_ROOF (it stops short)
            double end = 0;
            bool arch = false, dry = false;
            for (double t = 0; t <= L + ARCH_NECK; t += 0.5 * dx) {
                const double z = ground(x0 + ux * t, y0 + uy * t);
                const bool w = z <= sea + 1.5;
                if (!w) dry = true;
                if (dry && w) { arch = t <= ARCH_NECK + 2.0 * dx; end = t; break; }
                if (dry && z < sea + Hh + SEA_ROOF) { end = t; break; }
                if (t <= L) end = t;
            }
            if (!dry || end < 2 * dx) continue;
            if (arch) {   // (an arch stands only under a roof of rock: its height to the headland's lowest less the roof)
                double low = 1e300;
                for (double t = 3 * dx; t <= end - 3 * dx; t += 0.5 * dx) low = std::min(low, ground(x0 + ux * t, y0 + uy * t));
                if (low < 1e299 && low - sea - SEA_ROOF < 2.0 * Hh) continue;
            }
            const int32_t id = 3000000 + br++;
            const int steps = std::max(2, int(end / (0.5 * dx)));
            bool any = false;
            for (int i = 0; i <= steps; ++i) {
                const double t = end * i / steps, x = x0 + ux * t, y = y0 + uy * t;
                // the floor at the waterline at its mouth, rising a metre to its back (the storm beach)
                const double zf = sea - 1.0 + (arch ? 0.0 : 2.0 * t / std::max(end, 1.0)) + 0.3;
                const double xl = x - m * dx, yl = y - m * dx;
                if (xl < -2 * dx || yl < -2 * dx || xl > tile + 2 * dx || yl > tile + 2 * dx) continue;
                T.add(xl, yl, zf, W, Hh, 0.0, id, false);
                if (any) { const double l = std::hypot(xl - T.p[T.p.size() - 6], yl - T.p[T.p.size() - 5]); T.length_m += l; T.run_m += l; }
                if (i == 0 || (arch && i == steps)) { T.openings.insert(T.openings.end(), {xl, yl, sea, W}); T.run_open = true; }
                any = true;
            }
            if (any) ++T.passages;
            if (arch) ++T.arches;
            T.close();
        }
    return T;
}

// A kind's passages into the site's carve arrays (cavegen::segments, appended), the site's tables made for a rock
// that has none yet (a lava or a shore tile: no dissolution, so no beds' retreat, grooves, pockets or scallops).
inline void append(Site& S, const Passages2& T, const std::vector<double>& ground, int ny, int nx, double dx) {
    if (T.W.empty()) return;
    const cavegen::Segments seg = cavegen::segments(T.W.size(), T.p.data(), T.W.data(), T.H.data(), T.floor.data(),
                                                    T.tube.data(), T.kind.data(), T.branch.data(), T.active.data(),
                                                    T.open.data(), ny, nx, ground.data(), dx, 0, nullptr);
    auto cat = [](std::vector<double>& a, const std::vector<double>& b) { a.insert(a.end(), b.begin(), b.end()); };
    cat(S.A, seg.A); cat(S.B, seg.B); cat(S.W, seg.W0); cat(S.H, seg.H0); cat(S.W1, seg.W1); cat(S.H1, seg.H1);
    cat(S.FL, seg.FL); cat(S.TB, seg.TB); cat(S.G, seg.G); cat(S.ACT, seg.ACT); cat(S.OPN, seg.OPN);
    S.KD.insert(S.KD.end(), seg.KD.begin(), seg.KD.end()); S.BR.insert(S.BR.end(), seg.BR.begin(), seg.BR.end());
    cat(S.openings, T.openings);
    S.segments += int(seg.size()); S.mouths += int(T.openings.size() / 4);
    S.passages_km += T.length_m / 1000.0;
}

// The tables of a site that is not karst: its ground and slope, the beds (flows or strata, carve_beds), and the carve's
// rock with no dissolution.
inline void plain_tables(Site& S, const Input& in, const double* jd) {
    const int n = in.n, m = in.margin;
    S.ground.resize(size_t(n) * n);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) S.ground[size_t(r) * n + c] = in.H[size_t(r + m) * in.nxw + (c + m)];
    double lo = S.ground[0], hi = S.ground[0];
    for (double v : S.ground) { lo = std::min(lo, v); hi = std::max(hi, v); }
    const double base = lo - ROCK_UNDER_M, top = hi + 1.0;
    const int cap_b = std::max(2000, int((top - base) / 0.6) + 16);
    S.part.resize(size_t(cap_b)); S.rates.resize(size_t(cap_b) + 1); S.hard.resize(size_t(cap_b) + 1);
    const int nb = carve_beds(base, top, 0, nullptr, WORLD_SEED, cap_b, S.part.data(), S.rates.data(), S.hard.data());
    S.part.resize(size_t(std::max(nb, 0))); S.rates.resize(size_t(std::max(nb, 0)) + 1); S.hard.resize(size_t(std::max(nb, 0)) + 1);
    S.gny = n; S.gnx = n; S.gdx = in.dx;
    S.ts.assign(S.ground.size(), 0.0);
    S.roof = S.ground;   // (no halls: the roof's ground is read only by them)
    // k_smooth rough collapse detail | retreat und_amp und_wl throw joint_spacing | groove pocket scallop | outcrop
    S.rp = CarveRock{0.6, 0.06, 0.75, 1.0, 0.0, 0.4, 30.0, 0.3, 4.5, 0.0, 0.0, 0.0, 0.0, {0, 0, 0, 0}, 2, WORLD_SEED};
    for (int k = 0; k < 2; ++k) {
        const double az = cavegen::deg2rad(jd[k]);
        S.rp.jn[2 * k] = std::cos(az); S.rp.jn[2 * k + 1] = -std::sin(az);
    }
}

// The window's joints (land_joints on its drainage, as the karst's): the shore's caves follow them.
inline void window_joints(const Input& in, double jd[2]) {
    const size_t NW = size_t(in.nyw) * in.nxw;
    std::vector<double> fw(NW), aw(NW);
    land_drain(in.nyw, in.nxw, in.dx, in.H, fw.data(), aw.data());
    jd[0] = 0; jd[1] = 90;
    land_joints(in.nyw, in.nxw, fw.data(), aw.data(), 0.05, 36, jd);
}

// A tile's caves: its rock's kind (karst in limestone, lava tubes in volcanic rock), then the shore's sea caves and
// arches in any rock but sand where the sea's level is known.
inline Site grow(const Input& in) {
    const auto t0 = std::chrono::steady_clock::now();
    Site S;
    double jd[2] = {0, 90};
    if (in.rock_id == ROCK_LIMESTONE) {
        S = grow_karst(in);
        if (S.rp.n_joints) for (int k = 0; k < 2; ++k) jd[k] = std::atan2(-S.rp.jn[2 * k + 1], S.rp.jn[2 * k]) * 180.0 / M_PI;
    }
    const bool shore = !std::isnan(in.sea) && in.shore_rock != ROCK_SAND && in.shore_rock >= 0;
    const bool lava = in.rock_id == ROCK_VOLCANIC;
    if (S.ground.empty()) {   // (a non-karst tile such as sandstone, volcanic or coast: build its CarveRock beds & joints!)
        window_joints(in, jd);
        plain_tables(S, in, jd);
    }
    if (!lava && !shore) {
        S.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return S;
    }
    // (the share joined to the surface over every kind's length: the karst's by its graph, the others' by passage)
    double all = S.passages_km * 1000.0, joined = S.connected_share * all;
    if (lava) {
        const Passages2 T = lava_tubes(in, in.sea);
        append(S, T, S.ground, in.n, in.n, in.dx);
        S.tubes = T.passages; all += T.length_m; joined += T.joined_m;
    }
    if (shore) {
        const Passages2 T = sea_caves(in, in.sea, jd);
        append(S, T, S.ground, in.n, in.n, in.dx);
        S.sea_caves = T.passages; S.arches = T.arches; all += T.length_m; joined += T.joined_m;
    }
    S.connected_share = all > 0 ? joined / all : 0.0;
    S.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return S;
}

}}}  // namespace yomi::caves::grower
