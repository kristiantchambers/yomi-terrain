#pragma once
// The caves' grower (docs/systems/caves.md step 2): a place's network of passages and halls grown from its ground, its
// drainage and its rock, in C++, with no bake. It is the offline generator's own stages (runtime/tdrt/tools/caves:
// land_native, fastnet, cavegen_native, passages_native, post_native, carve_native) in the order post_native.py's
// passages() runs them, so a grown site is the offline pipeline's caves for that ground and seed.
//
// Compiled inside yomi_caves.cpp's unit, after cavegen_native.cpp (it calls that unit's functions directly) and
// yomi_cave_halls.h (the grown halls).
//
// A site is a square tile of the world's plan, grown from the ground over it and a margin round it (the margin's
// streams give the tile its catchments and joints; the network stops at the tile's edge). Frame: the site's x east and
// y the generator's z (both from the tile's corner), z up: the generator's own axes, so no mirror is needed.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <set>
#include <vector>

namespace yomi { namespace caves { namespace grower {

// The rock a site's caves grow in: soluble from base to top (metres up), with its inception horizons (soft partings).
struct RockBand {
    double top = 0, base = 0;
    std::vector<double> horizons;
};

struct Input {
    const double* H = nullptr;   // the ground over the window, rows along +y (the generator's +z), nyw x nxw
    int nyw = 0, nxw = 0;
    int margin = 0;              // cells of margin on every side of the tile
    int n = 0;                   // the tile's cells a side
    double dx = 7.5;
    int64_t tx = 0, ty = 0;      // the tile's index (its seeds)
    const RockBand* rock = nullptr;   // null: the rule below
    int rock_id = -1;                 // the tile's rock (yomi_cave_kinds.h's tile_rock: limestone, volcanic, or -1)
    int shore_rock = -1;              // the coast's rock (any but sand holds sea caves)
    double sea = std::nan("");        // the sea's level over the tile (NaN: not known, no sea caves)
    bool keep_hall_inputs = false;    // (the check's: what each hall was grown from, kept on the site)
};

// What the halls were grown from (kept only when asked: check.py 2 grows them again in chambers.py and compares).
struct HallInputs {
    std::vector<double> p, W, H, floor, tube, ground, G, horizons;
    std::vector<int32_t> kind, branch;
    std::vector<uint8_t> active;
    double top = 0, base = 0, joints_deg[2] = {0, 0};
    uint64_t seed = 0;
};

// What a grown site carries: carve_block's arrays (as bake_runtime.py wrote them) and the judgment's numbers.
struct Site {
    std::vector<double> A, B, W, H, W1, H1, FL, TB, G, ACT, OPN, part, rates, hz, giants, ground, ts, roof, gmeta;
    std::vector<int32_t> KD, BR;
    std::vector<uint8_t> hard;
    std::vector<float> gdata;
    std::vector<Hall> grown_halls;   // (their grids are packed into gmeta and gdata; kept for the judgment's numbers)
    HallInputs hall_inputs;
    CarveRock rp{};
    int gny = 0, gnx = 0;
    double gdx = 7.5;
    // the judgment (caves.md step 2)
    std::vector<double> openings;     // every mouth to the surface: x, y, z, width (site frame)
    std::vector<double> water_table;  // active aquifer hydraulic head (ny x nx, site frame, metres)
    std::vector<double> ground_orig;  // pre-seating natural ground (ny x nx) -> dH_karst = ground - ground_orig
    std::vector<double> sinks_out;    // every active sink/swallet/doline: x, y, z, km2, kind (5 doubles/row)
    std::vector<double> springs_out;  // every surface spring/paleo mouth: x, y, z, active_today, discharge_m3s (5 doubles/row)
    double passages_km = 0, connected_share = 0, seconds = 0;
    int segments = 0, halls = 0, sinks = 0, springs = 0, routed_sinks = 0, mouths = 0, stages = 0;
    int tubes = 0, sea_caves = 0, arches = 0;   // (step 5's kinds: yomi_cave_kinds.h)
};

// The rock that dissolves into karst. The world's rock (the geology raster the runtime holds, VoxelGeneratorYomi::
// rock_map: one rock a 7.68 km cell) names its rocks in game/Rendering/npr_profile.json's rock_strata.rocks order:
// 0 limestone, 1 sandstone, 2 shale, 3 crystalline, 4 shield, 5 volcanic, 6 sand (yomi_geology_port.h's
// voxel_joint_set reads the same order). Of them only limestone is a carbonate that water dissolves into conduits
// (karst); sandstone, shale, crystalline, shield and sand do not; volcanic rock holds lava tubes, which are not
// dissolved (caves.md step 5, their own kind).
constexpr int ROCK_LIMESTONE = 0;

constexpr uint64_t WORLD_SEED = 7;   // native_libs.WORLD_SEED: the rock's beds and joints belong to the world
// The karst site the generator's densities were set on (the Ozarks, 7.1 x 4.0 km: 60 sinks, 80 dead ends and 10 loops
// a stage); a tile takes them in proportion to its area, as bench_region.py's regions do.
constexpr double DENSITY_KM2 = 28.6;
// The base levels: the karst site's three stages (+70 m, +35 m and today's over its 200 m of relief), as shares of a
// tile's relief.
constexpr double STAGE_SHARE[3] = {0.35, 0.175, 0.0};
// The limestone's thickness when the land gives no beds: through the whole relief down to 150 m under its lowest ground,
// no cap, no horizons (land.py's game(): the world's rock map gives a cell's rock, not its beds).
constexpr double ROCK_UNDER_M = 150.0;
// One hall a hall spacing's square (post_native.passages: 1.5 km apart).
constexpr double HALL_SPACING = 1500.0;

// scipy.ndimage.gaussian_filter(H, sigma) on a double grid: mode 'reflect', truncate 4 (carve.NativeField's roof).
inline std::vector<double> gaussian(const std::vector<double>& in, int ny, int nx, double sigma) {
    const int r = int(4.0 * sigma + 0.5);
    std::vector<double> w(size_t(2 * r + 1));
    double s = 0;
    for (int i = -r; i <= r; ++i) s += (w[size_t(i + r)] = std::exp(-0.5 * double(i) * i / (sigma * sigma)));
    for (double& v : w) v /= s;
    auto refl = [](int i, int n) { while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - i - 1; return i; };
    std::vector<double> t(in.size()), out(in.size());
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            double a = 0;
            for (int i = -r; i <= r; ++i) a += w[size_t(i + r)] * in[size_t(refl(y + i, ny)) * nx + x];
            t[size_t(y) * nx + x] = a;
        }
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            double a = 0;
            for (int i = -r; i <= r; ++i) a += w[size_t(i + r)] * t[size_t(y) * nx + refl(x + i, nx)];
            out[size_t(y) * nx + x] = a;
        }
    return out;
}

// The karst (the generator's stages); yomi_cave_kinds.h's grow() calls it for a limestone tile.
inline Site grow_karst(const Input& in) {
    const auto t0 = std::chrono::steady_clock::now();
    Site S;
    if (in.rock_id != ROCK_LIMESTONE) return S;   // (no karst rock: no caves)
    const int ny = in.n, nx = in.n, m = in.margin;
    const double dx = in.dx;
    const size_t N = size_t(ny) * nx, NW = size_t(in.nyw) * in.nxw;
    // the drainage over the window, then cut to the tile (bench_region.crop: the catchments include the margin's)
    std::vector<double> fw(NW), aw(NW);
    land_drain(in.nyw, in.nxw, dx, in.H, fw.data(), aw.data());
    double jd[2] = {0, 90};
    land_joints(in.nyw, in.nxw, fw.data(), aw.data(), 0.05, 36, jd);
    std::vector<double> H(N), filled(N), area(N);
    for (int r = 0; r < ny; ++r)
        for (int c = 0; c < nx; ++c) {
            const size_t k = size_t(r + m) * in.nxw + (c + m);
            H[size_t(r) * nx + c] = in.H[k]; filled[size_t(r) * nx + c] = fw[k]; area[size_t(r) * nx + c] = aw[k];
        }
    double hmin = H[0], hmax = H[0];
    for (double v : H) { hmin = std::min(hmin, v); hmax = std::max(hmax, v); }
    cavegen::Rock rock;
    if (in.rock) { rock.top = in.rock->top; rock.base = in.rock->base; rock.horizons = in.rock->horizons; }
    else { rock.top = hmax + 1.0; rock.base = hmin - ROCK_UNDER_M; }
    rock.joints_deg = {jd[0], jd[1]};
    if (!(rock.top > rock.base + 10.0)) return S;   // (no soluble rock here: no caves)
    // the network, every base level
    cavegen::Site site;
    site.ny = ny; site.nx = nx; site.dx = dx; site.H = H.data(); site.filled = filled.data(); site.area = area.data();
    // The base level. A tile with a river (land.py's: a catchment of 5 km2) has its springs on the river's valley walls;
    // one without drains to a base level past its edge, as a karst plateau's water leaves for a valley beyond it
    // (land.py's silberen): where the window's drainage gathers most, at the level of its filled ground.
    if (!std::any_of(area.begin(), area.end(), [](double v) { return v >= 5.0; })) {
        const size_t k = size_t(std::max_element(aw.begin(), aw.end()) - aw.begin());
        const int r = int(k / size_t(in.nxw)), c = int(k % size_t(in.nxw));
        site.has_outlet = true;
        site.outlet[0] = (c - m + 0.5) * dx; site.outlet[1] = (r - m + 0.5) * dx; site.outlet[2] = fw[k];
    }
    const double km2 = double(ny) * nx * dx * dx / 1e6, share = km2 / DENSITY_KM2;
    cavegen::NetParams a;
    a.sinks = std::max(1, int(std::lround(60 * share)));
    a.deadends = int(std::lround(80 * share));
    a.loops = std::max(1, int(std::lround(10 * share)));
    a.seed = ::caves::region_seed(WORLD_SEED, in.tx, in.ty, 0);
    std::vector<double> rises;
    for (double f : STAGE_SHARE) rises.push_back(f * (hmax - hmin));
    const std::vector<cavegen::Stage> net = cavegen::network(site, rock, a, rises);
    S.stages = int(net.size());
    const cavegen::Stage& now = net.back();
    S.sinks = int(now.sinks.size()); S.springs = int(now.springs.size()); S.routed_sinks = now.routed;
    S.water_table = now.wt;
    S.ground_orig = H;
    for (const auto& k : now.sinks) {
        S.sinks_out.insert(S.sinks_out.end(), {k.x, k.y, k.z, k.km2, double(k.kind)});
    }
    // Sum routed discharge (m3/s) arriving at each active spring node from now.edges/now.flow
    auto spring_discharge = [&](const double* xyz) -> double {
        if (now.nodes.empty() || now.edges.empty()) return 0.0;
        const auto nd = cavegen::nearest_node(now.nodes, xyz);
        if (nd.first < 0 || nd.second > 60.0) return 0.0;
        double q_sum = 0.0;
        for (size_t e = 0; e * 2 < now.edges.size(); ++e) {
            if (now.edges[2 * e] == nd.first || now.edges[2 * e + 1] == nd.first) {
                q_sum += now.flow[e];
            }
        }
        return q_sum;
    };
    // the passages
    const uint64_t seed = ::caves::region_seed(WORLD_SEED, in.tx, in.ty, 200);
    cavegen::Passages P = cavegen::passages(net, ny, nx, dx, rock.joints_deg, 1.0, seed);
    std::vector<double> p = P.p, W = P.W, Hh = P.H, floor_ = P.floor, tube = P.tube;
    std::vector<int64_t> kind(P.kind.begin(), P.kind.end()), stage(P.stage.begin(), P.stage.end()),
        branch(P.branch.begin(), P.branch.end());
    std::vector<uint8_t> active = P.active;
    if (W.empty()) return S;
    // the river's meander cut-off (sections.add_piracy)
    std::vector<int64_t> course(std::max<size_t>(1, size_t(std::count_if(area.begin(), area.end(), [](double v) { return v >= 5.0; }))));
    course.resize(size_t(std::max<int64_t>(0, std::min<int64_t>(int64_t(course.size()),
        post_river_course(ny, nx, filled.data(), area.data(), 5.0, int64_t(course.size()), course.data())))));
    std::vector<double> piracy;
    {
        double nk[12];
        if (!course.empty() && post_meander_neck(ny, nx, dx, H.data(), area.data(), int64_t(course.size()), course.data(),
                                                 rock.base, rock.top, 700.0, 260.0, 3.0, 0.45, 30.0, nk)) {
            const double* qa = nk; const double* qb = nk + 3;
            const int64_t cap = int64_t(std::sqrt((qb[0] - qa[0]) * (qb[0] - qa[0]) + (qb[1] - qa[1]) * (qb[1] - qa[1]) +
                                                  (qb[2] - qa[2]) * (qb[2] - qa[2]))) + 2;
            std::vector<double> op(size_t(cap) * 3), oW(static_cast<size_t>(cap)), oH(static_cast<size_t>(cap));
            const int64_t k = post_piracy(qa, qb, nk[6], 1.25, cavegen::RIVER_WIDTH, seed, cap, op.data(), oW.data(), oH.data());
            if (k > 0) {
                const int64_t st = *std::max_element(stage.begin(), stage.end()), br = *std::max_element(branch.begin(), branch.end()) + 1;
                for (int64_t i = 0; i < k; ++i) {
                    p.insert(p.end(), &op[size_t(3 * i)], &op[size_t(3 * i)] + 3);
                    W.push_back(oW[size_t(i)]); Hh.push_back(oH[size_t(i)]); kind.push_back(0); floor_.push_back(0.08);
                    tube.push_back(1.0); stage.push_back(st); active.push_back(1); branch.push_back(br);
                }
                piracy = {qa[0], qa[1], qa[2], qb[0], qb[1], qb[2], nk[6], oW[0], nk[7]};
            }
        }
    }
    // the ground seated: the sinks' blind valleys and dolines, and the river in its channel
    std::vector<double> rows, Hs(N), H2(N);
    for (const auto& k : now.sinks) { rows.insert(rows.end(), {k.x, k.y, k.km2, k.kind == 2 ? 1.0 : 0.0}); }
    post_seat_sinks(ny, nx, dx, H.data(), int64_t(rows.size() / 4), rows.data(), Hs.data());
    {
        std::vector<double> riv(course.size() * 3 + 3);
        post_river_channel(ny, nx, dx, H.data(), Hs.data(), int64_t(course.size()), course.data(),
                           piracy.empty() ? 10.0 : piracy[7] / 1.25, 1.2, H2.data(), riv.data());
        Hs.swap(H2);
    }
    // every mouth with its passage's width; the openings over them (the springs that open at the surface only)
    std::vector<double> sp;   // x, y, z, today
    std::vector<double> spring_pts;
    for (size_t st = 0; st < net.size(); ++st) {
        std::vector<double> q;
        for (const auto& s : net[st].springs) q.insert(q.end(), {s.x, s.y, s.z});
        std::vector<int8_t> keep(q.size() / 3 + 1);
        post_surface_springs(ny, nx, dx, Hs.data(), int64_t(q.size() / 3), q.data(), keep.data());
        for (size_t i = 0; i * 3 < q.size(); ++i) {
            spring_pts.insert(spring_pts.end(), &q[3 * i], &q[3 * i] + 3);   // (every stage's, for the entrances)
            if (keep[i]) {
                const bool is_today = (st + 1 == net.size());
                sp.insert(sp.end(), {q[3 * i], q[3 * i + 1], q[3 * i + 2], is_today ? 1.0 : 0.0});
                const double q_m3s = is_today ? spring_discharge(&q[3 * i]) : 0.0;
                S.springs_out.insert(S.springs_out.end(), {q[3 * i], q[3 * i + 1], q[3 * i + 2], is_today ? 1.0 : 0.0, q_m3s});
            }
        }
    }
    const size_t n = W.size();
    const int64_t nm = int64_t(sp.size() / 4) + (piracy.empty() ? 0 : 2);
    std::vector<double> mouths(size_t(std::max<int64_t>(nm, 1)) * 4);
    std::vector<float> opn(n);
    const int64_t cap_win = 4096;
    std::vector<int64_t> win_at(cap_win), win_half(cap_win);
    if (post_openings(int64_t(n), p.data(), W.data(), Hh.data(), floor_.data(), branch.data(), ny, nx, dx, Hs.data(),
                      int64_t(sp.size() / 4), sp.data(), piracy.empty() ? nullptr : piracy.data(), seed, mouths.data(),
                      opn.data(), cap_win, win_at.data(), win_half.data(), H2.data()) >= 0)
        Hs.swap(H2);
    mouths.resize(size_t(nm) * 4);
    S.mouths = int(nm);
    S.openings = mouths;
    // the beds (one table for the rock: the halls grow up them and the carve's walls retreat by them)
    const int cap_b = std::max(2000, int((rock.top - rock.base) / 0.6) + 16);
    S.part.resize(static_cast<size_t>(cap_b)); S.rates.resize(size_t(cap_b) + 1); S.hard.resize(size_t(cap_b) + 1);
    const int nb = carve_beds(rock.base, rock.top, int(rock.horizons.size()), rock.horizons.data(), WORLD_SEED, cap_b,
                              S.part.data(), S.rates.data(), S.hard.data());
    if (nb < 0) return Site{};
    S.part.resize(static_cast<size_t>(nb)); S.rates.resize(size_t(nb) + 1); S.hard.resize(size_t(nb) + 1);
    // the halls' sites (giants.sites: the biggest trunks under the most rock)
    const int n_halls = std::max(1, int(std::lround(km2 * 1e6 / (HALL_SPACING * HALL_SPACING))));
    const size_t NF = sizeof(GiantRow) / sizeof(double);
    std::vector<double> G(size_t(n_halls) * NF);
    std::vector<int64_t> at(static_cast<size_t>(n_halls));
    const int64_t ng = std::max<int64_t>(0, post_giant_sites(int64_t(n), p.data(), W.data(), Hh.data(), floor_.data(),
        stage.data(), branch.data(), ny, nx, dx, Hs.data(), now.wt.data(), 2, jd, nullptr, n_halls, HALL_SPACING, 8.0,
        30.0, seed, G.data(), at.data()));
    G.resize(size_t(ng) * NF);
    // each hall grown where it sits (chambers.grow: floodwater widening, then breakdown up the beds; not drawn), from
    // the passages as they are before the trunks' clearance, as post_native.passages grows them
    {
        std::vector<int32_t> kind32(kind.begin(), kind.end()), branch32(branch.begin(), branch.end());
        HallSource hs;
        hs.n = n; hs.p = p.data(); hs.W = W.data(); hs.H = Hh.data(); hs.floor = floor_.data(); hs.tube = tube.data();
        hs.kind = kind32.data(); hs.branch = branch32.data(); hs.active = active.data();
        hs.ground = Hs.data(); hs.ny = ny; hs.nx = nx; hs.dx = dx; hs.top = rock.top; hs.horizons = &rock.horizons;
        hs.joints_deg = jd; hs.part = &S.part; hs.hard = &S.hard; hs.seed = seed;
        for (int64_t k = 0; k < ng; ++k) G[size_t(k) * NF + 10] = 0.0;   // (no drawn shaft: a hall breaks through only by
                                                                         // its own collapse)
        if (in.keep_hall_inputs) {
            HallInputs& I = S.hall_inputs;
            I.p = p; I.W = W; I.H = Hh; I.floor = floor_; I.tube = tube; I.ground = Hs; I.G = G; I.horizons = rock.horizons;
            I.kind = kind32; I.branch = branch32; I.active = active; I.top = rock.top; I.base = rock.base;
            I.joints_deg[0] = jd[0]; I.joints_deg[1] = jd[1]; I.seed = seed;
        }
        for (int64_t k = 0; k < ng; ++k) {
            Hall hall;
            if (grow_hall(hs, &G[size_t(k) * NF], HallParams{}, hall)) S.grown_halls.push_back(std::move(hall));
        }
        pack_halls(S.grown_halls, S.gmeta, S.gdata);
        // (a doline cut into the ground over a hall whose roof fell in: post_native's doline_cut)
        for (const Hall& hall : S.grown_halls)
            if (!hall.doline.empty()) post_doline_cut(ny, nx, dx, Hs.data(), int64_t(hall.doline.size() / 3), hall.doline.data());
        for (Hall& hall : S.grown_halls) {   // (packed: only the judgment's numbers are kept)
            std::vector<float>().swap(hall.sdf); std::vector<float>().swap(hall.floor);
            std::vector<float>().swap(hall.pile_lo); std::vector<double>().swap(hall.doline);
        }
    }
    S.halls = int(S.grown_halls.size());
    // the trunks a vehicle drives, and one drivable way into each hall
    post_trunk_clearance(int64_t(n), W.data(), Hh.data(), floor_.data(), branch.data(), 8.0, 51);
    std::set<int64_t> ent;
    for (size_t i = 0; i < n; ++i) if (opn[i] > 0) ent.insert(int64_t(i));
    {
        std::vector<double> q = spring_pts;
        const size_t n_sp = q.size() / 3;
        if (!piracy.empty()) q.insert(q.end(), piracy.begin(), piracy.begin() + 6);
        std::vector<int64_t> idx(q.size() / 3 + 1); std::vector<double> d(q.size() / 3 + 1);
        post_nearest(int64_t(n), p.data(), int64_t(q.size() / 3), q.data(), idx.data(), d.data());
        for (size_t i = 0; i * 3 < q.size(); ++i) if (i >= n_sp || d[i] < 30) ent.insert(idx[i]);
    }
    std::vector<int64_t> entv(ent.begin(), ent.end());
    if (ng) {
        std::vector<double> rm(static_cast<size_t>(ng)), sm(static_cast<size_t>(ng)); std::vector<int64_t> ei(static_cast<size_t>(ng));
        post_vehicle_routes(int64_t(n), p.data(), W.data(), Hh.data(), floor_.data(), branch.data(), ng, G.data(),
                            int64_t(S.part.size()), S.part.data(), int64_t(entv.size()), entv.data(), 8.0, 6.0, 15.0,
                            rm.data(), sm.data(), ei.data());
    }
    // the judgment: passages' length, and the share of it joined to the surface (a mouth, a spring, a sink's shaft)
    {
        const auto E = graph_edges(int64_t(n), p.data(), branch.data());
        std::vector<int64_t> up(n);
        std::iota(up.begin(), up.end(), 0);
        auto find = [&](int64_t i) { while (up[size_t(i)] != i) i = up[size_t(i)] = up[size_t(up[size_t(i)])]; return i; };
        for (const auto& e : E) up[size_t(find(e.first))] = find(e.second);
        std::vector<int64_t> ent2 = entv;   // (the sinks too: each stage's water comes in there)
        {
            std::vector<double> q;
            for (const auto& st : net) for (const auto& k : st.sinks) q.insert(q.end(), {k.x, k.y, k.z});
            std::vector<int64_t> idx(q.size() / 3 + 1); std::vector<double> d(q.size() / 3 + 1);
            post_nearest(int64_t(n), p.data(), int64_t(q.size() / 3), q.data(), idx.data(), d.data());
            for (size_t i = 0; i * 3 < q.size(); ++i) if (d[i] < 30) ent2.push_back(idx[i]);
        }
        std::set<int64_t> open_roots;
        for (int64_t i : ent2) open_roots.insert(find(i));
        double all = 0, joined = 0;
        for (const auto& e : E) {
            const double* qa = &p[size_t(3 * e.first)]; const double* qb = &p[size_t(3 * e.second)];
            const double L = std::sqrt((qb[0] - qa[0]) * (qb[0] - qa[0]) + (qb[1] - qa[1]) * (qb[1] - qa[1]) + (qb[2] - qa[2]) * (qb[2] - qa[2]));
            all += L;
            if (open_roots.count(find(e.first))) joined += L;
        }
        S.passages_km = all / 1000.0;
        S.connected_share = all > 0 ? joined / all : 0.0;
    }
    // carve_block's arrays (carve.NativeField's, as bake_runtime.py wrote them)
    std::vector<int32_t> kind32(kind.begin(), kind.end()), branch32(branch.begin(), branch.end());
    cavegen::Segments seg = cavegen::segments(n, p.data(), W.data(), Hh.data(), floor_.data(), tube.data(), kind32.data(),
                                              branch32.data(), active.data(), opn.data(), ny, nx, Hs.data(), dx,
                                              size_t(nm), mouths.data());
    S.A = seg.A; S.B = seg.B; S.W = seg.W0; S.H = seg.H0; S.W1 = seg.W1; S.H1 = seg.H1; S.FL = seg.FL; S.TB = seg.TB;
    S.KD = seg.KD; S.BR = seg.BR; S.G = seg.G; S.ACT = seg.ACT; S.OPN = seg.OPN;
    S.segments = int(seg.size());
    S.hz = rock.horizons;
    // (the drawn halls are carved only where none grew, carve.NativeField's rule)
    if (S.grown_halls.empty()) S.giants = G;
    S.gny = ny; S.gnx = nx; S.gdx = dx;
    S.ground = Hs;
    S.ts.resize(N);
    for (int r = 0; r < ny; ++r)
        for (int c = 0; c < nx; ++c) {   // (numpy.gradient: central inside, one-sided at the edges)
            const size_t k = size_t(r) * nx + c;
            const double gy = ny < 2 ? 0.0 : r == 0 ? (Hs[k + nx] - Hs[k]) / dx : r == ny - 1 ? (Hs[k] - Hs[k - nx]) / dx
                                                     : (Hs[k + nx] - Hs[k - nx]) / (2.0 * dx);
            const double gx = nx < 2 ? 0.0 : c == 0 ? (Hs[k + 1] - Hs[k]) / dx : c == nx - 1 ? (Hs[k] - Hs[k - 1]) / dx
                                                     : (Hs[k + 1] - Hs[k - 1]) / (2.0 * dx);
            S.ts[k] = std::hypot(gx, gy);
        }
    S.roof = gaussian(Hs, ny, nx, 40.0 / dx);   // (the halls' roofs follow it, smoothly)
    // native_libs.rock_params, as bake_runtime.py's NativeField set it (outcrop 0: the carve is void only)
    S.rp = CarveRock{0.6, 0.06, 0.75, 1.0, 0.7, 0.4, 30.0, 0.3, 4.5, 0.06, 0.25, 0.04, 0.0, {0, 0, 0, 0}, 2, WORLD_SEED};
    for (int k = 0; k < 2; ++k) {
        const double az = cavegen::deg2rad(jd[k]);
        S.rp.jn[2 * k] = std::cos(az); S.rp.jn[2 * k + 1] = -std::sin(az);
    }
    S.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return S;
}

}}}  // namespace yomi::caves::grower
