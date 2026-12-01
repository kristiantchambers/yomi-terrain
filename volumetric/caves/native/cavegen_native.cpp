// The caves' generation in C++, one unit for the game and the offline tools (docs/evidence/2026-10-27-caves/realtime.md;
// the owner, 28 Oct: "Start porting cave generation into the game now"): the native sources it is made of, compiled
// here as they are (the carve's with them), and the pipeline that runs them, stage by stage as the Python did. The game
// compiles this file in runtime/yomi/native/yomi_caves.cpp, one unit for all the caves' code; the offline tools build it
// alone (native_libs.build("cavegen", ...)).
//
// The network (fastnet.py's stage and its loop): for each base level, the stage's land (land_native.cpp: its water
// table, the ground of its time, its sinks and springs), the lattice's ground and water table sampled as
// map_coordinates(order=1, mode='nearest') samples them (post_native.cpp's at_xy), the growth (fastnet_stage), its
// segments each once, and the floods routed from each sink to the nearest spring along the network. Equal to the
// Python's results to the bit but for two orders it left to its libraries, made the same on every platform here:
// - the sinks of equal catchment, kept in land_sinks' order (numpy's argsort was free to swap them);
// - the routing's shortest paths where two are equally short (on a lattice they often are): the one whose last step
//   came from the lower-numbered node, as a binary heap ordered by (distance, node) settles them (scipy's dijkstra
//   keeps whichever its Fibonacci heap settles first); and a sink's or spring's nearest node among equally near ones,
//   the lowest-numbered (cKDTree's choice is its tree's).
#pragma STDC FP_CONTRACT OFF

#include "carve_native.cpp"   // (the carve, and the beds' table the halls grow in)
#include "land_native.cpp"
#include "fastnet.cpp"
#include "passages_native.cpp"
#include "post_native.cpp"
#include "stope_native.cpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <utility>
#include <vector>

namespace cavegen {

constexpr double RECHARGE_M_Y = 0.45;      // network.py's: net recharge
constexpr double FLOOD_OVER_MEAN = 30.0;   // a karst conduit's flood over its mean flow
constexpr double YEAR_S = 3.15576e7;

struct Site {
    int ny = 0, nx = 0;
    double dx = 0;
    const double *H = nullptr, *filled = nullptr, *area = nullptr;
    bool has_outlet = false;
    double outlet[3] = {0, 0, 0};
};

struct Rock {
    double top = 0, base = 0;
    std::vector<double> horizons, joints_deg;
};

// fastnet.py's settings (its command line's defaults, a province's over them)
struct NetParams {
    double spacing = 30, vstep = 10, rock_var = 0.25, f_vadose = 1.5, f_horizon = 1.15, f_down = 1.0, f_shaft = 0.7,
           f_joint = 0.8, f_old = 0.7, cohesion = 0.5;
    int deadends = 80, loops = 10, sinks = 60, springs = 7;
    uint64_t seed = 7;
};

struct Sink { double x, y, z, km2; int32_t kind, r, c; };
struct Spring { double x, y, z; int32_t r, c; };

struct Stage {
    double rise = 0;
    std::vector<double> nodes;      // x, y, z per node
    std::vector<int8_t> vadose;
    std::vector<int32_t> edges;     // node pairs, each once, the lower first, in order
    std::vector<double> flow;       // per edge: the flood routed along it, m3/s
    std::vector<Sink> sinks;
    std::vector<Spring> springs;
    std::vector<double> wt;         // the water table on every cell
    int32_t counts[6] = {0, 0, 0, 0, 0, 0};
    int routed = 0;
};

// numpy.arange(start, stop, step): its length and its values as numpy fills them (the first two, then their difference)
inline std::vector<double> np_arange(double start, double stop, double step) {
    const double len_f = std::ceil((stop - start) / step);
    std::vector<double> out;
    if (!(len_f > 0)) return out;
    const int64_t n = int64_t(len_f);
    const double delta = (start + step) - start;
    out.resize(size_t(n));
    for (int64_t i = 0; i < n; ++i) out[size_t(i)] = start + double(i) * delta;
    return out;
}

inline double deg2rad(double d) { return d * (M_PI / 180.0); }   // (numpy's radians)

// the node nearest to p (squared distance; the lowest-numbered among equally near ones) and its distance
inline std::pair<int64_t, double> nearest_node(const std::vector<double>& nodes, const double* p) {
    int64_t best = -1;
    double bd = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i * 3 < nodes.size(); ++i) {
        const double dx = nodes[3 * i] - p[0], dy = nodes[3 * i + 1] - p[1], dz = nodes[3 * i + 2] - p[2];
        const double d = dx * dx + dy * dy + dz * dz;
        if (d < bd) { bd = d; best = int64_t(i); }
    }
    return {best, std::sqrt(bd)};
}

// network.route: each sink's flood down the network to its nearest spring by length along it, summed on every edge
inline void route(Stage& S, const std::vector<double>& sink_xyz, const std::vector<double>& sink_q,
                  const std::vector<double>& spring_xyz) {
    const int64_t n = int64_t(S.nodes.size() / 3), ne = int64_t(S.edges.size() / 2);
    S.flow.assign(size_t(ne), 0.0);
    S.routed = 0;
    std::vector<std::vector<std::pair<int64_t, int64_t>>> adj(static_cast<size_t>(n));   // (neighbour, edge)
    std::vector<double> len(static_cast<size_t>(ne));
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t a = S.edges[2 * e], b = S.edges[2 * e + 1];
        const double dx = S.nodes[3 * b] - S.nodes[3 * a], dy = S.nodes[3 * b + 1] - S.nodes[3 * a + 1],
                     dz = S.nodes[3 * b + 2] - S.nodes[3 * a + 2];
        len[size_t(e)] = std::sqrt((dx * dx + dy * dy) + dz * dz);   // (numpy's norm: x*x summed pairwise)
        adj[size_t(a)].push_back({b, e});
        adj[size_t(b)].push_back({a, e});
    }
    std::vector<int64_t> springs_ok;
    for (size_t k = 0; k * 3 < spring_xyz.size(); ++k) {
        auto nd = nearest_node(S.nodes, &spring_xyz[3 * k]);
        if (nd.second < 60) springs_ok.push_back(nd.first);
    }
    if (springs_ok.empty() || n == 0) return;
    // a shortest-path tree from each spring (distance, predecessor's edge)
    std::vector<std::vector<double>> dist(springs_ok.size());
    std::vector<std::vector<int64_t>> pred(springs_ok.size());
    for (size_t j = 0; j < springs_ok.size(); ++j) {
        auto& D = dist[j];
        auto& P = pred[j];
        D.assign(size_t(n), std::numeric_limits<double>::infinity());
        P.assign(size_t(n), -1);
        using E = std::pair<double, int64_t>;
        std::priority_queue<E, std::vector<E>, std::greater<E>> pq;
        D[size_t(springs_ok[j])] = 0.0;
        pq.push({0.0, springs_ok[j]});
        while (!pq.empty()) {
            const auto [d, u] = pq.top();
            pq.pop();
            if (d > D[size_t(u)]) continue;
            for (const auto& [v, e] : adj[size_t(u)]) {
                const double nd = d + len[size_t(e)];
                if (nd < D[size_t(v)]) {
                    D[size_t(v)] = nd;
                    P[size_t(v)] = e;
                    pq.push({nd, v});
                }
            }
        }
    }
    for (size_t k = 0; k * 3 < sink_xyz.size(); ++k) {
        const auto nd = nearest_node(S.nodes, &sink_xyz[3 * k]);
        if (nd.second > 60) continue;
        const int64_t s = nd.first;
        size_t j = 0;
        for (size_t q = 1; q < springs_ok.size(); ++q)
            if (dist[q][size_t(s)] < dist[j][size_t(s)]) j = q;
        if (!std::isfinite(dist[j][size_t(s)])) continue;
        ++S.routed;
        int64_t u = s;
        while (u != springs_ok[j]) {
            const int64_t e = pred[j][size_t(u)];
            S.flow[size_t(e)] += sink_q[k];
            u = S.edges[2 * e] == u ? S.edges[2 * e + 1] : S.edges[2 * e];
        }
    }
}

// fastnet.py's stage: one base level's network
inline Stage stage(const Site& site, const Rock& rock, const NetParams& a, double rise, int k_stage,
                   const std::vector<double>& old) {
    Stage S;
    S.rise = rise;
    const int ny = site.ny, nx = site.nx;
    const int step = 8;
    const int cny = (ny + step - 1) / step, cnx = (nx + step - 1) / step;
    std::vector<double> wt(size_t(cny) * cnx);
    if (site.has_outlet)
        land_water_table_outlet(ny, nx, site.dx, site.H, site.outlet[0], site.outlet[1], site.outlet[2], rise, 0.01, step, wt.data());
    else
        land_water_table(ny, nx, site.dx, site.H, site.area, rise, 0.01, step, wt.data());
    S.wt.resize(size_t(ny) * nx);
    land_zoom_linear(cny, cnx, wt.data(), ny, nx, S.wt.data());
    std::vector<double> Hs(site.H, site.H + size_t(ny) * nx);
    if (rise > 0 && !site.has_outlet) land_past_ground(ny, nx, site.dx, site.H, site.area, rise, Hs.data());
    // the sinks, the biggest catchments first
    {
        const int64_t cap = std::max(a.sinks, 1);
        std::vector<double> f(size_t(cap) * 4);
        std::vector<int32_t> ii(size_t(cap) * 3);
        int64_t m = land_sinks(ny, nx, site.dx, site.H, site.filled, site.area, cny, cnx, wt.data(), rock.top, rock.base,
                               int(rock.horizons.size()), rock.horizons.data(), 0.05, 15.0, a.sinks, cap, f.data(), ii.data());
        m = std::min(std::max(m, int64_t(0)), cap);
        for (int64_t i = 0; i < m; ++i)
            S.sinks.push_back({f[size_t(4 * i)], f[size_t(4 * i + 1)], f[size_t(4 * i + 2)], f[size_t(4 * i + 3)],
                               ii[size_t(3 * i)], ii[size_t(3 * i + 1)], ii[size_t(3 * i + 2)]});
    }
    // the springs
    {
        const int64_t cap = std::max(a.springs, 1);
        std::vector<double> xyz(size_t(cap) * 3);
        std::vector<int32_t> rc(size_t(cap) * 2);
        int64_t m;
        if (site.has_outlet)
            m = land_springs_outlet(ny, nx, site.dx, site.H, site.outlet[0], site.outlet[1], site.outlet[2], rise, 0.01,
                                    700.0, 1500.0, a.springs, cap, xyz.data(), rc.data());
        else {
            int64_t used = -1;
            m = land_springs(ny, nx, site.dx, site.H, site.area, rise, 700.0, a.springs, 0, 0, -1, cap, xyz.data(),
                             rc.data(), &used);
        }
        m = std::min(std::max(m, int64_t(0)), cap);
        for (int64_t i = 0; i < m; ++i)
            S.springs.push_back({xyz[size_t(3 * i)], xyz[size_t(3 * i + 1)], xyz[size_t(3 * i + 2)], rc[size_t(2 * i)],
                                 rc[size_t(2 * i + 1)]});
    }
    // the lattice's ground and water table
    const double s_ = a.spacing;
    const std::vector<double> xs = np_arange(s_ / 2, nx * site.dx, s_), ys = np_arange(s_ / 2, ny * site.dx, s_);
    const int ly = int(ys.size()), lx = int(xs.size());
    std::vector<double> g(size_t(ly) * lx), w(size_t(ly) * lx);
    for (int i = 0; i < ly; ++i)
        for (int j = 0; j < lx; ++j) {
            g[size_t(i) * lx + j] = at_xy(Hs.data(), ny, nx, site.dx, xs[size_t(j)], ys[size_t(i)]);
            w[size_t(i) * lx + j] = std::max(at_xy(S.wt.data(), ny, nx, site.dx, xs[size_t(j)], ys[size_t(i)]), rock.base + 2.0);
        }
    const std::vector<double> levels = np_arange(rock.base + a.vstep, rock.top + 1e-6, a.vstep);
    std::vector<int8_t> on_hz(levels.size(), 0);
    for (size_t i = 0; i < levels.size(); ++i) {
        double best = std::numeric_limits<double>::infinity();
        for (double h : rock.horizons) best = std::min(best, std::fabs(h - levels[i]));
        on_hz[i] = int8_t(best <= a.vstep / 2);
    }
    std::vector<double> joints;
    for (double d : rock.joints_deg) joints.push_back(deg2rad(d));
    StageParams prm{s_, a.vstep, rock.base, rock.top, a.f_vadose, a.f_horizon, a.f_down, a.f_shaft, a.f_joint, a.f_old,
                    a.cohesion, deg2rad(15.0), 40.0, 250.0, 300.0, 40.0, 150.0, 600.0, a.rock_var, a.deadends, a.loops,
                    caves::region_seed(a.seed, 0, 0, uint64_t(100 + k_stage))};
    std::vector<double> sinks_xyz, springs_xyz;
    for (const Sink& k : S.sinks) { sinks_xyz.push_back(k.x); sinks_xyz.push_back(k.y); sinks_xyz.push_back(k.z); }
    for (const Spring& p : S.springs) { springs_xyz.push_back(p.x); springs_xyz.push_back(p.y); springs_xyz.push_back(p.z); }
    const int cap = 400000;
    std::vector<double> out_xyz(size_t(cap) * 3);
    std::vector<int8_t> out_vad(static_cast<size_t>(cap));
    std::vector<int32_t> out_e(size_t(cap) * 2);
    const int nn = fastnet_stage(ly, lx, g.data(), w.data(), nullptr, int(levels.size()), levels.data(), on_hz.data(),
                                 int(joints.size()), joints.data(), &prm, int(old.size() / 3), old.data(),
                                 int(S.sinks.size()), sinks_xyz.data(), int(S.springs.size()), springs_xyz.data(), cap,
                                 out_xyz.data(), out_vad.data(), cap, out_e.data(), S.counts);
    if (nn < 0) return S;   // (the buffers too small: no network)
    S.nodes.assign(out_xyz.begin(), out_xyz.begin() + size_t(nn) * 3);
    S.vadose.assign(out_vad.begin(), out_vad.begin() + nn);
    // each segment once: its ends in order, the pairs sorted, no self-loops (numpy.unique of the sorted pairs)
    std::vector<std::pair<int32_t, int32_t>> ed;
    for (int i = 0; i < S.counts[1]; ++i) {
        int32_t u = out_e[size_t(2 * i)], v = out_e[size_t(2 * i + 1)];
        if (u > v) std::swap(u, v);
        if (u != v) ed.push_back({u, v});
    }
    std::sort(ed.begin(), ed.end());
    ed.erase(std::unique(ed.begin(), ed.end()), ed.end());
    for (const auto& [u, v] : ed) { S.edges.push_back(u); S.edges.push_back(v); }
    std::vector<double> q;
    for (const Sink& k : S.sinks) q.push_back(k.km2 * 1e6 * RECHARGE_M_Y / YEAR_S * FLOOD_OVER_MEAN);
    route(S, sinks_xyz, q, springs_xyz);
    return S;
}

// fastnet.py's loop: every stage, each grown beside the passages of those before it
inline std::vector<Stage> network(const Site& site, const Rock& rock, const NetParams& a, const std::vector<double>& rises) {
    std::vector<Stage> out;
    std::vector<double> old;
    for (size_t k = 0; k < rises.size(); ++k) {
        out.push_back(stage(site, rock, a, rises[k], int(k), old));
        old.insert(old.end(), out.back().nodes.begin(), out.back().nodes.end());
    }
    return out;
}

// sections.py's passages, as sections.build calls passages_build: each passage's points (p, W, H, kind, floor, tube,
// stage, active, branch) and the merged skeleton
struct Passages {
    std::vector<double> p, W, H, floor, tube;
    std::vector<int32_t> kind, stage, branch;
    std::vector<uint8_t> active;
    std::vector<double> sk_nodes, sk_diss;
    std::vector<int32_t> sk_edges, sk_kind, sk_first;
    std::vector<uint8_t> sk_active, sk_used;
    int32_t counts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

constexpr double STAGE_SPAN_FIRST = 1.0, STAGE_SPAN_LAST = 0.6;   // sections.STAGE_SPAN's ends
constexpr double R_MU = 0.3629, R_SD = 0.6312, RIVER_WIDTH = 7.2;    // sections.py's
constexpr double WANDER[2][2] = {{25.0, 0.03}, {60.0, 0.025}};
constexpr double MEANDERS[2][3] = {{10.0, -0.19, 12.0}, {25.0, 0.14, 30.0}};

// numpy.linspace(start, stop, n): i * ((stop - start) / (n - 1)) + start, the last exactly stop
inline std::vector<double> np_linspace(double start, double stop, int n) {
    std::vector<double> y(static_cast<size_t>(std::max(n, 0)));
    if (n == 1) { y[0] = start; return y; }
    const double step = (stop - start) / double(n - 1);
    for (int i = 0; i < n; ++i) y[size_t(i)] = double(i) * step + start;
    if (n > 1) y[size_t(n - 1)] = stop;
    return y;
}

// sections.build (its packing and the one native call): `size` the province's passages over the surveys' sizes
inline Passages passages(const std::vector<Stage>& net, int ny, int nx, double dx, const std::vector<double>& joints_deg,
                         double size, uint64_t seed) {
    Passages P;
    const int n_st = int(net.size());
    std::vector<int64_t> node_off{0}, edge_off{0};
    std::vector<double> xyz, vad, fl, wts;
    std::vector<int32_t> ed;
    double seg = 0;
    for (const Stage& S : net) {
        xyz.insert(xyz.end(), S.nodes.begin(), S.nodes.end());
        for (int8_t v : S.vadose) vad.push_back(double(v));
        ed.insert(ed.end(), S.edges.begin(), S.edges.end());
        fl.insert(fl.end(), S.flow.begin(), S.flow.end());
        wts.insert(wts.end(), S.wt.begin(), S.wt.end());
        node_off.push_back(node_off.back() + int64_t(S.nodes.size() / 3));
        edge_off.push_back(edge_off.back() + int64_t(S.edges.size() / 2));
        for (size_t e = 0; e * 2 < S.edges.size(); ++e) {
            const double* a = &S.nodes[3 * size_t(S.edges[2 * e])];
            const double* b = &S.nodes[3 * size_t(S.edges[2 * e + 1])];
            seg += std::sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]) + (b[2] - a[2]) * (b[2] - a[2]));
        }
    }
    const std::vector<double> spans = n_st > 1 ? np_linspace(STAGE_SPAN_FIRST, STAGE_SPAN_LAST, n_st)
                                               : std::vector<double>{STAGE_SPAN_FIRST};
    std::vector<double> jr;
    for (double d : joints_deg) jr.push_back(deg2rad(d));
    const double wl[2] = {WANDER[0][0], WANDER[1][0]}, wa[2] = {WANDER[0][1], WANDER[1][1]};
    const double* sc = &MEANDERS[0][0];
    const double step = 1.0;
    BuildParams bp{step, 0.4, 0.45, 30.0, 0.6, 2.0, 0.3, 0.22, 3.0, 5.0, RIVER_WIDTH, R_MU + std::log(size), R_SD,
                   30.0, -8.0, dx, n_st, seed};
    const int64_t n_edges = int64_t(ed.size() / 2);
    const int64_t cap = int64_t(1.6 * seg / step) + 20 * n_edges + 1000;
    P.p.resize(size_t(cap) * 3); P.W.resize(size_t(cap)); P.H.resize(size_t(cap)); P.kind.resize(size_t(cap));
    P.floor.resize(size_t(cap)); P.tube.resize(size_t(cap)); P.stage.resize(size_t(cap)); P.active.resize(size_t(cap));
    P.branch.resize(size_t(cap));
    const int64_t cn = int64_t(xyz.size() / 3), ce = n_edges;
    P.sk_nodes.resize(size_t(cn) * 3); P.sk_edges.resize(size_t(ce) * 2); P.sk_kind.resize(size_t(ce));
    P.sk_first.resize(size_t(ce)); P.sk_active.resize(size_t(ce)); P.sk_diss.resize(size_t(ce)); P.sk_used.resize(size_t(ce));
    const int64_t m = passages_build(&bp, node_off.data(), xyz.data(), vad.data(), edge_off.data(), ed.data(), fl.data(),
                                     spans.data(), ny, nx, wts.data(), int(jr.size()), jr.data(), 2, wl, wa, 2, sc, cap,
                                     P.p.data(), P.W.data(), P.H.data(), P.kind.data(), P.floor.data(), P.tube.data(),
                                     P.stage.data(), P.active.data(), P.branch.data(), cn, P.sk_nodes.data(), ce,
                                     P.sk_edges.data(), P.sk_kind.data(), P.sk_first.data(), P.sk_active.data(),
                                     P.sk_diss.data(), P.sk_used.data(), P.counts);
    const size_t n = size_t(std::max<int64_t>(m, 0));
    P.p.resize(n * 3); P.W.resize(n); P.H.resize(n); P.kind.resize(n); P.floor.resize(n); P.tube.resize(n);
    P.stage.resize(n); P.active.resize(n); P.branch.resize(n);
    const size_t nP = size_t(P.counts[1]), nE = size_t(P.counts[2]);
    P.sk_nodes.resize(nP * 3); P.sk_edges.resize(nE * 2); P.sk_kind.resize(nE); P.sk_first.resize(nE);
    P.sk_active.resize(nE); P.sk_diss.resize(nE); P.sk_used.resize(nE);
    return P;
}

// carve.py's segments: each pair of a branch's consecutive points a segment, its section at each end and their mean,
// its floor, tube, kind, branch, activity and opening from its first point, and the ground over its middle; then each
// mouth (x, y, z, width) a recess, a short segment set out from the hill by 0.6 of its radius (numpy's gradient of the
// ground, sampled as map_coordinates samples it) and 1.6 times the mouth wide. (carve.py's chambers where three
// passages meet are off: their width threshold, 1e9 m, admits none.)
struct Segments {
    std::vector<double> A, B, W, H, W0, H0, W1, H1, FL, TB, G, ACT, OPN;
    std::vector<int32_t> KD, BR;
    size_t size() const { return W.size(); }
};

constexpr int32_t KIND_RECESS = 4;   // carve.py's RECESS

inline Segments segments(size_t n, const double* p, const double* Wp, const double* Hp, const double* floor_,
                         const double* tube, const int32_t* kind, const int32_t* branch, const uint8_t* active,
                         const float* open, int ny, int nx, const double* ground, double dx, size_t n_mouths,
                         const double* mouths) {
    Segments S;
    auto add = [&](const double* a, const double* b, double w, double h, double w0, double h0, double w1, double h1,
                   double fl, double tb, int32_t kd, int32_t br, double act, double opn) {
        S.A.insert(S.A.end(), a, a + 3); S.B.insert(S.B.end(), b, b + 3);
        S.W.push_back(w); S.H.push_back(h); S.W0.push_back(w0); S.H0.push_back(h0); S.W1.push_back(w1); S.H1.push_back(h1);
        S.FL.push_back(fl); S.TB.push_back(tb); S.KD.push_back(kd); S.BR.push_back(br); S.ACT.push_back(act);
        S.OPN.push_back(opn);
    };
    for (size_t i = 0; i + 1 < n; ++i) {
        if (branch[i] != branch[i + 1]) continue;
        add(p + 3 * i, p + 3 * (i + 1), 0.5 * (Wp[i] + Wp[i + 1]), 0.5 * (Hp[i] + Hp[i + 1]), Wp[i], Hp[i], Wp[i + 1],
            Hp[i + 1], floor_[i], tube[i], kind[i], branch[i], active[i] ? 1.0 : 0.0, open ? double(open[i]) : 0.0);
    }
    if (n_mouths) {
        // numpy.gradient(ground, dx): central differences inside, one-sided at the edges; rows first (y), then columns
        std::vector<double> gy(size_t(ny) * nx), gx(size_t(ny) * nx);
        for (int r = 0; r < ny; ++r)
            for (int c = 0; c < nx; ++c) {
                const size_t k = size_t(r) * nx + c;
                gy[k] = ny < 2 ? 0.0 : r == 0 ? (ground[k + nx] - ground[k]) / dx
                      : r == ny - 1 ? (ground[k] - ground[k - nx]) / dx : (ground[k + nx] - ground[k - nx]) / (2.0 * dx);
                gx[k] = nx < 2 ? 0.0 : c == 0 ? (ground[k + 1] - ground[k]) / dx
                      : c == nx - 1 ? (ground[k] - ground[k - 1]) / dx : (ground[k + 1] - ground[k - 1]) / (2.0 * dx);
            }
        int32_t k_br = -100000;
        for (size_t m = 0; m < n_mouths; ++m) {
            const double* q = mouths + 4 * m;
            const double sx = at_xy(gx.data(), ny, nx, dx, q[0], q[1]), sy = at_xy(gy.data(), ny, nx, dx, q[0], q[1]);
            double ox = -sx, oy = -sy;
            const double nrm = std::max(std::sqrt(ox * ox + oy * oy), 1e-6);
            ox /= nrm; oy /= nrm;
            const double R = 0.8 * std::max(q[3], 4.0);
            const double c[3] = {q[0] + ox * (0.6 * R), q[1] + oy * (0.6 * R), q[2]};
            const double d[3] = {c[0] + 0.0, c[1] + 0.0, c[2] + 0.01};
            add(c, d, 2 * R, 2 * R, 2 * R, 2 * R, 2 * R, 2 * R, 0.0, 1.0, KIND_RECESS, k_br--, 0.0, 0.0);
        }
    }
    S.G.resize(S.size());
    for (size_t i = 0; i < S.size(); ++i) {
        const double mx = 0.5 * (S.A[3 * i] + S.B[3 * i]), my = 0.5 * (S.A[3 * i + 1] + S.B[3 * i + 1]);
        S.G[i] = ground ? at_xy(ground, ny, nx, dx, mx, my) : 1e9;
    }
    return S;
}

}  // namespace cavegen

extern "C" {

struct CavegenNetParams {
    double spacing, vstep, rock_var, f_vadose, f_horizon, f_down, f_shaft, f_joint, f_old, cohesion;
    int deadends, loops, sinks, springs;
    uint64_t seed;
};

// The network of a site: an opaque handle (cavegen_network_free), its stages read with the calls below.
void* cavegen_network(int ny, int nx, double dx, const double* H, const double* filled, const double* area,
                      int has_outlet, const double* outlet, double top, double base, int n_hz, const double* hz,
                      int n_joints, const double* joints_deg, const CavegenNetParams* p, int n_stages, const double* rises) {
    cavegen::Site site;
    site.ny = ny; site.nx = nx; site.dx = dx; site.H = H; site.filled = filled; site.area = area;
    site.has_outlet = has_outlet != 0;
    if (site.has_outlet) for (int i = 0; i < 3; ++i) site.outlet[i] = outlet[i];
    cavegen::Rock rock;
    rock.top = top; rock.base = base;
    rock.horizons.assign(hz, hz + n_hz);
    rock.joints_deg.assign(joints_deg, joints_deg + n_joints);
    cavegen::NetParams a;
    a.spacing = p->spacing; a.vstep = p->vstep; a.rock_var = p->rock_var; a.f_vadose = p->f_vadose;
    a.f_horizon = p->f_horizon; a.f_down = p->f_down; a.f_shaft = p->f_shaft; a.f_joint = p->f_joint; a.f_old = p->f_old;
    a.cohesion = p->cohesion; a.deadends = p->deadends; a.loops = p->loops; a.sinks = p->sinks; a.springs = p->springs;
    a.seed = p->seed;
    return new std::vector<cavegen::Stage>(cavegen::network(site, rock, a, std::vector<double>(rises, rises + n_stages)));
}

void cavegen_network_free(void* h) { delete static_cast<std::vector<cavegen::Stage>*>(h); }

// sizes of stage k: [nodes, edges, sinks, springs, routed, counts 0-5]
void cavegen_network_sizes(void* h, int k, int64_t* out) {
    const auto& S = (*static_cast<std::vector<cavegen::Stage>*>(h))[size_t(k)];
    out[0] = int64_t(S.nodes.size() / 3); out[1] = int64_t(S.edges.size() / 2);
    out[2] = int64_t(S.sinks.size()); out[3] = int64_t(S.springs.size()); out[4] = S.routed;
    for (int i = 0; i < 6; ++i) out[5 + i] = S.counts[i];
}

// stage k's arrays into the caller's: nodes (n x 3), vadose (n), edges (m x 2), flow (m), sinks (s x 4 doubles and
// s x 3 ints: kind, row, col), springs (p x 3 doubles and p x 2 ints), the water table (ny x nx)
void cavegen_network_read(void* h, int k, double* nodes, int8_t* vadose, int32_t* edges, double* flow, double* sinks_f,
                          int32_t* sinks_i, double* springs_f, int32_t* springs_i, double* wt) {
    const auto& S = (*static_cast<std::vector<cavegen::Stage>*>(h))[size_t(k)];
    std::copy(S.nodes.begin(), S.nodes.end(), nodes);
    std::copy(S.vadose.begin(), S.vadose.end(), vadose);
    std::copy(S.edges.begin(), S.edges.end(), edges);
    std::copy(S.flow.begin(), S.flow.end(), flow);
    for (size_t i = 0; i < S.sinks.size(); ++i) {
        const auto& q = S.sinks[i];
        sinks_f[4 * i] = q.x; sinks_f[4 * i + 1] = q.y; sinks_f[4 * i + 2] = q.z; sinks_f[4 * i + 3] = q.km2;
        sinks_i[3 * i] = q.kind; sinks_i[3 * i + 1] = q.r; sinks_i[3 * i + 2] = q.c;
    }
    for (size_t i = 0; i < S.springs.size(); ++i) {
        const auto& q = S.springs[i];
        springs_f[3 * i] = q.x; springs_f[3 * i + 1] = q.y; springs_f[3 * i + 2] = q.z;
        springs_i[2 * i] = q.r; springs_i[2 * i + 1] = q.c;
    }
    std::copy(S.wt.begin(), S.wt.end(), wt);
}

// The passages of a network (a cavegen_network handle): an opaque handle (cavegen_passages_free).
void* cavegen_passages(void* net, int ny, int nx, double dx, int n_joints, const double* joints_deg, double size,
                       uint64_t seed) {
    const auto& N = *static_cast<std::vector<cavegen::Stage>*>(net);
    return new cavegen::Passages(cavegen::passages(N, ny, nx, dx, std::vector<double>(joints_deg, joints_deg + n_joints),
                                                   size, seed));
}

void cavegen_passages_free(void* h) { delete static_cast<cavegen::Passages*>(h); }

// sizes: [points, skeleton nodes, skeleton edges, counts 0-7]
void cavegen_passages_sizes(void* h, int64_t* out) {
    const auto& P = *static_cast<cavegen::Passages*>(h);
    out[0] = int64_t(P.W.size()); out[1] = int64_t(P.sk_nodes.size() / 3); out[2] = int64_t(P.sk_kind.size());
    for (int i = 0; i < 8; ++i) out[3 + i] = P.counts[i];
}

void cavegen_passages_read(void* h, double* p, double* W, double* H, int32_t* kind, double* floor, double* tube,
                           int32_t* stage, uint8_t* active, int32_t* branch, double* sk_nodes, int32_t* sk_edges,
                           int32_t* sk_kind, int32_t* sk_first, uint8_t* sk_active, double* sk_diss, uint8_t* sk_used) {
    const auto& P = *static_cast<cavegen::Passages*>(h);
    std::copy(P.p.begin(), P.p.end(), p); std::copy(P.W.begin(), P.W.end(), W); std::copy(P.H.begin(), P.H.end(), H);
    std::copy(P.kind.begin(), P.kind.end(), kind); std::copy(P.floor.begin(), P.floor.end(), floor);
    std::copy(P.tube.begin(), P.tube.end(), tube); std::copy(P.stage.begin(), P.stage.end(), stage);
    std::copy(P.active.begin(), P.active.end(), active); std::copy(P.branch.begin(), P.branch.end(), branch);
    std::copy(P.sk_nodes.begin(), P.sk_nodes.end(), sk_nodes); std::copy(P.sk_edges.begin(), P.sk_edges.end(), sk_edges);
    std::copy(P.sk_kind.begin(), P.sk_kind.end(), sk_kind); std::copy(P.sk_first.begin(), P.sk_first.end(), sk_first);
    std::copy(P.sk_active.begin(), P.sk_active.end(), sk_active); std::copy(P.sk_diss.begin(), P.sk_diss.end(), sk_diss);
    std::copy(P.sk_used.begin(), P.sk_used.end(), sk_used);
}

// carve.py's segments (cavegen::segments) into caller arrays sized n_points - 1 + n_mouths; returns the count
int64_t cavegen_segments(int64_t n, const double* p, const double* W, const double* H, const double* floor_,
                         const double* tube, const int32_t* kind, const int32_t* branch, const uint8_t* active,
                         const float* open, int ny, int nx, const double* ground, double dx, int64_t n_mouths,
                         const double* mouths, double* A, double* B, double* oW, double* oH, double* W0, double* H0,
                         double* W1, double* H1, double* FL, double* TB, int32_t* KD, int32_t* BR, double* G,
                         double* ACT, double* OPN) {
    const cavegen::Segments S = cavegen::segments(size_t(n), p, W, H, floor_, tube, kind, branch, active, open, ny, nx,
                                                  ground, dx, size_t(n_mouths), mouths);
    std::copy(S.A.begin(), S.A.end(), A); std::copy(S.B.begin(), S.B.end(), B);
    std::copy(S.W.begin(), S.W.end(), oW); std::copy(S.H.begin(), S.H.end(), oH);
    std::copy(S.W0.begin(), S.W0.end(), W0); std::copy(S.H0.begin(), S.H0.end(), H0);
    std::copy(S.W1.begin(), S.W1.end(), W1); std::copy(S.H1.begin(), S.H1.end(), H1);
    std::copy(S.FL.begin(), S.FL.end(), FL); std::copy(S.TB.begin(), S.TB.end(), TB);
    std::copy(S.KD.begin(), S.KD.end(), KD); std::copy(S.BR.begin(), S.BR.end(), BR);
    std::copy(S.G.begin(), S.G.end(), G); std::copy(S.ACT.begin(), S.ACT.end(), ACT); std::copy(S.OPN.begin(), S.OPN.end(), OPN);
    return int64_t(S.size());
}

}  // extern "C"
