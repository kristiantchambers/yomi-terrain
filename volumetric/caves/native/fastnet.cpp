// The cave network's growth, native (the owner, 27 Oct: "do c++ or something so that it's as fast as possible").
//
// On a lattice graph (CSR: indptr, indices, cost per directed step), as KarstNSim grows it but each search local:
// - grow: the sinks in order (largest catchment first); the first reaches a spring by its cheapest path; each next one
//   joins the network where its own path's cost plus `cohesion` times the network's cost from there to its spring is
//   least (water already flowing enlarges its conduit, so the next sink's water is drawn into it: tributaries meet
//   trunks). Each search stops as soon as nothing cheaper can be found.
// - deadends: from given points near the network, the cheapest way to it (side passages ending blind), each at most
//   max_cost long.
// - connect: the cheapest path between given pairs of network nodes (loops: a second route between two passages close
//   in space but far apart along the network).
// Out: each node's parent toward its spring (-1 not in the network, -2 a spring) and its cost to the spring along it.
//
// No dependencies beyond the standard library, so it can move into tdrt's runtime as it is. Built by fastnet.py:
// clang++ -O3 -std=c++17 -shared -fPIC.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <limits>
#include <random>

#include "caves_rng.h"
#include <queue>
#include <utility>
#include <vector>

namespace {

struct Search {
    std::vector<double> dist;
    std::vector<int32_t> prev;
    std::vector<int32_t> touched;
    explicit Search(int n) : dist(n, std::numeric_limits<double>::infinity()), prev(n, -1) {}
    void reset() {
        for (int32_t v : touched) {
            dist[v] = std::numeric_limits<double>::infinity();
            prev[v] = -1;
        }
        touched.clear();
    }
};

using Item = std::pair<double, int32_t>;

// Adds the path from `from` (searched back through prev) to `join` (already in the network) to the network.
void attach_path(Search& s, int32_t from, int32_t join, int32_t* parent, double* to_spring) {
    int32_t v = join;
    while (v != from) {
        int32_t u = s.prev[v];
        if (u < 0) break;
        if (parent[u] == -1) {
            parent[u] = v;
            to_spring[u] = (s.dist[v] - s.dist[u]) + to_spring[v];
        }
        v = u;
    }
}

}  // namespace

extern "C" {

// The growth by a join-cost field: phi[v], the least of (the cost from v to a network node u) + cohesion x (u's cost to
// its spring), over the whole lattice, and toward[v] the next step on that way. The network only grows, so the field only
// falls: each new path's nodes are pushed with their own join cost and the fall spreads from them alone (a decrease-only
// Dijkstra). A sink's join is then phi[sink] and its path the toward steps: the same least join cost a search from the
// sink finds (fastnet_grow_search), without a search over most of the lattice per sink (on a 2 km deep site the stopping
// cost, half the network's cost to its spring, is kilometres: each sink's search swept the whole lattice).
int fastnet_grow(int n, const int64_t* indptr, const int32_t* indices, const double* cost,
                 int n_springs, const int32_t* springs, int n_sinks, const int32_t* sinks, double cohesion,
                 int32_t* parent, double* to_spring) {
    const double INF = std::numeric_limits<double>::infinity();
    std::vector<double> phi(n, INF);
    std::vector<int32_t> toward(n, -1);
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> q;
    for (int i = 0; i < n; ++i) { parent[i] = -1; to_spring[i] = INF; }
    auto seed = [&](int32_t v) {   // a network node: its own join cost
        double c = cohesion * to_spring[v];
        if (c < phi[v]) { phi[v] = c; toward[v] = -1; q.push({c, v}); }
    };
    auto spread = [&]() {
        while (!q.empty()) {
            auto [d, u] = q.top(); q.pop();
            if (d > phi[u]) continue;
            for (int64_t e = indptr[u]; e < indptr[u + 1]; ++e) {
                int32_t v = indices[e];
                double nd = d + cost[e];
                if (nd < phi[v]) { phi[v] = nd; toward[v] = u; q.push({nd, v}); }
            }
        }
    };
    for (int k = 0; k < n_springs; ++k) { parent[springs[k]] = -2; to_spring[springs[k]] = 0.0; seed(springs[k]); }
    spread();
    int joined = 0;
    std::vector<int32_t> path;
    for (int k = 0; k < n_sinks; ++k) {
        int32_t src = sinks[k];
        if (src < 0) continue;
        if (parent[src] != -1) { ++joined; continue; }
        if (std::isinf(phi[src])) continue;
        path.clear();   // src to its join along the toward steps (through any network node on the way, as the search
        int32_t v = src;   // from the sink joins both stretches)
        while (toward[v] >= 0) { path.push_back(v); v = toward[v]; }
        if (parent[v] == -1) continue;
        for (size_t i = path.size(); i-- > 0;) {   // from the join back to the sink: each its step's cost on
            int32_t a = path[i], b = (i + 1 < path.size()) ? path[i + 1] : v;
            if (parent[a] != -1) continue;
            double c = INF;
            for (int64_t e = indptr[a]; e < indptr[a + 1]; ++e) if (indices[e] == b) c = std::min(c, cost[e]);
            parent[a] = b; to_spring[a] = c + to_spring[b];
        }
        for (int32_t a : path) seed(a);
        spread();
        ++joined;
    }
    return joined;
}

// The growth by a search from each sink (the reference fastnet_grow was checked against): the same joins, slow on a
// deep site.
int fastnet_grow_search(int n, const int64_t* indptr, const int32_t* indices, const double* cost,
                 int n_springs, const int32_t* springs, int n_sinks, const int32_t* sinks, double cohesion,
                 int32_t* parent, double* to_spring) {
    for (int i = 0; i < n; ++i) {
        parent[i] = -1;
        to_spring[i] = std::numeric_limits<double>::infinity();
    }
    for (int k = 0; k < n_springs; ++k) {
        parent[springs[k]] = -2;
        to_spring[springs[k]] = 0.0;
    }
    Search s(n);
    int joined = 0;
    for (int k = 0; k < n_sinks; ++k) {
        int32_t src = sinks[k];
        if (src < 0) continue;
        if (parent[src] != -1) { ++joined; continue; }
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> q;
        s.dist[src] = 0.0; s.touched.push_back(src);
        q.push({0.0, src});
        double best = std::numeric_limits<double>::infinity();
        int32_t best_node = -1;
        while (!q.empty()) {
            auto [d, u] = q.top(); q.pop();
            if (d > s.dist[u]) continue;
            if (d >= best) break;
            if (parent[u] != -1) {
                double c = d + cohesion * to_spring[u];
                if (c < best) { best = c; best_node = u; }
            }
            for (int64_t e = indptr[u]; e < indptr[u + 1]; ++e) {
                int32_t v = indices[e];
                double nd = d + cost[e];
                if (nd < s.dist[v]) {
                    if (std::isinf(s.dist[v])) s.touched.push_back(v);
                    s.dist[v] = nd; s.prev[v] = u;
                    q.push({nd, v});
                }
            }
        }
        if (best_node >= 0) {
            attach_path(s, src, best_node, parent, to_spring);
            ++joined;
        }
        s.reset();
    }
    return joined;
}

int fastnet_deadends(int n, const int64_t* indptr, const int32_t* indices, const double* cost, int n_pts,
                     const int32_t* pts, double max_cost, int32_t* parent, double* to_spring) {
    Search s(n);
    int added = 0;
    for (int k = 0; k < n_pts; ++k) {
        int32_t src = pts[k];
        if (src < 0 || parent[src] != -1) continue;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> q;
        s.dist[src] = 0.0; s.touched.push_back(src);
        q.push({0.0, src});
        int32_t hit = -1;
        while (!q.empty()) {
            auto [d, u] = q.top(); q.pop();
            if (d > s.dist[u]) continue;
            if (d > max_cost) break;
            if (parent[u] != -1) { hit = u; break; }
            for (int64_t e = indptr[u]; e < indptr[u + 1]; ++e) {
                int32_t v = indices[e];
                double nd = d + cost[e];
                if (nd < s.dist[v]) {
                    if (std::isinf(s.dist[v])) s.touched.push_back(v);
                    s.dist[v] = nd; s.prev[v] = u;
                    q.push({nd, v});
                }
            }
        }
        if (hit >= 0) { attach_path(s, src, hit, parent, to_spring); ++added; }
        s.reset();
    }
    return added;
}

int fastnet_connect(int n, const int64_t* indptr, const int32_t* indices, const double* cost, int n_pairs,
                    const int32_t* a, const int32_t* b, double max_cost, int cap, int32_t* out_edges) {
    // the cheapest path between each pair (a loop: a second route between two passages far apart along the network),
    // its steps appended to out_edges (pairs of nodes, at most cap); returns the number of steps written
    Search s(n);
    int m = 0;
    for (int k = 0; k < n_pairs; ++k) {
        int32_t src = a[k], dst = b[k];
        if (src < 0 || dst < 0) continue;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> q;
        s.dist[src] = 0.0; s.touched.push_back(src);
        q.push({0.0, src});
        bool found = false;
        while (!q.empty()) {
            auto [d, u] = q.top(); q.pop();
            if (d > s.dist[u]) continue;
            if (d > max_cost) break;
            if (u == dst) { found = true; break; }
            for (int64_t e = indptr[u]; e < indptr[u + 1]; ++e) {
                int32_t v = indices[e];
                double nd = d + cost[e];
                if (nd < s.dist[v]) {
                    if (std::isinf(s.dist[v])) s.touched.push_back(v);
                    s.dist[v] = nd; s.prev[v] = u;
                    q.push({nd, v});
                }
            }
        }
        if (found) {
            for (int32_t v = dst; v != src && s.prev[v] >= 0 && m < cap; v = s.prev[v]) {
                out_edges[2 * m] = s.prev[v]; out_edges[2 * m + 1] = v; ++m;
            }
        }
        s.reset();
    }
    return m;
}


// One stage, whole: the lattice built here (so its millions of steps never leave native code), the sinks and springs
// attached, the network grown, its dead ends and loops added. Inputs per column (ny x nx, row-major, columns every
// `spacing` from spacing/2): the stage's ground, its water table and the rock's cost variation (null: made here from
// the seed, caves_rng.h, the same on every platform). Levels: the vadose
// nodes' heights and whether each lies on an inception horizon. Out: the network's nodes (xyz, vadose flag) and its
// steps, at most cap_nodes / cap_edges; returns the node count (negative: a buffer too small).
struct StageParams {
    double spacing, vstep, z_base, z_top;
    double f_vadose, f_horizon, f_down, f_shaft, f_joint, f_old, cohesion, joint_tol;
    double dead_min, dead_max, dead_cost, loop_min, loop_max, loop_cost;
    double rock_var;
    int n_dead, n_loops;
    uint64_t seed;
};

int fastnet_stage(int ny, int nx, const double* ground, const double* wt, const double* noise,
                  int n_levels, const double* levels, const int8_t* on_horizon,
                  int n_joints, const double* joints_rad, const StageParams* prm,
                  int n_old, const double* old_xyz,
                  int n_sinks, const double* sinks_xyz, int n_springs, const double* springs_xyz,
                  int cap_nodes, double* out_xyz, int8_t* out_vadose, int cap_edges, int32_t* out_edges,
                  int32_t* out_counts) {
    const StageParams& P = *prm;
    const double sp = P.spacing;
    // the rock's own variation, exp(rock_var n), n a smooth random field at ~300 m (made here from the stage's seed
    // unless the caller passes one)
    std::vector<double> noise_own;
    if (!noise) {
        caves::Rng nr(P.seed ^ 0x5DEECE66DULL);
        std::vector<double> f(size_t(ny) * nx);
        for (double& v : f) v = nr.normal();
        double sig = 300.0 / sp / 2.0;
        int rad = int(4.0 * sig + 0.5);
        std::vector<double> w(2 * rad + 1); double sw = 0;
        for (int k = -rad; k <= rad; ++k) { w[k + rad] = std::exp(-0.5 * k * k / (sig * sig)); sw += w[k + rad]; }
        for (double& v : w) v /= sw;
        auto refl = [](int i, int n) { int p = 2 * n; int r = i % p; if (r < 0) r += p; return r < n ? r : p - 1 - r; };
        std::vector<double> t(f.size());
        for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) {
            double a = 0; for (int k = -rad; k <= rad; ++k) a += w[k + rad] * f[size_t(y) * nx + refl(x + k, nx)];
            t[size_t(y) * nx + x] = a;
        }
        for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) {
            double a = 0; for (int k = -rad; k <= rad; ++k) a += w[k + rad] * t[size_t(refl(y + k, ny)) * nx + x];
            f[size_t(y) * nx + x] = a;
        }
        double m = 0, v2 = 0;
        for (double v : f) m += v;
        m /= double(f.size());
        for (double v : f) v2 += (v - m) * (v - m);
        double sd = std::sqrt(v2 / double(f.size()));
        noise_own.resize(f.size());
        for (size_t i = 0; i < f.size(); ++i) noise_own[i] = std::exp(P.rock_var * f[i] / std::max(sd, 1e-9));
        noise = noise_own.data();
    }
    const int L = n_levels + 1;                     // layer 0 the water table, 1.. the vadose levels
    const int64_t ncol = int64_t(ny) * nx;
    std::vector<int32_t> id(size_t(L) * ncol, -1);
    std::vector<double> X, Y, Z;
    std::vector<int8_t> vad;
    std::vector<int32_t> colof;
    auto node = [&](int k, int64_t c) -> int32_t& { return id[size_t(k) * ncol + c]; };
    for (int k = 0; k < L; ++k) {
        for (int64_t c = 0; c < ncol; ++c) {
            double g = ground[c], w = wt[c];
            bool ok;
            double z;
            if (k == 0) { z = w; ok = (w < g - 2.0) && (w <= P.z_top); }
            else { z = levels[k - 1]; ok = (z > w + 2.0) && (z < g - 3.0); }
            if (!ok) continue;
            node(k, c) = int32_t(X.size());
            X.push_back((c % nx + 0.5) * sp); Y.push_back((c / nx + 0.5) * sp); Z.push_back(z);
            vad.push_back(k == 0 ? 0 : 1); colof.push_back(int32_t(c));
        }
    }
    const int32_t n_lat = int32_t(X.size());
    // the earlier stages' passages, marked on the lattice's cells (a cell either way)
    const int nz = int(std::ceil((P.z_top + 50.0 - P.z_base) / P.vstep)) + 2;
    std::vector<uint8_t> oldmark;
    auto cellz = [&](double z) { return std::min(std::max(int((z - P.z_base) / P.vstep), 0), nz - 1); };
    if (n_old > 0) {
        oldmark.assign(size_t(nz) * ncol, 0);
        for (int i = 0; i < n_old; ++i) {
            int ix = std::min(std::max(int(old_xyz[3 * i] / sp), 0), nx - 1);
            int iy = std::min(std::max(int(old_xyz[3 * i + 1] / sp), 0), ny - 1);
            int iz = cellz(old_xyz[3 * i + 2]);
            for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) for (int dz = -1; dz <= 1; ++dz) {
                int jx = ix + dx, jy = iy + dy, jz = iz + dz;
                if (jx < 0 || jy < 0 || jx >= nx || jy >= ny || jz < 0 || jz >= nz) continue;
                oldmark[size_t(jz) * ncol + size_t(jy) * nx + jx] = 1;
            }
        }
    }
    auto is_old = [&](int32_t v) {
        if (oldmark.empty() || v >= n_lat) return false;
        return oldmark[size_t(cellz(Z[v])) * ncol + colof[v]] != 0;
    };
    // the steps: generated twice (count, then fill) into a CSR
    static const int D16[8][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}, {2, 1}, {1, 2}, {-1, 2}, {2, -1}};
    static const int D8[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    auto joint_factor = [&](double ddx, double ddy) {
        if (std::hypot(ddx, ddy) < 1e-9) return 1.0;
        double az = std::atan2(ddx, ddy);
        for (int j = 0; j < n_joints; ++j) {
            double off = std::fmod(std::fabs(az - joints_rad[j]) + 2.0 * M_PI, M_PI);
            off = std::min(off, M_PI - off);
            if (off <= P.joint_tol) return P.f_joint;
        }
        return 1.0;
    };
    // (a lattice step's bearing is its direction's: the joint factor per direction, once, not an atan2 a step)
    double jf16[8], jf8[8];
    for (int k = 0; k < 8; ++k) { jf16[k] = joint_factor(D16[k][0], D16[k][1]); jf8[k] = joint_factor(D8[k][0], D8[k][1]); }
    // sinks and springs: a sink drops to the highest node under it within a cell; a spring meets the water table
    std::vector<int32_t> sink_node(n_sinks, -1), sink_top(n_sinks, -1);
    int32_t n_all = n_lat;
    for (int s = 0; s < n_sinks; ++s) {
        double sx = sinks_xyz[3 * s], sy = sinks_xyz[3 * s + 1], sz = sinks_xyz[3 * s + 2];
        int ix = int(sx / sp), iy = int(sy / sp);
        int32_t best = -1; double bz = -1e18;
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
            int jx = ix + dx, jy = iy + dy;
            if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
            if (std::hypot((jx + 0.5) * sp - sx, (jy + 0.5) * sp - sy) > sp) continue;
            for (int k = 0; k < L; ++k) {
                int32_t v = node(k, int64_t(jy) * nx + jx);
                if (v >= 0 && Z[v] < sz && Z[v] > bz) { bz = Z[v]; best = v; }
            }
        }
        if (best >= 0) { sink_top[s] = best; sink_node[s] = n_all++; }
    }
    std::vector<int32_t> spring_node;
    for (int s = 0; s < n_springs; ++s) {
        double qx = springs_xyz[3 * s], qy = springs_xyz[3 * s + 1], qz = springs_xyz[3 * s + 2];
        int ix = int(qx / sp), iy = int(qy / sp);
        int32_t best = -1; double bd = 80.0;
        for (int dy = -3; dy <= 3; ++dy) for (int dx = -3; dx <= 3; ++dx) {
            int jx = ix + dx, jy = iy + dy;
            if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
            int32_t v = node(0, int64_t(jy) * nx + jx);
            if (v < 0) continue;
            double d = std::sqrt((X[v] - qx) * (X[v] - qx) + (Y[v] - qy) * (Y[v] - qy) + (Z[v] - qz) * (Z[v] - qz));
            if (d < bd) { bd = d; best = v; }
        }
        if (best >= 0 && std::find(spring_node.begin(), spring_node.end(), best) == spring_node.end()) spring_node.push_back(best);
    }
    std::vector<int64_t> indptr(size_t(n_all) + 1, 0);
    std::vector<int32_t> indices;
    std::vector<double> cost;
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<int64_t> fill;
        if (pass == 1) {
            for (int32_t i = 0; i < n_all; ++i) indptr[i + 1] += indptr[i];
            indices.resize(size_t(indptr[n_all])); cost.resize(size_t(indptr[n_all]));
            fill.assign(indptr.begin(), indptr.end() - 1);
        }
        auto step = [&](int32_t a, int32_t b, double c) {
            if (pass == 0) { ++indptr[a + 1]; ++indptr[b + 1]; return; }
            indices[size_t(fill[a])] = b; cost[size_t(fill[a]++)] = c;
            indices[size_t(fill[b])] = a; cost[size_t(fill[b]++)] = c;
        };
        auto edge = [&](int32_t a, int32_t b, double f, double fj) {
            if (pass == 0) { step(a, b, 0.0); return; }   // (the counting pass needs no cost)
            double ddx = X[b] - X[a], ddy = Y[b] - Y[a], ddz = Z[b] - Z[a];
            double le = std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz);
            double c = le * f * fj * 0.5 * (noise[colof[a]] + noise[colof[b]]);
            if (is_old(a) && is_old(b)) c *= P.f_old;
            step(a, b, c);
        };
        for (int k = 0; k < L; ++k) {
            double f = k == 0 ? 1.0 : (on_horizon[k - 1] ? P.f_horizon : P.f_vadose);
            for (int iy = 0; iy < ny; ++iy) for (int ix = 0; ix < nx; ++ix) {
                int32_t a = node(k, int64_t(iy) * nx + ix);
                if (a < 0) continue;
                for (int di = 0; di < 8; ++di) {
                    int jx = ix + D16[di][0], jy = iy + D16[di][1];
                    if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
                    int32_t b = node(k, int64_t(jy) * nx + jx);
                    if (b >= 0) edge(a, b, f, jf16[di]);
                }
                if (k >= 2) {   // descending to a neighbour one level down
                    for (int di = 0; di < 8; ++di) {
                        int jx = ix + D8[di][0], jy = iy + D8[di][1];
                        if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
                        int32_t b = node(k - 1, int64_t(jy) * nx + jx);
                        if (b >= 0) edge(a, b, P.f_down, jf8[di]);
                    }
                }
            }
        }
        // shafts: each node to the next node below it in its column
        for (int64_t c = 0; c < ncol; ++c) {
            int32_t below = node(0, c);
            for (int k = 1; k < L; ++k) {
                int32_t v = node(k, c);
                if (v < 0) continue;
                if (below >= 0) {
                    double le = Z[v] - Z[below];
                    double cc = le * P.f_shaft * noise[c];
                    if (is_old(v) && is_old(below)) cc *= P.f_old;
                    step(v, below, cc);
                }
                below = v;
            }
        }
        for (int s = 0; s < n_sinks; ++s) {
            if (sink_node[s] < 0) continue;
            int32_t t = sink_top[s];
            double ddx = X[t] - sinks_xyz[3 * s], ddy = Y[t] - sinks_xyz[3 * s + 1], ddz = Z[t] - sinks_xyz[3 * s + 2];
            step(sink_node[s], t, std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz) * P.f_shaft);
        }
    }
    for (int s = 0; s < n_sinks; ++s) {
        if (sink_node[s] < 0) continue;
        X.push_back(sinks_xyz[3 * s]); Y.push_back(sinks_xyz[3 * s + 1]); Z.push_back(sinks_xyz[3 * s + 2]);
        vad.push_back(1); colof.push_back(-1);
    }
    // growth
    std::vector<int32_t> parent(n_all);
    std::vector<double> to_spring(n_all);
    std::vector<int32_t> sinks_v;
    for (int s = 0; s < n_sinks; ++s) if (sink_node[s] >= 0) sinks_v.push_back(sink_node[s]);
    const char* how = std::getenv("FASTNET_GROW");   // (FASTNET_GROW=search: the reference, a search from each sink)
    auto grow = (how && std::string(how) == "search") ? fastnet_grow_search : fastnet_grow;
    int joined = grow(n_all, indptr.data(), indices.data(), cost.data(), int(spring_node.size()),
                              spring_node.data(), int(sinks_v.size()), sinks_v.data(), P.cohesion, parent.data(),
                              to_spring.data());
    // dead ends: from lattice nodes dead_min-dead_max off the network in plan (a column distance by chamfer steps)
    caves::Rng rng(P.seed);
    {
        std::vector<double> cd(size_t(ncol), 1e18);
        std::priority_queue<std::pair<double, int64_t>, std::vector<std::pair<double, int64_t>>, std::greater<>> q;
        for (int32_t v = 0; v < n_lat; ++v) if (parent[v] != -1 && cd[colof[v]] > 0) { cd[colof[v]] = 0; q.push({0.0, colof[v]}); }
        while (!q.empty()) {
            auto [d, c] = q.top(); q.pop();
            if (d > cd[c] || d > P.dead_max) continue;
            int ix = int(c % nx), iy = int(c / nx);
            for (const auto& o : D8) {
                int jx = ix + o[0], jy = iy + o[1];
                if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
                double nd = d + sp * std::hypot(double(o[0]), double(o[1]));
                int64_t cc = int64_t(jy) * nx + jx;
                if (nd < cd[cc]) { cd[cc] = nd; q.push({nd, cc}); }
            }
        }
        std::vector<int32_t> cand;
        for (int32_t v = 0; v < n_lat; ++v)
            if (parent[v] == -1 && cd[colof[v]] > P.dead_min && cd[colof[v]] < P.dead_max) cand.push_back(v);
        std::vector<int32_t> pts;
        for (int k = 0; k < P.n_dead && !cand.empty(); ++k) {
            size_t j = size_t(rng.below(cand.size()));
            pts.push_back(cand[j]); cand[j] = cand.back(); cand.pop_back();
        }
        fastnet_deadends(n_all, indptr.data(), indices.data(), cost.data(), int(pts.size()), pts.data(), P.dead_cost,
                         parent.data(), to_spring.data());
    }
    // loops: pairs of network nodes loop_min-loop_max apart in space but over three times that apart along it
    std::vector<int32_t> loop_edges;
    {
        std::vector<int32_t> net;
        for (int32_t v = 0; v < n_all; ++v) if (parent[v] != -1) net.push_back(v);
        // the network's own adjacency (the tree's steps)
        std::vector<std::vector<std::pair<int32_t, double>>> adj(n_all);
        for (int32_t v : net) if (parent[v] >= 0) {
            int32_t u = parent[v];
            double le = std::sqrt((X[u] - X[v]) * (X[u] - X[v]) + (Y[u] - Y[v]) * (Y[u] - Y[v]) + (Z[u] - Z[v]) * (Z[u] - Z[v]));
            adj[v].push_back({u, le}); adj[u].push_back({v, le});
        }
        std::vector<int32_t> pa, pb;
        std::vector<double> dn(n_all, std::numeric_limits<double>::infinity());
        std::vector<int32_t> touched;
        for (int tries = 0; tries < 6 * P.n_loops && int(pa.size()) < P.n_loops && net.size() > 10; ++tries) {
            int32_t u = net[size_t(rng.below(net.size()))];
            // network distances from u, up to 3 x loop_max
            std::priority_queue<Item, std::vector<Item>, std::greater<Item>> q;
            dn[u] = 0; touched.push_back(u); q.push({0.0, u});
            while (!q.empty()) {
                auto [d, a] = q.top(); q.pop();
                if (d > dn[a] || d > 3.0 * P.loop_max) continue;
                for (auto [b, le] : adj[a]) {
                    double nd = d + le;
                    if (nd < dn[b]) { if (std::isinf(dn[b])) touched.push_back(b); dn[b] = nd; q.push({nd, b}); }
                }
            }
            std::vector<int32_t> far;
            for (int32_t v : net) {
                double e = std::sqrt((X[u] - X[v]) * (X[u] - X[v]) + (Y[u] - Y[v]) * (Y[u] - Y[v]) + (Z[u] - Z[v]) * (Z[u] - Z[v]));
                if (e > P.loop_min && e < P.loop_max && dn[v] > 3.0 * e) far.push_back(v);
            }
            for (int32_t v : touched) dn[v] = std::numeric_limits<double>::infinity();
            touched.clear();
            if (!far.empty()) { pa.push_back(u); pb.push_back(far[size_t(rng.below(far.size()))]); }
        }
        if (!pa.empty()) {
            loop_edges.resize(2 * 4000);
            int m = fastnet_connect(n_all, indptr.data(), indices.data(), cost.data(), int(pa.size()), pa.data(), pb.data(),
                                    P.loop_cost, 4000, loop_edges.data());
            loop_edges.resize(2 * size_t(m));
        }
    }
    // out: the network's nodes and steps, renumbered
    std::vector<int32_t> remap(n_all, -1);
    int32_t nn = 0;
    auto take = [&](int32_t v) {
        if (remap[v] >= 0) return remap[v];
        if (nn >= cap_nodes) return int32_t(-1);
        remap[v] = nn; out_xyz[3 * nn] = X[v]; out_xyz[3 * nn + 1] = Y[v]; out_xyz[3 * nn + 2] = Z[v];
        out_vadose[nn] = vad[v]; return nn++;
    };
    int32_t ne = 0;
    bool overflow = false;
    auto put = [&](int32_t a, int32_t b) {
        int32_t ra = take(a), rb = take(b);
        if (ra < 0 || rb < 0 || ne >= cap_edges) { overflow = true; return; }
        out_edges[2 * ne] = ra; out_edges[2 * ne + 1] = rb; ++ne;
    };
    for (int32_t v = 0; v < n_all; ++v) if (parent[v] >= 0) put(v, parent[v]);
    for (size_t i = 0; i + 1 < loop_edges.size(); i += 2) put(loop_edges[i], loop_edges[i + 1]);
    out_counts[0] = nn; out_counts[1] = ne; out_counts[2] = joined; out_counts[3] = n_lat;
    out_counts[4] = int32_t(indptr[n_all] / 2); out_counts[5] = int32_t(spring_node.size());
    return overflow ? -1 : nn;
}

// A region's seed for one stream (caves_rng.h), for callers outside C++.
uint64_t fastnet_region_seed(uint64_t world, int64_t rx, int64_t ry, uint64_t stream) {
    return caves::region_seed(world, rx, ry, stream);
}

}  // extern "C"
