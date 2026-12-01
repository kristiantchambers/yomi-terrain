// The passage step's per-branch geometry, native (the owner, 27 Oct: "Move the lattice build and the passage step into
// C++ next, until a 2 x 2 km region is under a second"): sections.py's resample_branch, kinked, wander, stairs and
// meander, for all of a region's branches in one call, each branch with its own random stream (seed, branch), so a
// branch's shape does not depend on the order regions are baked in. The filters reproduce scipy.ndimage's (Gaussian
// truncated at 4 sigma; 'reflect', 'nearest' and 'wrap' edges) and numpy's gradient (second order inside, first at the
// ends; uneven spacing where given). Standard library only. Built by sections.py with clang++ -O3.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

#include "caves_rng.h"
#include "caves_passages.h"

using namespace caves;

extern "C" {

// Per branch (Q points q_off[b]..q_off[b+1]): resample at `step`, legs along the joints, wander, stairs. Out: the fine
// points, each one's branch and its position along the skeleton branch (for the edges' attributes); returns the count
// (negative: cap too small).
int passages_geometry(int n_br, const int64_t* q_off, const double* q_xyz, int n_joints, const double* joints_rad,
                      int n_wander, const double* wander_lam, const double* wander_amp, double step, uint64_t seed,
                      int64_t cap, double* out_xyz, int32_t* out_branch, double* out_t) {
    Vec joints(joints_rad, joints_rad + n_joints), lams(wander_lam, wander_lam + n_wander), amps(wander_amp, wander_amp + n_wander);
    int64_t m = 0;
    for (int b = 0; b < n_br; ++b) {
        caves::Rng rng(caves::region_seed(seed, b, 0, 1));
        Path Q;
        for (int64_t i = q_off[b]; i < q_off[b + 1]; ++i) { Q.x.push_back(q_xyz[3 * i]); Q.y.push_back(q_xyz[3 * i + 1]); Q.z.push_back(q_xyz[3 * i + 2]); }
        if (Q.size() < 2) continue;
        Vec t;
        Path C = resample(Q, step, t);
        if (n_joints > 0) {
            Path C2 = kinked(C, joints, rng);
            if (C2.size() != C.size()) {
                double tl = t.back(); int k2 = int(C2.size()); t.resize(k2);
                for (int i = 0; i < k2; ++i) t[i] = k2 > 1 ? tl * i / (k2 - 1) : 0.0;
            }
            C = C2;
        }
        wander(C, rng, lams, amps);
        stairs(C, rng);
        if (m + int64_t(C.size()) > cap) return -1;
        for (size_t i = 0; i < C.size(); ++i, ++m) {
            out_xyz[3 * m] = C.x[i]; out_xyz[3 * m + 1] = C.y[i]; out_xyz[3 * m + 2] = C.z[i];
            out_branch[m] = b; out_t[m] = t[i];
        }
    }
    return int(m);
}

// The meanders on every branch (points grouped by branch, b_off[k]..b_off[k+1]), W and fac per point, in place.
void passages_meander(int n_br, const int64_t* b_off, double* xyz, const double* W, const double* fac,
                      int n_scales, const double* scales, uint64_t seed) {
    for (int b = 0; b < n_br; ++b) {
        caves::Rng rng(caves::region_seed(seed, b, 0, 2));
        int64_t a = b_off[b], e = b_off[b + 1];
        Path C;
        for (int64_t i = a; i < e; ++i) { C.x.push_back(xyz[3 * i]); C.y.push_back(xyz[3 * i + 1]); C.z.push_back(xyz[3 * i + 2]); }
        meander(C, W + a, fac + a, rng, scales, n_scales);
        for (int64_t i = a; i < e; ++i) { xyz[3 * i] = C.x[i - a]; xyz[3 * i + 1] = C.y[i - a]; }
    }
}

}  // extern "C"

// ---- the whole passage step's core (sections.build), native ----


extern "C" {

struct BuildParams {
    double step, beta, sigma, corr_range, hw_tube, hw_canyon, hw_spread, short_sigma, short_range, q_cap, river_width;
    double r_mu, r_sd;          // the passages' equivalent radii: log-normal (fitted to the surveys; the surveys
                                // themselves are non-commercial and never ship)
    double stub_m, deep_dead_m, dx;
    int n_stages;
    uint64_t seed;
};

// sections.build's core. In: each stage's network (nodes, edges, flows, vadose flags; offsets per stage), each stage's
// span and water table (ny x nx, the last today's), joints, wander and meander scales. Out (capacities given): the fine
// passages (p, W, H, kind, floor, tube, stage, active, branch) and the merged skeleton (nodes, edges, and per edge its
// kind, first stage, active flag and dissolution). Returns the fine point count (negative: a buffer too small).
int passages_build(const BuildParams* bp,
                   const int64_t* node_off, const double* nodes_xyz, const double* nodes_vad,
                   const int64_t* edge_off, const int32_t* edges, const double* flows,
                   const double* spans, int wt_ny, int wt_nx, const double* wts,
                   int n_joints, const double* joints_rad, int n_wander, const double* wander_lam, const double* wander_amp,
                   int n_mscales, const double* mscales,
                   int64_t cap_p, double* o_p, double* o_W, double* o_H, int32_t* o_kind, double* o_floor, double* o_tube,
                   int32_t* o_stage, uint8_t* o_active, int32_t* o_branch,
                   int64_t cap_sk_n, double* sk_nodes, int64_t cap_sk_e, int32_t* sk_edges, int32_t* sk_kind,
                   int32_t* sk_first, uint8_t* sk_active, double* sk_diss, uint8_t* sk_used, int32_t* out_counts) {
    const BuildParams& B = *bp;
    const int ns = B.n_stages;
    // merge: nodes by position to the centimetre (round half to even, as numpy), first seen first
    struct CmKey { int64_t a, b, c; bool operator==(const CmKey& o) const { return a == o.a && b == o.b && c == o.c; } };
    struct CmHash { size_t operator()(const CmKey& k) const {
        return size_t(uint64_t(k.a) * 0x9E3779B97F4A7C15ULL ^ uint64_t(k.b) * 0xC2B2AE3D27D4EB4FULL ^ uint64_t(k.c) * 0x165667B19E3779F9ULL); } };
    std::unordered_map<CmKey, int32_t, CmHash> key;
    std::vector<double> P; std::vector<double> vad_first;
    std::vector<std::pair<int32_t, int32_t>> E;
    std::vector<std::vector<double>> F;            // per edge, each stage's flow (NaN unused)
    std::unordered_map<uint64_t, int32_t> ekey;
    auto pkey = [](double x, double y, double z) {   // (numpy's round: half to even, as nearbyint by default)
        return CmKey{int64_t(std::nearbyint(x * 100)), int64_t(std::nearbyint(y * 100)), int64_t(std::nearbyint(z * 100))};
    };
    const double NaN = std::numeric_limits<double>::quiet_NaN();
    for (int s = 0; s < ns; ++s) {
        std::vector<int32_t> idx;
        for (int64_t i = node_off[s]; i < node_off[s + 1]; ++i) {
            const double* q = nodes_xyz + 3 * i;
            CmKey k = pkey(q[0], q[1], q[2]);
            auto it = key.find(k);
            if (it == key.end()) {
                int32_t id = int32_t(P.size() / 3);
                key.emplace(k, id); P.insert(P.end(), {q[0], q[1], q[2]}); vad_first.push_back(nodes_vad[i]);
                idx.push_back(id);
            } else idx.push_back(it->second);
        }
        for (int64_t e = edge_off[s]; e < edge_off[s + 1]; ++e) {
            int32_t a = idx[edges[2 * e] - 0], b = idx[edges[2 * e + 1] - 0];
            if (a == b) continue;
            int32_t lo = std::min(a, b), hi = std::max(a, b);
            uint64_t k = uint64_t(uint32_t(lo)) << 32 | uint32_t(hi);
            auto it = ekey.find(k);
            int32_t eid;
            if (it == ekey.end()) { eid = int32_t(E.size()); ekey.emplace(k, eid); E.push_back({lo, hi}); F.push_back(std::vector<double>(ns, NaN)); }
            else eid = it->second;
            double q = flows[e];
            F[eid][s] = std::isnan(F[eid][s]) ? q : F[eid][s] + q;
        }
    }
    const int32_t nP = int32_t(P.size() / 3), nE = int32_t(E.size());
    // each edge's history
    std::vector<int32_t> first(nE), kind(nE);
    std::vector<uint8_t> active(nE);
    std::vector<double> diss(nE), qmax(nE);
    for (int32_t e = 0; e < nE; ++e) {
        int32_t a = E[e].first, b = E[e].second;
        int f = 0; while (f < ns && std::isnan(F[e][f])) ++f;
        first[e] = std::min(f, ns - 1);
        kind[e] = std::max(vad_first[a], vad_first[b]) > 0.5 ? VADOSE_K : PHREATIC_K;
        double mx = 0.5 * (P[3 * a] + P[3 * b]), my = 0.5 * (P[3 * a + 1] + P[3 * b + 1]), mz = 0.5 * (P[3 * a + 2] + P[3 * b + 2]);
        bool later_vadose = false;
        for (int s = 0; s < ns; ++s) {
            if (std::isnan(F[e][s]) || first[e] >= s) continue;
            double w = bilinear(wts + size_t(s) * wt_ny * wt_nx, wt_ny, wt_nx, B.dx, mx, my);
            if (mz > w + 1.0) later_vadose = true;
        }
        if (kind[e] == PHREATIC_K && later_vadose) kind[e] = KEYHOLE_K;
        double d = 0, qm = 0;
        for (int s = 0; s < ns; ++s) if (!std::isnan(F[e][s])) { d += (F[e][s] + 0.02) * spans[s]; qm = std::max(qm, F[e][s]); }
        diss[e] = d; qmax[e] = qm; active[e] = !std::isnan(F[e][ns - 1]);
    }
    if (nP > cap_sk_n || nE > cap_sk_e) return -2;
    for (int32_t i = 0; i < 3 * nP; ++i) sk_nodes[i] = P[i];
    for (int32_t e = 0; e < nE; ++e) {
        sk_edges[2 * e] = E[e].first; sk_edges[2 * e + 1] = E[e].second;
        sk_kind[e] = kind[e]; sk_first[e] = first[e]; sk_active[e] = active[e]; sk_diss[e] = diss[e];
        uint8_t m = 0; for (int s = 0; s < ns && s < 8; ++s) if (!std::isnan(F[e][s])) m |= uint8_t(1u << s);
        sk_used[e] = m;
    }
    // branches (metrics.branches): between key nodes (degree other than 2), then rings
    std::vector<std::vector<std::pair<int32_t, int32_t>>> adj(nP);
    for (int32_t e = 0; e < nE; ++e) { adj[E[e].first].push_back({E[e].second, e}); adj[E[e].second].push_back({E[e].first, e}); }
    std::vector<uint8_t> used(nE, 0);
    std::vector<std::vector<int32_t>> br;
    std::vector<std::vector<int32_t>> br_e;
    for (int32_t sN = 0; sN < nP; ++sN) {
        int dg = int(adj[sN].size());
        if (dg == 2 || dg == 0) continue;
        for (auto [nb, e] : adj[sN]) {
            if (used[e]) continue;
            std::vector<int32_t> path{sN}, pe{e};
            used[e] = 1;
            int32_t cur = nb;
            while (adj[cur].size() == 2) {
                path.push_back(cur);
                auto [n0, e0] = adj[cur][0]; auto [n1, e1] = adj[cur][1];
                int32_t nxt = !used[e1] ? n1 : n0, ne = !used[e1] ? e1 : e0;
                if (used[ne]) break;
                used[ne] = 1; pe.push_back(ne); cur = nxt;
            }
            path.push_back(cur);
            br.push_back(path); br_e.push_back(pe);
        }
    }
    for (int32_t e = 0; e < nE; ++e) {
        if (used[e]) continue;
        int32_t a = E[e].first, cur = E[e].second;
        std::vector<int32_t> path{a}, pe{e};
        used[e] = 1;
        while (cur != a) {
            path.push_back(cur);
            if (adj[cur].size() != 2) break;
            auto [n0, e0] = adj[cur][0]; auto [n1, e1] = adj[cur][1];
            int32_t nxt = !used[e1] ? n1 : n0, ne = !used[e1] ? e1 : e0;
            if (used[ne]) break;
            used[ne] = 1; pe.push_back(ne); cur = nxt;
        }
        path.push_back(a);
        br.push_back(path); br_e.push_back(pe);
    }
    // each branch kept (a stub under stub_m, or a dead end deep under today's water table, dropped), its fine line
    const double* wt_now = wts + size_t(ns - 1) * wt_ny * wt_nx;
    std::vector<double> trend, q_pt;
    std::vector<int32_t> knd, stg, brn;
    std::vector<uint8_t> act;
    std::vector<int64_t> goff{0};
    Path all;
    int dropped = 0;
    for (size_t bi = 0; bi < br.size(); ++bi) {
        const auto& path = br[bi];
        Path Q;
        for (int32_t v : path) { Q.x.push_back(P[3 * v]); Q.y.push_back(P[3 * v + 1]); Q.z.push_back(P[3 * v + 2]); }
        Vec d = cumlen(Q.x, Q.y, Q.z, false);
        bool e0 = adj[path.front()].size() == 1, e1 = adj[path.back()].size() == 1;
        if ((e0 || e1) && d.back() < B.stub_m) { ++dropped; continue; }
        if (e0 || e1) {
            double zmin = 1e18;
            if (e0) zmin = std::min(zmin, Q.z.front() - bilinear(wt_now, wt_ny, wt_nx, B.dx, Q.x.front(), Q.y.front()));
            if (e1) zmin = std::min(zmin, Q.z.back() - bilinear(wt_now, wt_ny, wt_nx, B.dx, Q.x.back(), Q.y.back()));
            if (zmin < B.deep_dead_m) { ++dropped; continue; }
        }
        caves::Rng rng(caves::region_seed(B.seed, int64_t(goff.size()) - 1, 0, 1));   // (by kept branch)
        Vec t;
        Path C = resample(Q, B.step, t);
        if (n_joints > 0) {
            Path C2 = kinked(C, Vec(joints_rad, joints_rad + n_joints), rng);
            if (C2.size() != C.size()) {
                double tl = t.back(); int k2 = int(C2.size()); t.resize(k2);
                for (int i = 0; i < k2; ++i) t[i] = k2 > 1 ? tl * i / (k2 - 1) : 0.0;
            }
            C = C2;
        }
        {   // the shafts as series of pitches (a count change rescales t evenly, as kinked's does)
            Path C3 = pitches(C, Vec(joints_rad, joints_rad + n_joints), rng);
            if (C3.size() != C.size()) {
                double tl = t.back(); int k3 = int(C3.size()); t.resize(k3);
                for (int i = 0; i < k3; ++i) t[i] = k3 > 1 ? tl * i / (k3 - 1) : 0.0;
            }
            C = C3;
        }
        wander(C, rng, Vec(wander_lam, wander_lam + n_wander), Vec(wander_amp, wander_amp + n_wander));
        stairs(C, rng);
        const auto& pe = br_e[bi];
        for (size_t i = 0; i < C.size(); ++i) {
            int seg = int(std::upper_bound(d.begin(), d.end(), t[i]) - d.begin()) - 1;
            seg = std::min(std::max(seg, 0), int(pe.size()) - 1);
            int32_t ek = pe[seg];
            trend.push_back(B.beta * std::log(std::max(diss[ek], 1e-6)));
            knd.push_back(kind[ek]); stg.push_back(first[ek]); act.push_back(active[ek]); q_pt.push_back(qmax[ek]);
            brn.push_back(int32_t(bi));
            all.x.push_back(C.x[i]); all.y.push_back(C.y[i]); all.z.push_back(C.z[i]);
        }
        goff.push_back(int64_t(all.size()));
    }
    const int64_t n = int64_t(all.size());
    if (n > cap_p) return -1;
    const int nb = int(goff.size()) - 1;
    // sizes: the process orders (trend), a residual along each passage, matched by length to the surveys' radii
    caves::Rng r_res(caves::region_seed(B.seed, 0, 0, 3)), r_hw(caves::region_seed(B.seed, 0, 0, 4)),
        r_short(caves::region_seed(B.seed, 0, 0, 5)), r_tube(caves::region_seed(B.seed, 0, 0, 6));
    auto ar1 = [&](caves::Rng& rng, double range) {
        Vec x(n);
        double rho = std::exp(-B.step / range), s2 = std::sqrt(1 - rho * rho);
        for (int k = 0; k < nb; ++k) for (int64_t i = goff[k]; i < goff[k + 1]; ++i)
            x[i] = i == goff[k] ? rng.normal() : rho * x[i - 1] + s2 * rng.normal();
        return x;
    };
    Vec resid = ar1(r_res, B.corr_range);
    double tm = 0, tv = 0;
    for (double v : trend) tm += v;
    tm /= std::max<int64_t>(n, 1);
    for (double v : trend) tv += (v - tm) * (v - tm);
    double tsd = std::max(std::sqrt(tv / std::max<int64_t>(n, 1)), 1e-9);
    Vec score(n), len(n, 0.0);
    for (int64_t i = 0; i < n; ++i) score[i] = (trend[i] - tm) / tsd * std::sqrt(1 - B.sigma * B.sigma) + resid[i] * B.sigma;
    for (int k = 0; k < nb; ++k) for (int64_t i = goff[k]; i + 1 < goff[k + 1]; ++i)
        len[i] = std::sqrt((all.x[i + 1] - all.x[i]) * (all.x[i + 1] - all.x[i]) + (all.y[i + 1] - all.y[i]) * (all.y[i + 1] - all.y[i]) + (all.z[i + 1] - all.z[i]) * (all.z[i + 1] - all.z[i]));
    std::vector<int64_t> ord(n);
    for (int64_t i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) { return score[a] < score[b]; });
    double total = 0; for (double v : len) total += v;
    Vec r(n);
    double cum = 0;
    for (int64_t k = 0; k < n; ++k) {
        cum += len[ord[k]];
        double pq = std::min(std::max(cum / std::max(total, 1e-12), 0.001), 0.999);
        r[ord[k]] = std::exp(B.r_mu + B.r_sd * norm_ppf(pq));
    }
    Vec hw(n);
    for (int64_t i = 0; i < n; ++i) {
        double base = knd[i] == VADOSE_K ? B.hw_canyon : B.hw_tube;
        hw[i] = knd[i] == KEYHOLE_K ? B.hw_tube : base * std::exp(r_hw.normal(0.0, B.hw_spread));
    }
    Vec Wv(n), Hv(n);
    Vec shortn = ar1(r_short, B.short_range);
    for (int k = 0; k < nb; ++k) {
        Vec seg(hw.begin() + goff[k], hw.begin() + goff[k + 1]);
        Vec hs = gauss1d(seg, 8.0, REFLECT);
        for (int64_t i = goff[k]; i < goff[k + 1]; ++i) {
            double h_ = hs[i - goff[k]];
            Wv[i] = 2 * r[i] / std::sqrt(h_) * std::exp(B.short_sigma * shortn[i]);
            Hv[i] = 2 * r[i] * std::sqrt(h_);
        }
    }
    // a river's trunk at least its channel's width (the flood flow, filtered over the whole array as before)
    Vec qf = uniform1d(q_pt, 25);
    for (int64_t i = 0; i < n; ++i) {
        double q = std::min(std::max(qf[i], 0.0), B.q_cap), wr = B.river_width * std::sqrt(q);
        if (wr > Wv[i]) { Hv[i] *= wr / Wv[i]; Wv[i] = wr; }
        double tube = knd[i] == KEYHOLE_K ? 1.0 / (1.0 + r_tube.uniform(0.3, 1.0)) : 1.0;
        if (knd[i] == KEYHOLE_K) Hv[i] /= tube;
        o_tube[i] = tube;
        o_floor[i] = knd[i] == PHREATIC_K ? (act[i] ? 0.10 : 0.33) : 0.0;
    }
    // meanders, each branch with its own widths
    for (int k = 0; k < nb; ++k) {
        int64_t a = goff[k], e = goff[k + 1];
        caves::Rng rng(caves::region_seed(B.seed, k, 0, 2));
        Path C;
        Vec fac0;
        for (int64_t i = a; i < e; ++i) { C.x.push_back(all.x[i]); C.y.push_back(all.y[i]); C.z.push_back(all.z[i]); fac0.push_back(knd[i] == VADOSE_K ? 1.0 : 0.25); }
        Vec fac = uniform1d(fac0, 15);
        meander(C, Wv.data() + a, fac.data(), rng, mscales, n_mscales);
        for (int64_t i = a; i < e; ++i) { all.x[i] = C.x[i - a]; all.y[i] = C.y[i - a]; }
    }
    for (int64_t i = 0; i < n; ++i) {
        o_p[3 * i] = all.x[i]; o_p[3 * i + 1] = all.y[i]; o_p[3 * i + 2] = all.z[i];
        o_W[i] = Wv[i]; o_H[i] = Hv[i]; o_kind[i] = knd[i]; o_stage[i] = stg[i]; o_active[i] = act[i]; o_branch[i] = brn[i];
    }
    out_counts[0] = int32_t(n); out_counts[1] = nP; out_counts[2] = nE; out_counts[3] = dropped; out_counts[4] = nb;
    return int(n);
}

}  // extern "C"
