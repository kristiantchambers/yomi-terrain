#pragma once
// Multithreaded C++17 Coupled Surface-Subsurface Hydrology, Leopold-Wolman Meanders, Waterfall Plunge Pools,
// and Sub-Pixel 2D Newton Zero-Contour 3D Water Mesh Generator (`runtime/native/yomi_rt_hydrology.h`).

#include <queue>
#include "yomi_rt_common.h"

namespace yomi::rt {

struct HydroMeshBuffers {
    std::vector<float> verts;    // 3 * nv
    std::vector<int32_t> faces;  // 3 * nf
    std::vector<uint8_t> colors; // 3 * nv
};

inline void priority_flood_spill_and_parent(
    const double* h,
    const uint8_t* sea_m,
    int H, int W,
    double* spill_out,
    int64_t* parent_out,
    int64_t* order_out
) {
    const size_t N = size_t(H) * size_t(W);
    std::memcpy(spill_out, h, N * sizeof(double));
    std::fill(parent_out, parent_out + N, int64_t(-1));
    std::vector<uint8_t> seen(N, 0);

    using Item = std::pair<double, int64_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;

    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            size_t k = size_t(r) * W + c;
            if (r == 0 || r == H - 1 || c == 0 || c == W - 1 || (sea_m && sea_m[k] > 0)) {
                seen[k] = 1;
                pq.push({spill_out[k], int64_t(k)});
            }
        }
    }

    static const int dr8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int dc8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const double dd8[8] = {1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356};
    double h_lo = h[0];
    for (size_t i = 1; i < N; ++i) if (h[i] < h_lo) h_lo = h[i];
    size_t n_ord = 0;

    while (!pq.empty()) {
        auto [z_cur, k] = pq.top();
        pq.pop();
        order_out[n_ord++] = k;
        int r = int(k / W), c = int(k % W);
        for (int d = 0; d < 8; ++d) {
            int nr = r + dr8[d], nc = c + dc8[d];
            if (nr >= 0 && nr < H && nc >= 0 && nc < W) {
                size_t nk = size_t(nr) * W + nc;
                if (!seen[nk]) {
                    seen[nk] = 1;
                    parent_out[nk] = k;
                    if (spill_out[nk] <= z_cur) {
                        spill_out[nk] = z_cur + 2e-6 * dd8[d] + 5e-7 * std::max(h[nk] - h_lo, 0.0);
                    }
                    pq.push({spill_out[nk], int64_t(nk)});
                }
            }
        }
    }
}

inline void solve_coupled_hydrology_cpp(
    const double* H_arr,
    int ny, int nx,
    double dx, double x0_m, double z0_m,
    const double* area_up_m2_opt,
    const double* precip_grid,
    const double* hard_grid_in,
    const double* strata_beds_opt,
    double sea_level, int has_sea_level,
    const uint8_t* lake_mask_opt, const double* lake_z_opt,
    const double* sinks_5, int n_sinks,
    const double* springs_5, int n_springs,
    int carve_channels, int deposit_alluvium,
    double min_river_q_m3s,
    float* h_eroded_out,
    float* water_depth_out,
    float* water_z_out,
    uint8_t* water_mask_out,
    float* discharge_out,
    float* velocity_out,
    float* stream_power_out,
    float* erosion_out,
    float* deposition_out,
    double stats_out_4[4],  // [sink_captured, spring_added, max_q, wet_frac]
    double rain_multiplier = 1.0,
    float* catchment_km2_out = nullptr,
    float* sediment_load_out = nullptr
) {
    const size_t N = size_t(ny) * size_t(nx);
    const double cell_area = dx * dx;
    const double rain_scale = std::max(rain_multiplier, 0.0);
    std::vector<double> hard_grid(N);
    for (size_t i = 0; i < N; ++i) {
        double hv = hard_grid_in[i];
        if (strata_beds_opt) hv += 0.18 * strata_beds_opt[i];
        hard_grid[i] = clampd(hv, 0.15, 0.98);
    }

    std::vector<uint8_t> sea_m(N, 0);
    if (has_sea_level && std::isfinite(sea_level)) {
        for (size_t i = 0; i < N; ++i) sea_m[i] = (H_arr[i] <= sea_level + 0.05) ? 1 : 0;
    }

    std::vector<double> h_spill(N);
    std::vector<int64_t> parent(N, -1);
    std::vector<int64_t> order_lh(N, 0);
    priority_flood_spill_and_parent(H_arr, sea_m.data(), ny, nx, h_spill.data(), parent.data(), order_lh.data());

    const double sec_per_yr = 365.25 * 86400.0;
    const double runoff_coeff = 0.42;
    std::vector<double> q_in(N, 0.0);
    double p_sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        p_sum += precip_grid[i];
        if (!sea_m[i]) q_in[i] = precip_grid[i] * runoff_coeff * (dx * dx) / sec_per_yr;
    }
    double p_mean = p_sum / double(std::max<size_t>(1, N));

    // Perimeter trunk catchment inflows (`area_up_m2`)
    if (area_up_m2_opt && ny > 16 && nx > 16) {
        std::vector<double> a_km2(N);
        for (size_t i = 0; i < N; ++i) a_km2[i] = std::max(0.0, area_up_m2_opt[i] * 1e-6);
        int win_240 = std::max(7, int(std::llround(240.0 / dx)) | 1);
        int snap_r = std::max(4, std::min(ny / 3, int(std::llround(190.0 / dx))));
        int m_in = std::min(std::max(3, int(std::llround(24.0 / dx))), ny / 6);
        std::vector<double> a_eff(N), a_max_loc(N);
        box_minmax_2d(a_km2.data(), nullptr, a_eff.data(), ny, nx, 2 * m_in + 1);
        box_minmax_2d(a_eff.data(), nullptr, a_max_loc.data(), ny, nx, win_240);

        std::vector<std::pair<int, int>> used_inflows;
        int min_run = std::min(22, std::max(4, std::min(ny, nx) / 8));
        auto try_ring_cell = [&](int r0, int c0) {
            size_t k0 = size_t(r0) * nx + c0;
            if (sea_m[k0] || a_eff[k0] < 6.0 || a_eff[k0] < 0.98 * a_max_loc[k0]) return;
            for (auto [ur, uc] : used_inflows) {
                if (std::abs(r0 - ur) + std::abs(c0 - uc) < win_240 / 2) return;
            }
            int ra = std::max(2, r0 - snap_r), rb = std::min(ny - 2, r0 + snap_r + 1);
            int ca = std::max(2, c0 - snap_r), cb = std::min(nx - 2, c0 + snap_r + 1);
            std::vector<std::pair<double, std::pair<int, int>>> cands;
            cands.reserve(size_t((rb - ra) * (cb - ca)));
            for (int rr = ra; rr < rb; ++rr) {
                for (int cc = ca; cc < cb; ++cc) {
                    cands.push_back({H_arr[size_t(rr) * nx + cc], {rr, cc}});
                }
            }
            size_t lim = std::min<size_t>(64, cands.size());
            std::partial_sort(cands.begin(), cands.begin() + lim, cands.end());
            for (size_t ci_k = 0; ci_k < lim; ++ci_k) {
                auto [sr_t, sc_t] = cands[ci_k].second;
                int64_t cur_k = int64_t(sr_t) * nx + sc_t;
                int steps_ok = 0;
                for (int st = 0; st < min_run; ++st) {
                    cur_k = parent[size_t(cur_k)];
                    if (cur_k < 0) break;
                    int rrk = int(cur_k / nx), cck = int(cur_k % nx);
                    if (rrk <= 1 || rrk >= ny - 2 || cck <= 1 || cck >= nx - 2) break;
                    ++steps_ok;
                }
                if (steps_ok >= min_run) {
                    used_inflows.push_back({r0, c0});
                    q_in[size_t(sr_t) * nx + sc_t] += 0.28 * std::max(p_mean, 0.25) * std::pow(a_eff[k0], 0.78);
                    break;
                }
            }
        };
        for (int c = m_in; c < nx - m_in; ++c) { try_ring_cell(m_in, c); try_ring_cell(ny - 1 - m_in, c); }
        for (int r = m_in + 1; r < ny - 1 - m_in; ++r) { try_ring_cell(r, m_in); try_ring_cell(r, nx - 1 - m_in); }
    }

    // Karst spring resurgences (`[sx, sy, sz, active, q]`)
    double spring_added = 0.0;
    if (springs_5 && n_springs > 0) {
        for (int s = 0; s < n_springs; ++s) {
            const double* sp = springs_5 + s * 5;
            if (sp[3] <= 0.1) continue;
            double q_sp = (sp[4] > 0.05) ? sp[4] : 2.8;
            int ci = int(std::llround((sp[0] - x0_m) / dx - 0.5));
            int ri = int(std::llround((sp[2] - z0_m) / dx - 0.5));
            if (ri >= 1 && ri < ny - 1 && ci >= 1 && ci < nx - 1) {
                double qe = std::max(q_sp, 1.8);
                q_in[size_t(ri) * nx + ci] += qe;
                spring_added += qe;
            }
        }
    }

    // Karst ponor swallow-holes (`[kx, ky, kz, km2, kind]`)
    std::vector<double> sink_cap(N, 0.0);
    if (sinks_5 && n_sinks > 0) {
        for (int s = 0; s < n_sinks; ++s) {
            const double* sk = sinks_5 + s * 5;
            double km2 = std::max(sk[3], 0.5);
            int ci = int(std::llround((sk[0] - x0_m) / dx - 0.5));
            int ri = int(std::llround((sk[2] - z0_m) / dx - 0.5));
            if (ri >= 2 && ri < ny - 2 && ci >= 2 && ci < nx - 2) {
                double cq = (0.65 * km2 + 1.2) / 9.0;
                for (int dr = -1; dr <= 1; ++dr)
                    for (int dc = -1; dc <= 1; ++dc)
                        sink_cap[size_t(ri + dr) * nx + (ci + dc)] += cq;
            }
        }
    }

    // High-to-low discharge & catchment accumulation (Quinn 1991 MFD on un-ponded slopes + spill-tree routing) + karst sink capture
    std::vector<double> q_m3s(N);
    std::vector<double> area_m2(N);
    for (size_t k = 0; k < N; ++k) {
        q_m3s[k] = q_in[k] * rain_scale;
        area_m2[k] = cell_area + (area_up_m2_opt ? std::max(area_up_m2_opt[k], 0.0) : 0.0);
    }
    std::vector<double> slope_h(N, 1e-3);
    double sink_captured = 0.0;
    static const int dr8_q[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int dc8_q[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const double dd8_q[8] = {1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356};
    static const double w_iso_q[8] = {0.70710678, 1.0, 0.70710678, 1.0, 1.0, 0.70710678, 1.0, 0.70710678};
    for (int64_t idx = int64_t(N) - 1; idx >= 0; --idx) {
        size_t k = size_t(order_lh[size_t(idx)]);
        double qk = q_m3s[k];
        double ak = area_m2[k];
        if (qk <= 1e-9 && ak <= 0.0) continue;
        if (sink_cap[k] > 0.0 && qk > 0.0) {
            double take = std::min(qk, sink_cap[k]);
            double frac_keep = (qk > 1e-9) ? ((qk - take) / qk) : 0.0;
            qk -= take;
            ak *= frac_keep;
            q_m3s[k] = qk;
            area_m2[k] = ak;
            sink_captured += take;
            if (qk <= 1e-9) continue;
        }
        int64_t p = parent[k];
        if (p < 0) continue;

        int r = int(k / nx), c = int(k % nx);
        bool ponded = (h_spill[k] - H_arr[k]) > 2e-3;
        if (!ponded && qk < 3.5) {
            double z0 = h_spill[k], w_sum = 0.0;
            double w_dn[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int d = 0; d < 8; ++d) {
                int nr = r + dr8_q[d], nc = c + dc8_q[d];
                if (nr >= 0 && nr < ny && nc >= 0 && nc < nx) {
                    size_t nk = size_t(nr) * nx + nc;
                    double dz = z0 - h_spill[nk];
                    if (dz > 2e-4) {
                        double sl = dz / (dd8_q[d] * dx);
                        double w = std::pow(sl, (sl < 0.04) ? 1.15 : 1.85) * w_iso_q[d];
                        w_dn[d] = w;
                        w_sum += w;
                    }
                }
            }
            if (w_sum > 1e-12) {
                for (int d = 0; d < 8; ++d) {
                    if (w_dn[d] > 0.0) {
                        size_t dnk = size_t(r + dr8_q[d]) * nx + (c + dc8_q[d]);
                        double fw = w_dn[d] / w_sum;
                        q_m3s[dnk] += qk * fw;
                        area_m2[dnk] += ak * fw;
                    }
                }
                continue;
            }
        }
        q_m3s[size_t(p)] += qk;
        area_m2[size_t(p)] += ak;
    }
    for (size_t k = 0; k < N; ++k) {
        int64_t p = parent[k];
        if (p >= 0) {
            int r = int(k / nx), c = int(k % nx);
            int pr = int(p / nx), pc = int(p % nx);
            double dd = dx * ((pr != r && pc != c) ? 1.41421356 : 1.0);
            int64_t p2 = (parent[size_t(p)] >= 0) ? parent[size_t(p)] : p;
            int64_t p3 = (parent[size_t(p2)] >= 0) ? parent[size_t(p2)] : p2;
            int r3 = int(p3 / nx), c3 = int(p3 % nx);
            double dist3 = std::max(std::hypot((r3 - r) * dx, (c3 - c) * dx), dd);
            slope_h[k] = std::max((h_spill[k] - h_spill[size_t(p3)]) / dist3, 1.5e-4);
        }
    }

    // Rock-dependent stream-power thalweg incision + resistant caprock knickpoint lips (v0.2.0):
    // Soft shale/sandstone (`hard_grid < 0.35`) cuts deep slot canyons (`up to 8.2 m`),
    // while hard granite/basalt/caprock ledges (`hard_grid > 0.80`) resist cutting and spill over crisp waterfall lips!
    std::vector<double> h_thal(H_arr, H_arr + N);
    for (size_t k = 0; k < N; ++k) {
        if (q_m3s[k] >= min_river_q_m3s) {
            double hk = hard_grid[k];
            double erod = 1.42 * std::pow(1.06 - 0.82 * hk, 1.38);
            double sp_boost = clampd(std::pow(slope_h[k] / 0.015, 0.24), 0.72, 1.55);
            double max_cut = 3.2 + 5.2 * (1.0 - hk);
            double d_eq = std::min(max_cut, 0.48 * std::pow(q_m3s[k], 0.36) * erod * sp_boost);
            h_thal[k] -= d_eq;
        }
    }
    for (int64_t idx = int64_t(N) - 1; idx >= 0; --idx) {
        size_t k = size_t(order_lh[size_t(idx)]);
        int64_t p = parent[k];
        if (p >= 0 && q_m3s[k] >= min_river_q_m3s) {
            double pond_d = std::max(h_spill[k] - H_arr[k], h_spill[size_t(p)] - H_arr[size_t(p)]);
            double hp = hard_grid[size_t(p)];
            double max_breach = 9.4 - 3.6 * hp;
            if (pond_d <= max_breach) {
                double max_sill_cut = 8.0 - 3.8 * hp;
                double tgt = std::max(h_thal[k] - 0.0005 * dx, H_arr[size_t(p)] - max_sill_cut);
                if (h_thal[size_t(p)] > tgt) h_thal[size_t(p)] = tgt;
            }
        }
    }

    // Extract active river curves + Leopold-Wolman meandering + waterfall plunge pools
    std::vector<uint8_t> act_flat(N, 0);
    size_t act_cnt = 0;
    for (size_t k = 0; k < N; ++k) {
        if (q_m3s[k] >= min_river_q_m3s && (h_spill[k] - H_arr[k]) <= 8.5) {
            act_flat[k] = 1;
            ++act_cnt;
        }
    }

    struct CurveSample {
        double ry, cx, q, z, inc, s, tx, ty, kap;
    };
    struct PlungePool {
        double ry, cx, q, w;
    };
    std::vector<CurveSample> samples;
    std::vector<PlungePool> plunge_pools;

    if (act_cnt >= 4) {
        std::vector<int32_t> in_deg(N, 0);
        for (size_t k = 0; k < N; ++k) {
            if (act_flat[k] && parent[k] >= 0 && act_flat[size_t(parent[k])]) {
                in_deg[size_t(parent[k])]++;
            }
        }
        std::vector<size_t> heads;
        size_t best_act = 0;
        for (size_t k = 0; k < N; ++k) {
            if (act_flat[k]) {
                if (q_m3s[k] > q_m3s[best_act]) best_act = k;
                if (in_deg[k] == 0) heads.push_back(k);
            }
        }
        if (heads.empty()) heads.push_back(best_act);
        std::sort(heads.begin(), heads.end(), [&](size_t a, size_t b) { return q_m3s[a] > q_m3s[b]; });

        int cor_px = std::max(5, int(std::llround(45.0 / dx)) | 1);
        std::vector<double> cor_lo(N), cor_hi(N), cor_rel(N);
        box_minmax_2d(H_arr, cor_lo.data(), cor_hi.data(), ny, nx, cor_px);
        for (size_t i = 0; i < N; ++i) cor_rel[i] = cor_hi[i] - cor_lo[i];

        auto blur_1d = [](const std::vector<double>& v, double sigma) {
            int n = int(v.size());
            std::vector<double> k = make_gauss_kernel_1d(sigma, 3.0);
            int rad = int(k.size()) / 2;
            std::vector<double> out(size_t(n), 0.0);
            for (int i = 0; i < n; ++i) {
                double s = 0.0;
                for (int d = -rad; d <= rad; ++d) s += k[size_t(d + rad)] * v[size_t(clampi(i + d, 0, n - 1))];
                out[size_t(i)] = s;
            }
            return out;
        };
        auto grad_1d = [](const std::vector<double>& v) {
            int n = int(v.size());
            std::vector<double> g(size_t(n), 0.0);
            if (n < 2) return g;
            g[0] = v[1] - v[0];
            g[size_t(n - 1)] = v[size_t(n - 1)] - v[size_t(n - 2)];
            for (int i = 1; i < n - 1; ++i) g[size_t(i)] = 0.5 * (v[size_t(i + 1)] - v[size_t(i - 1)]);
            return g;
        };

        std::vector<uint8_t> visited(N, 0);
        for (size_t hd : heads) {
            std::vector<size_t> chain;
            int64_t cur = int64_t(hd);
            while (cur >= 0 && act_flat[size_t(cur)]) {
                chain.push_back(size_t(cur));
                if (visited[size_t(cur)]) break;
                visited[size_t(cur)] = 1;
                cur = parent[size_t(cur)];
            }
            int M = int(chain.size());
            if (M < 4) continue;

            std::vector<double> ry(M), cx(M), qc(M), zc(M), incc(M), sc(M), hc(M), wc_m(M);
            for (int i = 0; i < M; ++i) {
                size_t k = chain[size_t(i)];
                ry[size_t(i)] = double(k / nx);
                cx[size_t(i)] = double(k % nx);
                qc[size_t(i)] = q_m3s[k];
                zc[size_t(i)] = h_thal[k];
                incc[size_t(i)] = std::max(0.25, H_arr[k] - h_thal[k]);
                sc[size_t(i)] = slope_h[k];
                hc[size_t(i)] = hard_grid[k];
                wc_m[size_t(i)] = std::max(2.8 * std::pow(std::max(qc[size_t(i)], 0.05), 0.48) * (1.20 - 0.45 * hc[size_t(i)]), 1.8 * dx);
            }

            const size_t uM = static_cast<size_t>(M);
            double sig_sm = std::min(std::max(2.5, 22.0 / dx), std::max(1.2, 0.20 * double(M)));
            std::vector<double> w_pin(uM, 1.0);
            int taper_n = std::min(6, M / 3);
            for (int i = 0; i < taper_n; ++i) {
                double rmp = (taper_n > 1) ? (double(i) / double(taper_n - 1)) : 0.0;
                w_pin[size_t(i)] = rmp;
                w_pin[size_t(M - 1 - i)] = rmp;
            }
            auto ry_b = blur_1d(ry, sig_sm);
            auto cx_b = blur_1d(cx, sig_sm);
            std::vector<double> ry_sm(uM), cx_sm(uM);
            for (int i = 0; i < M; ++i) {
                ry_sm[size_t(i)] = ry[size_t(i)] + w_pin[size_t(i)] * (ry_b[size_t(i)] - ry[size_t(i)]);
                cx_sm[size_t(i)] = cx[size_t(i)] + w_pin[size_t(i)] * (cx_b[size_t(i)] - cx[size_t(i)]);
            }
            for (int it = 0; it < 2; ++it) {
                for (int i = 0; i < M; ++i) {
                    int ric = clampi(int(std::llround(ry_sm[size_t(i)])), 0, ny - 1);
                    int cic = clampi(int(std::llround(cx_sm[size_t(i)])), 0, nx - 1);
                    double climb = std::max(0.0, H_arr[size_t(ric) * nx + cic] - (H_arr[chain[size_t(i)]] + 1.2));
                    double pull = clampd(climb / 2.5, 0.0, 0.92);
                    ry_sm[size_t(i)] = (1.0 - pull) * ry_sm[size_t(i)] + pull * ry[size_t(i)];
                    cx_sm[size_t(i)] = (1.0 - pull) * cx_sm[size_t(i)] + pull * cx[size_t(i)];
                }
            }

            // Leopold & Wolman (1960) floodplain meanders
            auto gx_s = grad_1d(cx_sm), gy_s = grad_1d(ry_sm);
            std::vector<double> arc_m(uM, 0.0), nx_p(uM), ny_p(uM), w_flat(uM);
            double max_wf = 0.0;
            for (int i = 0; i < M; ++i) {
                double ds = std::hypot(gx_s[size_t(i)], gy_s[size_t(i)]);
                arc_m[size_t(i)] = ((i > 0) ? arc_m[size_t(i - 1)] : 0.0) + std::max(ds * dx, 0.2 * dx);
                double tn = std::max(ds, 1e-6);
                nx_p[size_t(i)] = -gy_s[size_t(i)] / tn;
                ny_p[size_t(i)] = gx_s[size_t(i)] / tn;
                int ris = clampi(int(std::llround(ry_sm[size_t(i)])), 0, ny - 1);
                int cis = clampi(int(std::llround(cx_sm[size_t(i)])), 0, nx - 1);
                w_flat[size_t(i)] = clampd((3.2 - cor_rel[size_t(ris) * nx + cis]) / 2.0, 0.0, 1.0) * w_pin[size_t(i)];
                max_wf = std::max(max_wf, w_flat[size_t(i)]);
            }
            if (max_wf > 0.05 && arc_m.back() > 80.0) {
                std::vector<double> wc_sorted = wc_m;
                std::nth_element(wc_sorted.begin(), wc_sorted.begin() + M / 2, wc_sorted.end());
                double lam_m = clampd(10.8 * wc_sorted[size_t(M / 2)], 140.0, 620.0);
                double ph0 = std::fmod((x0_m + cx_sm[0] * dx) * 0.0071 + (z0_m + ry_sm[0] * dx) * 0.0113, 2.0 * PI);
                if (ph0 < 0.0) ph0 += 2.0 * PI;
                std::vector<double> disp_px(uM);
                for (int i = 0; i < M; ++i) {
                    double th = 2.0 * PI * arc_m[size_t(i)] / lam_m + ph0;
                    double wave = std::sin(th) + 0.22 * std::sin(2.0 * th + 1.1) - 0.12 * std::cos(3.0 * th);
                    disp_px[size_t(i)] = wave * (1.55 * wc_m[size_t(i)] / dx) * w_flat[size_t(i)];
                }
                for (double shrink : {1.0, 0.65, 0.35}) {
                    for (int i = 0; i < M; ++i) {
                        int ty_i = clampi(int(std::llround(clampd(ry_sm[size_t(i)] + disp_px[size_t(i)] * shrink * ny_p[size_t(i)], 1.0, double(ny - 2)))), 0, ny - 1);
                        int tx_i = clampi(int(std::llround(clampd(cx_sm[size_t(i)] + disp_px[size_t(i)] * shrink * nx_p[size_t(i)], 1.0, double(nx - 2)))), 0, nx - 1);
                        if (H_arr[size_t(ty_i) * nx + tx_i] > H_arr[chain[size_t(i)]] + 1.8) disp_px[size_t(i)] *= 0.50;
                    }
                }
                auto disp_sm = blur_1d(disp_px, std::max(2.0, 10.0 / dx));
                for (int i = 0; i < M; ++i) {
                    ry_sm[size_t(i)] = clampd(ry_sm[size_t(i)] + disp_sm[size_t(i)] * ny_p[size_t(i)], 1.0, double(ny - 2));
                    cx_sm[size_t(i)] = clampd(cx_sm[size_t(i)] + disp_sm[size_t(i)] * nx_p[size_t(i)], 1.0, double(nx - 2));
                }
            }

            // Dense 0.45 px resampling
            std::vector<double> cum_px(uM, 0.0);
            for (int i = 1; i < M; ++i) {
                cum_px[size_t(i)] = cum_px[size_t(i - 1)] + std::max(1e-4, std::hypot(cx_sm[size_t(i)] - cx_sm[size_t(i - 1)], ry_sm[size_t(i)] - ry_sm[size_t(i - 1)]));
            }
            double tot_px = cum_px.back();
            int n_dense = std::max(M * 2, int(std::ceil(tot_px / 0.45)) + 1);
            const size_t uD = static_cast<size_t>(n_dense);
            std::vector<double> ry_d(uD), cx_d(uD), q_d(uD), z_d(uD), inc_d(uD), s_d(uD), hc_d(uD);
            size_t seg_k = 0;
            for (int i = 0; i < n_dense; ++i) {
                double uq = (n_dense > 1) ? (tot_px * double(i) / double(n_dense - 1)) : 0.0;
                while (seg_k + 2 < size_t(M) && cum_px[seg_k + 1] < uq) ++seg_k;
                double denom = std::max(cum_px[seg_k + 1] - cum_px[seg_k], 1e-9);
                double t = clampd((uq - cum_px[seg_k]) / denom, 0.0, 1.0);
                ry_d[size_t(i)] = ry_sm[seg_k] + t * (ry_sm[seg_k + 1] - ry_sm[seg_k]);
                cx_d[size_t(i)] = cx_sm[seg_k] + t * (cx_sm[seg_k + 1] - cx_sm[seg_k]);
                q_d[size_t(i)] = qc[seg_k] + t * (qc[seg_k + 1] - qc[seg_k]);
                z_d[size_t(i)] = zc[seg_k] + t * (zc[seg_k + 1] - zc[seg_k]);
                inc_d[size_t(i)] = incc[seg_k] + t * (incc[seg_k + 1] - incc[seg_k]);
                s_d[size_t(i)] = sc[seg_k] + t * (sc[seg_k + 1] - sc[seg_k]);
                hc_d[size_t(i)] = hc[seg_k] + t * (hc[seg_k + 1] - hc[seg_k]);
            }
            for (int i = n_dense - 2; i >= 0; --i) {
                if (z_d[size_t(i)] < z_d[size_t(i + 1)]) z_d[size_t(i)] = z_d[size_t(i + 1)];
            }

            auto d_cx = grad_1d(cx_d), d_ry = grad_1d(ry_d);
            std::vector<double> tx_d(uD), ty_d(uD), ds_m(uD);
            for (int i = 0; i < n_dense; ++i) {
                double hp = std::max(std::hypot(d_cx[size_t(i)], d_ry[size_t(i)]), 1e-6);
                tx_d[size_t(i)] = d_cx[size_t(i)] / hp;
                ty_d[size_t(i)] = d_ry[size_t(i)] / hp;
                ds_m[size_t(i)] = std::max(hp * dx, 1e-4);
            }
            auto dd_cx = grad_1d(tx_d), dd_ry = grad_1d(ty_d);
            std::vector<double> kap_raw(uD);
            for (int i = 0; i < n_dense; ++i) kap_raw[size_t(i)] = (tx_d[size_t(i)] * dd_ry[size_t(i)] - ty_d[size_t(i)] * dd_cx[size_t(i)]) / ds_m[size_t(i)];
            auto kap_d = blur_1d(kap_raw, 3.0);

            for (int i = 0; i < n_dense; ++i) {
                samples.push_back({ry_d[size_t(i)], cx_d[size_t(i)], q_d[size_t(i)], z_d[size_t(i)], inc_d[size_t(i)], s_d[size_t(i)], tx_d[size_t(i)], ty_d[size_t(i)], kap_d[size_t(i)]});
            }

            // Plunge pools below >= 3.2 m waterfall knickpoints
            int step_k = std::max(3, int(std::llround((22.0 / dx) / 0.45)));
            int min_sep_k = std::max(6, int(std::llround((48.0 / dx) / 0.45)));
            int last_pool_k = -min_sep_k * 2;
            for (int kk = 2; kk < n_dense - step_k - 2; ++kk) {
                if (kk - last_pool_k < min_sep_k) continue;
                double dz_drop = z_d[size_t(kk)] - z_d[size_t(kk + step_k)];
                if (dz_drop >= 3.2 && q_d[size_t(kk + step_k)] >= std::max(min_river_q_m3s, 0.75)) {
                    double max_s = 0.0;
                    for (int m = kk; m < kk + step_k; ++m) max_s = std::max(max_s, s_d[size_t(m)]);
                    if (max_s >= 0.22) {
                        int k_toe = kk + step_k;
                        while (k_toe + 3 < n_dense && (z_d[size_t(k_toe)] - z_d[size_t(k_toe + 3)]) > 0.28 * 1.35 * dx) ++k_toe;
                        double qt = q_d[size_t(k_toe)];
                        double wt = std::max(2.8 * std::pow(std::max(qt, 0.05), 0.48) * (1.20 - 0.45 * hc_d[size_t(k_toe)]), 2.0 * dx);
                        plunge_pools.push_back({ry_d[size_t(k_toe)], cx_d[size_t(k_toe)], qt, wt});
                        last_pool_k = k_toe;
                    }
                }
            }
        }
    }

    std::vector<double> erosion_m(N, 0.0), point_bar_dep(N, 0.0), plunge_scour(N, 0.0);
    std::vector<double> w_ch(N, std::max(2.0 * dx, 1.0));
    std::vector<double> z_thal_near(N, 0.0), q_near(N, 0.0), s_near(N, 1e-3), u_abs(N, 1e9);
    const bool has_curves = !samples.empty();

    if (has_curves) {
        // Exact 2D spatial cell acceleration grid (`BUCKET = 12 px`) for ultra-fast parallel nearest-curve lookup!
        const int B = 12;
        const int gH = (ny + B - 1) / B;
        const int gW = (nx + B - 1) / B;
        std::vector<std::vector<int32_t>> grid(size_t(gH) * size_t(gW));
        for (size_t si = 0; si < samples.size(); ++si) {
            int br = clampi(int(samples[si].ry) / B, 0, gH - 1);
            int bc = clampi(int(samples[si].cx) / B, 0, gW - 1);
            grid[size_t(br) * gW + bc].push_back(int32_t(si));
        }
        int max_rad = std::min(std::max(gH, gW), int(std::ceil(std::max(110.0, 8.0 * dx) / (double(B) * dx))) + 2);

        parallel_for(ny, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                int br0 = r / B;
                for (int c = 0; c < nx; ++c) {
                    int bc0 = c / B;
                    double best_d2 = 1e30;
                    int32_t best_idx = -1;
                    for (int rad = 0; rad <= max_rad; ++rad) {
                        if (rad >= 2) {
                            double min_box_d = double(rad - 1) * double(B);
                            if (min_box_d * min_box_d > best_d2) break;
                        }
                        int ra = std::max(0, br0 - rad), rb = std::min(gH - 1, br0 + rad);
                        int ca = std::max(0, bc0 - rad), cb = std::min(gW - 1, bc0 + rad);
                        for (int rr = ra; rr <= rb; ++rr) {
                            for (int cc = ca; cc <= cb; ++cc) {
                                if (rad > 0 && rr > br0 - rad && rr < br0 + rad && cc > bc0 - rad && cc < bc0 + rad) continue;
                                for (int32_t idx_s : grid[size_t(rr) * gW + cc]) {
                                    double dy = double(r) - samples[size_t(idx_s)].ry;
                                    double dxp = double(c) - samples[size_t(idx_s)].cx;
                                    double d2 = dxp * dxp + dy * dy;
                                    if (d2 < best_d2) { best_d2 = d2; best_idx = idx_s; }
                                }
                            }
                        }
                    }

                    size_t k = size_t(r) * nx + c;
                    if (best_idx < 0) {
                        z_thal_near[k] = H_arr[k];
                        u_abs[k] = 1e9;
                        continue;
                    }
                    const auto& cs = samples[size_t(best_idx)];
                    double dist_m = std::sqrt(best_d2) * dx;
                    q_near[k] = cs.q;
                    z_thal_near[k] = cs.z;
                    s_near[k] = std::max(cs.s, 2e-4);
                    double wc = std::max(2.8 * std::pow(std::max(cs.q, 0.05), 0.48) * (1.20 - 0.45 * hard_grid[k]), 2.0 * dx);
                    w_ch[k] = wc;
                    double hw_safe = std::max(0.5 * wc, 0.5 * dx);
                    double dx_m_p = (double(c) - cs.cx) * dx;
                    double dy_m_p = (double(r) - cs.ry) * dx;
                    double lat_m = dx_m_p * (-cs.ty) + dy_m_p * cs.tx;
                    double u_sgn = lat_m / hw_safe;
                    double u_end = dist_m / hw_safe;
                    double ua = std::max(std::abs(u_sgn), u_end);
                    u_abs[k] = ua;

                    double bend_asym = std::tanh(3.8 * cs.kap * wc);
                    double u_thal = -0.34 * bend_asym;
                    double span_side = (u_sgn >= u_thal) ? std::max(1.0 - u_thal, 0.35) : std::max(1.0 + u_thal, 0.35);
                    double u_rel = std::max(std::abs(u_sgn - u_thal) / span_side, u_end);
                    double core_u = std::min(0.45, std::max(0.28, 0.85 * dx / std::max(0.5 * wc, dx)));
                    double u_wall = clampd((u_rel - core_u) / std::max(1.0 - core_u, 0.25), 0.0, 1.0);
                    double exp_bank = ((u_sgn * bend_asym) < 0.0) ? 2.2 : 1.15;
                    double prof = (ua < 1.05) ? std::pow(clampd(1.0 - u_wall * u_wall, 0.0, 1.0), 1.0 / exp_bank) : 0.0;

                    if (carve_channels && !sea_m[k]) {
                        double raw_cut = std::max(0.0, H_arr[k] - cs.z);
                        erosion_m[k] = std::min(raw_cut, cs.inc + 3.6) * prof;
                    }
                    if (deposit_alluvium && !sea_m[k]) {
                        double inner_side = std::max(0.0, ((bend_asym >= 0.0) ? 1.0 : -1.0) * u_sgn);
                        if (inner_side > 0.1) {
                            double bar_ring = std::exp(-std::pow((ua - 1.08) / 0.38, 2.0)) * std::abs(bend_asym);
                            point_bar_dep[k] = 0.65 * clampd(bar_ring, 0.0, 1.0);
                        }
                    }
                }
            }
        });

        if (carve_channels && !plunge_pools.empty()) {
            for (const auto& pp : plunge_pools) {
                double r_pool = clampd(1.15 * pp.w, std::max(6.5, 2.2 * dx), 26.0);
                double d_scour = clampd(1.25 * std::pow(pp.q, 0.33), 1.1, 5.2);
                int rad_px = int(std::ceil(r_pool / dx)) + 1;
                int ra = std::max(0, int(std::floor(pp.ry)) - rad_px), rb = std::min(ny - 1, int(std::ceil(pp.ry)) + rad_px);
                int ca = std::max(0, int(std::floor(pp.cx)) - rad_px), cb = std::min(nx - 1, int(std::ceil(pp.cx)) + rad_px);
                for (int r = ra; r <= rb; ++r) {
                    for (int c = ca; c <= cb; ++c) {
                        size_t k = size_t(r) * nx + c;
                        if (sea_m[k]) continue;
                        double d2 = std::pow((double(c) - pp.cx) * dx, 2.0) + std::pow((double(r) - pp.ry) * dx, 2.0);
                        if (d2 < r_pool * r_pool) {
                            double bowl = std::pow(1.0 - d2 / (r_pool * r_pool), 1.45);
                            plunge_scour[k] = std::max(plunge_scour[k], d_scour * bowl);
                        }
                    }
                }
            }
            for (size_t k = 0; k < N; ++k) erosion_m[k] += plunge_scour[k];
        }
    }

    std::vector<double> h_after_erode(N);
    for (size_t k = 0; k < N; ++k) h_after_erode[k] = H_arr[k] - erosion_m[k];

    std::vector<double> deposition_m(N, 0.0);
    if (deposit_alluvium) {
        std::vector<double> h_sm(N), sl_sm(N), sl_up(N), q_sqrt(N), q_fan(N), dep_raw(N), dep_sm(N);
        gauss_blur_2d(h_after_erode.data(), h_sm.data(), ny, nx, std::max(1.0, 12.0 / dx));
        parallel_for(ny, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                int rm1 = std::max(0, r - 1), rp1 = std::min(ny - 1, r + 1);
                double dy_s = double(rp1 - rm1) * dx;
                for (int c = 0; c < nx; ++c) {
                    int cm1 = std::max(0, c - 1), cp1 = std::min(nx - 1, c + 1);
                    double dx_s = double(cp1 - cm1) * dx;
                    double gx = (h_sm[size_t(r) * nx + cp1] - h_sm[size_t(r) * nx + cm1]) / std::max(dx_s, 1e-6);
                    double gy = (h_sm[size_t(rp1) * nx + c] - h_sm[size_t(rm1) * nx + c]) / std::max(dy_s, 1e-6);
                    sl_sm[size_t(r) * nx + c] = std::hypot(gx, gy);
                    q_sqrt[size_t(r) * nx + c] = std::sqrt(std::max(q_m3s[size_t(r) * nx + c], 0.0));
                }
            }
        });
        box_minmax_2d(sl_sm.data(), nullptr, sl_up.data(), ny, nx, std::max(3, int(std::llround(36.0 / dx))));
        gauss_blur_2d(q_sqrt.data(), q_fan.data(), ny, nx, std::max(1.2, 18.0 / dx));
        for (size_t k = 0; k < N; ++k) {
            bool in_wet = has_curves ? ((u_abs[k] < 0.92) || (plunge_scour[k] > 0.05)) : (q_m3s[k] >= min_river_q_m3s);
            if (!in_wet && !sea_m[k]) {
                double sd = clampd((sl_up[k] - sl_sm[k] - 0.12) / 0.28, 0.0, 1.0) * (1.0 - clampd((sl_sm[k] - 0.14) / 0.12, 0.0, 1.0));
                dep_raw[k] = 0.55 * std::tanh(q_fan[k] / 1.4) * sd;
            }
        }
        gauss_blur_2d(dep_raw.data(), dep_sm.data(), ny, nx, std::max(1.0, 9.0 / dx));
        for (size_t k = 0; k < N; ++k) {
            bool in_wet = has_curves ? ((u_abs[k] < 0.92) || (plunge_scour[k] > 0.05)) : (q_m3s[k] >= min_river_q_m3s);
            if (!in_wet) deposition_m[k] = dep_sm[k] + point_bar_dep[k];
        }
    }

    std::vector<double> h_er(N);
    for (size_t k = 0; k < N; ++k) h_er[k] = h_after_erode[k] + deposition_m[k];

    // Smooth energy-grade river water surface
    std::vector<double> d_river(N, 0.0), vel(N, 0.0);
    if (has_curves) {
        std::vector<double> z_ws_raw(N), z_ws_thal(N);
        for (size_t k = 0; k < N; ++k) {
            double nm = 0.035 + 0.018 * hard_grid[k];
            double dc = clampd(std::pow((q_near[k] * nm) / (w_ch[k] * std::sqrt(s_near[k])), 0.60), 0.22, 8.5);
            z_ws_raw[k] = z_thal_near[k] + dc;
        }
        gauss_blur_2d(z_ws_raw.data(), z_ws_thal.data(), ny, nx, std::max(2.0, 16.0 / dx));
        for (size_t k = 0; k < N; ++k) {
            if (!sea_m[k] && (u_abs[k] <= 1.28 || plunge_scour[k] > 0.06)) {
                double dr = std::max(0.0, z_ws_thal[k] - h_er[k]);
                d_river[k] = dr;
                if (dr > 0.02) {
                    double nm = 0.035 + 0.018 * hard_grid[k];
                    vel[k] = (1.0 / nm) * std::pow(dr, 2.0 / 3.0) * std::sqrt(s_near[k]);
                }
            }
        }
    }

    std::vector<double> d_pond(N, 0.0);
    if (!carve_channels) {
        std::vector<double> q_np(N);
        box_minmax_2d(q_m3s.data(), nullptr, q_np.data(), ny, nx, 7);
        double z_base_plain = 1e30;
        if (n_sinks > 0) {
            std::vector<double> hc_p(H_arr, H_arr + N);
            size_t i28 = std::min(N - 1, size_t(0.28 * double(N)));
            std::nth_element(hc_p.begin(), hc_p.begin() + i28, hc_p.end());
            z_base_plain = hc_p[i28] + 5.0;
        }
        for (size_t k = 0; k < N; ++k) {
            double rsd = h_spill[k] - h_er[k];
            if (n_sinks > 0) {
                if (rsd >= 1.8 && rsd <= 8.0 && h_spill[k] <= z_base_plain && q_np[k] >= std::max(2.5 * min_river_q_m3s, 1.2)) d_pond[k] = rsd;
            } else {
                if (rsd >= 2.2 && rsd <= 14.0 && q_np[k] >= std::max(3.5 * min_river_q_m3s, 1.8)) d_pond[k] = rsd;
            }
        }
    }

    double max_q = 0.0;
    size_t wet_cnt = 0;
    for (size_t k = 0; k < N; ++k) {
        double dl = (lake_mask_opt && lake_z_opt && lake_mask_opt[k]) ? std::max(0.0, lake_z_opt[k] - h_er[k]) : 0.0;
        double ds = 0.0;
        if (has_sea_level && std::isfinite(sea_level)) {
            if (sea_m[k]) h_er[k] = std::min(h_er[k], sea_level - 2.2);
            ds = std::max(0.0, sea_level - h_er[k]);
        }
        double wd = std::max({d_river[k], d_pond[k], dl, ds});
        uint8_t wm = (wd > 0.06) ? 1 : 0;
        if (wm) ++wet_cnt;
        if (q_m3s[k] > max_q) max_q = q_m3s[k];

        h_eroded_out[k] = float(h_er[k]);
        water_depth_out[k] = float(wd);
        water_z_out[k] = float(h_er[k] + wd);
        water_mask_out[k] = wm;
        discharge_out[k] = float(q_m3s[k]);
        velocity_out[k] = float(clampd(vel[k], 0.0, 12.0));
        double sp_val = 9810.0 * q_m3s[k] * slope_h[k] / std::max(w_ch[k], dx);
        stream_power_out[k] = float(sp_val);
        erosion_out[k] = float(erosion_m[k]);
        deposition_out[k] = float(deposition_m[k]);
        if (catchment_km2_out) catchment_km2_out[k] = float(area_m2[k] * 1e-6);
        if (sediment_load_out) {
            double sed_conc = clampd((0.35 * erosion_m[k] + 0.0018 * sp_val * (1.2 - 0.7 * hard_grid[k])) / (1.0 + 0.25 * q_m3s[k]), 0.0, 1.0);
            sediment_load_out[k] = float(sed_conc);
        }
    }
    stats_out_4[0] = sink_captured;
    stats_out_4[1] = spring_added;
    stats_out_4[2] = max_q;
    stats_out_4[3] = double(wet_cnt) / double(std::max<size_t>(1, N));
}

inline HydroMeshBuffers build_water_mesh_cpp(
    const float* h_eroded,
    const float* water_depth,
    const float* water_z,
    const float* velocity_ms,
    int ny, int nx,
    double dx, double ox_loc, double oz_loc,
    double min_depth_m, double z_bias_m
) {
    (void)h_eroded;
    HydroMeshBuffers out;
    const size_t N = size_t(ny) * size_t(nx);
    std::vector<uint8_t> wet(N, 0);
    size_t wet_n = 0;
    for (size_t i = 0; i < N; ++i) {
        if (double(water_depth[i]) >= min_depth_m) { wet[i] = 1; ++wet_n; }
    }
    if (wet_n == 0) return out;

    // Extend smooth water surface elevation horizontally 3 cells into dry banks (`wz_ext`) so the water sheet
    // tucks cleanly underneath sloped riverbanks/cliffs with ZERO shoreline gaps or Cartesian sawtooth!
    std::vector<double> wz_ext(N);
    std::vector<uint8_t> wet_pad = wet;
    for (size_t i = 0; i < N; ++i) wz_ext[i] = double(water_z[i]) + z_bias_m;

    for (int ring = 0; ring < 2; ++ring) {
        std::vector<uint8_t> nxt_pad = wet_pad;
        std::vector<double> nxt_wz = wz_ext;
        for (int r = 0; r < ny; ++r) {
            for (int c = 0; c < nx; ++c) {
                size_t k = size_t(r) * nx + c;
                if (wet_pad[k]) continue;
                double acc = 0.0, cnt = 0.0;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        int rr = r + dr, cc = c + dc;
                        if (rr >= 0 && rr < ny && cc >= 0 && cc < nx && wet_pad[size_t(rr) * nx + cc]) {
                            double w = (dr != 0 && dc != 0) ? 0.70710678 : 1.0;
                            acc += w * wz_ext[size_t(rr) * nx + cc];
                            cnt += w;
                        }
                    }
                }
                if (cnt > 0.0) {
                    nxt_pad[k] = 1;
                    nxt_wz[k] = acc / cnt;
                }
            }
        }
        wet_pad.swap(nxt_pad);
        wz_ext.swap(nxt_wz);
    }

    std::vector<uint8_t> quad_ok(size_t(ny - 1) * size_t(nx - 1), 0);
    std::vector<uint8_t> v_used(N, 0);
    size_t q_cnt = 0;
    for (int r = 0; r < ny - 1; ++r) {
        for (int c = 0; c < nx - 1; ++c) {
            int cnt_w = int(wet_pad[size_t(r) * nx + c]) + int(wet_pad[size_t(r + 1) * nx + c])
                      + int(wet_pad[size_t(r) * nx + c + 1]) + int(wet_pad[size_t(r + 1) * nx + c + 1]);
            if (cnt_w >= 3) {
                quad_ok[size_t(r) * (nx - 1) + c] = 1;
                v_used[size_t(r) * nx + c] = 1;
                v_used[size_t(r + 1) * nx + c] = 1;
                v_used[size_t(r) * nx + c + 1] = 1;
                v_used[size_t(r + 1) * nx + c + 1] = 1;
                ++q_cnt;
            }
        }
    }
    if (q_cnt == 0) return out;

    std::vector<int32_t> v_idx(N, -1);
    int32_t nv = 0;
    for (size_t i = 0; i < N; ++i) if (v_used[i]) v_idx[i] = nv++;

    out.verts.resize(size_t(nv) * 3u);
    out.colors.resize(size_t(nv) * 3u);

    for (int r = 0; r < ny; ++r) {
        for (int c = 0; c < nx; ++c) {
            size_t k = size_t(r) * nx + c;
            int32_t id = v_idx[k];
            if (id < 0) continue;
            double vx = ox_loc + (double(c) + 0.5) * dx;
            double vy = oz_loc + (double(r) + 0.5) * dx;
            double vz = wz_ext[k] - (wet[k] ? 0.0 : 0.03);
            out.verts[size_t(id) * 3u + 0] = float(vx);
            out.verts[size_t(id) * 3u + 1] = float(vy);
            out.verts[size_t(id) * 3u + 2] = float(vz);
            out.colors[size_t(id) * 3u + 0] = uint8_t(clampd(double(velocity_ms[k]) / 4.5, 0.0, 1.0) * 255.0);
            out.colors[size_t(id) * 3u + 1] = uint8_t(clampd(double(water_depth[k]) / 4.0, 0.0, 1.0) * 255.0);
            out.colors[size_t(id) * 3u + 2] = 220u;
        }
    }

    out.faces.reserve(q_cnt * 6u);
    for (int r = 0; r < ny - 1; ++r) {
        for (int c = 0; c < nx - 1; ++c) {
            if (!quad_ok[size_t(r) * (nx - 1) + c]) continue;
            int32_t i00 = v_idx[size_t(r) * nx + c];
            int32_t i10 = v_idx[size_t(r + 1) * nx + c];
            int32_t i01 = v_idx[size_t(r) * nx + c + 1];
            int32_t i11 = v_idx[size_t(r + 1) * nx + c + 1];
            out.faces.insert(out.faces.end(), {i00, i01, i11, i00, i11, i10});
        }
    }
    return out;
}

}  // namespace yomi::rt
