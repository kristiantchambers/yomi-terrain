#pragma once
// Unified Physical Stratigraphic Column + Cliff-and-Bench Landscape Evolution Solver (`physics/native/yomi_cliff_bench.h`).
//
// Implements the physical geomorphology models from `02_replacements.md` Sections 1-2 & 4 (2A):
//   1. Named physical stratigraphic column (`StratUnit`): real `log10(K)` erodibility (unclamped, 10-100x cliff/shale contrast),
//      explicit `is_cliff` cliff-former flag, bare-rock weathering rate `w0`, thickness-scaled joint spacing
//      (Narr & Suppe 1991; Bai & Pollard 2000), parting spacing, and carbonate solubility — re-evaluated at the
//      CURRENT bedrock elevation `h_bed(x, y)` on every step!
//   2. Implicit Stream Power + Sediment Deposition (Braun & Willett 2013; Yuan et al. 2019 FastScape-Deposition)
//      with nested parent-boundary discharge & sediment influx support.
//   3. Exponential Bedrock-to-Debris Weathering (`w = w0 * exp(-H_d / H*)`, Heimsath 1997; Glade, Anderson & Tucker 2017)
//      with coarse fallen caprock boulder armouring (`h_blk`).
//   4. Undermining Cliff-Retreat Block Failure (Howard & Selby 1994; Ward, Berlin & Anderson 2011; Glade et al. 2017):
//      cliff-forming units have NO artificial slope limit (`lim_tan` deleted!) — they retreat ONLY when the underlying
//      weak unit lowers below the cliff base, failing along joint blocks and conserving 100% mass into downslope `h_blk` + `h_deb`.
//   5. Conservative Nonlinear Hillslope Debris Transport (`q = -D * grad(z) / (1 - (|grad z| / S_c)^2)`,
//      Roering, Kirchner & Dietrich 1999) strictly on mobile debris (`h_deb`) + supercritical boulder runout on `h_blk`.

#include "yomi_common.h"
#include <queue>

namespace yomi::phys {

struct StratUnit {
    double z_bot_m;          // Stratigraphic bottom elevation (m)
    double z_top_m;          // Stratigraphic top elevation (m)
    double log10_k;          // Physical stream-power erodibility log10(K) in m^(1-2m)/yr
    int is_cliff;            // 1 = sheer cliff-former (retreats ONLY when undermined!), 0 = slope-former
    double w0_m_yr;          // Bare-rock weathering production rate w0 (m/yr)
    double joint_spacing_m;  // Master joint spacing (~0.8-1.2 * thickness; Narr & Suppe 1991; Bai & Pollard 2000)
    double parting_m;        // Bedding parting spacing (m)
    double solubility;       // Carbonate dissolution susceptibility [0, 1]
    double boulder_frac;     // Fraction of failed cliff mass landing as coarse armouring boulders `h_blk`
};

struct CliffBenchParams {
    int steps = 80;                  // Coupled geological steps
    double dt_yr = 2500.0;           // Timestep (yr)
    double m_area = 0.50;            // Drainage area exponent m
    double g_dep = 0.85;             // Yuan et al. (2019) dimensionless fluvial deposition factor G
    double k_sed_mult = 4.0;         // Loose alluvium erodibility multiplier vs softest bedrock
    double h_star_m = 0.85;          // Heimsath exponential debris-shielding depth H* (m)
    double w_boulder_rate = 2.0e-5;  // Coarse boulder breakdown rate to fine debris (1/yr; ~50 kyr lifetime)
    double d_creep = 0.012;          // Roering nonlinear hillslope diffusivity D (m^2/yr)
    double sc_debris = 0.675;        // Critical talus slope S_c = tan(34 deg)
    double sc_boulder = 0.700;       // Critical coarse rockfall slope tan(35 deg)
    double undercut_thresh_m = 2.0;  // Minimum vertical undermining below cliff unit base (m)
    double debris_buttress_m = 4.0;  // Debris thickness above cliff base that buttresses/pauses failure (m)
    double cliff_retreat_k = 0.00045;// Undermining notch-advance rate (m / (m_undercut * yr))
    double joint_erode_boost = 1.6;  // Fluvial & retreat enhancement along tectonic joints
    double sea_level = -1e9;         // Ocean base level (NaN or very negative = open borders only)
    double dip_x = 0.012;            // Regional stratigraphic dip dZ/dX
    double dip_y = -0.008;           // Regional stratigraphic dip dZ/dY
    double fold_amp_m = 24.0;        // Broad monocline/fold stratigraphic undulation amplitude (m)
    double fold_wl_m = 5200.0;       // Broad fold wavelength (m)
    double fold_az_rad = 0.35;       // Fold strike azimuth (rad)
    double joint_az_rad = 0.42;      // Primary conjugate joint set azimuth (rad)
    int creep_substeps = 8;          // Conservative Roering nonlinear debris substeps per step
    int fix_border = 1;              // 1 = Dirichlet fixed parent elevation on outer 1-cell border (nested runs!)
    uint64_t seed = 42;
};

struct StratEval {
    int unit_idx;
    double z_strat;
    double z_base_world;
    double z_top_world;
    double log10_k;
    int is_cliff;
    double w0_m_yr;
    double joint_spacing_m;
    double joint_damage;
    double boulder_frac;
    uint64_t block_hash;
};

inline double eval_strat_deform(double wx, double wy, const CliffBenchParams& p) {
    const double cf = std::cos(p.fold_az_rad), sf = std::sin(p.fold_az_rad);
    const double u_f = wx * cf + wy * sf;
    const double v_f = -wx * sf + wy * cf;
    const double wl = std::max(p.fold_wl_m, 200.0);
    const double warp = 0.45 * fbm2(wx, wy, wl * 1.3, 3, p.seed + 107);
    const double fold_z = p.fold_amp_m * (
        0.78 * std::sin(2.0 * PI * u_f / wl + warp) +
        0.22 * std::cos(2.0 * PI * (1.7 * u_f + 0.35 * v_f) / wl - 0.6 * warp)
    );
    return p.dip_x * wx + p.dip_y * wy + fold_z;
}

inline StratEval eval_strat_column(
    double wx, double wy, double wz_bed,
    const StratUnit* units, int n_units,
    const CliffBenchParams& p
) {
    StratEval out{};
    const double def = eval_strat_deform(wx, wy, p);
    const double zs = wz_bed - def;
    out.z_strat = zs;

    int uid = 0;
    if (n_units > 0) {
        uid = n_units - 1;
        for (int u = 0; u < n_units; ++u) {
            if (zs <= units[u].z_top_m || u == n_units - 1) {
                uid = u;
                break;
            }
        }
    }
    const StratUnit& U = units[uid];
    out.unit_idx = uid;
    out.z_base_world = U.z_bot_m + def;
    out.z_top_world = U.z_top_m + def;
    out.log10_k = U.log10_k;
    out.is_cliff = U.is_cliff;
    out.w0_m_yr = U.w0_m_yr;
    out.joint_spacing_m = U.joint_spacing_m;
    out.boulder_frac = clampd(U.boulder_frac, 0.0, 1.0);

    // Thickness-scaled conjugate tectonic joint set (Narr & Suppe 1991; Bai & Pollard 2000)
    double j_dmg = 0.0;
    int64_t blk[2] = {0, 0};
    if (U.joint_spacing_m > 1.0) {
        const double sp0 = U.joint_spacing_m;
        const double jwx = 0.14 * sp0 * fbm2(wx, wy, sp0 * 3.2, 2, p.seed + 311 + uint64_t(uid) * 19ULL);
        const double jwy = 0.14 * sp0 * fbm2(wx + 73.1, wy - 29.4, sp0 * 3.2, 2, p.seed + 317 + uint64_t(uid) * 23ULL);
        const double jx = wx + jwx, jy = wy + jwy;
        const double azs[2] = {p.joint_az_rad, p.joint_az_rad + 1.44};  // ~82 deg conjugate set
        const double sps[2] = {sp0, sp0 * 1.32};
        const double wts[2] = {1.0, 0.68};
        for (int k = 0; k < 2; ++k) {
            const double ca = std::cos(azs[k]), sa = std::sin(azs[k]);
            const double t = jx * ca + jy * sa;
            const double along = -jx * sa + jy * ca;
            const double sp = sps[k];
            const int64_t i0 = int64_t(std::floor(t / sp));
            int64_t b = i0;
            const uint64_t ks = p.seed ^ (uint64_t(k + 1) * 0xBF58476D1CE4E5B9ULL) ^ (uint64_t(uid + 1) * 0x9E3779B97F4A7C15ULL);
            double d_min = 1e9;
            double pres = 0.0;
            for (int64_t ci = i0 - 1; ci <= i0 + 1; ++ci) {
                const double off = (0.18 + 0.64 * (0.5 + 0.5 * hash2_signed(ci, 13, ks))) * sp;
                const double pos = double(ci) * sp + off;
                const double d = std::fabs(t - pos);
                if (ci == i0 && t < pos) b = i0 - 1;
                if (d < d_min) {
                    d_min = d;
                    const double va = along / (sp * 2.6);
                    const int64_t iv = int64_t(std::floor(va));
                    const double fv = smoothstep(0.0, 1.0, va - double(iv));
                    const double p0 = 0.5 + 0.5 * hash2_signed(ci, iv, ks ^ 0x1337ULL);
                    const double p1 = 0.5 + 0.5 * hash2_signed(ci, iv + 1, ks ^ 0x1337ULL);
                    pres = clampd((p0 + (p1 - p0) * fv - 0.22) / 0.78, 0.0, 1.0);
                }
            }
            blk[k] = b;
            const double jw = std::max(0.10 * sp, 1.5);
            const double val = wts[k] * pres * std::exp(-(d_min * d_min) / (jw * jw));
            if (val > j_dmg) j_dmg = val;
        }
    }
    out.joint_damage = j_dmg;
    out.block_hash = splitmix64(uint64_t(blk[0]) * 0x9E3779B97F4A7C15ULL ^ uint64_t(blk[1]) * 0xBF58476D1CE4E5B9ULL ^ uint64_t(uid) ^ p.seed);
    return out;
}

inline void run_cliff_bench_evolution(
    double* h_bed,                 // [H*W] bedrock elevation (m, in/out)
    double* h_deb,                 // [H*W] fine mobile debris/talus/alluvium thickness (m, in/out)
    double* h_blk,                 // [H*W] coarse fallen caprock boulder armour thickness (m, in/out)
    const double* uplift_opt,      // optional [H*W] tectonic uplift rate (m/yr)
    const double* inflow_area_opt, // optional [H*W] parent boundary drainage area influx (m^2, nested runs!)
    const double* precip_opt,      // optional [H*W] runoff multiplier >= 0.05
    double* area_out,              // optional [H*W] final drainage area A (m^2)
    double* unit_id_out,           // optional [H*W] exposed stratigraphic unit index
    int H, int W,
    double ox_m, double oy_m, double dx_m,
    const StratUnit* units, int n_units,
    const CliffBenchParams& p
) {
    if (n_units <= 0 || H < 3 || W < 3) return;
    const size_t N = size_t(H) * size_t(W);
    const bool has_sea = std::isfinite(p.sea_level) && (p.sea_level > -1e8);
    static const int DR[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int DC[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const double DIST[8] = {1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356};
    static const double W_ISO[8] = {0.70710678, 1.0, 0.70710678, 1.0, 1.0, 0.70710678, 1.0, 0.70710678};

    std::vector<double> z_tot(N), z_pf(N), z_new(N), dist_r(N), area(N), qs(N);
    std::vector<double> notch(N, 0.0);   // cumulative lateral undermining notch depth per cliff column (m)
    std::vector<uint8_t> vis(N);
    std::vector<int32_t> rec(N), head(N), next_d(N), stack;
    stack.reserve(N);
    std::vector<StratEval> strat(N);

    const int nt = default_threads();
    std::vector<std::vector<double>> db_thr(size_t(nt), std::vector<double>(N, 0.0));
    std::vector<std::vector<double>> dd_thr(size_t(nt), std::vector<double>(N, 0.0));
    std::vector<std::vector<double>> dk_thr(size_t(nt), std::vector<double>(N, 0.0));

    // Find softest bedrock K so mobile alluvium erodes `k_sed_mult` faster than softest shale
    double max_log10_k = units[0].log10_k;
    for (int u = 1; u < n_units; ++u) max_log10_k = std::max(max_log10_k, units[u].log10_k);
    const double k_alluv = std::pow(10.0, max_log10_k) * std::max(p.k_sed_mult, 1.0);

    for (size_t i = 0; i < N; ++i) {
        h_deb[i] = std::max(0.0, h_deb[i]);
        h_blk[i] = std::max(0.0, h_blk[i]);
        z_tot[i] = h_bed[i] + h_deb[i] + h_blk[i];
    }

    struct HeapNode {
        double z;
        int32_t idx;
        bool operator>(const HeapNode& o) const { return z > o.z; }
    };
    std::priority_queue<HeapNode, std::vector<HeapNode>, std::greater<HeapNode>> pq;
    const double cell_area = dx_m * dx_m;

    for (int st = 0; st < p.steps; ++st) {
        // 0) Re-evaluate the SINGLE 3D stratigraphic column at the CURRENT bedrock surface `h_bed(x, y)`!
        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                double wy = oy_m + (double(r) + 0.5) * dx_m;
                for (int c = 0; c < W; ++c) {
                    double wx = ox_m + (double(c) + 0.5) * dx_m;
                    size_t i = size_t(r) * W + size_t(c);
                    strat[i] = eval_strat_column(wx, wy, h_bed[i], units, n_units, p);
                }
            }
        });

        // 1) Barnes (2014) Priority-Flood -> exact pit-free routing surface on total elevation `z_tot`
        std::fill(vis.begin(), vis.end(), 0);
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                size_t i = size_t(r) * W + size_t(c);
                bool is_border = (r == 0 || r == H - 1 || c == 0 || c == W - 1);
                bool is_sea = (has_sea && z_tot[i] <= p.sea_level);
                if (is_border || is_sea) {
                    vis[i] = 1;
                    z_pf[i] = z_tot[i];
                    pq.push(HeapNode{z_tot[i], int32_t(i)});
                }
            }
        }
        while (!pq.empty()) {
            HeapNode cur = pq.top();
            pq.pop();
            int r = cur.idx / W, c = cur.idx % W;
            for (int k = 0; k < 8; ++k) {
                int rr = r + DR[k], cc = c + DC[k];
                if (rr < 0 || rr >= H || cc < 0 || cc >= W) continue;
                size_t j = size_t(rr) * W + size_t(cc);
                if (vis[j]) continue;
                vis[j] = 1;
                double zn = std::max(z_tot[j], cur.z + 1e-4);
                z_pf[j] = zn;
                pq.push(HeapNode{zn, int32_t(j)});
            }
        }

        // 2) True D8 Steepest-Descent Receiver + CSR Donor Graph + Topological Order
        std::fill(head.begin(), head.end(), -1);
        std::fill(rec.begin(), rec.end(), -1);
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                size_t i = size_t(r) * W + size_t(c);
                bool is_border = (r == 0 || r == H - 1 || c == 0 || c == W - 1);
                bool is_sea = (has_sea && z_tot[i] <= p.sea_level);
                if (is_border || is_sea) continue;
                double z0 = z_pf[i];
                double best_s = 0.0, best_d = dx_m;
                int32_t best_j = -1;
                for (int k = 0; k < 8; ++k) {
                    int rr = r + DR[k], cc = c + DC[k];
                    if (rr < 0 || rr >= H || cc < 0 || cc >= W) continue;
                    size_t j = size_t(rr) * W + size_t(cc);
                    double d_m = DIST[k] * dx_m;
                    double s = (z0 - z_pf[j]) / d_m;
                    if (s > best_s) { best_s = s; best_j = int32_t(j); best_d = d_m; }
                }
                if (best_j >= 0) {
                    rec[i] = best_j;
                    dist_r[i] = best_d;
                    next_d[i] = head[size_t(best_j)];
                    head[size_t(best_j)] = int32_t(i);
                }
            }
        }
        stack.clear();
        for (size_t i = 0; i < N; ++i) if (rec[i] < 0) stack.push_back(int32_t(i));
        for (size_t q = 0; q < stack.size(); ++q) {
            int32_t u = stack[q];
            for (int32_t d = head[size_t(u)]; d >= 0; d = next_d[size_t(d)]) stack.push_back(d);
        }

        // 3) Drainage Area Accumulation (including parent-nest boundary discharge injection!)
        for (size_t i = 0; i < N; ++i) {
            double pr = precip_opt ? std::max(precip_opt[i], 0.05) : 1.0;
            double inf_a = inflow_area_opt ? std::max(inflow_area_opt[i], 0.0) : 0.0;
            area[i] = cell_area * pr + inf_a;
        }
        for (size_t k = stack.size(); k-- > 0; ) {
            int32_t u = stack[k];
            int32_t r_idx = rec[size_t(u)];
            if (r_idx >= 0) area[size_t(r_idx)] += area[size_t(u)];
        }

        // 4) Yuan et al. (2019) Implicit Stream Power + Fluvial Deposition (3-pass Gauss-Seidel)
        std::copy(z_tot.begin(), z_tot.end(), z_new.begin());
        const int n_gs = (p.g_dep > 1e-6) ? 3 : 1;
        for (int gs = 0; gs < n_gs; ++gs) {
            // Leaves -> Roots: accumulate upstream eroded sediment volume flux Q_s (m^3/yr)
            std::fill(qs.begin(), qs.end(), 0.0);
            if (p.g_dep > 1e-6 && gs > 0) {
                for (size_t k = stack.size(); k-- > 0; ) {
                    int32_t u = stack[k];
                    size_t ui = size_t(u);
                    int32_t r_idx = rec[ui];
                    if (r_idx < 0) continue;
                    double U_i = uplift_opt ? uplift_opt[ui] : 0.0;
                    double net_e = std::max(0.0, (z_tot[ui] + p.dt_yr * U_i - z_new[ui]) / std::max(p.dt_yr, 1e-6));
                    qs[size_t(r_idx)] += qs[ui] + net_e * cell_area;
                }
            }
            // Roots -> Leaves: implicit update separating loose debris incision (`k_alluv`) from bedrock (`k_bed`)
            // so thin surface dust can NEVER cause alluvial-speed incision through resistant caprock!
            for (size_t k = 0; k < stack.size(); ++k) {
                int32_t u = stack[k];
                size_t ui = size_t(u);
                int32_t r_idx = rec[ui];
                if (r_idx < 0) continue;
                int r = u / W, c = u % W;
                if (p.fix_border && (r == 0 || r == H - 1 || c == 0 || c == W - 1)) continue;

                double U_i = uplift_opt ? uplift_opt[ui] : 0.0;
                const StratEval& se = strat[ui];
                double k_bed = std::pow(10.0, se.log10_k) * (1.0 + p.joint_erode_boost * se.joint_damage);
                // Coarse fallen caprock boulders armour the bed against fluvial bedrock incision (Glade et al. 2017)
                double armour = std::exp(-h_blk[ui] / std::max(p.h_star_m, 0.1));
                double k_bed_eff = k_bed * (0.15 + 0.85 * armour);
                double area_m = std::pow(std::max(area[ui], 1.0), p.m_area);
                double inv_d = 1.0 / std::max(dist_r[ui], 1e-3);
                double dep_rate = (p.g_dep > 1e-6) ? (p.g_dep * qs[ui] / std::max(area[ui], 1.0)) : 0.0;
                dep_rate = std::min(dep_rate, 0.008);
                double z_rec = z_new[size_t(r_idx)];
                double z_rhs = z_tot[ui] + p.dt_yr * (U_i + dep_rate);
                double zn = z_rhs;
                if (z_rhs > z_rec) {
                    double dt_rem = p.dt_yr;
                    // Stage 1: erode loose mobile debris `h_deb` at alluvial rate `k_alluv`
                    if (h_deb[ui] > 1e-6 && k_alluv > 0.0) {
                        double a_sed = dt_rem * k_alluv * area_m * inv_d;
                        double z_sed = (zn + a_sed * z_rec) / (1.0 + a_sed);
                        double cut_pot = std::max(0.0, zn - z_sed);
                        if (cut_pot <= h_deb[ui]) {
                            zn = z_sed;
                            dt_rem = 0.0;
                        } else {
                            // Debris exhausted mid-step: consume proportional fraction of dt, leave rest for bedrock!
                            double frac_used = h_deb[ui] / std::max(cut_pot, 1e-12);
                            zn -= h_deb[ui];
                            dt_rem *= std::max(0.0, 1.0 - frac_used);
                        }
                    }
                    // Stage 2: incise bedrock strictly at its own true physical `k_bed_eff` over remaining `dt_rem`!
                    if (dt_rem > 1e-9 && zn > z_rec && k_bed_eff > 0.0) {
                        double a_bed = dt_rem * k_bed_eff * area_m * inv_d;
                        zn = (zn + a_bed * z_rec) / (1.0 + a_bed);
                    }
                    if (zn < z_rec) zn = z_rec;
                }
                if (has_sea && zn < p.sea_level) zn = p.sea_level;
                z_new[ui] = zn;
            }
        }
        // Apply fluvial net incision/deposition cleanly across `(h_bed, h_deb, h_blk)`
        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                for (int c = 0; c < W; ++c) {
                    size_t i = size_t(r) * W + size_t(c);
                    if (p.fix_border && (r == 0 || r == H - 1 || c == 0 || c == W - 1)) continue;
                    double U_i = uplift_opt ? uplift_opt[i] : 0.0;
                    double dz_up = p.dt_yr * U_i;
                    double z_pre = z_tot[i] + dz_up;
                    double dz_net = z_new[i] - z_pre;
                    h_bed[i] += dz_up;
                    if (dz_net < 0.0) {
                        double cut = -dz_net;
                        double c_deb = std::min(h_deb[i], cut);
                        h_deb[i] -= c_deb;
                        cut -= c_deb;
                        double c_blk = std::min(h_blk[i], cut);
                        h_blk[i] -= c_blk;
                        cut -= c_blk;
                        if (cut > 0.0) {
                            // Never incise bedrock faster than its true bedrock K even if debris ran out mid-step!
                            h_bed[i] -= cut;
                        }
                    } else if (dz_net > 0.0) {
                        h_deb[i] += dz_net;
                    }
                    z_tot[i] = h_bed[i] + h_deb[i] + h_blk[i];
                }
            }
        });

        // 5) Exponential Bedrock Weathering (`w = w0 * exp(-H_d / H*)`) + Coarse Boulder Breakdown (100% conserved!)
        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                for (int c = 0; c < W; ++c) {
                    if (p.fix_border && (r == 0 || r == H - 1 || c == 0 || c == W - 1)) continue;
                    size_t i = size_t(r) * W + size_t(c);
                    if (has_sea && z_tot[i] <= p.sea_level) continue;
                    const StratEval& se = strat[i];
                    double hd = h_deb[i] + h_blk[i];
                    // Weak slope-forming units weather exponentially under debris shield; cliff-formers barely weather!
                    if (se.w0_m_yr > 0.0) {
                        double dw = se.w0_m_yr * std::exp(-hd / std::max(p.h_star_m, 0.05)) * p.dt_yr;
                        dw = std::min(dw, 0.85 * dx_m);
                        h_bed[i] -= dw;
                        h_deb[i] += dw;
                    }
                    if (h_blk[i] > 1e-6 && p.w_boulder_rate > 0.0) {
                        double dw_b = std::min(h_blk[i], h_blk[i] * p.w_boulder_rate * p.dt_yr);
                        h_blk[i] -= dw_b;
                        h_deb[i] += dw_b;
                    }
                    z_tot[i] = h_bed[i] + h_deb[i] + h_blk[i];
                }
            }
        });

        // 6) Undermining Cliff-Retreat Block Failure (Howard & Selby 1994; Ward et al. 2011; Glade et al. 2017)
        //    + Mass-Conserved Weak-Shale Bedrock Slumping (ONLY for `!is_cliff` slope-forming mudstone/shale!).
        //    Cliff-forming units have NO slope limit! A cliff cell fails ONLY when a downslope neighbor's bedrock
        //    has lowered below the cliff unit's base AND is not buttressed by talus -> 100% of collapsed block volume
        //    transfers into downslope `h_blk` (armouring boulders) + `h_deb` (talus scree)!
        //    Weak slope-forming shale (`!is_cliff`) that gets over-steepened above `sc_shale` by fluvial incision
        //    slumps conservatively into downslope `h_deb` -> produces authentic 25-34 deg Chinle/Moenkopi slopes
        //    and strips shale cleanly off resistant horizontal sandstone benches (White Rim / Cedar Mesa)!
        for (int t = 0; t < nt; ++t) {
            std::fill(db_thr[size_t(t)].begin(), db_thr[size_t(t)].end(), 0.0);
            std::fill(dd_thr[size_t(t)].begin(), dd_thr[size_t(t)].end(), 0.0);
            std::fill(dk_thr[size_t(t)].begin(), dk_thr[size_t(t)].end(), 0.0);
        }
        const double sc_shale = std::max(p.sc_debris * 1.08, 0.62);
        parallel_for(H - 2, [&](int r0_off, int r1_off, int tid) {
            double* db_loc = db_thr[size_t(tid)].data();
            double* dd_loc = dd_thr[size_t(tid)].data();
            double* dk_loc = dk_thr[size_t(tid)].data();
            for (int r = r0_off + 1; r < r1_off + 1; ++r) {
                for (int c = 1; c < W - 1; ++c) {
                    size_t i = size_t(r) * W + size_t(c);
                    const StratEval& se = strat[i];
                    if (!se.is_cliff) {
                        // Weak mudstone/shale Coulomb bedrock slumping (100% mass-conserved into downslope `h_deb`)
                        // Never erodes below the top of an underlying resistant cliff unit (`se.z_base_world`)!
                        double avail = std::max(0.0, h_bed[i] - se.z_base_world);
                        if (avail <= 0.05) continue;
                        double ex[8] = {0};
                        double ex_sum = 0.0;
                        for (int k = 0; k < 8; ++k) {
                            size_t j = size_t(r + DR[k]) * W + size_t(c + DC[k]);
                            double d_m = DIST[k] * dx_m;
                            double dz = h_bed[i] - z_tot[j] - sc_shale * d_m;
                            if (dz > 0.0) {
                                ex[k] = dz * W_ISO[k];
                                ex_sum += ex[k];
                            }
                        }
                        if (ex_sum > 1e-6) {
                            double mv = std::min(avail, 0.24 * ex_sum / 6.828427);
                            db_loc[i] -= mv;
                            for (int k = 0; k < 8; ++k) {
                                if (ex[k] > 0.0) {
                                    size_t j = size_t(r + DR[k]) * W + size_t(c + DC[k]);
                                    dd_loc[j] += mv * (ex[k] / ex_sum);
                                }
                            }
                        }
                        continue;
                    }
                    double z_base = se.z_base_world;
                    double col_h = h_bed[i] - z_base;
                    if (col_h <= 0.5) continue;

                    // Check if any downslope neighbor is undermined below `z_base` and NOT buttressed by talus
                    double max_undercut = 0.0;
                    double w_dn[8] = {0};
                    double w_sum = 0.0;
                    for (int k = 0; k < 8; ++k) {
                        size_t j = size_t(r + DR[k]) * W + size_t(c + DC[k]);
                        double uc = z_base - h_bed[j];
                        double buttress_clear = (z_base + p.debris_buttress_m) - z_tot[j];
                        if (uc > p.undercut_thresh_m && buttress_clear > 0.0) {
                            double eff_uc = std::min(uc, buttress_clear * 2.5);
                            if (eff_uc > max_undercut) max_undercut = eff_uc;
                            w_dn[k] = eff_uc * W_ISO[k];
                            w_sum += w_dn[k];
                        }
                    }
                    if (max_undercut <= 0.0 || w_sum <= 1e-9) continue;

                    // Advance undermining notch into the cliff foot; critical cantilever overhang scales as sqrt(col_h)
                    // (Kogure et al. 2003: l_c = sqrt(h * S_t / (3 * gamma))) so thin eroded caprock feather-edges spall
                    // quickly while full-thickness sheer Wingate monoliths retreat steadily parallel to themselves!
                    double unit_th = std::max(se.z_top_world - se.z_base_world, 10.0);
                    double cant_fac = std::sqrt(clampd(col_h / unit_th, 0.04, 1.0));
                    double blk_var = 0.72 + 0.56 * (double(se.block_hash & 0xFFFFULL) / 65535.0);
                    double j_fac = 1.0 + p.joint_erode_boost * se.joint_damage;
                    notch[i] += p.cliff_retreat_k * max_undercut * j_fac * p.dt_yr;
                    double fail_thresh = dx_m * blk_var * cant_fac;
                    if (notch[i] >= fail_thresh) {
                        notch[i] = 0.0;
                        // Entire undermined cliff column drops cleanly to `z_base` -> stays sheer vertical on intact neighbor!
                        // 100.000% of removed solid mass transfers to downslope talus boulders (`h_blk`) + scree (`h_deb`)!
                        double v_fail = col_h;
                        db_loc[i] -= v_fail;
                        double bf = se.boulder_frac;
                        for (int k = 0; k < 8; ++k) {
                            if (w_dn[k] > 0.0) {
                                size_t j = size_t(r + DR[k]) * W + size_t(c + DC[k]);
                                double share = v_fail * (w_dn[k] / w_sum);
                                dk_loc[j] += bf * share;
                                dd_loc[j] += (1.0 - bf) * share;
                            }
                        }
                    }
                }
            }
        });
        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                for (int c = 0; c < W; ++c) {
                    if (p.fix_border && (r == 0 || r == H - 1 || c == 0 || c == W - 1)) continue;
                    size_t i = size_t(r) * W + size_t(c);
                    double ab = 0.0, ad = 0.0, ak = 0.0;
                    for (int t = 0; t < nt; ++t) {
                        ab += db_thr[size_t(t)][i];
                        ad += dd_thr[size_t(t)][i];
                        ak += dk_thr[size_t(t)][i];
                    }
                    h_bed[i] += ab;
                    h_deb[i] = std::max(0.0, h_deb[i] + ad);
                    h_blk[i] = std::max(0.0, h_blk[i] + ak);
                    z_tot[i] = h_bed[i] + h_deb[i] + h_blk[i];
                }
            }
        });

        // 7) Conservative Roering, Kirchner & Dietrich (1999) Nonlinear Hillslope Debris Transport
        //    `q = -D * grad(z) / (1 - (|grad z| / S_c)^2)` STRICTLY on mobile debris `h_deb` + supercritical boulder runout on `h_blk`
        //    (NEVER touches solid cliff-forming bedrock `h_bed` -> preserves sheer >60 deg Wingate walls above 25-34 deg talus!)
        const double dt_sub = p.dt_yr / double(std::max(p.creep_substeps, 1));
        for (int cs = 0; cs < p.creep_substeps; ++cs) {
            for (int t = 0; t < nt; ++t) {
                std::fill(dd_thr[size_t(t)].begin(), dd_thr[size_t(t)].end(), 0.0);
                std::fill(dk_thr[size_t(t)].begin(), dk_thr[size_t(t)].end(), 0.0);
            }
            parallel_for(H - 2, [&](int r0_off, int r1_off, int tid) {
                double* dd_loc = dd_thr[size_t(tid)].data();
                double* dk_loc = dk_thr[size_t(tid)].data();
                for (int r = r0_off + 1; r < r1_off + 1; ++r) {
                    for (int c = 1; c < W - 1; ++c) {
                        size_t i = size_t(r) * W + size_t(c);
                        double hd0 = h_deb[i];
                        double hb0 = h_blk[i];
                        if (hd0 <= 1e-6 && hb0 <= 1e-6) continue;
                        double z0 = z_tot[i];

                        // Fine mobile debris: Roering nonlinear creep + supercritical repose avalanche
                        if (hd0 > 1e-6) {
                            double fl[8] = {0};
                            double fl_sum = 0.0;
                            double max_dz = 0.0;
                            for (int k = 0; k < 8; ++k) {
                                size_t j = size_t(r + DR[k]) * W + size_t(c + DC[k]);
                                double dz = z0 - z_tot[j];
                                if (dz <= 1e-6) continue;
                                if (dz > max_dz) max_dz = dz;
                                double d_m = DIST[k] * dx_m;
                                double S = dz / d_m;
                                double r_sc = std::min(S / std::max(p.sc_debris, 0.1), 0.94);
                                double q_nl = (p.d_creep * S / (1.0 - r_sc * r_sc)) * (dt_sub / d_m) * (W_ISO[k] / 6.828427);
                                double q_av = (S > p.sc_debris) ? (0.38 * (dz - p.sc_debris * d_m) * (W_ISO[k] / 6.828427)) : 0.0;
                                fl[k] = q_nl + q_av;
                                fl_sum += fl[k];
                            }
                            if (fl_sum > 1e-8) {
                                double cap = std::min(hd0, 0.45 * max_dz);
                                double sc = (fl_sum > cap) ? (cap / fl_sum) : 1.0;
                                double moved = fl_sum * sc;
                                dd_loc[i] -= moved;
                                for (int k = 0; k < 8; ++k) {
                                    if (fl[k] > 0.0) {
                                        size_t j = size_t(r + DR[k]) * W + size_t(c + DC[k]);
                                        dd_loc[j] += fl[k] * sc;
                                    }
                                }
                            }
                        }

                        // Coarse fallen caprock boulders: move ONLY by supercritical rockfall runout (>35 deg),
                        // lodging naturally on the upper-mid talus apron to armour underlying soft shale!
                        if (hb0 > 1e-6) {
                            double ex[8] = {0};
                            double ex_sum = 0.0;
                            for (int k = 0; k < 8; ++k) {
                                size_t j = size_t(r + DR[k]) * W + size_t(c + DC[k]);
                                double d_m = DIST[k] * dx_m;
                                double dz = z0 - z_tot[j] - p.sc_boulder * d_m;
                                if (dz > 0.0) {
                                    ex[k] = dz * W_ISO[k];
                                    ex_sum += ex[k];
                                }
                            }
                            if (ex_sum > 1e-6) {
                                double mv_b = std::min(hb0, 0.36 * ex_sum / 6.828427);
                                dk_loc[i] -= mv_b;
                                for (int k = 0; k < 8; ++k) {
                                    if (ex[k] > 0.0) {
                                        size_t j = size_t(r + DR[k]) * W + size_t(c + DC[k]);
                                        dk_loc[j] += mv_b * (ex[k] / ex_sum);
                                    }
                                }
                            }
                        }
                    }
                }
            });
            parallel_for(H, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    for (int c = 0; c < W; ++c) {
                        if (p.fix_border && (r == 0 || r == H - 1 || c == 0 || c == W - 1)) continue;
                        size_t i = size_t(r) * W + size_t(c);
                        double ad = 0.0, ak = 0.0;
                        for (int t = 0; t < nt; ++t) {
                            ad += dd_thr[size_t(t)][i];
                            ak += dk_thr[size_t(t)][i];
                        }
                        h_deb[i] = std::max(0.0, h_deb[i] + ad);
                        h_blk[i] = std::max(0.0, h_blk[i] + ak);
                        z_tot[i] = h_bed[i] + h_deb[i] + h_blk[i];
                    }
                }
            });
        }
    }

    if (area_out) std::copy(area.begin(), area.end(), area_out);
    if (unit_id_out) {
        for (size_t i = 0; i < N; ++i) unit_id_out[i] = double(strat[i].unit_idx);
    }
}

}  // namespace yomi::phys
