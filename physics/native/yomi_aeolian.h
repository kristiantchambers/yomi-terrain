#pragma once
// Pillar 7: Aeolian (Wind) Sand Transport, Slip-Face Dune Formation & Joint-Guided Bedrock Yardangs
// (`physics/native/yomi_aeolian.h`).
//
// Follows Paris et al. (SIGGRAPH 2019 *Desertscape*) + Jackson-Hunt windward stoss speedup:
//   1. Exact 15 deg leeward wind-shadow flow separation raymarch along wind direction
//   2. Positive-feedback dune instability: windward stoss slopes experience strong shear speedup
//      (tau_eff ~ (1 - shadow) * (1 + 4.5 * max(slope_windward, 0))), launching sand slabs across crests
//      where 100% traps cleanly inside the 15 deg leeward wind shadow!
//   3. Exact 33 deg dry-sand angle-of-repose avalanching -> razor-sharp sinuous barchan, transverse & star crests!
//   4. Wind-sandblasting abrasion along exposed Pillar 1 joints -> streamlined aerodynamic bedrock yardangs!

#include "yomi_common.h"

namespace yomi::phys {

struct AeolianParams {
    int steps = 160;                 // Coupled saltation + avalanche steps
    double wind_dir_rad = 0.35;      // Primary prevailing wind vector azimuth (rad)
    double wind_speed = 1.0;         // Normalized wind shear strength (0.5..2.0)
    int bimodal_star = 0;            // 1 = seasonal wind rotation (forms multi-armed star dunes!)
    double saltation_hop_cells = 3.2;// Mean saltation hop length in grid cells
    double q_salt = 0.38;            // Saltation slab thickness per step (m)
    double q_rept = 0.05;            // Surface reptation creep
    double shadow_tan = 0.268;       // tan(15 deg): turbulent leeward flow separation slope
    double sand_repose_tan = 0.649;  // tan(33 deg): razor-sharp dry-sand slip-face angle
    double k_yardang = 0.025;        // Bedrock wind-abrasion rate where exposed bedrock meets saltating grit
    int avalanche_substeps = 8;      // Angle-of-repose relaxation passes per saltation step
    int periodic_bc = 0;             // 1 = wraparound boundaries (clean infinite erg patch), 0 = clamped
};

inline void run_aeolian_dunes_and_yardangs(
    double* h_bed,                   // [H*W] bedrock elevation (modified by yardang wind abrasion!)
    double* h_sand,                  // [H*W] mobile erg sand thickness (sculpted into crisp dunes!)
    const double* hardness_opt,      // optional [H*W] Pillar 1 bedrock hardness (weak along wind-aligned joints!)
    const double* mask_opt,          // optional [H*W] arid erg/desert mask [0, 1]
    int H, int W, double dx_m,
    const AeolianParams& p
) {
    const size_t N = size_t(H) * size_t(W);
    std::vector<double> h_tot(N), shadow(N), d_sand(N), d_bed(N);
    static const int DR[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int DC[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const double DIST[8] = {1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356};

    auto wrap_or_clamp = [&](double& x, double& y) -> bool {
        if (p.periodic_bc) {
            x = std::fmod(x, double(W));
            if (x < 0.0) x += double(W);
            y = std::fmod(y, double(H));
            if (y < 0.0) y += double(H);
            return true;
        }
        if (x < 0.0 || x > double(W - 1) || y < 0.0 || y > double(H - 1)) return false;
        return true;
    };

    auto sample_grid = [&](const double* g, double fx, double fy) -> double {
        if (!p.periodic_bc) return sample_bilinear(g, H, W, fx, fy);
        fx = std::fmod(fx, double(W)); if (fx < 0.0) fx += double(W);
        fy = std::fmod(fy, double(H)); if (fy < 0.0) fy += double(H);
        int x0 = int(std::floor(fx)) % W;
        int y0 = int(std::floor(fy)) % H;
        int x1 = (x0 + 1) % W;
        int y1 = (y0 + 1) % H;
        double tx = fx - std::floor(fx), ty = fy - std::floor(fy);
        double a = g[size_t(y0) * W + size_t(x0)] * (1.0 - tx) + g[size_t(y0) * W + size_t(x1)] * tx;
        double b = g[size_t(y1) * W + size_t(x0)] * (1.0 - tx) + g[size_t(y1) * W + size_t(x1)] * tx;
        return a * (1.0 - ty) + b * ty;
    };

    auto splat_grid = [&](double* g, double fx, double fy, double val) {
        if (!p.periodic_bc) { splat_bilinear(g, H, W, fx, fy, val); return; }
        fx = std::fmod(fx, double(W)); if (fx < 0.0) fx += double(W);
        fy = std::fmod(fy, double(H)); if (fy < 0.0) fy += double(H);
        int x0 = int(std::floor(fx)) % W;
        int y0 = int(std::floor(fy)) % H;
        int x1 = (x0 + 1) % W;
        int y1 = (y0 + 1) % H;
        double tx = fx - std::floor(fx), ty = fy - std::floor(fy);
        g[size_t(y0) * W + size_t(x0)] += val * (1.0 - tx) * (1.0 - ty);
        g[size_t(y0) * W + size_t(x1)] += val * tx * (1.0 - ty);
        g[size_t(y1) * W + size_t(x0)] += val * (1.0 - tx) * ty;
        g[size_t(y1) * W + size_t(x1)] += val * tx * ty;
    };

    const int max_shadow_steps = std::min(48, std::max(H, W) / 2);

    for (int st = 0; st < p.steps; ++st) {
        for (size_t i = 0; i < N; ++i) h_tot[i] = h_bed[i] + h_sand[i];

        double w_ang = p.wind_dir_rad;
        if (p.bimodal_star) {
            // Seasonal 3-regime wind rotation -> pyramidal multi-armed star dunes!
            int phase = (st / 26) % 3;
            if (phase == 1) w_ang += 2.0943951;
            else if (phase == 2) w_ang -= 2.0943951;
        }
        const double wx = std::cos(w_ang), wy = std::sin(w_ang);

        // 1) Exact 15 deg leeward wind-shadow separation raymarch
        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                for (int c = 0; c < W; ++c) {
                    size_t i = size_t(r) * W + size_t(c);
                    double msk = mask_opt ? mask_opt[i] : 1.0;
                    if (msk <= 0.01) { shadow[i] = 1.0; continue; }
                    double z0 = h_tot[i];
                    double max_ang = 0.0;
                    for (int k = 1; k <= max_shadow_steps; ++k) {
                        double ux = double(c) - wx * double(k);
                        double uy = double(r) - wy * double(k);
                        if (!wrap_or_clamp(ux, uy)) break;
                        double zu = sample_grid(h_tot.data(), ux, uy);
                        double slope = (zu - z0) / (double(k) * dx_m);
                        if (slope > max_ang) max_ang = slope;
                        if (max_ang > p.shadow_tan * 1.45) break;
                    }
                    shadow[i] = smoothstep(p.shadow_tan * 0.65, p.shadow_tan * 1.05, max_ang);
                }
            }
        });

        // 2) Jackson-Hunt Windward Speedup Saltation + Multi-Bounce Hopping into Shadow Traps + Yardang Abrasion!
        std::fill(d_sand.begin(), d_sand.end(), 0.0);
        std::fill(d_bed.begin(), d_bed.end(), 0.0);

        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                size_t i = size_t(r) * W + size_t(c);
                double msk = mask_opt ? clampd(mask_opt[i], 0.0, 1.0) : 1.0;
                if (msk <= 0.01) continue;
                double sh = shadow[i];
                double hs = h_sand[i];

                // Local upwind slope dz/ds along wind vector: > 0 on windward stoss face (strong speedup!)
                double ux = double(c) - wx * 1.5, uy = double(r) - wy * 1.5;
                double dx_p = double(c) + wx * 1.5, dy_p = double(r) + wy * 1.5;
                double slope_w = 0.0;
                if (wrap_or_clamp(ux, uy) && wrap_or_clamp(dx_p, dy_p)) {
                    double z_up = sample_grid(h_tot.data(), ux, uy);
                    double z_dn = sample_grid(h_tot.data(), dx_p, dy_p);
                    slope_w = (z_dn - z_up) / (3.0 * dx_m);
                }

                // Exposed bedrock -> wind-blown abrasive grit carves streamlined corridors along weak joints (yardangs!)
                if (hs < 0.6 && sh < 0.65 && p.k_yardang > 0.0) {
                    double hard = hardness_opt ? clampd(hardness_opt[i], 0.08, 1.0) : 0.5;
                    double w_face = 0.35 + 1.8 * clampd(slope_w, 0.0, 0.6);
                    double abrade = p.k_yardang * p.wind_speed * (1.0 - sh) * w_face * (1.15 - 0.95 * hard) * msk;
                    d_bed[i] -= abrade;
                    d_sand[i] += 0.30 * abrade;
                }

                if (hs <= 1e-5 || sh >= 0.98) continue;

                // Jackson-Hunt windward stoss acceleration amplifies dune crests rapidly into bold crisp dunes!
                double speedup = 1.0 + 4.8 * clampd(slope_w, 0.0, 0.45) - 1.2 * clampd(-slope_w, 0.0, 0.3);
                speedup = clampd(speedup, 0.25, 3.2);
                double lift = std::min(hs, p.q_salt * p.wind_speed * (1.0 - sh) * speedup * msk);
                if (lift <= 1e-7) continue;

                d_sand[i] -= lift;
                double rem = lift;
                double px = double(c), py = double(r);
                double hop = p.saltation_hop_cells * p.wind_speed * (0.75 + 0.35 * speedup);

                // Multi-hop saltation with sub-cell stochastic jitter (eliminates discrete grid-hop chevron marks `))))`
                // at slip-face toes while preserving sharp crest amplification!)
                uint64_t h_seed = uint64_t(st) * 0x9E3779B97F4A7C15ULL ^ uint64_t(i) * 0xBF58476D1CE4E5B9ULL;
                for (int h_it = 0; h_it < 4 && rem > 1e-6; ++h_it) {
                    double j_along = 0.90 + 0.20 * (0.5 + 0.5 * hash2_signed(int64_t(c) + h_it * 17, int64_t(r) + st * 31, h_seed));
                    double j_lat = 0.18 * hash2_signed(int64_t(r) - h_it * 23, int64_t(c) + st * 13, h_seed ^ 0x517CC1B7ULL);
                    px += wx * (hop * j_along) - wy * j_lat;
                    py += wy * (hop * j_along) + wx * j_lat;
                    if (!wrap_or_clamp(px, py)) { rem = 0.0; break; }
                    double sh_l = sample_grid(shadow.data(), px, py);
                    double hs_l = sample_grid(h_sand, px, py);
                    double base_stick = (hs_l > 0.25) ? 0.52 : 0.14;
                    double p_stick = clampd(base_stick + (1.0 - base_stick) * smoothstep(0.05, 0.45, sh_l), 0.12, 1.0);
                    if (h_it == 3) p_stick = 1.0;
                    double dep = rem * p_stick;
                    splat_grid(d_sand.data(), px, py, dep);
                    rem -= dep;
                    hop *= 0.85;
                }
            }
        }

        for (size_t i = 0; i < N; ++i) {
            h_bed[i] += d_bed[i];
            h_sand[i] = std::max(0.0, h_sand[i] + d_sand[i]);
            h_tot[i] = h_bed[i] + h_sand[i];
        }

        // 3) Isotropic 33 deg Dry-Sand Angle-of-Repose Avalanching + Along-Crest Anti-Zipper Polish!
        static const double W_ISO[8] = {0.70710678, 1.0, 0.70710678, 1.0, 1.0, 0.70710678, 1.0, 0.70710678};
        for (int av = 0; av < p.avalanche_substeps; ++av) {
            std::fill(d_sand.begin(), d_sand.end(), 0.0);
            for (int r = 0; r < H; ++r) {
                for (int c = 0; c < W; ++c) {
                    size_t i = size_t(r) * W + size_t(c);
                    if (h_sand[i] <= 1e-6) continue;
                    double z0 = h_tot[i];
                    double ex_sum = 0.0;
                    double ex[8] = {0};
                    int nr_arr[8], nc_arr[8];
                    for (int k = 0; k < 8; ++k) {
                        int rr = r + DR[k], cc = c + DC[k];
                        if (p.periodic_bc) {
                            rr = (rr + H) % H;
                            cc = (cc + W) % W;
                        } else if (rr < 0 || rr >= H || cc < 0 || cc >= W) {
                            nr_arr[k] = -1;
                            continue;
                        }
                        nr_arr[k] = rr;
                        nc_arr[k] = cc;
                        double dz = z0 - h_tot[size_t(rr) * W + size_t(cc)];
                        double lim = p.sand_repose_tan * DIST[k] * dx_m;
                        if (dz > lim) {
                            ex[k] = (dz - lim) * W_ISO[k];
                            ex_sum += ex[k];
                        }
                    }
                    if (ex_sum > 1e-6) {
                        double move = std::min(h_sand[i], 0.45 * ex_sum / 6.828427);
                        d_sand[i] -= move;
                        for (int k = 0; k < 8; ++k) {
                            if (ex[k] > 0.0 && nr_arr[k] >= 0) {
                                d_sand[size_t(nr_arr[k]) * W + size_t(nc_arr[k])] += move * (ex[k] / ex_sum);
                            }
                        }
                    }
                }
            }
            for (size_t i = 0; i < N; ++i) {
                h_sand[i] = std::max(0.0, h_sand[i] + d_sand[i]);
                h_tot[i] = h_bed[i] + h_sand[i];
            }
        }
        // Gentle anisotropic along-crest reptation polish in mature phase: erases diagonal
        // zipper aliasing along sharp brinks while preserving full 33-deg slip-face relief & height!
        if ((st >= p.steps / 2) && ((st % 16) == 15 || st == p.steps - 1) && p.q_rept > 0.0) {
            std::vector<double> hs_new(N);
            for (int r = 0; r < H; ++r) {
                for (int c = 0; c < W; ++c) {
                    size_t i = size_t(r) * W + size_t(c);
                    double gx = 0.5 * (sample_grid(h_tot.data(), double(c) + 1.0, double(r)) -
                                       sample_grid(h_tot.data(), double(c) - 1.0, double(r)));
                    double gy = 0.5 * (sample_grid(h_tot.data(), double(c), double(r) + 1.0) -
                                       sample_grid(h_tot.data(), double(c), double(r) - 1.0));
                    double gn = std::hypot(gx, gy);
                    if (gn < 1e-4) { hs_new[i] = h_sand[i]; continue; }
                    double tx = -gy / gn, ty = gx / gn;
                    double s_p = sample_grid(h_sand, double(c) + tx, double(r) + ty);
                    double s_m = sample_grid(h_sand, double(c) - tx, double(r) - ty);
                    hs_new[i] = 0.80 * h_sand[i] + 0.10 * (s_p + s_m);
                }
            }
            for (size_t i = 0; i < N; ++i) h_sand[i] = std::max(0.0, hs_new[i]);
        }
    }
}

}  // namespace yomi::phys
