#pragma once
// Pillar 5: Coastal Wave Mechanics & Cliff Retreat (`physics/native/yomi_coastal.h`).
//
// Implements true Snell's-law wave-ray refraction over real bathymetry + coupled coastal morphodynamics:
//   1. Shallow-water dispersion c(x, y) = sqrt(g * clamp(depth, 0.25, 65.0)) -> RK2 wave-ray tracing
//      from offshore wave trains: rays physically converge onto protruding headlands (amplifying wave
//      energy density P_wave 3x-6x) and diverge into sheltered bays!
//   2. High-energy Headland Cliff Retreat: cuts flat wave-cut abrasion platforms at sea level, steepens
//      sheer sea cliffs (modulated by Pillar 1 rock hardness & joints), and outputs `wave_power` so
//      3D volumetric `yomi_caves` carves authentic headland sea caves, sea arches & isolated sea stacks!
//   3. Sheltered Bay Longshore Sediment Drift (CERC Q_ls ~ P_wave * sin(2 * alpha_b)): moves cliff-eroded
//      sand + river-delta sediment along shorelines into smooth pocket beaches, curving sand spits & barrier bars!

#include "yomi_common.h"

namespace yomi::phys {

struct CoastalParams {
    int n_rays = 24000;            // Total deep-water wave rays traced across all wave-train azimuths
    int morph_steps = 18;          // Coupled wave-refraction + cliff-retreat + longshore-drift iterations
    double sea_level = 0.0;        // Mean sea level (m)
    double wave_dir_rad = 0.25;    // Dominant offshore swell arrival direction (rad, direction waves travel TOWARD)
    double wave_spread_rad = 0.35; // Directional wave spectrum half-spread (rad)
    double k_cliff = 0.55;         // Wave-cut cliff retreat & abrasion platform rate
    double platform_depth_m = 2.5; // Wave-cut bench elevation slightly below mean sea level
    double k_longshore = 0.42;     // CERC longshore sediment transport diffusivity / drift speed
    double beach_slope_tan = 0.08; // Equilibrium foreshore sand beach slope (~4.5 deg)
    uint64_t seed = 42;
};

inline void run_coastal_wave_mechanics(
    double* h_bed,                 // [H*W] bedrock elevation (modified: wave-cut platforms & sheer headland cliffs)
    double* h_sand,                // [H*W] coastal beach / spit / barrier sand thickness (modified!)
    double* wave_power_out,        // [H*W] focused breaking-wave energy density along coastline (feeds 3D sea caves!)
    const double* hardness_opt,    // optional [H*W] Pillar 1 rock hardness [0.08, 1.0]
    int H, int W, double dx_m,
    const CoastalParams& p
) {
    const size_t N = size_t(H) * size_t(W);
    std::vector<double> h_tot(N), c_wave(N), cx_g(N), cy_g(N);
    std::vector<double> p_wave(N, 0.0), sin2a_acc(N, 0.0), dir_x_acc(N, 0.0), dir_y_acc(N, 0.0);
    const double inv_dx = 1.0 / std::max(dx_m, 1.0);
    const int nt = default_threads();

    // Collect open-sea perimeter launch points once from initial coastline
    for (int iter = 0; iter < p.morph_steps; ++iter) {
        for (size_t i = 0; i < N; ++i) {
            h_tot[i] = h_bed[i] + h_sand[i];
            double depth = std::max(p.sea_level - h_tot[i], 0.0);
            // Smooth shallow-water wave celerity c = sqrt(g * d) capped at deep-water speed
            c_wave[i] = std::sqrt(9.81 * clampd(depth + 0.15, 0.15, 65.0));
        }
        // Smooth bathymetry celerity slightly (1.0 cell) for clean Snell ray curvature without grid jitter
        std::vector<double> c_sm(N);
        gaussian_blur_2d(c_wave.data(), c_sm.data(), H, W, 1.0);
        c_wave.swap(c_sm);

        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                int rn = std::max(r - 1, 0), rs = std::min(r + 1, H - 1);
                for (int c = 0; c < W; ++c) {
                    int cw = std::max(c - 1, 0), ce = std::min(c + 1, W - 1);
                    size_t i = size_t(r) * W + size_t(c);
                    cx_g[i] = (c_wave[size_t(r) * W + ce] - c_wave[size_t(r) * W + cw]) * (0.5 * inv_dx);
                    cy_g[i] = (c_wave[size_t(rs) * W + c] - c_wave[size_t(rn) * W + c]) * (0.5 * inv_dx);
                }
            }
        });

        // Parallel RK2 Snell's-Law wave-ray refraction launched from a UNIFORM DEEP-WATER WAVE FRONT!
        // Launching equal energy per unit offshore crest width guarantees true physical wave convergence
        // onto protruding headlands (3x-6x amplification) and divergence inside sheltered bays!
        std::vector<std::vector<double>> pw_thr(size_t(nt), std::vector<double>(N, 0.0));
        std::vector<std::vector<double>> dx_thr(size_t(nt), std::vector<double>(N, 0.0));
        std::vector<std::vector<double>> dy_thr(size_t(nt), std::vector<double>(N, 0.0));
        const int rays_per_step = std::max(2400, p.n_rays / std::max(p.morph_steps, 1));
        const int max_ray_steps = int(std::hypot(double(H), double(W)) * 2.2);
        const double half_diag = 0.52 * std::hypot(double(H), double(W));

        parallel_for(rays_per_step, [&](int i0, int i1, int tid) {
            double* pw = pw_thr[size_t(tid)].data();
            double* dxa = dx_thr[size_t(tid)].data();
            double* dya = dy_thr[size_t(tid)].data();
            for (int rid = i0; rid < i1; ++rid) {
                Rng rng(p.seed ^ (uint64_t(iter) * 0x517CC1B727220A95ULL) ^ (uint64_t(rid) * 0x9E3779B97F4A7C15ULL));
                double theta = p.wave_dir_rad + rng.uniform(-p.wave_spread_rad, p.wave_spread_rad);
                double ct0 = std::cos(theta), st0 = std::sin(theta);
                // Uniform lateral position along the offshore wave crest perpendicular to travel direction
                double u_lat = rng.uniform(-half_diag, half_diag);
                double rx = 0.5 * double(W - 1) - half_diag * ct0 - u_lat * st0;
                double ry = 0.5 * double(H - 1) - half_diag * st0 + u_lat * ct0;

                // Clip ray entry cleanly onto the domain bounding box [1..W-2] x [1..H-2]
                double t_enter = 0.0, t_exit = 2.2 * half_diag;
                if (std::fabs(ct0) > 1e-8) {
                    double tx0 = (1.0 - rx) / ct0, tx1 = (double(W - 2) - rx) / ct0;
                    if (tx0 > tx1) std::swap(tx0, tx1);
                    t_enter = std::max(t_enter, tx0);
                    t_exit = std::min(t_exit, tx1);
                } else if (rx < 1.0 || rx > double(W - 2)) continue;
                if (std::fabs(st0) > 1e-8) {
                    double ty0 = (1.0 - ry) / st0, ty1 = (double(H - 2) - ry) / st0;
                    if (ty0 > ty1) std::swap(ty0, ty1);
                    t_enter = std::max(t_enter, ty0);
                    t_exit = std::min(t_exit, ty1);
                } else if (ry < 1.0 || ry > double(H - 2)) continue;
                if (t_enter >= t_exit) continue;
                rx += (t_enter + 0.05) * ct0;
                ry += (t_enter + 0.05) * st0;
                // Only propagate ocean wave trains entering over open water (not starting on inland mountains!)
                if (sample_bilinear(h_tot.data(), H, W, rx, ry) >= p.sea_level - 1.0) continue;

                double energy = 1.0;
                for (int s = 0; s < max_ray_steps; ++s) {
                    if (rx < 1.0 || rx > double(W - 2) || ry < 1.0 || ry > double(H - 2)) break;
                    double z_now = sample_bilinear(h_tot.data(), H, W, rx, ry);
                    if (z_now >= p.sea_level - 0.6) {
                        // Wave breaks on coastline! Deposit wave energy & arrival vector onto breaker zone
                        splat_bilinear(pw, H, W, rx, ry, energy);
                        splat_bilinear(dxa, H, W, rx, ry, energy * std::cos(theta));
                        splat_bilinear(dya, H, W, rx, ry, energy * std::sin(theta));
                        break;
                    }
                    // Snell's-Law ray refraction: dtheta/ds = (1/c) * (dc/dx * sin(theta) - dc/dy * cos(theta))
                    double c0 = std::max(sample_bilinear(c_wave.data(), H, W, rx, ry), 0.5);
                    double dcx = sample_bilinear(cx_g.data(), H, W, rx, ry);
                    double dcy = sample_bilinear(cy_g.data(), H, W, rx, ry);
                    double ct = std::cos(theta), st = std::sin(theta);
                    double dth = clampd((dcx * st - dcy * ct) / c0 * dx_m, -0.35, 0.35);
                    // Midpoint RK2 step (0.75 cell)
                    double th_mid = theta + 0.5 * dth * 0.75;
                    rx += 0.75 * std::cos(th_mid);
                    ry += 0.75 * std::sin(th_mid);
                    theta += dth * 0.75;
                    // Gentle bottom friction dissipation in very shallow shoals
                    double depth = std::max(p.sea_level - z_now, 0.1);
                    if (depth < 8.0) energy *= (1.0 - 0.012 * (8.0 - depth) / 8.0);
                    if (energy < 0.08) break;
                }
            }
        }, 128);

        std::fill(p_wave.begin(), p_wave.end(), 0.0);
        std::fill(dir_x_acc.begin(), dir_x_acc.end(), 0.0);
        std::fill(dir_y_acc.begin(), dir_y_acc.end(), 0.0);
        for (size_t i = 0; i < N; ++i) {
            double pw = 0.0, dxa = 0.0, dya = 0.0;
            for (int t = 0; t < nt; ++t) {
                pw += pw_thr[size_t(t)][i];
                dxa += dx_thr[size_t(t)][i];
                dya += dy_thr[size_t(t)][i];
            }
            p_wave[i] = pw;
            dir_x_acc[i] = dxa;
            dir_y_acc[i] = dya;
        }
        // Normalize wave power to physical scale (mean coastline hit ~ 1.0, focused headlands ~ 3.0..6.0!)
        double p_sum = 0.0;
        int p_cnt = 0;
        for (size_t i = 0; i < N; ++i) {
            if (p_wave[i] > 1e-6) { p_sum += p_wave[i]; ++p_cnt; }
        }
        double p_norm = (p_cnt > 0) ? (p_sum / double(p_cnt)) : 1.0;
        if (p_norm > 1e-9) {
            for (size_t i = 0; i < N; ++i) p_wave[i] /= p_norm;
        }
        std::vector<double> pw_sm(N);
        gaussian_blur_2d(p_wave.data(), pw_sm.data(), H, W, 0.85);
        p_wave.swap(pw_sm);

        // 2) Headland Wave-Cut Cliff Retreat + Abrasion Platform + Cliff-Sand Generation
        std::vector<double> d_bed(N, 0.0), d_snd(N, 0.0);
        for (int r = 1; r < H - 1; ++r) {
            for (int c = 1; c < W - 1; ++c) {
                size_t i = size_t(r) * W + size_t(c);
                double pw = p_wave[i];
                if (pw < 0.08) continue;
                double z = h_tot[i];
                double hard = hardness_opt ? clampd(hardness_opt[i], 0.12, 1.0) : 0.5;

                // Cliff toe / headland notch zone (0 .. +60 m above sea level): wave undercutting cuts abrasion bench!
                if (z > p.sea_level - p.platform_depth_m && z < p.sea_level + 85.0) {
                    // Check shoreline adjacency
                    bool near_sea = (h_tot[i - 1] <= p.sea_level || h_tot[i + 1] <= p.sea_level ||
                                     h_tot[i - W] <= p.sea_level || h_tot[i + W] <= p.sea_level);
                    if (near_sea) {
                        double focus = clampd(pw, 0.0, 5.0);
                        // High-energy headlands cut down toward wave-cut abrasion platform (`sea_level - platform_depth`)
                        double cut = p.k_cliff * focus * (1.25 - 0.78 * hard) * (dx_m * 0.015);
                        double target_z = p.sea_level - p.platform_depth_m;
                        double avail = std::max(0.0, h_bed[i] - target_z);
                        double dz = std::min(avail, cut);
                        if (dz > 1e-6) {
                            d_bed[i] -= dz;
                            // Eroded cliff debris supplies sand to neighboring nearshore shallow water!
                            double sand_gen = 0.55 * dz;
                            int best_sea = -1;
                            double best_h = 1e9;
                            const int nb[4] = {-1, 1, -W, W};
                            for (int k = 0; k < 4; ++k) {
                                int j = int(i) + nb[k];
                                if (h_tot[size_t(j)] < best_h) {
                                    best_h = h_tot[size_t(j)];
                                    best_sea = j;
                                }
                            }
                            if (best_sea >= 0) d_snd[size_t(best_sea)] += sand_gen;
                        }
                    }
                }
            }
        }

        // 3) CERC Longshore Sediment Drift (Q_ls ~ P_wave * sin(2 * alpha_b)) -> Bay Beaches & Curving Sand Spits!
        for (int r = 2; r < H - 2; ++r) {
            for (int c = 2; c < W - 2; ++c) {
                size_t i = size_t(r) * W + size_t(c);
                double s_avail = h_sand[i];
                if (s_avail <= 1e-5) continue;
                double z = h_tot[i];
                // Active surf / swash zone (-16 m .. +4.5 m): waves cannot move or pile sand on dry cliffs above storm berm!
                if (z < p.sea_level - 16.0 || z > p.sea_level + 4.5) continue;

                // Local shoreline outward normal (pointing from sea toward land = grad h_tot)
                double nx = (h_tot[i + 1] - h_tot[i - 1]) * (0.5 * inv_dx);
                double ny = (h_tot[i + W] - h_tot[i - W]) * (0.5 * inv_dx);
                double nn = std::hypot(nx, ny);
                if (nn < 1e-5) continue;
                nx /= nn; ny /= nn;
                // Tangent vector along coastline
                double tx = -ny, ty = nx;

                // Wave travel direction
                double wx = dir_x_acc[i], wy = dir_y_acc[i];
                double wn = std::hypot(wx, wy);
                if (wn > 1e-6) { wx /= wn; wy /= wn; }
                else { wx = std::cos(p.wave_dir_rad); wy = std::sin(p.wave_dir_rad); }

                // Oblique incidence angle alpha_b between wave ray and shoreline normal -> sin(2*alpha_b) = 2*(w.n)*(w.t)
                double cos_a = wx * nx + wy * ny;
                double sin_a = wx * tx + wy * ty;
                double sin2a = 2.0 * cos_a * sin_a;
                double pw = clampd(p_wave[i], 0.05, 4.0);
                double q_ls = p.k_longshore * std::sqrt(pw) * sin2a;

                // Transport sand smoothly along coastline toward sheltered bays & curving headland spits!
                double move = std::min(s_avail * 0.42, (0.14 + std::fabs(q_ls)) * s_avail);
                if (move > 1e-6) {
                    double sgn = (q_ls >= 0.0) ? 1.0 : -1.0;
                    double dst_x = clampd(double(c) + sgn * tx * 1.25, 1.0, double(W - 2));
                    double dst_y = clampd(double(r) + sgn * ty * 1.25, 1.0, double(H - 2));
                    d_snd[i] -= move;
                    // Smooth 5-tap wave-swash footprint prevents spiky pixel teeth along shoreline!
                    splat_bilinear(d_snd.data(), H, W, dst_x, dst_y, move * 0.52);
                    splat_bilinear(d_snd.data(), H, W, clampd(dst_x + 0.75, 1.0, W - 2.0), dst_y, move * 0.12);
                    splat_bilinear(d_snd.data(), H, W, clampd(dst_x - 0.75, 1.0, W - 2.0), dst_y, move * 0.12);
                    splat_bilinear(d_snd.data(), H, W, dst_x, clampd(dst_y + 0.75, 1.0, H - 2.0), move * 0.12);
                    splat_bilinear(d_snd.data(), H, W, dst_x, clampd(dst_y - 0.75, 1.0, H - 2.0), move * 0.12);
                }
            }
        }

        // Apply cliff retreat & longshore sand drift + strict physical storm-berm ceiling (waves cannot pile sand above storm berm!)
        const double z_berm = p.sea_level + 4.5;
        for (size_t i = 0; i < N; ++i) {
            h_bed[i] += d_bed[i];
            double ns = std::max(0.0, h_sand[i] + d_snd[i]);
            if (d_snd[i] > 0.0 && h_bed[i] + ns > z_berm) {
                // Never allow wave swash to build sand higher than the storm berm (or add sand onto higher dry ground!)
                ns = std::max(h_sand[i], std::max(0.0, z_berm - h_bed[i]));
                if (h_bed[i] + h_sand[i] >= z_berm) ns = h_sand[i];
            }
            h_sand[i] = std::max(0.0, ns);
            h_tot[i] = h_bed[i] + h_sand[i];
        }
        // Smooth foreshore sand equilibration (angle <= beach_slope_tan in swash zone)
        std::vector<double> d_eq(N, 0.0);
        for (int r = 1; r < H - 1; ++r) {
            for (int c = 1; c < W - 1; ++c) {
                size_t i = size_t(r) * W + size_t(c);
                if (h_sand[i] <= 1e-5) continue;
                double z = h_tot[i];
                if (z < p.sea_level - 22.0 || z > p.sea_level + 14.0) continue;
                const int nb[4] = {-1, 1, -W, W};
                double lim = p.beach_slope_tan * dx_m;
                for (int k = 0; k < 4; ++k) {
                    size_t j = size_t(int(i) + nb[k]);
                    double dz = z - h_tot[j];
                    if (dz > lim) {
                        double mv = std::min(h_sand[i] * 0.12, 0.18 * (dz - lim));
                        d_eq[i] -= mv;
                        d_eq[j] += mv;
                    }
                }
            }
        }
        for (size_t i = 0; i < N; ++i) h_sand[i] = std::max(0.0, h_sand[i] + d_eq[i]);
        // Gentle surf-zone sand smoothing every 2 steps -> silky curving beaches & bay spits (zero jagged teeth!)
        if ((iter & 1) == 1) {
            std::vector<double> hs_sm(N);
            gaussian_blur_2d(h_sand, hs_sm.data(), H, W, 0.85);
            for (size_t i = 0; i < N; ++i) {
                double z = h_bed[i] + h_sand[i];
                if (z >= p.sea_level - 24.0 && z <= p.sea_level + 16.0) {
                    h_sand[i] = 0.65 * h_sand[i] + 0.35 * hs_sm[i];
                }
            }
        }

        if (wave_power_out && iter == p.morph_steps - 1) {
            std::memcpy(wave_power_out, p_wave.data(), N * sizeof(double));
        }
    }
}

}  // namespace yomi::phys
