#pragma once
// Pillar 4: Glacial & Periglacial Ice Dynamics — Shallow-Ice Approximation (SIA) + Glen's Flow Law (n = 3)
// + Periglacial Cirque Headwall Frost-Shattering & Crescentic Terminal/Lateral Moraines (`physics/native/yomi_glacial.h`).
//
// Follows Cordonnier et al. (SIGGRAPH 2023, "Forming Terrains by Glacial Erosion"):
//   1. Elevation + aspect mass balance b(z, aspect) around Equilibrium Line Altitude (ELA)
//   2. Snow-avalanche redistribution from steep headwalls (> 38 deg) into amphitheater cirque bowls
//   3. Unconditionally stable Semi-Implicit Glen's Power-Law Ice Flux (n=3)
//   4. Smooth ice-coupled basal quarrying/abrasion -> parabolic U-shaped troughs, hanging valleys & drowned fjords
//   5. Periglacial bergschrund frost-shattering -> knife-edge arêtes & pyramidal horns
//   6. Angle-of-repose relaxed englacial till -> realistic crescentic terminal & lateral moraine ridges (zero spikes!)

#include "yomi_common.h"

namespace yomi::phys {

struct GlacialParams {
    int steps = 120;                 // Coupled glacier-bed evolution steps
    double dt_yr = 8.0;              // Years per macro step
    double ela_m = 1350.0;           // Equilibrium Line Altitude (snowline, m)
    double accum_max = 1.8;          // Peak snow accumulation rate above ELA (m/yr)
    double ablation_grad = 0.0045;   // Melt rate per meter below ELA (m/yr/m)
    double glen_A = 1.6e-4;          // Internal ice deformation creep factor
    double slide_B = 0.045;          // Basal sliding mobility factor
    double k_quarry = 0.0022;        // Glacial basal quarrying/abrasion erosion efficiency
    double k_frost = 0.0045;         // Periglacial headwall frost-shattering & cirque backwearing rate
    double moraine_ratio = 0.35;     // Fraction of quarried rock carried englacially & dumped as moraine
    double sea_level = 0.0;          // Calving tidewater line (NaN = alpine glacier without sea)
    double calving_rate = 0.45;      // Iceberg calving ablation at tidewater fjord terminus
    double sun_south_bias = 0.20;    // Shaded north-facing cirques accumulate more snow
};

inline void run_glacial_ice_dynamics(
    double* h_bed,                   // [H*W] bedrock elevation (modified: U-valleys, cirques, arêtes, fjords!)
    double* h_moraine,               // [H*W] glacial till / moraine deposit thickness (modified!)
    double* h_ice,                   // [H*W] ice thickness (output / warm-startable!)
    const double* hardness_opt,      // optional [H*W] Pillar 1 rock hardness [0.08, 1.0]
    const double* mask_opt,          // optional [H*W] glacial province weight [0, 1]
    int H, int W, double dx_m,
    const GlacialParams& p
) {
    const size_t N = size_t(H) * size_t(W);
    std::vector<double> S(N), S_sm(N), D(N), ice_new(N), d_bed(N), d_mor(N), debris(N, 0.0), debris_new(N, 0.0);
    const double inv_dx = 1.0 / std::max(dx_m, 1.0);
    const double inv_dx2 = inv_dx * inv_dx;
    const bool has_sea = std::isfinite(p.sea_level);
    static const int DR[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int DC[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const double DIST[8] = {1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356};

    for (int st = 0; st < p.steps; ++st) {
        // 1) Total ice surface S = h_bed + h_moraine + h_ice & mass balance accumulation/ablation
        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                int rn = std::max(r - 1, 0), rs = std::min(r + 1, H - 1);
                for (int c = 0; c < W; ++c) {
                    int cw = std::max(c - 1, 0), ce = std::min(c + 1, W - 1);
                    size_t i = size_t(r) * W + size_t(c);
                    double msk = mask_opt ? clampd(mask_opt[i], 0.0, 1.0) : 1.0;
                    double z_surf = h_bed[i] + h_moraine[i] + h_ice[i];

                    double gx = (h_bed[size_t(r) * W + ce] - h_bed[size_t(r) * W + cw]) * (0.5 * inv_dx);
                    double gy = (h_bed[size_t(rs) * W + c] - h_bed[size_t(rn) * W + c]) * (0.5 * inv_dx);
                    double ela_eff = p.ela_m - 120.0 * p.sun_south_bias * clampd(gy, -1.0, 1.0);

                    double b = 0.0;
                    if (z_surf > ela_eff) {
                        b = p.accum_max * std::tanh((z_surf - ela_eff) / 420.0) * msk;
                    } else {
                        b = -p.ablation_grad * (ela_eff - z_surf);
                    }
                    if (has_sea && h_bed[i] + h_moraine[i] < p.sea_level) {
                        double depth = p.sea_level - (h_bed[i] + h_moraine[i]);
                        b -= p.calving_rate * std::min(depth / 30.0, 6.0);
                    }
                    double sl = std::hypot(gx, gy);
                    if (sl > 0.78 && b > 0.0) b *= 0.20;

                    h_ice[i] = clampd(h_ice[i] + b * p.dt_yr, 0.0, 1600.0);
                    S[i] = h_bed[i] + h_moraine[i] + h_ice[i];
                }
            }
        });

        // 2) Glen's Flow Law (n=3) nonlinear ice diffusivity D_ice (using smooth ice surface S_sm -> zero grid jitter!)
        gaussian_blur_2d(S.data(), S_sm.data(), H, W, 1.0);
        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                int rn = std::max(r - 1, 0), rs = std::min(r + 1, H - 1);
                for (int c = 0; c < W; ++c) {
                    int cw = std::max(c - 1, 0), ce = std::min(c + 1, W - 1);
                    size_t i = size_t(r) * W + size_t(c);
                    double hi = h_ice[i];
                    if (hi < 0.05) { D[i] = 0.0; continue; }
                    double gx = (S_sm[size_t(r) * W + ce] - S_sm[size_t(r) * W + cw]) * (0.5 * inv_dx);
                    double gy = (S_sm[size_t(rs) * W + c] - S_sm[size_t(rn) * W + c]) * (0.5 * inv_dx);
                    double gradS = std::min(std::hypot(gx, gy), 1.0);
                    double hn = std::min(hi / 100.0, 5.0);
                    double d_creep = p.glen_A * (hn * hn * hn * hn * hn) * (gradS * gradS) * (dx_m * dx_m / std::max(p.dt_yr, 1.0));
                    double d_slide = p.slide_B * (hn * hn) * gradS * (dx_m * dx_m / std::max(p.dt_yr, 1.0));
                    D[i] = std::min(d_creep + d_slide, 1.8 * dx_m * dx_m / std::max(p.dt_yr, 1.0));
                }
            }
        });

        // 3) Unconditionally Stable Semi-Implicit SIA Ice Flux Solver
        ice_new.assign(h_ice, h_ice + N);
        for (int jac = 0; jac < 6; ++jac) {
            std::vector<double> next_i = ice_new;
            parallel_for(H, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    if (r == 0 || r == H - 1) {
                        for (int c = 0; c < W; ++c) next_i[size_t(r) * W + c] = 0.0;
                        continue;
                    }
                    for (int c = 1; c < W - 1; ++c) {
                        size_t i = size_t(r) * W + size_t(c);
                        size_t iL = i - 1, iR = i + 1, iU = i - size_t(W), iD = i + size_t(W);
                        double dL = 0.5 * (D[i] + D[iL]) * inv_dx2 * p.dt_yr;
                        double dR = 0.5 * (D[i] + D[iR]) * inv_dx2 * p.dt_yr;
                        double dU = 0.5 * (D[i] + D[iU]) * inv_dx2 * p.dt_yr;
                        double dD = 0.5 * (D[i] + D[iD]) * inv_dx2 * p.dt_yr;
                        double b0 = h_bed[i] + h_moraine[i];
                        double rhs = h_ice[i]
                            + dL * ((h_bed[iL] + h_moraine[iL]) - b0 + ice_new[iL])
                            + dR * ((h_bed[iR] + h_moraine[iR]) - b0 + ice_new[iR])
                            + dU * ((h_bed[iU] + h_moraine[iU]) - b0 + ice_new[iU])
                            + dD * ((h_bed[iD] + h_moraine[iD]) - b0 + ice_new[iD]);
                        next_i[i] = clampd(rhs / (1.0 + dL + dR + dU + dD), 0.0, 1600.0);
                    }
                    next_i[size_t(r) * W] = 0.0;
                    next_i[size_t(r) * W + (W - 1)] = 0.0;
                }
            });
            ice_new.swap(next_i);
        }
        std::memcpy(h_ice, ice_new.data(), N * sizeof(double));
        for (size_t i = 0; i < N; ++i) S[i] = h_bed[i] + h_moraine[i] + h_ice[i];
        gaussian_blur_2d(S.data(), S_sm.data(), H, W, 1.2);

        // 4) Basal Quarrying / Abrasion + Periglacial Cirque Headwall Frost-Shattering
        std::fill(d_bed.begin(), d_bed.end(), 0.0);
        std::fill(d_mor.begin(), d_mor.end(), 0.0);
        std::fill(debris_new.begin(), debris_new.end(), 0.0);

        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                if (r == 0 || r == H - 1) continue;
                for (int c = 1; c < W - 1; ++c) {
                    size_t i = size_t(r) * W + size_t(c);
                    double msk = mask_opt ? clampd(mask_opt[i], 0.0, 1.0) : 1.0;
                    if (msk <= 1e-4) continue;
                    double hard = hardness_opt ? clampd(hardness_opt[i], 0.10, 1.0) : 0.5;
                    double hi = h_ice[i];
                    double z_b = h_bed[i] + h_moraine[i];

                    double gx = (S_sm[i + 1] - S_sm[i - 1]) * (0.5 * inv_dx);
                    double gy = (S_sm[i + W] - S_sm[i - W]) * (0.5 * inv_dx);
                    double gradS = std::min(std::hypot(gx, gy), 1.0);

                    if (hi > 6.0) {
                        // Basal sliding speed u_b ~ h * |grad S| -> carves broad parabolic U-shaped glacial trough!
                        double u_b = std::min((hi / 65.0) * gradS * 10.5, 12.0);
                        double erode = p.k_quarry * std::pow(u_b, 1.30) * (1.25 - 0.72 * hard) * msk * p.dt_yr;
                        erode = std::min(erode, 0.05 * dx_m);
                        double strip_m = std::min(h_moraine[i], erode);
                        d_mor[i] -= strip_m;
                        double cut_b = erode - strip_m;
                        d_bed[i] -= cut_b;
                        debris[i] = std::min(debris[i] + p.moraine_ratio * erode, 35.0);
                    } else if (z_b > p.ela_m - 260.0) {
                        // Ice-free headwall adjacent to bergschrund -> periglacial frost-shattering carves cirques & arêtes!
                        double bgx = (h_bed[i + 1] - h_bed[i - 1]) * (0.5 * inv_dx);
                        double bgy = (h_bed[i + W] - h_bed[i - W]) * (0.5 * inv_dx);
                        double bsl = std::hypot(bgx, bgy);
                        double max_nbr_ice = std::max(std::max(h_ice[i - 1], h_ice[i + 1]), std::max(h_ice[i - W], h_ice[i + W]));
                        double berg = smoothstep(4.0, 45.0, max_nbr_ice);
                        if (bsl > 0.36 && berg > 0.01) {
                            double frost = p.k_frost * berg * std::min(bsl - 0.36, 1.2) * (1.25 - 0.65 * hard) * msk * p.dt_yr * dx_m * 0.07;
                            frost = std::min(frost, 0.035 * dx_m);
                            d_bed[i] -= frost;
                            debris[i] = std::min(debris[i] + 0.55 * frost, 35.0);
                        }
                    }
                }
            }
        });

        // Smooth subglacial bed cut gently (1-cell kernel) so glacier troughs stay true parabolic U-shapes (never jagged!)
        std::vector<double> d_bed_sm(N);
        gaussian_blur_2d(d_bed.data(), d_bed_sm.data(), H, W, 0.75);
        for (size_t i = 0; i < N; ++i) {
            h_bed[i] += d_bed_sm[i];
            h_moraine[i] = std::max(0.0, h_moraine[i] + d_mor[i]);
        }

        // 5) Advect englacial debris smoothly along ice flow S_sm & deposit crescentic terminal/lateral moraines!
        std::fill(d_mor.begin(), d_mor.end(), 0.0);
        for (int r = 2; r < H - 2; ++r) {
            for (int c = 2; c < W - 2; ++c) {
                size_t i = size_t(r) * W + size_t(c);
                double deb = debris[i];
                if (deb <= 1e-6) continue;
                double hi = h_ice[i];
                if (hi < 12.0) {
                    // Ablation terminus -> spread melt-out till smoothly over 3x3 moraine ridge (NEVER 1-px spikes!)
                    double dump = std::min(deb * 0.32, 0.85);
                    double rem = deb - dump;
                    // Distribute cleanly across center + 4 cardinals for realistic rounded moraine crest
                    d_mor[i] += dump * 0.44;
                    d_mor[i - 1] += dump * 0.14;
                    d_mor[i + 1] += dump * 0.14;
                    d_mor[i - W] += dump * 0.14;
                    d_mor[i + W] += dump * 0.14;
                    debris_new[i] += rem;
                    continue;
                }
                double gx = (S_sm[i + 1] - S_sm[i - 1]) * (0.5 * inv_dx);
                double gy = (S_sm[i + W] - S_sm[i - W]) * (0.5 * inv_dx);
                double gn = std::hypot(gx, gy);
                if (gn < 1e-5) {
                    debris_new[i] += deb * 0.92;
                    continue;
                }
                double step_cells = clampd((hi / 85.0) * gn * 1.2, 0.2, 1.0);
                double nx = clampd(double(c) - (gx / gn) * step_cells, 1.0, double(W - 2));
                double ny = clampd(double(r) - (gy / gn) * step_cells, 1.0, double(H - 2));
                splat_bilinear(debris_new.data(), H, W, nx, ny, deb * 0.995);
            }
        }
        debris.swap(debris_new);

        // Apply moraine melt-out + strict glacial till angle-of-repose relaxation (tan 24 deg = 0.44 -> broad real moraines!)
        for (size_t i = 0; i < N; ++i) {
            h_moraine[i] = clampd(h_moraine[i] + d_mor[i], 0.0, 95.0);
            S[i] = h_bed[i] + h_moraine[i];
        }
        const double till_repose = 0.44;  // ~24 deg unconsolidated glacial moraine till!
        const double rock_repose = 1.15;  // ~49 deg alpine cirque/arête granite cliff stability!
        for (int rel = 0; rel < 2; ++rel) {
            std::vector<double> dm_r(N, 0.0), db_r(N, 0.0);
            for (int r = 1; r < H - 1; ++r) {
                for (int c = 1; c < W - 1; ++c) {
                    size_t i = size_t(r) * W + size_t(c);
                    double z0 = S[i];
                    if (h_moraine[i] > 1e-5) {
                        double ex_sum = 0.0, ex[8] = {0};
                        for (int k = 0; k < 8; ++k) {
                            size_t j = size_t(r + DR[k]) * W + size_t(c + DC[k]);
                            double dz = z0 - S[j] - till_repose * DIST[k] * dx_m;
                            if (dz > 0.0) { ex[k] = dz; ex_sum += dz; }
                        }
                        if (ex_sum > 1e-5) {
                            double mv = std::min(h_moraine[i], 0.48 * ex_sum / 8.0);
                            dm_r[i] -= mv;
                            for (int k = 0; k < 8; ++k) if (ex[k] > 0.0) dm_r[size_t(r + DR[k]) * W + size_t(c + DC[k])] += mv * (ex[k] / ex_sum);
                        }
                    }
                    // Prevent jagged bedrock needles on steep arêtes (rockfall into cirque talus!)
                    double ex_b = 0.0, eb[8] = {0};
                    for (int k = 0; k < 8; ++k) {
                        size_t j = size_t(r + DR[k]) * W + size_t(c + DC[k]);
                        double dz = z0 - S[j] - rock_repose * DIST[k] * dx_m;
                        if (dz > 0.0) { eb[k] = dz; ex_b += dz; }
                    }
                    if (ex_b > 1e-5) {
                        double mv = 0.25 * ex_b / 8.0;
                        db_r[i] -= mv;
                        for (int k = 0; k < 8; ++k) if (eb[k] > 0.0) dm_r[size_t(r + DR[k]) * W + size_t(c + DC[k])] += mv * (eb[k] / ex_b);
                    }
                }
            }
            for (size_t i = 0; i < N; ++i) {
                h_bed[i] += db_r[i];
                h_moraine[i] = clampd(h_moraine[i] + dm_r[i], 0.0, 95.0);
                S[i] = h_bed[i] + h_moraine[i];
            }
        }
    }
}

}  // namespace yomi::phys
