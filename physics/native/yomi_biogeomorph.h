#pragma once
// Pillar 9: Regolith Production, Orographic Climate & Biogeomorphology (`physics/native/yomi_biogeomorph.h`).
//
// Couples atmospheric moisture, soil weathering, and vegetation root-cohesion feedback directly into landform shape:
//   1. Orographic Precipitation & Rain-Shadow Advection: moist marine air lifted over windward mountain ranges
//      condenses heavy rain, then descends dry across leeward rain-shadow deserts & ergs!
//   2. Heimsath Exponential Soil-Production Law (Heimsath et al. 1997):
//        dh_reg/dt = P_0 * exp(-h_reg / h_star) * f(T, precip) * (1 - 0.6 * hardness)
//      converts bedrock into a mobile regolith/soil mantle + nonlinear soil creep (convex hilltops!).
//   3. Dynamic Biomass & Root Cohesion B(x, y) driven by temperature lapse, precip, TWI wetness & soil thickness:
//      root cohesion physically stabilizes soil slopes & riverbanks (output `root_cohesion` feeds Pillar 2 SGT!).
//   4. Peat & Wetland Accumulation in low-slope, high-wetness hollows -> realistic flat valley fens & bogs!

#include "yomi_common.h"

namespace yomi::phys {

struct BiogeomorphParams {
    int steps = 28;                   // Coupled soil-production + creep + vegetation-feedback iterations
    double wind_dir_rad = 0.20;       // Prevailing moist marine wind direction (rad)
    double sea_level = 0.0;           // Ocean moisture source elevation (m)
    double base_precip = 1.0;         // Baseline coastal humidity / precipitation
    double orog_lift_gain = 1.45;     // Windward condensation amplification
    double rain_shadow_decay = 0.018; // Moisture depletion per cell over high peaks -> leeward arid rain shadow!
    double treeline_m = 2150.0;       // Alpine treeline elevation (m)
    double p0_weather = 0.22;         // Bare-bedrock -> regolith weathering rate per step (m)
    double h_star_m = 3.2;            // Heimsath characteristic shielding soil thickness (m)
    double creep_coeff = 0.12;        // Biotic soil creep diffusivity -> smooth convex vegetated hillslopes!
    double peat_rate = 0.14;          // Wetland peat infilling rate in saturated low-slope basins
    double max_regolith_m = 14.0;     // Equilibrium maximum regolith mantle thickness (m)
};

inline void run_biogeomorphology(
    double* h_bed,                    // [H*W] bedrock elevation (weathers downward into regolith!)
    double* h_reg,                    // [H*W] regolith/soil/peat mantle thickness (modified!)
    double* precip_out,               // [H*W] orographic precipitation & rain-shadow field
    double* biomass_out,              // [H*W] equilibrium vegetation/biomass density [0, 1]
    double* root_cohesion_out,        // [H*W] effective root cohesion [0, 1] (feeds Pillar 2 SGT!)
    const double* hardness_opt,       // optional [H*W] Pillar 1 rock hardness [0.08, 1.0]
    const double* flow_opt,           // optional [H*W] hydrologic wetness / flow accumulation
    int H, int W, double dx_m,
    const BiogeomorphParams& p
) {
    const size_t N = size_t(H) * size_t(W);
    std::vector<double> h_tot(N), moist(N, p.base_precip), sl_grid(N, 0.0);
    const double inv_dx = 1.0 / std::max(dx_m, 1.0);
    const double wx = std::cos(p.wind_dir_rad), wy = std::sin(p.wind_dir_rad);

    // 1) Orographic Precipitation & Leeward Rain-Shadow Solver (multi-sweep upwind moisture advection!)
    for (size_t i = 0; i < N; ++i) h_tot[i] = h_bed[i] + h_reg[i];
    std::vector<double> h_sm(N);
    gaussian_blur_2d(h_tot.data(), h_sm.data(), H, W, 1.5);

    // Determine sweep order aligned with wind vector (wx, wy) so moisture advects cleanly downwind in 1 pass
    const int r_start = (wy >= 0.0) ? 0 : H - 1;
    const int r_end   = (wy >= 0.0) ? H : -1;
    const int r_step  = (wy >= 0.0) ? 1 : -1;
    const int c_start = (wx >= 0.0) ? 0 : W - 1;
    const int c_end   = (wx >= 0.0) ? W : -1;
    const int c_step  = (wx >= 0.0) ? 1 : -1;

    std::fill(precip_out, precip_out + N, p.base_precip);
    for (int sweep = 0; sweep < 3; ++sweep) {
        for (int r = r_start; r != r_end; r += r_step) {
            for (int c = c_start; c != c_end; c += c_step) {
                size_t i = size_t(r) * W + size_t(c);
                if (h_tot[i] <= p.sea_level) {
                    // Open ocean recharges atmospheric vapor column to saturation!
                    moist[i] = p.base_precip * 1.15;
                    precip_out[i] = p.base_precip;
                    continue;
                }
                double ux = clampd(double(c) - wx, 0.0, double(W - 1));
                double uy = clampd(double(r) - wy, 0.0, double(H - 1));
                double m_up = sample_bilinear(moist.data(), H, W, ux, uy);
                double z_up = sample_bilinear(h_sm.data(), H, W, ux, uy);
                double lift = (h_sm[i] - z_up) * inv_dx;  // positive on windward climb, negative in leeward descent!
                double elev_f = clampd(h_sm[i] / 2400.0, 0.0, 1.2);

                double rain_out = m_up * (0.28 + p.orog_lift_gain * std::max(lift, 0.0) * 6.0 + 0.35 * elev_f);
                // Leeward adiabatic warming suppresses rainfall sharply (true rain shadow!)
                if (lift < -0.005) rain_out *= std::exp(lift * 14.0);
                rain_out = clampd(rain_out, 0.04, 3.5);
                precip_out[i] = rain_out;

                // Deplete vapor column downwind proportionally to condensed rain, with slow evapotranspiration recharge
                double evap_rec = 0.004 * p.base_precip;
                moist[i] = clampd(m_up - p.rain_shadow_decay * rain_out + evap_rec, 0.08 * p.base_precip, 1.6 * p.base_precip);
            }
        }
    }
    std::vector<double> pr_sm(N);
    gaussian_blur_2d(precip_out, pr_sm.data(), H, W, 1.2);
    std::memcpy(precip_out, pr_sm.data(), N * sizeof(double));

    // 2) Coupled Heimsath Regolith Production + Biotic Soil Creep + Root Cohesion + Peat Wetlands
    std::vector<double> d_reg(N, 0.0);
    for (int st = 0; st < p.steps; ++st) {
        for (size_t i = 0; i < N; ++i) h_tot[i] = h_bed[i] + h_reg[i];

        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                int rn = std::max(r - 1, 0), rs = std::min(r + 1, H - 1);
                for (int c = 0; c < W; ++c) {
                    int cw = std::max(c - 1, 0), ce = std::min(c + 1, W - 1);
                    size_t i = size_t(r) * W + size_t(c);
                    double z = h_tot[i];
                    if (z <= p.sea_level) {
                        biomass_out[i] = 0.0;
                        root_cohesion_out[i] = 0.0;
                        sl_grid[i] = 0.0;
                        continue;
                    }
                    double gx = (h_tot[size_t(r) * W + ce] - h_tot[size_t(r) * W + cw]) * (0.5 * inv_dx);
                    double gy = (h_tot[size_t(rs) * W + c] - h_tot[size_t(rn) * W + c]) * (0.5 * inv_dx);
                    double sl = std::hypot(gx, gy);
                    sl_grid[i] = sl;

                    // Temperature factor (drops to 0 above alpine treeline)
                    double f_temp = 1.0 - smoothstep(p.treeline_m * 0.65, p.treeline_m * 1.08, z);
                    // Moisture factor (precip + topographic wetness index from river flow)
                    double flow_w = flow_opt ? smoothstep(0.0, 25.0, flow_opt[i]) : 0.0;
                    double f_moist = smoothstep(0.14, 0.95, precip_out[i] + 0.55 * flow_w);
                    // Bare sheer rock cliffs (> 38 deg) cannot hold dense forest canopy
                    double f_slope = 1.0 - smoothstep(0.42, 0.85, sl);
                    double f_soil = smoothstep(0.05, 1.2, h_reg[i] + 0.25);

                    double bio = clampd(f_temp * f_moist * f_slope * f_soil, 0.0, 1.0);
                    biomass_out[i] = bio;
                    root_cohesion_out[i] = clampd(bio * smoothstep(0.1, 1.5, h_reg[i] + 0.15), 0.0, 1.0);

                    // Heimsath exponential bedrock-to-regolith weathering (shielded by existing soil depth!)
                    double hard = hardness_opt ? clampd(hardness_opt[i], 0.10, 1.0) : 0.5;
                    double clim = (0.25 + 0.75 * f_moist) * (0.35 + 0.65 * f_temp);
                    double prod = p.p0_weather * std::exp(-h_reg[i] / std::max(p.h_star_m, 0.2)) *
                                  clim * (1.15 - 0.70 * hard) * (1.0 + 0.55 * bio);
                    if (h_reg[i] < p.max_regolith_m) {
                        h_bed[i] -= prod;
                        h_reg[i] += 1.12 * prod;  // ~12% bedrock -> soil density expansion!
                    }
                    // Peat & wetland accumulation in flat saturated valley depressions (high wetness, low slope)
                    double wet = smoothstep(0.35, 1.2, precip_out[i] + 0.8 * flow_w) * (1.0 - smoothstep(0.015, 0.06, sl));
                    if (wet > 0.05 && f_temp > 0.2) {
                        h_reg[i] = std::min(p.max_regolith_m, h_reg[i] + p.peat_rate * wet * bio);
                    }
                }
            }
        });

        // Biotic Soil Creep Diffusion (creates unmistakable smooth convex soil-mantled vegetated hillslopes vs. sharp arid rills!)
        std::fill(d_reg.begin(), d_reg.end(), 0.0);
        for (int r = 1; r < H - 1; ++r) {
            for (int c = 1; c < W - 1; ++c) {
                size_t i = size_t(r) * W + size_t(c);
                if (h_tot[i] <= p.sea_level || h_reg[i] <= 1e-4) continue;
                double bio = biomass_out[i];
                double k_c = p.creep_coeff * (0.20 + 0.80 * bio);
                const int nb[4] = {-1, 1, -W, W};
                double flux_out = 0.0;
                double f_nb[4] = {0};
                for (int k = 0; k < 4; ++k) {
                    size_t j = size_t(int(i) + nb[k]);
                    double dz = h_tot[i] - h_tot[j];
                    if (dz > 0.0) {
                        // Nonlinear Andrews-Bucknam creep increases near critical slope
                        double s = dz * inv_dx;
                        double sc = 0.72 + 0.25 * root_cohesion_out[i];
                        double nl = 1.0 / std::max(1.0 - (s / sc) * (s / sc), 0.22);
                        double q = k_c * dz * 0.22 * std::min(nl, 3.0);
                        f_nb[k] = q;
                        flux_out += q;
                    }
                }
                if (flux_out > 1e-6) {
                    double scale = std::min(1.0, h_reg[i] * 0.55 / flux_out);
                    d_reg[i] -= flux_out * scale;
                    for (int k = 0; k < 4; ++k) {
                        if (f_nb[k] > 0.0) d_reg[size_t(int(i) + nb[k])] += f_nb[k] * scale;
                    }
                }
            }
        }
        for (size_t i = 0; i < N; ++i) {
            h_reg[i] = clampd(h_reg[i] + d_reg[i], 0.0, p.max_regolith_m * 1.6);
        }
    }
}

}  // namespace yomi::phys
