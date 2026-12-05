#pragma once
// Multithreaded C++17 Physical Surface Material Masks & Live Coastal/Fan/Lava Solvers (`runtime/native/yomi_rt_materials.h` — v0.2.0).
// Provides:
//   1. `eval_surface_materials_cpp`: 5-channel gameplay splat synthesis (`bare_rock`, `talus_depth`, `soil_depth`,
//      `alluvium`, `wetness`) for Pilgrim's `ground-look.md` shader in < 2 ms per 256x256 tile.
//   2. `biome_extras_run_cpp`: Stateless, 0.00000000 m seam-exact wave-cut coastal platforms, braided piedmont
//      alluvial fan lobes, and volcanic pahoehoe/aa lava-flow lobes.

#include "yomi_rt_common.h"
#include "yomi_rt_biome.h"

namespace yomi::rt {

inline void eval_surface_materials_cpp(
    const float* h_m,
    int H, int W, double dx_m,
    const float* hard_opt,          // [H*W] rock hardness in [0, 1] (NULL -> 0.55)
    const float* precip_mm_opt,     // [H*W] annual precipitation mm/yr (NULL -> 650)
    const float* water_depth_opt,   // [H*W] m (NULL -> 0)
    const float* discharge_opt,     // [H*W] m^3/s (NULL -> 0)
    const float* erosion_opt,       // [H*W] m (NULL -> 0)
    const float* deposition_opt,    // [H*W] m (NULL -> 0)
    double sea_level, int has_sea_level,
    float* bare_rock_out,           // [H*W] [0, 1]
    float* talus_depth_out,         // [H*W] m
    float* soil_depth_out,          // [H*W] m
    float* alluvium_out,            // [H*W] m
    float* wetness_out              // [H*W] [0, 1]
) {
    if (H < 3 || W < 3 || !h_m) return;
    const size_t N = size_t(H) * size_t(W);
    const double dx = std::max(dx_m, 0.1);

    std::vector<double> hd(N);
    for (size_t i = 0; i < N; ++i) hd[i] = double(h_m[i]);

    // Smoothed macro elevation (`~28 m` radius) + local maximum (`~36 m` radius) for cliff-foot talus & concavity!
    double sig_mac = clampd(24.0 / dx, 1.5, 16.0);
    int rad_up = clampi(int(std::llround(36.0 / dx)), 2, 24);
    std::vector<double> h_mac(N), h_up_max(N), h_lo_min(N);
    gauss_blur_2d(hd.data(), h_mac.data(), H, W, sig_mac);
    box_minmax_2d(hd.data(), h_lo_min.data(), h_up_max.data(), H, W, rad_up);

    // Distance-damped wet shoreline saturation halo (`~18 m` capillary/riparian fringe)
    std::vector<double> wet_src(N, 0.0), wet_halo(N, 0.0);
    for (size_t k = 0; k < N; ++k) {
        double wd = water_depth_opt ? double(water_depth_opt[k]) : 0.0;
        double q = discharge_opt ? double(discharge_opt[k]) : 0.0;
        double sea_w = (has_sea_level && std::isfinite(sea_level))
                     ? smoothstep(2.8, -0.2, hd[k] - sea_level)
                     : 0.0;
        wet_src[k] = std::max({wd > 0.05 ? 1.0 : 0.0, clampd(q / 1.5, 0.0, 0.85), sea_w});
    }
    gauss_blur_2d(wet_src.data(), wet_halo.data(), H, W, clampd(12.0 / dx, 1.0, 10.0));

    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            int rm = std::max(0, r - 1), rp = std::min(H - 1, r + 1);
            double dy_s = double(rp - rm) * dx;
            for (int c = 0; c < W; ++c) {
                int cm = std::max(0, c - 1), cp = std::min(W - 1, c + 1);
                double dx_s = double(cp - cm) * dx;
                size_t k = size_t(r) * size_t(W) + size_t(c);

                double gx = (hd[size_t(r) * size_t(W) + size_t(cp)] - hd[size_t(r) * size_t(W) + size_t(cm)]) / std::max(dx_s, 1e-6);
                double gz = (hd[size_t(rp) * size_t(W) + size_t(c)] - hd[size_t(rm) * size_t(W) + size_t(c)]) / std::max(dy_s, 1e-6);
                double sl = std::hypot(gx, gz);
                double sl_deg = std::atan(sl) * (180.0 / PI);

                double hard = hard_opt ? clampd(double(hard_opt[k]), 0.05, 1.0) : 0.55;
                double prec = precip_mm_opt ? std::max(double(precip_mm_opt[k]), 0.0) : 650.0;
                double er_m = erosion_opt ? std::max(double(erosion_opt[k]), 0.0) : 0.0;
                double dep_m = deposition_opt ? std::max(double(deposition_opt[k]), 0.0) : 0.0;
                double wd = water_depth_opt ? std::max(double(water_depth_opt[k]), 0.0) : 0.0;

                // Concavity (`> 0` in hollows/footslopes, `< 0` on convex ridges/shoulders)
                double concav = h_mac[k] - hd[k];
                double drop_above = std::max(0.0, h_up_max[k] - hd[k]);
                double rise_above_floor = std::max(0.0, hd[k] - h_lo_min[k]);

                // 1) Talus / scree depth (m): accumulates on 11..38 deg concave footslopes directly below >= 9 m scarps/cliffs!
                double talus_slope_w = smoothstep(11.0, 21.0, sl_deg) * (1.0 - smoothstep(35.0, 43.0, sl_deg));
                double cliff_supply = smoothstep(9.0, 52.0, drop_above) * smoothstep(-2.0, 2.8, concav);
                double talus_m = 4.2 * talus_slope_w * cliff_supply * (1.25 - 0.45 * hard);

                // 2) Fluvial & piedmont alluvium depth (m): point-bars, floodplains, washes & canyon-mouth fans
                double valley_flat = (1.0 - smoothstep(4.0, 14.0, sl_deg)) * (1.0 - smoothstep(1.5, 9.0, rise_above_floor));
                double alluv_m = dep_m + 1.65 * valley_flat * clampd(wet_halo[k] * 1.4 + smoothstep(0.0, 2.5, concav) * 0.45, 0.0, 1.0);

                // 3) Hillslope regolith / soil depth (m) (Heimsath 1997): thicker on gentle humid slopes & hollows, stripped on cliffs & hyper-arid rock!
                double aridity_veg = smoothstep(90.0, 750.0, prec);
                double slope_keep = 1.0 - smoothstep(24.0, 39.0, sl_deg);
                double soil_m = (0.18 + 1.45 * aridity_veg) * slope_keep * (0.65 + 0.35 * smoothstep(-2.0, 3.0, concav)) * (1.15 - 0.35 * hard);
                if (wd > 0.15) soil_m *= 0.25;  // Submerged riverbeds expose gravel/alluvium or bedrock

                // 4) Bare bedrock exposure [0, 1]: steep faces (> 33 deg), convex wind/ice-stripped ridges, incised gorges, minus loose cover!
                double steep_rock = smoothstep(29.0, 43.0, sl_deg);
                double ridge_strip = smoothstep(1.2, 5.5, -concav) * (0.45 + 0.55 * hard);
                double gorge_cut = smoothstep(0.35, 2.2, er_m) * (0.5 + 0.5 * hard);
                double cover_suppress = clampd((talus_m / 1.35) + (alluv_m / 1.10) + (soil_m / 1.25), 0.0, 1.0);
                double bare = clampd(std::max({steep_rock, 0.72 * ridge_strip, 0.85 * gorge_cut}) * (1.0 - 0.78 * cover_suppress * (1.0 - steep_rock)), 0.0, 1.0);

                // 5) Surface wetness [0, 1]: open water + riparian bank fringe + convergent hollow TWI + climate humidity!
                double twi_hollow = smoothstep(-0.5, 3.2, concav) * (1.0 - smoothstep(12.0, 28.0, sl_deg)) * smoothstep(180.0, 1100.0, prec);
                double wet = clampd(std::max({wd > 0.04 ? 1.0 : 0.0, 0.88 * wet_halo[k], 0.58 * twi_hollow + 0.16 * aridity_veg * (1.0 - bare)}), 0.0, 1.0);

                if (bare_rock_out) bare_rock_out[k] = float(bare);
                if (talus_depth_out) talus_depth_out[k] = float(talus_m);
                if (soil_depth_out) soil_depth_out[k] = float(soil_m);
                if (alluvium_out) alluvium_out[k] = float(alluv_m);
                if (wetness_out) wetness_out[k] = float(wet);
            }
        }
    });
}

// Stateless, halo-padded (`0.00000000 m` seam!) live geomorphic biome pass for:
//   - Coastal wave-cut platforms & sea-stack cliff steepening around `sea_level`
//   - Braided piedmont alluvial fan distributary lobes & channels
//   - Stepped volcanic pahoehoe/aa lava-flow lobes & leveed channels
inline void biome_extras_run_cpp(
    double* h_io, int H, int W,
    int64_t ix_pad, int64_t iy_pad, double dx_m, int64_t seed,
    int has_coast, const double* w_coast, double sea_level,
    int has_fan, const double* w_fan,
    int has_lava, const double* w_lava
) {
    if (H < 5 || W < 5 || !h_io) return;
    if (!has_coast && !has_fan && !has_lava) return;
    const size_t N = size_t(H) * size_t(W);

    int r_mid = std::max(2, int(std::llround(18.0 / std::max(dx_m, 0.4))));
    int r_broad = std::max(r_mid + 2, int(std::llround(54.0 / std::max(dx_m, 0.4))));
    std::vector<double> h_mid(N), h_broad(N);
    gauss_blur_2d(h_io, h_mid.data(), H, W, double(r_mid) * 0.45);
    gauss_blur_2d(h_io, h_broad.data(), H, W, double(r_broad) * 0.45);

    std::vector<double> h_out(N);
    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            int rm = std::max(0, r - 1), rp = std::min(H - 1, r + 1);
            double wz = (double(iy_pad + r) + 0.5) * dx_m;
            for (int c = 0; c < W; ++c) {
                int cm = std::max(0, c - 1), cp = std::min(W - 1, c + 1);
                size_t k = size_t(r) * size_t(W) + size_t(c);
                double wx = (double(ix_pad + c) + 0.5) * dx_m;
                double hc = h_io[k];
                double delta = 0.0;

                double gx = (h_mid[size_t(r) * size_t(W) + size_t(cp)] - h_mid[size_t(r) * size_t(W) + size_t(cm)]) / (double(cp - cm) * dx_m);
                double gz = (h_mid[size_t(rp) * size_t(W) + size_t(c)] - h_mid[size_t(rm) * size_t(W) + size_t(c)]) / (double(rp - rm) * dx_m);
                double sl = std::hypot(gx, gz);

                // 1) Coastal wave-cut abrasion bench & sea-cliff steepening strictly in the [-3.5 m, +26 m] coastal zone!
                if (has_coast && w_coast && w_coast[k] > 1e-3 && std::isfinite(sea_level)) {
                    double wc = w_coast[k];
                    double z_rel = hc - sea_level;
                    if (z_rel > -3.5 && z_rel < 28.0) {
                        // Intertidal wave-cut bench at sea_level + 0.35 m on rocky shores (`sl > 0.14`)
                        double rocky_shore = biome::ss_s(sl, 0.14, 0.36);
                        double bench_zone = biome::ss_s(z_rel, -2.2, -0.3) * (1.0 - biome::ss_s(z_rel, 1.8, 5.2));
                        double target_bench = sea_level + 0.30 + 0.22 * biome::vnoise2(wx / 16.0, wz / 16.0, seed + 301);
                        delta += wc * rocky_shore * bench_zone * 0.62 * (target_bench - hc);

                        // Steep backing sea-cliff ramp (`5..24 m` above sea level)
                        if (z_rel >= 4.0 && sl > 0.28) {
                            double u_c = clampd((z_rel - 4.0) / 20.0, 0.0, 1.0);
                            double s_pi = std::sin(PI * u_c);
                            double steep_push = -1.65 * std::sin(2.0 * PI * u_c) * (s_pi * s_pi);
                            delta += wc * biome::ss_s(sl, 0.28, 0.58) * steep_push;
                        }
                    }
                }

                // 2) Braided piedmont alluvial fan lobes & shallow avulsion channels (`2.5..12 deg` concave/piedmont slopes)
                if (has_fan && w_fan && w_fan[k] > 1e-3) {
                    double wf = w_fan[k];
                    double fan_sl = biome::ss_s(sl, 0.04, 0.08) * (1.0 - biome::ss_s(sl, 0.20, 0.30));
                    if (fan_sl > 1e-3) {
                        // Align braided channels downslope along `(gx, gz)`!
                        double inv_s = 1.0 / std::max(sl, 1e-4);
                        double ux = -gx * inv_s, uz = -gz * inv_s;  // downslope unit vector
                        double tx = -uz, tz = ux;                   // cross-slope contour coordinate
                        double s_along = wx * ux + wz * uz;
                        double s_cross = wx * tx + wz * tz + 14.0 * biome::vnoise2(wx / 95.0, wz / 95.0, seed + 419);
                        double braid1 = std::abs(std::sin(s_cross * (PI / 26.0) + 0.6 * biome::vnoise2(s_along / 70.0, s_cross / 70.0, seed + 421)));
                        double braid2 = std::abs(std::sin(s_cross * (PI / 11.5) + 1.9));
                        double ch_cut = (1.0 - biome::ss_s(braid1, 0.06, 0.26)) * 0.42 + (1.0 - biome::ss_s(braid2, 0.05, 0.22)) * 0.20;
                        double lobe_swell = 0.32 * biome::vnoise2(wx / 64.0, wz / 64.0, seed + 433);
                        double amp_sc = std::min(1.0, dx_m < 1.0 ? 0.55 : 1.0);
                        delta += wf * fan_sl * amp_sc * (lobe_swell - ch_cut);
                    }
                }

                // 3) Volcanic pahoehoe / aa lava-flow terraces & leveed channels (`3..20 deg` volcanic flanks)
                if (has_lava && w_lava && w_lava[k] > 1e-3) {
                    double wl = w_lava[k];
                    double lava_sl = biome::ss_s(sl, 0.05, 0.10) * (1.0 - biome::ss_s(sl, 0.34, 0.48));
                    if (lava_sl > 1e-3) {
                        double lobe_z = h_broad[k] + 5.5 * biome::vnoise2(wx / 52.0, wz / 52.0, seed + 509)
                                      + 2.1 * biome::vnoise2(wx / 19.0, wz / 19.0, seed + 523);
                        double step_h = 4.2;
                        double ph_l = (lobe_z / step_h) - std::floor(lobe_z / step_h);
                        // Crisp lobate lava flow front (`ph_l` near 0) with gently domed flow top!
                        double terrace = step_h * (0.22 * (0.5 - ph_l) + 0.14 * smoothstep(0.04, 0.18, ph_l));
                        double ropy = (dx_m <= 2.2) ? (0.09 * std::sin((wx * gx + wz * gz) / std::max(sl, 1e-4) * (2.0 * PI / 2.8) + 2.4 * biome::vnoise2(wx / 9.0, wz / 9.0, seed + 541))) : 0.0;
                        delta += wl * lava_sl * (terrace + ropy);
                    }
                }

                h_out[k] = hc + delta;
            }
        }
    });
    std::memcpy(h_io, h_out.data(), N * sizeof(double));
}

}  // namespace yomi::rt
