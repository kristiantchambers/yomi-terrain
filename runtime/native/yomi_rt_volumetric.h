#pragma once
// Multithreaded C++17 3D Volumetric Feature Field Evaluator (`alcove_void_3d`, `arch_void_3d`, `overhang_recess_3d`).
// Evaluates oblique multi-octave 3D rock fracture waves directly in registers (ZERO giant 3D temporary allocations!).

#include "yomi_rt_common.h"

namespace yomi::rt {

struct Wave3D {
    double dx, dy, dz, k, ph, half_amp;
};

struct RockFbm3Bank {
    Wave3D waves[12];
    int n_waves = 0;

    void init(uint64_t seed, const double* wls, const double* amps, int n_oct) {
        n_waves = 0;
        uint64_t st = splitmix64(seed);
        auto next_norm = [&]() -> double {
            double u1 = std::max(double(splitmix64(st += 0x9E3779B97F4A7C15ULL) >> 11) * (1.0 / 9007199254740992.0), 1e-12);
            double u2 = double(splitmix64(st += 0x9E3779B97F4A7C15ULL) >> 11) * (1.0 / 9007199254740992.0);
            return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
        };
        auto next_u01 = [&]() -> double {
            return double(splitmix64(st += 0x9E3779B97F4A7C15ULL) >> 11) * (1.0 / 9007199254740992.0);
        };
        for (int oc = 0; oc < n_oct && n_waves + 2 <= 12; ++oc) {
            double k = 2.0 * PI / std::max(wls[oc], 1e-3);
            double ha = 0.5 * amps[oc];
            for (int sub = 0; sub < 2; ++sub) {
                double x = next_norm();
                double y = next_norm() * 0.65;  // oblique tilt prevents horizontal banding
                double z = next_norm();
                double nm = std::max(std::sqrt(x * x + y * y + z * z), 1e-9);
                waves[n_waves++] = {x / nm, y / nm, z / nm, k, next_u01() * 2.0 * PI, ha};
            }
        }
    }

    inline double eval(double x, double y, double z) const {
        double s = 0.0;
        for (int i = 0; i < n_waves; ++i) {
            const auto& w = waves[i];
            s += w.half_amp * std::sin(w.k * (x * w.dx + y * w.dy + z * w.dz) + w.ph);
        }
        return s;
    }
};

// Packed alcove row: [cx, cy, cz, ix, iz, depth_m, width_m, height_m, arch_power, cavern_throat, seed] (11 doubles)
inline void eval_alcove_void_3d_cpp(
    const double* alcoves_11, int n_alcoves,
    double x0_w, double y0_up, double z0_w,
    int sx, int sy, int sz, double step_m,
    double* void_io  // (sx, sy, sz) in-place min!
) {
    if (n_alcoves <= 0 || !alcoves_11) return;
    const size_t stride_x = size_t(sy) * size_t(sz);
    const size_t stride_y = size_t(sz);

    for (int a_i = 0; a_i < n_alcoves; ++a_i) {
        const double* a = alcoves_11 + a_i * 11;
        double cx = a[0], cy = a[1], cz = a[2];
        double ix = a[3], iz = a[4];
        double inorm = std::max(std::hypot(ix, iz), 1e-9);
        ix /= inorm; iz /= inorm;
        double tx = -iz, tz = ix;
        double depth = a[5], width_m = a[6], height = a[7];
        double hw = 0.5 * width_m;
        double p_w = std::max(a[8], 2.4);
        bool cavern_throat = (a[9] > 0.5);
        int64_t seed = int64_t(std::llround(a[10]));

        double front_reach = std::max(24.0, 0.85 * depth);
        double pad_xy = std::max({hw, depth * 1.8, front_reach}) + 12.0;
        int ix0 = std::max(0, int(std::floor((cx - pad_xy - x0_w) / step_m)));
        int ix1 = std::min(sx, int(std::ceil((cx + pad_xy - x0_w) / step_m)) + 1);
        int iy0 = std::max(0, int(std::floor((cy - 16.0 - y0_up) / step_m)));
        int iy1 = std::min(sy, int(std::ceil((cy + height + 16.0 - y0_up) / step_m)) + 1);
        int iz0 = std::max(0, int(std::floor((cz - pad_xy - z0_w) / step_m)));
        int iz1 = std::min(sz, int(std::ceil((cz + pad_xy - z0_w) / step_m)) + 1);
        if (ix1 <= ix0 || iy1 <= iy0 || iz1 <= iz0) continue;

        RockFbm3Bank fbm_macro, fbm_med;
        const double wl_m[2] = {38.0, 19.0}, am_m[2] = {1.0, 0.55};
        const double wl_f[3] = {11.0, 5.2, 2.6}, am_f[3] = {1.0, 0.48, 0.22};
        fbm_macro.init(uint64_t(seed + 11), wl_m, am_m, 2);
        fbm_med.init(uint64_t(seed + 29), wl_f, am_f, 3);

        uint64_t st = splitmix64(uint64_t(seed));
        auto u_rng = [&](double lo, double hi) {
            double u = double(splitmix64(st += 0x9E3779B97F4A7C15ULL) >> 11) * (1.0 / 9007199254740992.0);
            return lo + (hi - lo) * u;
        };
        double j_ang[2] = {u_rng(-0.85, 0.85), u_rng(-0.85, 0.85) + 1.15};
        double j_sp[2] = {u_rng(7.5, 12.5), u_rng(7.5, 12.5)};
        double j_ca[2] = {std::cos(j_ang[0]), std::cos(j_ang[1])};
        double j_sa[2] = {std::sin(j_ang[0]), std::sin(j_ang[1])};

        double bed_z[5];
        for (int b = 0; b < 5; ++b) bed_z[b] = cy + u_rng(0.14 * height, 0.98 * height);
        std::sort(bed_z, bed_z + 5);
        double r_scale = std::min({depth, height, hw});
        double t_side = (seed % 2 == 0) ? 1.0 : -1.0;

        parallel_for(ix1 - ix0, [&](int bi0, int bi1, int) {
            for (int i = ix0 + bi0; i < ix0 + bi1; ++i) {
                double X = x0_w + double(i) * step_m;
                double dx = X - cx;
                for (int k = iz0; k < iz1; ++k) {
                    double Z = z0_w + double(k) * step_m;
                    double dz = Z - cz;
                    double u = dx * ix + dz * iz;
                    double w = dx * tx + dz * tz;
                    double u_pos = std::max(u, 0.0);
                    double tanh_ud = std::tanh(u / std::max(depth, 1.0));
                    for (int j = iy0; j < iy1; ++j) {
                        double Y = y0_up + double(j) * step_m;
                        double v = Y - cy;
                        double n_macro = fbm_macro.eval(u, v, w);
                        double n_med = fbm_med.eval(u, v, w);

                        double j_off = 0.0;
                        for (int ji = 0; ji < 2; ++ji) {
                            double coord = (u * j_ca[ji] + w * j_sa[ji] + 0.85 * n_macro) / j_sp[ji];
                            double fl = std::floor(coord);
                            double fs = coord - fl;
                            double ed = std::min(fs, 1.0 - fs) * j_sp[ji] / 0.55;
                            double dih = std::exp(-ed * ed);
                            double bid = std::sin(fl * 12.9898 + double(seed + 71 * ji));
                            j_off += 0.85 * bid - 0.80 * dih;
                        }

                        double bed_step = 0.0;
                        for (int bi = 0; bi < 5; ++bi) {
                            double sgn = (bi % 2 == 0) ? 1.0 : -1.0;
                            bed_step += sgn * 0.72 * std::tanh((Y - (bed_z[bi] + 0.45 * n_macro)) / 0.42);
                        }

                        double w_eff = w + 2.6 * n_macro + 0.10 * hw * tanh_ud;
                        double wn = w_eff / std::max(hw, 1.0);
                        double wn2 = wn * wn;

                        double v_floor = 0.16 * u_pos - 0.14 * std::max(-u, 0.0)
                                       + 2.0 * std::min(wn2, 1.6) + 0.70 * n_macro + 0.30 * n_med;

                        double wing_taper = std::pow(clampd(1.0 - 0.72 * wn2, 0.06, 1.0), 1.45);
                        double d_eff = std::max(depth * wing_taper + 2.2 * n_macro + 1.10 * j_off + 1.05 * bed_step, 2.5);
                        double h_eff = std::max(height * std::pow(clampd(1.0 - 0.55 * wn2, 0.18, 1.0), 0.65) + 1.6 * n_macro + 0.85 * j_off, 3.5);
                        double u_n = u_pos / d_eff;
                        double v_above = std::max(v - v_floor, 0.0);
                        double v_n = v_above / h_eff;
                        double q = std::pow(std::pow(std::abs(wn), p_w) + std::pow(u_n, 2.8) + std::pow(v_n, 3.8), 1.0 / 2.8);
                        double d_dome = (q - 1.0) * r_scale;

                        double wall_w = clampd((v - v_floor) / 2.5, 0.0, 1.0);
                        d_dome += wall_w * (0.95 * n_med + 0.90 * j_off + 0.75 * bed_step);
                        double d_floor = v_floor - v;
                        double d_front = -front_reach - u;
                        double alc_sdf = smax_poly(smax_poly(d_dome, d_floor, 1.1), d_front, 1.2);

                        if (cavern_throat) {
                            double w_t0 = t_side * 0.18 * hw;
                            double w_curve = w - (w_t0 + 1.4 * n_macro);
                            double v_t_fl = v_floor - 1.2 + 0.04 * std::max(u - 0.6 * depth, 0.0);
                            double t_w = std::max(0.44 * hw + 1.2 * n_med, 3.0);
                            double t_h = std::max(4.6 + 0.8 * n_macro, 2.0);
                            double vt_n = std::max(v - v_t_fl, 0.0) / t_h;
                            double wt_n = w_curve / t_w;
                            double d_t_arch = (std::sqrt(wt_n * wt_n + std::pow(vt_n, 2.4)) - 1.0) * std::min(t_w, t_h) + 0.50 * n_med;
                            double throat_sdf = smax_poly(
                                smax_poly(d_t_arch, v_t_fl - v, 1.8),
                                smax_poly(u - 1.22 * depth, 0.52 * depth - u, 2.8),
                                2.6
                            );
                            alc_sdf = smin_poly(alc_sdf, throat_sdf, 4.2);
                        }

                        size_t idx = size_t(i) * stride_x + size_t(j) * stride_y + size_t(k);
                        if (alc_sdf < void_io[idx]) void_io[idx] = alc_sdf;
                    }
                }
            }
        });
    }
}

// Packed arch row: [cx, cy, cz, ux, uz, span_m, height_m, through_len_m, is_sandstone, seed] (10 doubles)
inline void eval_arch_void_3d_cpp(
    const double* arches_10, int n_arches,
    double x0_w, double y0_up, double z0_w,
    int sx, int sy, int sz, double step_m,
    double* void_io
) {
    if (n_arches <= 0 || !arches_10) return;
    const size_t stride_x = size_t(sy) * size_t(sz);
    const size_t stride_y = size_t(sz);

    for (int a_i = 0; a_i < n_arches; ++a_i) {
        const double* a = arches_10 + a_i * 10;
        double cx = a[0], cy = a[1], cz = a[2];
        double ux = a[3], uz = a[4];
        double un = std::max(std::hypot(ux, uz), 1e-9);
        ux /= un; uz /= un;
        double tx = -uz, tz = ux;
        double hw = 0.5 * a[5], hh = a[6], hl = 0.5 * a[7];
        bool is_sand = (a[8] > 0.5);
        int64_t seed = int64_t(std::llround(a[9]));
        double pad = std::max(hw, hl) + 14.0;

        int ix0 = std::max(0, int(std::floor((cx - pad - x0_w) / step_m)));
        int ix1 = std::min(sx, int(std::ceil((cx + pad - x0_w) / step_m)) + 1);
        int iy0 = std::max(0, int(std::floor((cy - 12.0 - y0_up) / step_m)));
        int iy1 = std::min(sy, int(std::ceil((cy + hh + 14.0 - y0_up) / step_m)) + 1);
        int iz0 = std::max(0, int(std::floor((cz - pad - z0_w) / step_m)));
        int iz1 = std::min(sz, int(std::ceil((cz + pad - z0_w) / step_m)) + 1);
        if (ix1 <= ix0 || iy1 <= iy0 || iz1 <= iz0) continue;

        RockFbm3Bank fbm_m, fbm_f;
        const double wlm[2] = {24.0, 10.0}, amm[2] = {1.0, 0.48};
        const double wlf[2] = {5.5, 2.5}, amf[2] = {0.65, 0.28};
        fbm_m.init(uint64_t(seed + 17), wlm, amm, 2);
        fbm_f.init(uint64_t(seed + 43), wlf, amf, 2);

        double p_w = is_sand ? 2.05 : 1.90;
        double p_v = is_sand ? 2.15 : 1.95;
        double r_sc = std::min(hw, hh);

        parallel_for(ix1 - ix0, [&](int bi0, int bi1, int) {
            for (int i = ix0 + bi0; i < ix0 + bi1; ++i) {
                double X = x0_w + double(i) * step_m;
                for (int k = iz0; k < iz1; ++k) {
                    double Z = z0_w + double(k) * step_m;
                    double u = (X - cx) * ux + (Z - cz) * uz;
                    double w = (X - cx) * tx + (Z - cz) * tz;
                    double d_ends = std::abs(u) - hl;
                    for (int j = iy0; j < iy1; ++j) {
                        double Y = y0_up + double(j) * step_m;
                        double v = Y - cy;
                        double nm = fbm_m.eval(u, v, w);
                        double nf = fbm_f.eval(u, v, w);
                        double w_asym = w + 1.5 * nm + 0.08 * hw * std::tanh((v - 0.5 * hh) / std::max(hh, 1.0));
                        double w_eff = w_asym / std::max(hw, 1.0);
                        double v_fl = -1.2 - 0.04 * std::abs(u) + 1.5 * w_eff * w_eff + 0.40 * nm;
                        double v_eff = std::max(v - v_fl, 0.0) / std::max(hh + 1.1 * nm, 3.0);
                        double q = std::pow(std::pow(std::abs(w_eff), p_w) + std::pow(v_eff, p_v), 1.0 / 2.05);
                        double d_tube = (q - 1.0) * r_sc + 0.55 * nf;
                        double d_arch = smax_poly(smax_poly(d_tube, v_fl - v, 1.4), d_ends, 1.8);
                        size_t idx = size_t(i) * stride_x + size_t(j) * stride_y + size_t(k);
                        if (d_arch < void_io[idx]) void_io[idx] = d_arch;
                    }
                }
            }
        });
    }
}

// style_id: 0=sedimentary, 1=coastal_notch, 2=karst_tower, 3=columnar_basalt
inline void add_overhang_recess_3d_cpp(
    int style_id,
    double max_recess_m, double min_slope_deg, double min_drop_m,
    double bed_spacing_m, double sea_level, int64_t seed,
    const double* master_beds, int n_master_beds,
    double x0_w, double y0_up, double z0_w,
    int sx, int sy, int sz, double step_m,
    const double* ht_base,        // (sx, sz)
    const double* slope_deg_xz,   // (sx, sz)
    const double* drop_xz,        // (sx, sz)
    const double* edge_f,         // (sx, sz)
    double* natural_sdf_io        // (sx, sy, sz) += recess * edge_f
) {
    const size_t stride_x = size_t(sy) * size_t(sz);
    const size_t stride_y = size_t(sz);
    const size_t n_xz = size_t(sx) * size_t(sz);

    // Precompute 2D gates, local rim max, and backing gate
    std::vector<double> xz_gate(n_xz, 0.0);
    bool any_gate = false;
    for (size_t m = 0; m < n_xz; ++m) {
        double sg = smoothstep(min_slope_deg, min_slope_deg + 12.0, slope_deg_xz[m]);
        double dg = smoothstep(min_drop_m, min_drop_m + 16.0, drop_xz[m]);
        double g = sg * dg * (edge_f ? edge_f[m] : 1.0);
        xz_gate[m] = g;
        if (g > 1e-4) any_gate = true;
    }
    if (!any_gate) return;

    int win_rim = std::max(5, int(std::llround(12.0 / std::max(step_m, 0.5))));
    std::vector<double> h_loc_max(n_xz);
    box_minmax_2d(ht_base, nullptr, h_loc_max.data(), sx, sz, win_rim);

    std::vector<double> backing(n_xz, 1.0);
    if (style_id == 0 || style_id == 2) {
        double sig_b = std::max(2.0, (style_id == 2 ? 7.0 : 8.0) / std::max(step_m, 0.5));
        std::vector<double> h_sm(n_xz);
        gauss_blur_2d(ht_base, h_sm.data(), sx, sz, sig_b);
        double off_b = (style_id == 2) ? 9.0 : 8.0;
        for (size_t m = 0; m < n_xz; ++m) {
            backing[m] = clampd((h_sm[m] - (ht_base[m] - off_b)) / 8.0, 0.0, 1.0);
        }
    }

    // 18th percentile plain base for karst_tower
    double z_plain_base = 0.0;
    if (style_id == 2) {
        std::vector<double> h_copy(ht_base, ht_base + n_xz);
        size_t idx18 = std::min(n_xz - 1, size_t(0.18 * double(n_xz)));
        std::nth_element(h_copy.begin(), h_copy.begin() + idx18, h_copy.end());
        z_plain_base = h_copy[idx18];
    }

    RockFbm3Bank fbm_mb, fbm_1, fbm_2;
    if (n_master_beds > 0 && master_beds) {
        const double wmb[2] = {85.0, 32.0}, amb[2] = {1.05, 0.42};
        fbm_mb.init(uint64_t(seed + 61), wmb, amb, 2);
    }
    if (style_id == 1) {
        const double w1[2] = {22.0, 9.0}, a1[2] = {0.30, 0.15};
        fbm_1.init(uint64_t(seed + 7), w1, a1, 2);
    } else if (style_id == 2) {
        const double w1[2] = {68.0, 31.0}, a1[2] = {0.70, 0.35};
        const double w2[2] = {19.0, 8.5}, a2[2] = {0.55, 0.28};
        fbm_1.init(uint64_t(seed + 19), w1, a1, 2);
        fbm_2.init(uint64_t(seed + 31), w2, a2, 2);
    } else if (style_id == 0) {
        const double w1[2] = {110.0, 48.0}, a1[2] = {1.8, 0.7};
        const double w2[2] = {16.0, 7.0}, a2[2] = {0.12, 0.06};
        fbm_1.init(uint64_t(seed + 13), w1, a1, 2);
        fbm_2.init(uint64_t(seed + 37), w2, a2, 2);
    }

    uint64_t st = splitmix64(uint64_t(seed));
    auto u_rng = [&](double lo, double hi) {
        double u = double(splitmix64(st += 0x9E3779B97F4A7C15ULL) >> 11) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * u;
    };
    double a0_col = u_rng(0.0, PI / 3.0);
    double sed_ang[2] = {u_rng(-0.7, 0.7), u_rng(-0.7, 0.7) + 1.4};
    double sed_jsp[2] = {u_rng(16.0, 26.0), u_rng(16.0, 26.0)};

    double x_mid = x0_w + 0.5 * double(sx - 1) * step_m;
    double z_mid = z0_w + 0.5 * double(sz - 1) * step_m;

    parallel_for(sx, [&](int i0, int i1, int) {
        for (int i = i0; i < i1; ++i) {
            double X = x0_w + double(i) * step_m;
            for (int k = 0; k < sz; ++k) {
                size_t m = size_t(i) * size_t(sz) + size_t(k);
                double g_xz = xz_gate[m] * backing[m];
                if (g_xz <= 1e-5) continue;
                double Z = z0_w + double(k) * step_m;
                double ht = ht_base[m];
                double rim_top = h_loc_max[m] - 5.0;

                // Narrow-band Y window `[ht - 50, ht + 50]` where `near_face > 1e-4`
                int jy0 = std::max(0, int(std::floor((ht - 52.0 - y0_up) / step_m)));
                int jy1 = std::min(sy, int(std::ceil((ht + 52.0 - y0_up) / step_m)) + 1);

                double col_step_val = 0.0;
                if (style_id == 3) {
                    const double col_d = 6.5;
                    for (int kj = 0; kj < 3; ++kj) {
                        double ang = a0_col + double(kj) * (PI / 3.0);
                        double cc = (X * std::cos(ang) + Z * std::sin(ang)) / col_d;
                        double cid = std::floor(cc);
                        double fr = cc - cid;
                        double gr = std::exp(-std::pow(std::min(fr, 1.0 - fr) * col_d / 0.45, 2.0));
                        col_step_val += 0.38 * std::sin(cid * 19.13 + double(kj) * 7.7) + 0.55 * gr;
                    }
                    col_step_val = clampd(col_step_val, -0.4, 1.2);
                }

                double j_mod = 1.0;
                if (style_id == 0) {
                    for (int ji = 0; ji < 2; ++ji) {
                        double bid = std::floor((X * std::cos(sed_ang[ji]) + Z * std::sin(sed_ang[ji])) / sed_jsp[ji]);
                        j_mod *= 0.76 + 0.34 * (0.5 + 0.5 * std::sin(bid * 17.31 + double(ji) * 5.9));
                    }
                }

                for (int j = jy0; j < jy1; ++j) {
                    double Y = y0_up + double(j) * step_m;
                    double rim_p = clampd((rim_top - Y) / 6.0, 0.0, 1.0);
                    if (rim_p <= 1e-5) continue;
                    double ds = (ht - Y) / 18.0;
                    double near_f = std::exp(-ds * ds);

                    double mb_val = 0.0;
                    if (n_master_beds > 0 && master_beds && style_id != 1) {
                        double dip_mb = 0.011 * (X - x_mid) - 0.008 * (Z - z_mid) + fbm_mb.eval(X, Y * 0.15, Z);
                        for (int b = 0; b < n_master_beds; ++b) {
                            double dy_mb = (Y + dip_mb) - master_beds[b];
                            double seam = smoothstep(-2.8, 0.6, dy_mb) * (1.0 - smoothstep(4.7, 6.6, dy_mb));
                            mb_val = std::max(mb_val, 0.76 * max_recess_m * seam);
                        }
                    }

                    double raw = 0.0;
                    if (style_id == 1) {
                        double h_sea = Y - sea_level;
                        double notch = std::exp(-std::pow((h_sea - 1.6) / 2.6, 2.0));
                        raw = max_recess_m * clampd(notch * (0.85 + fbm_1.eval(X, Y, Z)), 0.0, 1.25);
                    } else if (style_id == 2) {
                        double basal = std::exp(-std::pow(((Y - z_plain_base) - 2.6) / 3.2, 2.0));
                        double nb = fbm_1.eval(X, Y * 0.35, Z);
                        double nf = fbm_2.eval(X, Y * 0.25, Z);
                        double sp_k = std::max(bed_spacing_m * 1.8, 26.0);
                        double ph_k = (Y + 0.012 * X - 0.009 * Z + 3.2 * nb) / sp_k;
                        ph_k -= std::floor(ph_k);
                        double lens_g = clampd((nb - 0.18) / 0.45, 0.0, 1.0);
                        double bed_l = std::exp(-std::pow((ph_k - 0.35) / 0.09, 2.0)) * lens_g;
                        raw = std::max(max_recess_m * clampd(0.92 * basal * (0.85 + 0.30 * nf) + 0.38 * bed_l, 0.0, 1.20), mb_val);
                    } else if (style_id == 3) {
                        double flow_z = Y + 0.015 * X - 0.012 * Z;
                        double fn = std::pow(std::max(0.0, std::sin(2.0 * PI * flow_z / std::max(bed_spacing_m, 10.0))), 2.6);
                        raw = std::max(max_recess_m * (0.65 * fn + 0.35 * col_step_val), mb_val);
                    } else {
                        double z_bed = Y + 0.016 * X - 0.012 * Z + fbm_1.eval(X, Y * 0.12, Z);
                        double sp1 = std::max(bed_spacing_m, 12.0);
                        double ph1 = (z_bed / sp1) - std::floor(z_bed / sp1);
                        double soft1 = smoothstep(0.04, 0.38, ph1) * (1.0 - smoothstep(0.40, 0.54, ph1));
                        double n_det = fbm_2.eval(X, Y, Z);
                        raw = std::max(max_recess_m * clampd(soft1 * j_mod + 0.35 * n_det * soft1, 0.0, 1.05), mb_val);
                    }

                    natural_sdf_io[size_t(i) * stride_x + size_t(j) * stride_y + size_t(k)] += raw * g_xz * near_f * rim_p;
                }
            }
        }
    });
}

}  // namespace yomi::rt
