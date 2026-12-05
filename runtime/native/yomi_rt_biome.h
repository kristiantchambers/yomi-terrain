#pragma once
// Multithreaded C++17 Multi-Biome Walkable Geomorphic Process Solver (`runtime/native/yomi_rt_biome.h`).
// Bit-accurate C++17 port of `stage_f/biome_physics.py` (0.00 s cold startup vs 51 s Numba JIT, <= 1.5 ms/tile!):
//   1. Aeolian Dune Saltation, Streamline Shock Brinklines & 0.47 m Ballistic Impact Ripples
//   2. Two-Phase Bare-Bedrock Ribs/Dikes/Plucked Steps/Granite Sheeting vs Smooth Regolith Chutes + MFD Gullies
//   3. Entrada Slickrock Parallel Fracture Fins, Fenglin Tower Karst / Rillenkarren & Flat-Floored Washes

#include "yomi_rt_common.h"

namespace yomi::rt::biome {

inline uint32_t pcg_u32(int64_t v) {
    uint32_t x = uint32_t(uint64_t(v) & 0xFFFFFFFFULL) * 747796405u + 2891336453u;
    uint32_t shift = ((x >> 28u) + 4u) & 31u;
    x = ((x ^ (x >> shift)) * 277803737u);
    return x ^ (x >> 22u);
}

inline double hash2_01(int64_t ix, int64_t iy, int64_t salt) {
    uint32_t h = pcg_u32(ix ^ int64_t(pcg_u32(iy ^ int64_t(pcg_u32(salt)))));
    return double(h >> 8u) * (1.0 / 16777216.0);
}

inline double ss_s(double x, double a, double b) {
    if (x <= a) return 0.0;
    if (x >= b) return 1.0;
    double t = (x - a) / (b - a);
    return t * t * (3.0 - 2.0 * t);
}

inline double vnoise2(double x, double y, int64_t salt) {
    int64_t ix = int64_t(std::floor(x));
    int64_t iy = int64_t(std::floor(y));
    double fx = x - double(ix);
    double fy = y - double(iy);
    double ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    double uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    double v00 = hash2_01(ix, iy, salt);
    double v10 = hash2_01(ix + 1, iy, salt);
    double v01 = hash2_01(ix, iy + 1, salt);
    double v11 = hash2_01(ix + 1, iy + 1, salt);
    double a = v00 + (v10 - v00) * ux;
    double b = v01 + (v11 - v01) * ux;
    return 2.0 * (a + (b - a) * uy) - 1.0;
}

inline double bilerp_clamped(const double* arr, int H, int W, double fy, double fx) {
    double y = clampd(fy, 0.0, double(H - 1));
    double x = clampd(fx, 0.0, double(W - 1));
    int y0 = int(std::floor(y));
    int x0 = int(std::floor(x));
    int y1 = std::min(H - 1, y0 + 1);
    int x1 = std::min(W - 1, x0 + 1);
    double ty = y - double(y0);
    double tx = x - double(x0);
    double a = arr[size_t(y0) * W + x0] * (1.0 - tx) + arr[size_t(y0) * W + x1] * tx;
    double b = arr[size_t(y1) * W + x0] * (1.0 - tx) + arr[size_t(y1) * W + x1] * tx;
    return a * (1.0 - ty) + b * ty;
}

inline double mse_joint_corridor(double u_spacings, double along_m, double spacing_m, double half_w_m, int64_t salt) {
    int64_t k0 = int64_t(std::floor(u_spacings));
    double best_d = 1e9;
    int64_t best_k = k0;
    for (int di = -1; di <= 1; ++di) {
        int64_t k = k0 + di;
        double pos = double(k) + 0.5 + 0.68 * (hash2_01(k, 17, salt) - 0.5);
        double d = std::abs(u_spacings - pos);
        if (d < best_d) { best_d = d; best_k = k; }
    }
    double dist_m = best_d * spacing_m;
    if (dist_m >= half_w_m) return 0.0;
    double cross_w = 1.0 - ss_s(dist_m, 0.48 * half_w_m, half_w_m);
    double seg_len = spacing_m * (4.2 + 5.5 * hash2_01(best_k, 31, salt + 1));
    double v = along_m / seg_len + 13.7 * hash2_01(best_k, 53, salt + 2);
    int64_t iv = int64_t(std::floor(v));
    double fv = ss_s(v - double(iv), 0.0, 1.0);
    double n0 = hash2_01(best_k, iv, salt + 3);
    double n1 = hash2_01(best_k, iv + 1, salt + 3);
    double nv = n0 + (n1 - n0) * fv;
    double thr = 0.18 + 0.24 * hash2_01(best_k, 79, salt + 4);
    return cross_w * ss_s(nv, thr - 0.10, thr + 0.10);
}

inline double entrada_parallel_fins(double wx, double wz, double spacing_m, double half_w_m, double warp_mult, int64_t seed) {
    const double dom_L = 6000.0;
    double jx = wx + 900.0 * vnoise2(wx / 2800.0, wz / 2800.0, seed + 71);
    double jz = wz + 900.0 * vnoise2(wx / 2800.0, wz / 2800.0, seed + 72);
    int64_t nx_dom = int64_t(std::floor(jx / dom_L + 0.5));
    int64_t nz_dom = int64_t(std::floor(jz / dom_L + 0.5));
    double lx = wx - double(nx_dom) * dom_L;
    double lz = wz - double(nz_dom) * dom_L;

    double az1 = -0.49 + 0.62 * (hash2_01(nx_dom, nz_dom, seed + 5) - 0.5);
    double az2 = az1 + 1.52 + 0.24 * (hash2_01(nx_dom, nz_dom, seed + 6) - 0.5);

    double w_amp = warp_mult * spacing_m;
    double wpx = lx + w_amp * vnoise2(lx / (3.8 * spacing_m), lz / (3.8 * spacing_m), seed + 83);
    double wpz = lz + w_amp * vnoise2(lx / (3.8 * spacing_m) + 19.3, lz / (3.8 * spacing_m) - 7.1, seed + 89);

    double c1 = std::cos(az1), s1 = std::sin(az1);
    double j1 = mse_joint_corridor((wpx * c1 + wpz * s1) / spacing_m, -wpx * s1 + wpz * c1, spacing_m, half_w_m, seed + 101);

    double c2 = std::cos(az2), s2 = std::sin(az2);
    double sp2 = 1.65 * spacing_m;
    double j2 = 0.22 * mse_joint_corridor((wpx * c2 + wpz * s2) / sp2, -wpx * s2 + wpz * c2, sp2, 0.85 * half_w_m, seed + 211);
    return std::max(j1, j2);
}

inline void jagla_rojo_cooling_cell(double wx, double wz, double mean_dia_m, int64_t seed, double& out_groove, double& out_col_off) {
    double inv_s = 1.0 / std::max(mean_dia_m, 0.25);
    double px = wx * inv_s, pz = wz * inv_s;
    int64_t row = int64_t(std::floor(pz / 0.8660254037844386));
    int64_t col = int64_t(std::floor(px - 0.5 * double(row & 1)));
    double d1 = 1e9, d2 = 1e9, best_h = 0.5;
    for (int dr = -1; dr <= 1; ++dr) {
        int64_t r = row + dr;
        double r_sh = 0.5 * double(r & 1);
        for (int dc = -1; dc <= 1; ++dc) {
            int64_t c = col + dc;
            double jx = (hash2_01(c, r, seed + 307) - 0.5) * 0.62;
            double jz = (hash2_01(c, r, seed + 313) - 0.5) * 0.62;
            double cx = double(c) + r_sh + 0.5 + jx;
            double cz = (double(r) + 0.5) * 0.8660254037844386 + jz;
            double dist = std::hypot(px - cx, pz - cz);
            if (dist < d1) { d2 = d1; d1 = dist; best_h = hash2_01(c, r, seed + 331); }
            else if (dist < d2) { d2 = dist; }
        }
    }
    out_groove = 1.0 - ss_s(0.5 * (d2 - d1), 0.02, 0.14);
    out_col_off = 2.0 * best_h - 1.0;
}

inline void atrous_binomial_2d(const double* src, double* out, double* tmp, int H, int W, int stride) {
    int s2 = 2 * stride;
    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            const double* srow = src + size_t(r) * W;
            double* trow = tmp + size_t(r) * W;
            for (int j = 0; j < W; ++j) {
                int jm2 = std::max(0, j - s2), jm1 = std::max(0, j - stride);
                int jp1 = std::min(W - 1, j + stride), jp2 = std::min(W - 1, j + s2);
                trow[j] = 0.0625 * (srow[jm2] + srow[jp2]) + 0.25 * (srow[jm1] + srow[jp1]) + 0.375 * srow[j];
            }
        }
    });
    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            int im2 = std::max(0, r - s2), im1 = std::max(0, r - stride);
            int ip1 = std::min(H - 1, r + stride), ip2 = std::min(H - 1, r + s2);
            double* orow = out + size_t(r) * W;
            for (int j = 0; j < W; ++j) {
                orow[j] = 0.0625 * (tmp[size_t(im2) * W + j] + tmp[size_t(ip2) * W + j])
                        + 0.25 * (tmp[size_t(im1) * W + j] + tmp[size_t(ip1) * W + j])
                        + 0.375 * tmp[size_t(r) * W + j];
            }
        }
    });
}

inline void run_biome_solvers_cpp(
    double* h_io,
    int H, int W,
    int64_t ix_pad, int64_t iy_pad,
    double dx_m, int64_t seed,
    int has_dune, const double* w_dune, const double* w_erg_pure,
    int has_twophase, const double* w_volc, const double* w_glac, const double* w_gran, const double* w_br,
    int has_slick, const double* w_slick, const double* w_karst
) {
    const size_t N = size_t(H) * size_t(W);
    std::vector<double> h_s1(N), h_mid(N), h_broad(N), tmp_a(N);
    atrous_binomial_2d(h_io, h_s1.data(), tmp_a.data(), H, W, 1);
    atrous_binomial_2d(h_s1.data(), h_mid.data(), tmp_a.data(), H, W, 2);
    atrous_binomial_2d(h_mid.data(), h_broad.data(), tmp_a.data(), H, W, 4);

    double inv_2dx = 0.5 / dx_m;
    std::vector<float> raw7(N * 7u), tmp7(N * 7u);
    std::vector<float> sl_mid(N), concav_ct(N), incoh(N), incoh_hp(N), oat_rms(N);

    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            int im1 = std::max(0, r - 1), ip1 = std::min(H - 1, r + 1);
            for (int j = 0; j < W; ++j) {
                int jm1 = std::max(0, j - 1), jp1 = std::min(W - 1, j + 1);
                size_t k = size_t(r) * W + j;
                double gx = (h_io[size_t(r) * W + jp1] - h_io[size_t(r) * W + jm1]) * inv_2dx;
                double gy = (h_io[size_t(ip1) * W + j] - h_io[size_t(im1) * W + j]) * inv_2dx;
                double gxh = ((h_io[size_t(r) * W + jp1] - h_mid[size_t(r) * W + jp1]) - (h_io[size_t(r) * W + jm1] - h_mid[size_t(r) * W + jm1])) * inv_2dx;
                double gyh = ((h_io[size_t(ip1) * W + j] - h_mid[size_t(ip1) * W + j]) - (h_io[size_t(im1) * W + j] - h_mid[size_t(im1) * W + j])) * inv_2dx;
                double d1 = h_io[k] - h_s1[k];
                double dm = h_io[k] - h_mid[k];
                float* p = raw7.data() + k * 7u;
                p[0] = float(gx * gx); p[1] = float(gy * gy); p[2] = float(gx * gy);
                p[3] = float(gxh * gxh); p[4] = float(gyh * gyh); p[5] = float(gxh * gyh);
                p[6] = float(0.65 * d1 * d1 + 0.35 * dm * dm);
            }
        }
    });

    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            for (int j = 0; j < W; ++j) {
                int jm4 = std::max(0, j - 4), jm2 = std::max(0, j - 2);
                int jp2 = std::min(W - 1, j + 2), jp4 = std::min(W - 1, j + 4);
                float* d = tmp7.data() + (size_t(r) * W + j) * 7u;
                const float* p_m4 = raw7.data() + (size_t(r) * W + jm4) * 7u;
                const float* p_m2 = raw7.data() + (size_t(r) * W + jm2) * 7u;
                const float* p_0  = raw7.data() + (size_t(r) * W + j) * 7u;
                const float* p_p2 = raw7.data() + (size_t(r) * W + jp2) * 7u;
                const float* p_p4 = raw7.data() + (size_t(r) * W + jp4) * 7u;
                for (int c = 0; c < 7; ++c) {
                    d[c] = float(0.0625 * (p_m4[c] + p_p4[c]) + 0.25 * (p_m2[c] + p_p2[c]) + 0.375 * p_0[c]);
                }
            }
        }
    });

    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            int im4 = std::max(0, r - 4), im2 = std::max(0, r - 2);
            int ip2 = std::min(H - 1, r + 2), ip4 = std::min(H - 1, r + 4);
            int im1 = std::max(0, r - 1), ip1 = std::min(H - 1, r + 1);
            for (int j = 0; j < W; ++j) {
                int jm1 = std::max(0, j - 1), jp1 = std::min(W - 1, j + 1);
                size_t k = size_t(r) * W + j;
                double v7[7];
                for (int c = 0; c < 7; ++c) {
                    v7[c] = 0.0625 * (tmp7[(size_t(im4) * W + j) * 7u + c] + tmp7[(size_t(ip4) * W + j) * 7u + c])
                          + 0.25   * (tmp7[(size_t(im2) * W + j) * 7u + c] + tmp7[(size_t(ip2) * W + j) * 7u + c])
                          + 0.375  *  tmp7[k * 7u + c];
                }
                double gxm = (h_mid[size_t(r) * W + jp1] - h_mid[size_t(r) * W + jm1]) * inv_2dx;
                double gym = (h_mid[size_t(ip1) * W + j] - h_mid[size_t(im1) * W + j]) * inv_2dx;
                sl_mid[k] = float(std::hypot(gxm, gym));

                double gxb = (h_broad[size_t(r) * W + jp1] - h_broad[size_t(r) * W + jm1]) * inv_2dx;
                double gyb = (h_broad[size_t(ip1) * W + j] - h_broad[size_t(im1) * W + j]) * inv_2dx;
                double sb = std::hypot(gxb, gyb);
                double ct_x = (sb > 1e-4) ? (-gyb / sb) : 1.0;
                double ct_y = (sb > 1e-4) ? (gxb / sb) : 0.0;
                double hp_ct = bilerp_clamped(h_mid.data(), H, W, double(r) + 4.0 * ct_y, double(j) + 4.0 * ct_x);
                double hm_ct = bilerp_clamped(h_mid.data(), H, W, double(r) - 4.0 * ct_y, double(j) - 4.0 * ct_x);
                concav_ct[k] = float(0.5 * (hp_ct + hm_ct) - h_mid[k]);

                double tr = v7[0] + v7[1];
                incoh[k] = (tr > 1e-7) ? clampf(float(1.0 - std::sqrt((v7[0] - v7[1]) * (v7[0] - v7[1]) + 4.0 * v7[2] * v7[2]) / tr), 0.0f, 1.0f) : 0.0f;
                double trh = v7[3] + v7[4];
                incoh_hp[k] = (trh > 1e-8) ? clampf(float(1.0 - std::sqrt((v7[3] - v7[4]) * (v7[3] - v7[4]) + 4.0 * v7[5] * v7[5]) / trh), 0.0f, 1.0f) : 0.0f;
                oat_rms[k] = float(std::sqrt(std::max(v7[6], 0.0)));
            }
        }
    });

    static const int dr8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int dc8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const double dist8[8] = {1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356};
    static const double w_iso8[8] = {0.70710678, 1.0, 0.70710678, 1.0, 1.0, 0.70710678, 1.0, 0.70710678};

    // ---- 1) Aeolian Dunes ----
    if (has_dune && w_dune && w_erg_pure) {
        const double tan_rep = std::tan(33.0 * PI / 180.0);
        const double tan_bedrock = std::tan(38.5 * PI / 180.0);
        const double sand_cap = (dx_m >= 5.0) ? 32.0 : ((dx_m >= 1.2) ? 10.5 : 2.6);
        const double oat_ref = (dx_m >= 5.0) ? 0.13 : ((dx_m >= 1.2) ? 0.055 : 0.016);
        const double c0_w = std::cos(0.50), s0_w = std::sin(0.50);

        std::vector<double> h_bed(N), h_tmp(N), lose_arr(N, 0.0), tot_arr(N, 0.0);
        std::vector<float> wx_f(N, 1.0f), wy_f(N, 0.0f);
        std::vector<uint8_t> active(N, 0);

        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                double wz = (double(iy_pad + r) + 0.5) * dx_m;
                int im1 = std::max(0, r - 1), ip1 = std::min(H - 1, r + 1);
                for (int j = 0; j < W; ++j) {
                    size_t k = size_t(r) * W + j;
                    double wd = w_dune[k];
                    if (wd <= 1e-4) { h_bed[k] = h_io[k]; continue; }
                    double wx = (double(ix_pad + j) + 0.5) * dx_m;
                    double ang = 0.50 + 0.20 * vnoise2(wx / 4500.0, wz / 4500.0, seed + 401);
                    wx_f[k] = float(std::cos(ang)); wy_f[k] = float(std::sin(ang));
                    int jm1 = std::max(0, j - 1), jp1 = std::min(W - 1, j + 1);
                    double sl0 = std::hypot((h_s1[size_t(r) * W + jp1] - h_s1[size_t(r) * W + jm1]) * inv_2dx,
                                            (h_s1[size_t(ip1) * W + j] - h_s1[size_t(im1) * W + j]) * inv_2dx);
                    double sb = std::hypot((h_broad[size_t(r) * W + jp1] - h_broad[size_t(r) * W + jm1]) * inv_2dx,
                                           (h_broad[size_t(ip1) * W + j] - h_broad[size_t(im1) * W + j]) * inv_2dx);
                    double rock_free = 1.0 - ss_s(sb, tan_bedrock, 0.96);
                    double eff_w = wd * rock_free;
                    if (eff_w > 1e-3) {
                        active[k] = 1;
                        double hc = h_io[k];
                        h_bed[k] = hc - sand_cap * eff_w;
                        double orr = double(oat_rms[k]);
                        double w_oat = std::max(
                            ss_s(double(incoh_hp[k]), 0.45, 0.58) * ss_s(orr, 0.48 * oat_ref, 1.30 * oat_ref),
                            ss_s(double(incoh[k]), 0.14, 0.30) * ss_s(orr, 0.52 * oat_ref, 1.35 * oat_ref)
                        );
                        double w_gentle = 1.0 - ss_s(sl0, 0.32, 0.46);
                        double strip_75 = (dx_m >= 5.0) ? 0.86 : (0.88 * w_oat);
                        double strip_w = eff_w * w_gentle * ((dx_m >= 0.8) ? strip_75 : (0.78 * w_oat + 0.18 * wd));
                        double hc_clean = hc + strip_w * (h_mid[k] - hc);
                        double w_erg = w_erg_pure[k] * rock_free;
                        if (dx_m >= 5.0) {
                            double dune_drive = eff_w * (1.0 - ss_s(sb, 0.24, 0.38));
                            if (dune_drive > 1e-3) {
                                double wl = (w_erg > 0.5) ? 92.0 : 86.0;
                                double amp_erg = (w_erg > 0.5) ? 11.2 : 9.0;
                                double along_w = wx * c0_w + wz * s0_w + 140.0 * vnoise2(wx / 1800.0, wz / 1800.0, seed + 413);
                                double cross_w = -wx * s0_w + wz * c0_w + 140.0 * vnoise2(wx / 1800.0 + 9.1, wz / 1800.0 - 4.7, seed + 417);
                                double warp = 0.58 * wl * vnoise2(cross_w / (2.3 * wl), along_w / (3.7 * wl), seed + 419);
                                double defect2 = 0.34 * wl * vnoise2(cross_w / (1.15 * wl) - 5.2, along_w / (1.85 * wl) + 3.7, seed + 423);
                                double horn_env = 0.46 + 0.54 * vnoise2(cross_w / (1.75 * wl) + 7.3, along_w / (2.8 * wl) - 4.1, seed + 431);
                                double u_ph = std::fmod((along_w + warp + defect2) / wl, 1.0);
                                if (u_ph < 0.0) u_ph += 1.0;
                                double prof;
                                if (u_ph < 0.18) prof = -0.44;
                                else if (u_ph < 0.79) { double ts = (u_ph - 0.18) / 0.61; prof = -0.44 + 1.00 * (ts * ts * (2.2 - 1.2 * ts)); }
                                else { double tl = (u_ph - 0.79) / 0.21; prof = 0.56 - 1.00 * (tl * tl * (3.0 - 2.0 * tl)); }
                                hc_clean += (amp_erg * dune_drive * horn_env) * prof;
                            }
                        }
                        h_io[k] = hc_clean;
                    } else {
                        h_bed[k] = h_io[k];
                    }
                }
            }
        });

        for (int pass_s = 0; pass_s < 2; ++pass_s) {
            const double* src = (pass_s & 1) ? h_tmp.data() : h_io;
            double* dst = (pass_s & 1) ? h_io : h_tmp.data();
            parallel_for(H, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    int im1 = std::max(0, r - 1), ip1 = std::min(H - 1, r + 1);
                    for (int j = 0; j < W; ++j) {
                        size_t k = size_t(r) * W + j;
                        if (!active[k]) { dst[k] = src[k]; continue; }
                        int jm1 = std::max(0, j - 1), jp1 = std::min(W - 1, j + 1);
                        double hc = src[k];
                        double wvx = double(wx_f[k]), wvy = double(wy_f[k]);
                        double gxs = src[size_t(r) * W + jp1] - src[size_t(r) * W + jm1];
                        double gys = src[size_t(ip1) * W + j] - src[size_t(im1) * W + j];
                        double gn = std::hypot(gxs, gys);
                        double tx = (gn > 0.14 * dx_m) ? (-gys / gn) : (-wvy);
                        double ty = (gn > 0.14 * dx_m) ? (gxs / gn) : wvx;
                        double hp_st = bilerp_clamped(src, H, W, double(r) + 0.95 * ty, double(j) + 0.95 * tx);
                        double hm_st = bilerp_clamped(src, H, W, double(r) - 0.95 * ty, double(j) - 0.95 * tx);
                        double strike_avg = 0.28 * (hp_st + hm_st) + 0.44 * hc;
                        double hu1 = bilerp_clamped(src, H, W, double(r) - 0.95 * wvy, double(j) - 0.95 * wvx);
                        double hd1 = bilerp_clamped(src, H, W, double(r) + 0.95 * wvy, double(j) + 0.95 * wvx);
                        double hd2 = bilerp_clamped(src, H, W, double(r) + 1.90 * wvy, double(j) + 1.90 * wvx);
                        double sl_dn1 = (hc - hd1) / (0.95 * dx_m);
                        double sl_dn2 = (hd1 - hd2) / (0.95 * dx_m);
                        double w_non_lidar = (dx_m >= 5.0) ? 1.0 : std::max(ss_s(double(oat_rms[k]), 0.45 * oat_ref, 1.20 * oat_ref), 0.90 * w_erg_pure[k]);
                        double shock_dh = 0.0;
                        if (sl_dn1 > 0.13 && sl_dn1 < 0.62) {
                            double w_sub = ss_s(sl_dn1, 0.13, 0.23) * (1.0 - ss_s(sl_dn1, 0.53, 0.62));
                            double shock_raw = 0.46 * dx_m * (sl_dn2 - sl_dn1) * w_sub * w_non_lidar * w_dune[k];
                            shock_dh = std::max(-0.26 * (hc - hd1), std::min(0.32 * std::max(hu1 - hc, 0.20 * dx_m), shock_raw));
                        }
                        dst[k] = std::max(h_bed[k], hc + 0.40 * w_non_lidar * (strike_avg - hc) + shock_dh);
                    }
                }
            });
        }

        for (int rep = 0; rep < 2; ++rep) {
            parallel_for(H, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    for (int j = 0; j < W; ++j) {
                        size_t k = size_t(r) * W + j;
                        if (!active[k]) { lose_arr[k] = 0.0; tot_arr[k] = 0.0; continue; }
                        double hc = h_io[k];
                        double sand_me = std::max(hc - h_bed[k], 0.0);
                        double ex_tot = 0.0, ex_max = 0.0;
                        for (int d = 0; d < 8; ++d) {
                            int ii = r + dr8[d], jj = j + dc8[d];
                            if (ii >= 0 && ii < H && jj >= 0 && jj < W) {
                                double e = hc - h_io[size_t(ii) * W + jj] - tan_rep * dist8[d] * dx_m;
                                if (e > 0.0) { ex_tot += e * w_iso8[d]; ex_max = std::max(ex_max, e); }
                            }
                        }
                        tot_arr[k] = ex_tot;
                        lose_arr[k] = (ex_tot > 1e-6) ? std::min(sand_me, 0.46 * ex_max) : 0.0;
                    }
                }
            });
            parallel_for(H, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    for (int j = 0; j < W; ++j) {
                        size_t k = size_t(r) * W + j;
                        double hc = h_io[k], gain = 0.0;
                        for (int d = 0; d < 8; ++d) {
                            int qi = r + dr8[d], qj = j + dc8[d];
                            if (qi >= 0 && qi < H && qj >= 0 && qj < W) {
                                size_t qk = size_t(qi) * W + qj;
                                if (lose_arr[qk] > 0.0) {
                                    double e2 = h_io[qk] - hc - tan_rep * dist8[d] * dx_m;
                                    if (e2 > 0.0) gain += lose_arr[qk] * ((e2 * w_iso8[d]) / tot_arr[qk]);
                                }
                            }
                        }
                        h_tmp[k] = hc - lose_arr[k] + gain;
                    }
                }
            });
            std::memcpy(h_io, h_tmp.data(), N * sizeof(double));
        }

        if (dx_m < 2.0) {
            parallel_for(H, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    int im1 = std::max(0, r - 1), ip1 = std::min(H - 1, r + 1);
                    for (int j = 0; j < W; ++j) {
                        size_t k = size_t(r) * W + j;
                        if (!active[k]) { h_tmp[k] = h_io[k]; continue; }
                        int jm1 = std::max(0, j - 1), jp1 = std::min(W - 1, j + 1);
                        double hc = h_io[k];
                        double gxc = (h_io[size_t(r) * W + jp1] - h_io[size_t(r) * W + jm1]) * inv_2dx;
                        double gyc = (h_io[size_t(ip1) * W + j] - h_io[size_t(im1) * W + j]) * inv_2dx;
                        double slc = std::hypot(gxc, gyc);
                        double w_pol = ss_s(slc, 0.20, 0.42) * std::max(ss_s(double(oat_rms[k]), 0.45 * oat_ref, 1.20 * oat_ref), w_erg_pure[k]);
                        if (w_pol > 1e-3 && slc > 1e-4) {
                            double tx = -gyc / slc, ty = gxc / slc;
                            double p1 = bilerp_clamped(h_io, H, W, double(r) + 0.95 * ty, double(j) + 0.95 * tx);
                            double m1 = bilerp_clamped(h_io, H, W, double(r) - 0.95 * ty, double(j) - 0.95 * tx);
                            double p2 = bilerp_clamped(h_io, H, W, double(r) + 1.85 * ty, double(j) + 1.85 * tx);
                            double m2 = bilerp_clamped(h_io, H, W, double(r) - 1.85 * ty, double(j) - 1.85 * tx);
                            double c_avg = 0.16 * (p2 + m2) + 0.24 * (p1 + m1) + 0.20 * hc;
                            h_tmp[k] = hc + ((dx_m < 0.8) ? 0.78 : 0.52) * w_pol * w_dune[k] * (c_avg - hc);
                        } else {
                            h_tmp[k] = hc;
                        }
                    }
                }
            });
            std::memcpy(h_io, h_tmp.data(), N * sizeof(double));
        }

        if (dx_m < 0.8) {
            parallel_for(H, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    double wz = (double(iy_pad + r) + 0.5) * dx_m;
                    int im1 = std::max(0, r - 1), ip1 = std::min(H - 1, r + 1);
                    for (int j = 0; j < W; ++j) {
                        size_t k = size_t(r) * W + j;
                        double hc = h_io[k];
                        if (!active[k]) { h_tmp[k] = hc; continue; }
                        int jm1 = std::max(0, j - 1), jp1 = std::min(W - 1, j + 1);
                        double gx = (h_io[size_t(r) * W + jp1] - h_io[size_t(r) * W + jm1]) * inv_2dx;
                        double gy = (h_io[size_t(ip1) * W + j] - h_io[size_t(im1) * W + j]) * inv_2dx;
                        double sl = std::hypot(gx, gy);
                        double stoss_up = gx * double(wx_f[k]) + gy * double(wy_f[k]);
                        double w_stoss = ss_s(stoss_up, 0.025, 0.105) * (1.0 - ss_s(sl, 0.34, 0.45)) * (1.0 - ss_s(-stoss_up, 0.01, 0.10));
                        double w_non_fp = std::max(ss_s(double(oat_rms[k]), 0.85 * oat_ref, 1.75 * oat_ref), w_erg_pure[k]);
                        double w_rip = w_stoss * w_dune[k] * w_non_fp;
                        if (w_rip > 1e-3) {
                            double wx = (double(ix_pad + j) + 0.5) * dx_m;
                            double along = wx * c0_w + wz * s0_w + 1.8 * vnoise2(wx / 28.0, wz / 28.0, seed + 457);
                            double cross = -wx * s0_w + wz * c0_w;
                            double defect = 0.45 * 1.30 * vnoise2(cross / 5.2, along / 5.2, seed + 461);
                            double patch_env = ss_s(vnoise2(wx / 14.0, wz / 14.0, seed + 467), -0.25, 0.48);
                            double ph = 2.0 * PI * (along + defect) / 1.30;
                            hc += (0.019 * w_rip * patch_env) * std::sin(ph - 0.38 * std::sin(ph));
                        }
                        h_tmp[k] = hc;
                    }
                }
            });
            std::memcpy(h_io, h_tmp.data(), N * sizeof(double));
        }
    }

    // ---- 2) Two-Phase Bare-Bedrock vs Smooth Regolith Chutes + MFD Gullies ----
    if (has_twophase && w_volc && w_glac && w_gran && w_br) {
        const double inv_dx = 1.0 / dx_m;
        const double oat_ref = (dx_m >= 5.0) ? 0.14 : ((dx_m >= 1.2) ? 0.055 : 0.025);
        std::vector<float> w_tot(N, 0.0f), w_reg(N, 0.0f), w_oat_g(N, 0.0f), q_cur(N, 0.0f), q_nxt(N, 0.0f), dn_sum(N, 0.0f);
        std::vector<uint8_t> active(N, 0);
        std::vector<double> h_tmp(N);

        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                for (int j = 0; j < W; ++j) {
                    size_t k = size_t(r) * W + j;
                    double wv = w_volc[k], wg = w_glac[k], wgr = w_gran[k], wb = w_br[k];
                    double wt = wv + wg + wgr + wb;
                    if (wt <= 1e-4) continue;
                    wt = std::min(1.0, wt);
                    w_tot[k] = float(wt);
                    active[k] = 1;

                    double sm = double(sl_mid[k]), cct = double(concav_ct[k]);
                    double prom_b = h_mid[k] - h_broad[k];
                    double chute = ss_s(cct, -0.06 * dx_m, 0.16 * dx_m) * ss_s(-prom_b, -0.18 * dx_m, 0.25 * dx_m);
                    double not_v = 1.0 - ss_s(sm, 1.18, 1.55);
                    double flat_l = (wv > 0.3) ? 0.36 : (((wg + wb) > 0.3) ? 0.28 : 0.12);
                    double apron = (1.0 - ss_s(sm, flat_l * 0.65, flat_l)) * (1.0 - ss_s(prom_b, 0.12 * dx_m, 0.45 * dx_m));
                    double gran_sh = wgr / std::max(wv + wg + wgr + wb, 1e-6);
                    double wr = std::max(chute * not_v, apron) * (1.0 - 0.78 * gran_sh);
                    w_reg[k] = float(wr);
                    q_cur[k] = float(1.0 + 2.5 * std::max(cct * inv_dx, 0.0));

                    double orr = double(oat_rms[k]);
                    double w_amp_guard = ss_s(orr, 0.55 * oat_ref, 1.35 * oat_ref);
                    double w_dis_mid = ss_s(double(incoh[k]), 0.09, 0.26) * ((dx_m >= 1.2) ? 1.0 : w_amp_guard);
                    double w_dis_hp = std::max(w_dis_mid, ss_s(double(incoh_hp[k]), 0.58, 0.69) * ss_s(orr, 0.65 * oat_ref, 1.55 * oat_ref));
                    w_oat_g[k] = float(w_amp_guard);

                    double hc = h_io[k];
                    if (wr > 0.05 || wgr > 0.05 || wg > 0.05) {
                        double slab_w = std::max({wr * 0.86, wgr * (1.0 - ss_s(sm, 0.80, 1.15)) * 0.84, wg * (1.0 - ss_s(sm, 0.45, 0.68)) * 0.72});
                        double h_cl = hc + (slab_w * w_dis_mid * wt) * (h_mid[k] - hc);
                        double p_w = (1.0 - slab_w * w_dis_mid) * 0.74 * w_dis_hp * wt;
                        h_io[k] = h_cl + p_w * (h_s1[k] - h_cl);
                    } else {
                        h_io[k] = hc + (0.74 * w_dis_hp * wt) * (h_s1[k] - hc);
                    }
                }
            }
        });

        for (int pass_k = 0; pass_k < 2; ++pass_k) {
            const double* src = (pass_k & 1) ? h_tmp.data() : h_io;
            double* dst = (pass_k & 1) ? h_io : h_tmp.data();
            parallel_for(H, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    int im1 = std::max(0, r - 1), ip1 = std::min(H - 1, r + 1);
                    for (int j = 0; j < W; ++j) {
                        size_t k = size_t(r) * W + j;
                        if (!active[k]) { dst[k] = src[k]; continue; }
                        int jm1 = std::max(0, j - 1), jp1 = std::min(W - 1, j + 1);
                        double hc = src[k];
                        double wr = double(w_reg[k]), sm = double(sl_mid[k]);
                        double k_sm = std::max({wr, w_gran[k] * (1.0 - ss_s(sm, 0.82, 1.12)) * 0.85, w_glac[k] * (1.0 - ss_s(sm, 0.52, 0.82)) * 0.55})
                                    * ss_s(double(incoh[k]), 0.09, 0.26) * ((dx_m >= 1.2) ? 1.0 : double(w_oat_g[k]));
                        if (k_sm <= 1e-3) { dst[k] = hc; continue; }
                        double gxm = (h_mid[size_t(r) * W + jp1] - h_mid[size_t(r) * W + jm1]) * inv_2dx;
                        double gym = (h_mid[size_t(ip1) * W + j] - h_mid[size_t(im1) * W + j]) * inv_2dx;
                        double ux = (sm > 1e-5) ? (gxm / sm) : 1.0;
                        double uy = (sm > 1e-5) ? (gym / sm) : 0.0;
                        double acc_dh = 0.0, w_sum = 0.0;
                        for (int di = -1; di <= 1; ++di) {
                            int ii = r + di;
                            if (ii < 0 || ii >= H) continue;
                            for (int dj = -1; dj <= 1; ++dj) {
                                if (di == 0 && dj == 0) continue;
                                int jj = j + dj;
                                if (jj < 0 || jj >= W) continue;
                                double dist = (di != 0 && dj != 0) ? 1.41421356 : 1.0;
                                double par = std::abs((double(dj) * ux + double(di) * uy) / dist);
                                double perp = std::sqrt(std::max(0.0, 1.0 - par * par));
                                double dz = src[size_t(ii) * W + jj] - hc;
                                double contact_ok, dir_w;
                                if (wr > 0.15) {
                                    contact_ok = 0.08 + 0.92 * std::min(wr, double(w_reg[size_t(ii) * W + jj])) / std::max(wr, 1e-6);
                                    dir_w = (1.80 * perp + 0.60 * par) / dist;
                                } else {
                                    contact_ok = 1.0 - ss_s(std::abs(dz) / (dist * dx_m), 0.55, 0.88);
                                    dir_w = 1.0 / dist;
                                }
                                double wij = contact_ok * dir_w;
                                acc_dh += wij * dz; w_sum += wij;
                            }
                        }
                        dst[k] = (w_sum > 1e-6) ? (hc + std::min(0.50, 0.46 * k_sm * double(w_tot[k])) * (acc_dh / w_sum)) : hc;
                    }
                }
            });
        }

        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                for (int j = 0; j < W; ++j) {
                    size_t k = size_t(r) * W + j;
                    if (!active[k]) continue;
                    double hc = h_io[k], s = 0.0;
                    for (int d = 0; d < 8; ++d) {
                        int ii = r + dr8[d], jj = j + dc8[d];
                        if (ii >= 0 && ii < H && jj >= 0 && jj < W) {
                            double drop = (hc - h_io[size_t(ii) * W + jj]) / (dist8[d] * dx_m);
                            if (drop > 1e-4) s += (drop * std::sqrt(drop)) * w_iso8[d];
                        }
                    }
                    dn_sum[k] = float(s);
                }
            }
        });
        for (int sq = 0; sq < 2; ++sq) {
            const float* qs = (sq & 1) ? q_nxt.data() : q_cur.data();
            float* qd = (sq & 1) ? q_cur.data() : q_nxt.data();
            parallel_for(H, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    for (int j = 0; j < W; ++j) {
                        size_t k = size_t(r) * W + j;
                        if (!active[k]) { qd[k] = 0.0f; continue; }
                        double hc = h_io[k], inflow = double(qs[k]) * 0.25 + 0.75;
                        for (int d = 0; d < 8; ++d) {
                            int qi = r + dr8[d], qj = j + dc8[d];
                            if (qi >= 0 && qi < H && qj >= 0 && qj < W) {
                                size_t qk = size_t(qi) * W + qj;
                                if (h_io[qk] > hc && dn_sum[qk] > 1e-9f) {
                                    double drop = (h_io[qk] - hc) / (dist8[d] * dx_m);
                                    inflow += double(qs[qk]) * ((drop * std::sqrt(drop) * w_iso8[d]) / double(dn_sum[qk]));
                                }
                            }
                        }
                        qd[k] = float(inflow);
                    }
                }
            });
        }

        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                double wz = (double(iy_pad + r) + 0.5) * dx_m;
                int im1 = std::max(0, r - 1), ip1 = std::min(H - 1, r + 1);
                for (int j = 0; j < W; ++j) {
                    size_t k = size_t(r) * W + j;
                    if (!active[k]) { h_tmp[k] = h_io[k]; continue; }
                    int jm1 = std::max(0, j - 1), jp1 = std::min(W - 1, j + 1);
                    double wx = (double(ix_pad + j) + 0.5) * dx_m;
                    double hc = h_io[k];
                    double wt = double(w_tot[k]), wr = double(w_reg[k]), w_bare = (1.0 - wr) * wt;
                    double wv = w_volc[k], wg = w_glac[k], wgr = w_gran[k], wb = w_br[k];
                    double sl = std::hypot((h_io[size_t(r) * W + jp1] - h_io[size_t(r) * W + jm1]) * inv_2dx,
                                           (h_io[size_t(ip1) * W + j] - h_io[size_t(im1) * W + j]) * inv_2dx);
                    double ich = double(incoh_hp[k]), w_amp_ok = double(w_oat_g[k]);
                    double w_rescue = (dx_m >= 5.0)
                        ? (std::max(ss_s(double(incoh[k]), 0.12, 0.30), 0.75 * ss_s(ich, 0.56, 0.67)) * w_amp_ok)
                        : (ss_s(double(incoh[k]), 0.13, 0.30) * w_amp_ok);
                    double delta = 0.0;

                    double q_val = double(q_cur[k]), cct = double(concav_ct[k]);
                    if (q_val > 2.8 && cct > 0.02 * dx_m && sl > 0.11 && sl < 0.95) {
                        double w_sl_rill = ss_s(sl, 0.11, 0.22) * (1.0 - ss_s(sl, 0.78, 0.95));
                        double k_rill = (0.16 * wr + 0.04 * (1.0 - 0.7 * (wgr / std::max(wt, 1e-6)))) * dx_m;
                        double excess_q = std::min(std::log1p(q_val - 2.6), 2.4);
                        double h_low_nb = std::min({h_io[size_t(im1) * W + j], h_io[size_t(ip1) * W + j], h_io[size_t(r) * W + jm1], h_io[size_t(r) * W + jp1]});
                        double max_cut = std::max(0.0, 0.65 * (hc - h_low_nb) + 0.09 * dx_m);
                        delta -= std::min(max_cut, k_rill * excess_q * w_sl_rill * w_rescue * wt);
                    }

                    if (w_bare > 0.05) {
                        double prom_b = h_mid[k] - h_broad[k];
                        double meso_b = h_s1[k] - h_mid[k];
                        if ((wv + wb) > 0.05 && sl > 0.28) {
                            double w_vb = (wv + 0.65 * wb) * w_bare * ss_s(sl, 0.28, 0.50);
                            double crag_c = 0.30 * dx_m * std::tanh(meso_b / std::max(0.35 * dx_m, 1e-4));
                            double dike_rib = entrada_parallel_fins(wx + 2300.0, wz - 1900.0, 38.0, std::max(1.4 * dx_m, 0.16 * 38.0), 0.24, seed + 509);
                            double spur_g = ss_s(prom_b, 0.05 * dx_m, 0.55 * dx_m);
                            double dike_amp = ((dx_m >= 5.0) ? 3.20 : ((dx_m >= 1.2) ? 0.68 : 0.16)) * wv;
                            delta += w_vb * w_rescue * (0.50 * crag_c + dike_amp * spur_g * dike_rib);
                        }
                        if (wg > 0.05) {
                            double rib_j = entrada_parallel_fins(wx, wz, 32.0, std::max(1.45 * dx_m, 4.6), 0.28, seed + 593);
                            if (rib_j > 0.02 && prom_b > 0.0) {
                                double rib_cut = (dx_m >= 5.0) ? 2.40 : ((dx_m >= 1.2) ? 0.42 : 0.16);
                                delta -= rib_cut * wg * w_bare * w_rescue * rib_j;
                            }
                            if (sl > 0.26 && sl < 1.85) {
                                double step_h = (dx_m >= 5.0) ? 4.80 : ((dx_m >= 1.2) ? 2.40 : 0.80);
                                double lx_st = wx - 4096.0 * std::floor(wx / 4096.0);
                                double lz_st = wz - 4096.0 * std::floor(wz / 4096.0);
                                double z_str = 0.55 * h_broad[k] + 0.45 * h_mid[k] + 0.06 * lx_st - 0.04 * lz_st + 0.35 * step_h * vnoise2(wx / 75.0, wz / 75.0, seed + 601);
                                double u_st = z_str / step_h;
                                double plucked = step_h * (0.20 * std::sin(2.0 * PI * ((u_st - std::floor(u_st)) - 0.15)));
                                double persist = 0.45 + 0.55 * vnoise2(wx / 55.0, wz / 55.0, seed + 607);
                                double w_step = wg * w_bare * ss_s(sl, 0.26, 0.46) * (1.0 - ss_s(sl, 1.40, 1.88));
                                delta += ((dx_m >= 5.0) ? 0.55 : 0.34) * w_step * w_rescue * persist * plucked;
                            }
                            if (dx_m <= 2.0 && sl > 0.62) {
                                double col_dia = (dx_m >= 1.2) ? 2.40 : 0.88;
                                double groove, col_off;
                                jagla_rojo_cooling_cell(wx, wz, col_dia, seed + 613, groove, col_off);
                                double w_col = wg * w_bare * ss_s(sl, 0.62, 0.96);
                                double w_col_oat = std::max(w_rescue, 0.65 * ss_s(ich, 0.60, 0.70) * w_amp_ok);
                                double shoulder = ss_s(meso_b, 0.02 * dx_m, 0.22 * dx_m);
                                delta += w_col * w_col_oat * ((-0.09 * col_dia * groove) + (0.12 * col_dia * shoulder * col_off));
                            }
                        }
                        if (wgr > 0.05 && w_amp_ok > 1e-3) {
                            double cd1 = ss_s(prom_b, 0.02 * dx_m, 0.45 * dx_m) * ss_s(sl, 0.22, 0.46) * (1.0 - ss_s(sl, 1.15, 1.60));
                            if (cd1 > 1e-3) {
                                double dw = 4.2 * vnoise2(wx / 85.0, wz / 85.0, seed + 709) + 2.1 * vnoise2(wx / 36.0, wz / 36.0, seed + 713);
                                double sc = (0.76 * h_broad[k] + 0.24 * h_mid[k] + dw) / 5.2;
                                double f_sh = sc - std::floor(sc);
                                double fm = ss_s(vnoise2(wx / 62.0, wz / 62.0, seed + 719), 0.14, 0.55);
                                double sa = (dx_m >= 5.0) ? 0.68 : ((dx_m >= 1.2) ? 0.32 : 0.08);
                                delta += wgr * w_bare * cd1 * fm * w_amp_ok * sa * std::sin(2.0 * PI * f_sh - 0.48 * std::sin(2.0 * PI * f_sh));
                            }
                            double cd2 = ss_s(prom_b, -0.04 * dx_m, 0.32 * dx_m) * ss_s(sl, 0.18, 0.42) * (1.0 - ss_s(sl, 1.15, 1.60));
                            if (cd2 > 1e-3) {
                                double sh_t = (dx_m >= 5.0) ? 7.2 : ((dx_m >= 1.2) ? 2.4 : 0.80);
                                double sc = (0.45 * h_mid[k] + 0.55 * hc + 2.2 * vnoise2(wx / 130.0, wz / 130.0, seed + 709)) / sh_t;
                                double f_sh = sc - std::floor(sc);
                                double fm = ss_s(vnoise2(wx / 80.0, wz / 80.0, seed + 719), -0.02, 0.38);
                                delta += wgr * w_bare * cd2 * fm * w_rescue * (0.17 * sh_t * std::sin(2.0 * PI * f_sh - 0.45 * std::sin(2.0 * PI * f_sh)));
                            }
                        }
                    }
                    h_tmp[k] = hc + delta;
                }
            }
        });
        std::memcpy(h_io, h_tmp.data(), N * sizeof(double));
    }

    // ---- 3) Slickrock Parallel Fracture Fins & Chinese Fenglin Tower Karst ----
    if (has_slick && w_slick && w_karst) {
        const bool atten_local_steep = (has_slick == 2);
        const double inv_dx = 1.0 / dx_m;
        const double oat_ref = (dx_m >= 5.0) ? 0.16 : ((dx_m >= 1.2) ? 0.065 : 0.020);
        bool any_karst = false;
        for (size_t i = 0; i < N; i += 7) if (w_karst[i] > 1e-4) { any_karst = true; break; }

        std::vector<double> h_wash_ref(N), h_crest_ref(any_karst ? N : 1), h_out(N);
        box_minmax_2d(h_broad.data(), h_wash_ref.data(), any_karst ? h_crest_ref.data() : nullptr, H, W, 5);

        std::vector<float> w_oat_s(N, 0.0f), q_cur(N, 0.0f), q_nxt(N, 0.0f), dn_sum(N, 0.0f);
        std::vector<uint8_t> active(N, 0);

        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                for (int j = 0; j < W; ++j) {
                    size_t k = size_t(r) * W + j;
                    double wk_l = w_karst[k];
                    double ws_l = w_slick[k];
                    if (atten_local_steep && ws_l > 0.0) {
                        ws_l *= (1.0 - ss_s(std::atan(double(sl_mid[k])) * (180.0 / PI), 22.0, 32.0));
                    }
                    double wt = std::min(1.0, ws_l + wk_l);
                    if (wt > 1e-4) {
                        active[k] = 1;
                        q_cur[k] = float(1.0 + 2.4 * std::max(double(concav_ct[k]) * inv_dx, 0.0));
                        double orr = double(oat_rms[k]);
                        double w_dis = std::max(
                            ss_s(double(incoh_hp[k]), 0.44, 0.58) * ss_s(orr, 0.38 * oat_ref, 1.15 * oat_ref),
                            ss_s(double(incoh[k]), 0.16, 0.34) * ss_s(orr, 0.45 * oat_ref, 1.25 * oat_ref)
                        );
                        w_oat_s[k] = float(w_dis);
                        double w_sheet = 1.0 - ss_s(double(sl_mid[k]), 0.38, 0.58);
                        double hc = h_io[k];
                        double h_cl = hc + (0.85 * w_sheet * w_dis * wt) * (h_mid[k] - hc);
                        double h_st = (wk_l > 0.25) ? (0.58 * h_s1[k] + 0.42 * h_mid[k]) : h_s1[k];
                        h_io[k] = h_cl + (0.76 * (1.0 - w_sheet) * w_dis * wt) * (h_st - h_cl);
                    }
                }
            }
        });

        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                for (int j = 0; j < W; ++j) {
                    size_t k = size_t(r) * W + j;
                    if (!active[k]) continue;
                    double hc = h_io[k], s = 0.0;
                    for (int d = 0; d < 8; ++d) {
                        int ii = r + dr8[d], jj = j + dc8[d];
                        if (ii >= 0 && ii < H && jj >= 0 && jj < W) {
                            double drop = (hc - h_io[size_t(ii) * W + jj]) / (dist8[d] * dx_m);
                            if (drop > 1e-4) s += (drop * std::sqrt(drop)) * w_iso8[d];
                        }
                    }
                    dn_sum[k] = float(s);
                }
            }
        });
        for (int sq = 0; sq < 2; ++sq) {
            const float* qs = (sq & 1) ? q_nxt.data() : q_cur.data();
            float* qd = (sq & 1) ? q_cur.data() : q_nxt.data();
            parallel_for(H, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    for (int j = 0; j < W; ++j) {
                        size_t k = size_t(r) * W + j;
                        if (!active[k]) { qd[k] = 0.0f; continue; }
                        double hc = h_io[k], inflow = double(qs[k]) * 0.25 + 0.75;
                        for (int d = 0; d < 8; ++d) {
                            int qi = r + dr8[d], qj = j + dc8[d];
                            if (qi >= 0 && qi < H && qj >= 0 && qj < W) {
                                size_t qk = size_t(qi) * W + qj;
                                if (h_io[qk] > hc && dn_sum[qk] > 1e-9f) {
                                    double drop = (h_io[qk] - hc) / (dist8[d] * dx_m);
                                    inflow += double(qs[qk]) * ((drop * std::sqrt(drop) * w_iso8[d]) / double(dn_sum[qk]));
                                }
                            }
                        }
                        qd[k] = float(inflow);
                    }
                }
            });
        }

        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                double wz = (double(iy_pad + r) + 0.5) * dx_m;
                int im1 = std::max(0, r - 1), ip1 = std::min(H - 1, r + 1);
                for (int j = 0; j < W; ++j) {
                    size_t k = size_t(r) * W + j;
                    if (!active[k]) { h_out[k] = h_io[k]; continue; }
                    int jm1 = std::max(0, j - 1), jp1 = std::min(W - 1, j + 1);
                    double wx = (double(ix_pad + j) + 0.5) * dx_m;
                    double sm = double(sl_mid[k]);
                    double hc = h_io[k], ws = w_slick[k], wk = w_karst[k];
                    if (atten_local_steep && ws > 0.0) {
                        ws *= (1.0 - ss_s(std::atan(sm) * (180.0 / PI), 22.0, 32.0));
                    }
                    double prom_w = std::max(0.0, hc - h_wash_ref[k]);
                    double upland = std::max(ss_s(prom_w, 0.22 * dx_m, 1.35 * dx_m), ss_s(sm, 0.075, 0.16) * ss_s(prom_w, 0.05 * dx_m, 0.45 * dx_m));
                    double w_rescue = double(w_oat_s[k]) * ss_s(double(incoh_hp[k]), 0.44, 0.58);
                    double delta = 0.0;

                    if (ws > 1e-3 && upland > 1e-3) {
                        double fin_hw = (dx_m >= 5.0) ? 8.2 : ((dx_m >= 1.2) ? 5.2 : 3.8);
                        double j_open = entrada_parallel_fins(wx, wz, 34.0, fin_hw, 0.15, seed + 809);
                        if (j_open > 0.02) {
                            double w_nc = 1.0 - ss_s(sm, 0.72, 1.05);
                            double fin_d = (dx_m >= 5.0) ? 4.20 : ((dx_m >= 1.2) ? 2.35 : 0.55);
                            delta -= ws * upland * w_nc * w_rescue * std::min(std::max(0.75 * prom_w, 0.45 * fin_d), fin_d) * j_open;
                        }
                    }

                    if (wk > 1e-3 && any_karst) {
                        double tower_rel = h_crest_ref[k] - h_wash_ref[k];
                        if (dx_m >= 5.0 && tower_rel > 34.0) {
                            double w_trel = ss_s(tower_rel, 34.0, 72.0);
                            double u_k = (h_s1[k] - h_wash_ref[k]) / std::max(tower_rel, 20.0);
                            double t_k = clampd((u_k - 0.05) / 0.84, 0.0, 1.0);
                            if (t_k > 0.0 && t_k < 1.0) {
                                double s_pi = std::sin(PI * t_k);
                                double du_t = -0.168 * std::sin(2.0 * PI * t_k) * (s_pi * s_pi);
                                double w_fl = ss_s(sm, 0.26, 0.46) * (1.0 - ss_s(sm, 1.55, 2.15));
                                delta += wk * w_trel * w_fl * tower_rel * du_t;
                            }
                            if (u_k < 0.12 && sm < 0.13) {
                                double w_pl = (1.0 - ss_s(u_k, 0.05, 0.12)) * (1.0 - ss_s(sm, 0.06, 0.13));
                                double h_pt = h_wash_ref[k] + 0.32 * (h_broad[k] - h_wash_ref[k]);
                                delta += wk * w_trel * w_pl * 0.58 * (h_pt - hc);
                            }
                        } else if (dx_m < 3.0 && sm > 0.72) {
                            double w_fk = ss_s(sm, 0.72, 1.05) * w_rescue;
                            if (w_fk > 1e-3) {
                                double fl_sp = (dx_m >= 1.2) ? 4.4 : 1.45;
                                double fl_ph = (wx * 0.81 + wz * 0.59 + 1.6 * vnoise2(wx / 22.0, wz / 22.0, seed + 861)) * (2.0 * PI / fl_sp);
                                double fl_rib = std::min(0.11, 0.065 * dx_m) * std::sin(fl_ph);
                                double bed_p = -std::min(0.08, 0.05 * dx_m) * ss_s(std::sin(2.0 * PI * h_mid[k] / 6.8), 0.65, 0.96);
                                delta += wk * w_fk * (fl_rib + bed_p);
                            }
                        }
                    }

                    double qv = double(q_cur[k]);
                    if (qv > 3.4 && (h_broad[k] - h_mid[k]) > 0.03 * dx_m && double(concav_ct[k]) > 0.02 * dx_m && sm < 0.30) {
                        double h_nb_min = std::min({h_io[size_t(im1) * W + j], h_io[size_t(ip1) * W + j], h_io[size_t(r) * W + jm1], h_io[size_t(r) * W + jp1]});
                        double h_nb_avg = 0.25 * (h_io[size_t(im1) * W + j] + h_io[size_t(ip1) * W + j] + h_io[size_t(r) * W + jm1] + h_io[size_t(r) * W + jp1]);
                        double wash_str = std::min(1.0, (qv - 3.4) / 4.5) * std::min(1.0, ws + wk) * double(w_oat_s[k]);
                        double cut_d = std::min(0.28 * dx_m, std::max(0.0, 0.55 * (hc - h_nb_min) + 0.08 * dx_m)) * wash_str;
                        delta += -cut_d + 0.38 * wash_str * (h_nb_avg - hc);
                    }
                    h_out[k] = hc + delta;
                }
            }
        });
        std::memcpy(h_io, h_out.data(), N * sizeof(double));
    }
}

}  // namespace yomi::rt::biome
