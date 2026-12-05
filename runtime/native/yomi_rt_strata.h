#pragma once
// Multithreaded C++17 4-Tier Sedimentary Strata, Sub-Cell VOF Peninsula Mesas, Monolith Cliffs,
// Bond-Max Concave Scree, Spur Benches & Walkable Cleavage/Rills (`runtime/native/yomi_rt_strata.h`).
// Bit-accurate C++17 port of `stage_f/strata_physics.py` (0.00 s cold startup, 0.00000000 m seam!).

#include "yomi_rt_common.h"

namespace yomi::rt::strata {

inline double ss_s(double x, double a, double b) {
    double t = (x - a) / (b - a);
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t * t * (3.0 - 2.0 * t);
}

inline double minmod_s(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return (std::abs(a) < std::abs(b)) ? a : b;
}

inline void gauss_1d_sep_2d(const double* a, const double* k, int k_len, int H, int W, double* out) {
    int rad = k_len / 2;
    std::vector<double> tmp(size_t(H) * W);
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            const double* srow = a + size_t(i) * W;
            double* trow = tmp.data() + size_t(i) * W;
            for (int j = 0; j < W; ++j) {
                double acc = 0.0;
                for (int d = -rad; d <= rad; ++d) {
                    acc += k[d + rad] * srow[clampi(j + d, 0, W - 1)];
                }
                trow[j] = acc;
            }
        }
    });
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            double* orow = out + size_t(i) * W;
            for (int j = 0; j < W; ++j) {
                double acc = 0.0;
                for (int d = -rad; d <= rad; ++d) {
                    acc += k[d + rad] * tmp[size_t(clampi(i + d, 0, H - 1)) * W + j];
                }
                orow[j] = acc;
            }
        }
    });
}

inline void gauss_3_sep_2d(
    const double* a0, const double* a1, const double* k, int k_len, int H, int W,
    double* o0, double* o1, double* o2
) {
    int rad = k_len / 2;
    size_t N = size_t(H) * W;
    std::vector<double> t0(N), t1(N), t2(N);
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            for (int j = 0; j < W; ++j) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                for (int d = -rad; d <= rad; ++d) {
                    int c = clampi(j + d, 0, W - 1);
                    double kv = k[d + rad];
                    double v1 = a1[size_t(i) * W + c];
                    s0 += kv * a0[size_t(i) * W + c];
                    s1 += kv * v1;
                    s2 += kv * v1 * v1;
                }
                size_t idx = size_t(i) * W + j;
                t0[idx] = s0; t1[idx] = s1; t2[idx] = s2;
            }
        }
    });
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            for (int j = 0; j < W; ++j) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                for (int d = -rad; d <= rad; ++d) {
                    int r = clampi(i + d, 0, H - 1);
                    double kv = k[d + rad];
                    size_t ridx = size_t(r) * W + j;
                    s0 += kv * t0[ridx];
                    s1 += kv * t1[ridx];
                    s2 += kv * t2[ridx];
                }
                size_t idx = size_t(i) * W + j;
                o0[idx] = s0; o1[idx] = s1; o2[idx] = s2;
            }
        }
    });
}

inline void max_filter_2d_sep(const double* a, int rad, int H, int W, double* out) {
    std::vector<double> tmp(size_t(H) * W);
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            for (int j = 0; j < W; ++j) {
                int c0 = std::max(0, j - rad), c1 = std::min(W - 1, j + rad);
                double mx = a[size_t(i) * W + c0];
                for (int c = c0 + 1; c <= c1; ++c) mx = std::max(mx, a[size_t(i) * W + c]);
                tmp[size_t(i) * W + j] = mx;
            }
        }
    });
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            int rr0 = std::max(0, i - rad), rr1 = std::min(H - 1, i + rad);
            for (int j = 0; j < W; ++j) {
                double mx = tmp[size_t(rr0) * W + j];
                for (int r = rr0 + 1; r <= rr1; ++r) mx = std::max(mx, tmp[size_t(r) * W + j]);
                out[size_t(i) * W + j] = mx;
            }
        }
    });
}

inline void disk_max_2d(const double* a, int rad, int H, int W, double* out) {
    size_t N = size_t(H) * W;
    std::vector<double> row_mx(size_t(rad + 1) * N);
    std::vector<int> chords(size_t(2 * rad + 1));
    for (int dr = -rad; dr <= rad; ++dr) chords[size_t(dr + rad)] = int(std::sqrt(double(rad * rad - dr * dr)));
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            for (int j = 0; j < W; ++j) {
                double mx = a[size_t(i) * W + j];
                row_mx[size_t(i) * W + j] = mx;
                for (int k = 1; k <= rad; ++k) {
                    mx = std::max({mx, a[size_t(i) * W + std::max(0, j - k)], a[size_t(i) * W + std::min(W - 1, j + k)]});
                    row_mx[size_t(k) * N + size_t(i) * W + j] = mx;
                }
            }
        }
    });
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            for (int j = 0; j < W; ++j) {
                double mx = row_mx[size_t(rad) * N + size_t(i) * W + j];
                for (int dr = -rad; dr <= rad; ++dr) {
                    int rr = clampi(i + dr, 0, H - 1);
                    int ch = chords[size_t(dr + rad)];
                    mx = std::max(mx, row_mx[size_t(ch) * N + size_t(rr) * W + j]);
                }
                out[size_t(i) * W + j] = mx;
            }
        }
    });
}

inline void laplace_2d(const double* a, int H, int W, double* out) {
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            int im = std::max(0, i - 1), ip = std::min(H - 1, i + 1);
            for (int j = 0; j < W; ++j) {
                int jm = std::max(0, j - 1), jp = std::min(W - 1, j + 1);
                out[size_t(i) * W + j] = a[size_t(im) * W + j] + a[size_t(ip) * W + j] + a[size_t(i) * W + jm] + a[size_t(i) * W + jp] - 4.0 * a[size_t(i) * W + j];
            }
        }
    });
}

inline void bilerp_2_240(
    const double* f0, const double* f1, int H2, int W2,
    double ox_m, double oz_m, double dx_m, int gx0, int gz0, int H, int W,
    double* o0, double* o1
) {
    const double inv240 = 1.0 / 240.0, inv6 = 1.0 / 6.0;
    std::vector<int> cx_arr(size_t(W) * 4u);
    std::vector<double> bx_arr(size_t(W) * 4u);
    for (int j = 0; j < W; ++j) {
        double ux = (ox_m + (double(j) + 0.5) * dx_m) * inv240 - double(gx0) - 0.5;
        int ix = int(std::floor(ux));
        double tx = ux - double(ix), tx2 = tx * tx, tx3 = tx2 * tx;
        bx_arr[size_t(j) * 4 + 0] = ((1.0 - tx) * (1.0 - tx) * (1.0 - tx)) * inv6;
        bx_arr[size_t(j) * 4 + 1] = (3.0 * tx3 - 6.0 * tx2 + 4.0) * inv6;
        bx_arr[size_t(j) * 4 + 2] = (-3.0 * tx3 + 3.0 * tx2 + 3.0 * tx + 1.0) * inv6;
        bx_arr[size_t(j) * 4 + 3] = tx3 * inv6;
        for (int m = 0; m < 4; ++m) cx_arr[size_t(j) * 4 + m] = clampi(ix - 1 + m, 0, W2 - 1);
    }
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            double uz = (oz_m + (double(i) + 0.5) * dx_m) * inv240 - double(gz0) - 0.5;
            int iz = int(std::floor(uz));
            double tz = uz - double(iz), tz2 = tz * tz, tz3 = tz2 * tz;
            double bz[4] = {
                ((1.0 - tz) * (1.0 - tz) * (1.0 - tz)) * inv6,
                (3.0 * tz3 - 6.0 * tz2 + 4.0) * inv6,
                (-3.0 * tz3 + 3.0 * tz2 + 3.0 * tz + 1.0) * inv6,
                tz3 * inv6
            };
            int rz[4] = {clampi(iz - 1, 0, H2 - 1), clampi(iz, 0, H2 - 1), clampi(iz + 1, 0, H2 - 1), clampi(iz + 2, 0, H2 - 1)};
            for (int j = 0; j < W; ++j) {
                const double* bx = bx_arr.data() + size_t(j) * 4;
                const int* cx = cx_arr.data() + size_t(j) * 4;
                double s0 = 0.0, s1 = 0.0;
                for (int r = 0; r < 4; ++r) {
                    const double* r0p = f0 + size_t(rz[r]) * W2;
                    const double* r1p = f1 + size_t(rz[r]) * W2;
                    s0 += bz[r] * (bx[0] * r0p[cx[0]] + bx[1] * r0p[cx[1]] + bx[2] * r0p[cx[2]] + bx[3] * r0p[cx[3]]);
                    s1 += bz[r] * (bx[0] * r1p[cx[0]] + bx[1] * r1p[cx[1]] + bx[2] * r1p[cx[2]] + bx[3] * r1p[cx[3]]);
                }
                o0[size_t(i) * W + j] = s0;
                o1[size_t(i) * W + j] = s1;
            }
        }
    });
}

inline void bilerp_6_240(
    const double* f0, const double* f1, const double* f_wbr, const double* f_th,
    const double* f_zcap, const double* f_dcap, const double* f_ref,
    int H2, int W2, double ox_m, double oz_m, double dx_m, int gx0, int gz0, int H, int W,
    double* o0, double* o1, double* owb, double* oth, double* ozc, double* odc
) {
    const double inv240 = 1.0 / 240.0, inv6 = 1.0 / 6.0, inv_2s2 = 1.0 / (2.0 * 26.0 * 26.0);
    std::vector<int> cx_arr(size_t(W) * 4u);
    std::vector<double> bx_arr(size_t(W) * 4u);
    for (int j = 0; j < W; ++j) {
        double ux = (ox_m + (double(j) + 0.5) * dx_m) * inv240 - double(gx0) - 0.5;
        int ix = int(std::floor(ux));
        double tx = ux - double(ix), tx2 = tx * tx, tx3 = tx2 * tx;
        bx_arr[size_t(j) * 4 + 0] = ((1.0 - tx) * (1.0 - tx) * (1.0 - tx)) * inv6;
        bx_arr[size_t(j) * 4 + 1] = (3.0 * tx3 - 6.0 * tx2 + 4.0) * inv6;
        bx_arr[size_t(j) * 4 + 2] = (-3.0 * tx3 + 3.0 * tx2 + 3.0 * tx + 1.0) * inv6;
        bx_arr[size_t(j) * 4 + 3] = tx3 * inv6;
        for (int m = 0; m < 4; ++m) cx_arr[size_t(j) * 4 + m] = clampi(ix - 1 + m, 0, W2 - 1);
    }
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            double uz = (oz_m + (double(i) + 0.5) * dx_m) * inv240 - double(gz0) - 0.5;
            int iz = int(std::floor(uz));
            double tz = uz - double(iz), tz2 = tz * tz, tz3 = tz2 * tz;
            double bz[4] = {
                ((1.0 - tz) * (1.0 - tz) * (1.0 - tz)) * inv6,
                (3.0 * tz3 - 6.0 * tz2 + 4.0) * inv6,
                (-3.0 * tz3 + 3.0 * tz2 + 3.0 * tz + 1.0) * inv6,
                tz3 * inv6
            };
            int rz[4] = {clampi(iz - 1, 0, H2 - 1), clampi(iz, 0, H2 - 1), clampi(iz + 1, 0, H2 - 1), clampi(iz + 2, 0, H2 - 1)};
            for (int j = 0; j < W; ++j) {
                const double* bx = bx_arr.data() + size_t(j) * 4;
                const int* cx = cx_arr.data() + size_t(j) * 4;
                double s0 = 0.0, s1 = 0.0, swb = 0.0, sth = 0.0, sz_uni = 0.0, sdc = 0.0, zref = 0.0;
                for (int r = 0; r < 4; ++r) {
                    size_t row = size_t(rz[r]) * W2;
                    for (int c = 0; c < 4; ++c) {
                        double w = bz[r] * bx[c];
                        size_t idx = row + size_t(cx[c]);
                        s0 += w * f0[idx]; s1 += w * f1[idx]; swb += w * f_wbr[idx]; sth += w * f_th[idx];
                        sz_uni += w * f_zcap[idx]; sdc += w * f_dcap[idx]; zref += w * f_ref[idx];
                    }
                }
                double wb_c = clampd(swb, 0.0, 1.0);
                double sz = sz_uni;
                if (wb_c > 1e-4) {
                    double num_b = 0.0, den_b = 0.0;
                    for (int r = 0; r < 4; ++r) {
                        size_t row = size_t(rz[r]) * W2;
                        for (int c = 0; c < 4; ++c) {
                            double zv = f_zcap[row + size_t(cx[c])];
                            double dz = zv - zref;
                            double u = dz * dz * inv_2s2;
                            double rw = 1.0 / (1.0 + u + 0.5 * u * u + 0.166667 * u * u * u);
                            double w = bz[r] * bx[c] * rw;
                            num_b += w * zv; den_b += w;
                        }
                    }
                    double sz_bilat = num_b / std::max(den_b, 1e-12);
                    sz = sz_uni + wb_c * (sz_bilat - sz_uni);
                }
                size_t k = size_t(i) * W + j;
                o0[k] = s0; o1[k] = s1; owb[k] = wb_c;
                oth[k] = clampd(sth, 0.0, 0.90);
                ozc[k] = sz; odc[k] = sdc;
            }
        }
    });
}

inline void bilerp_geo_5(
    const double* r0_g, const double* r1_g, const double* r2_g, const double* pl_g, const double* dp_g,
    int Wg, const int64_t* lz, const int64_t* lx, const double* fz_1d, const double* fx_1d, int H, int W,
    double* wr0, double* wr1, double* wr2, double* w_geo, double* w_plat, double* tan_dip
) {
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            size_t iz = size_t(lz[i]);
            double fz = fz_1d[i], omfz = 1.0 - fz;
            for (int j = 0; j < W; ++j) {
                size_t ix = size_t(lx[j]);
                double fx = fx_1d[j];
                double w00 = omfz * (1.0 - fx), w01 = omfz * fx, w10 = fz * (1.0 - fx), w11 = fz * fx;
                size_t a = iz * Wg + ix, b = iz * Wg + ix + 1, c = (iz + 1) * Wg + ix, d = (iz + 1) * Wg + ix + 1;
                double v0 = w00 * r0_g[a] + w01 * r0_g[b] + w10 * r0_g[c] + w11 * r0_g[d];
                double v1 = w00 * r1_g[a] + w01 * r1_g[b] + w10 * r1_g[c] + w11 * r1_g[d];
                double v2 = w00 * r2_g[a] + w01 * r2_g[b] + w10 * r2_g[c] + w11 * r2_g[d];
                double vp = w00 * pl_g[a] + w01 * pl_g[b] + w10 * pl_g[c] + w11 * pl_g[d];
                double vd = w00 * dp_g[a] + w01 * dp_g[b] + w10 * dp_g[c] + w11 * dp_g[d];
                double wraw = v0 + v1 + v2;
                size_t k = size_t(i) * W + j;
                wr0[k] = v0; wr1[k] = v1; wr2[k] = v2;
                w_geo[k] = ss_s(wraw, 0.25, 0.75);
                w_plat[k] = ss_s(vp, 0.25, 0.75);
                tan_dip[k] = (wraw > 1e-6) ? (vd / wraw) : 0.0;
            }
        }
    });
}

inline void promontory_seed_240(const double* s, const double* smin9, const double* rel9, int H, int W, double* w_seed) {
    const double inv_2dx = 1.0 / 480.0, inv_2diag = 1.0 / (480.0 * 1.4142135623730951), rad2deg = 180.0 / PI;
    std::fill(w_seed, w_seed + size_t(H) * W, 0.0);
    for (int r = 0; r < H; ++r) {
        int rm = std::max(0, r - 1), rp = std::min(H - 1, r + 1);
        for (int c = 0; c < W; ++c) {
            int cm = std::max(0, c - 1), cp = std::min(W - 1, c + 1);
            size_t k = size_t(r) * W + c;
            double sc = s[k];
            double perch = ss_s(sc - smin9[k], 72.0, 130.0) * ss_s(rel9[k], 135.0, 225.0);
            if (perch <= 1e-5) continue;
            double gx = (s[size_t(r) * W + cp] - s[size_t(r) * W + cm]) * inv_2dx;
            double gy = (s[size_t(rp) * W + c] - s[size_t(rm) * W + c]) * inv_2dx;
            double w_2d = 1.0 - ss_s(std::atan(std::hypot(gx, gy)) * rad2deg, 2.5, 6.8);

            double w_prom = 0.0;
            const double axes[4][3] = {
                {std::abs(s[size_t(rp) * W + c] - s[size_t(rm) * W + c]) * inv_2dx, sc - s[size_t(r) * W + cm], sc - s[size_t(r) * W + cp]},
                {std::abs(s[size_t(r) * W + cp] - s[size_t(r) * W + cm]) * inv_2dx, sc - s[size_t(rm) * W + c], sc - s[size_t(rp) * W + c]},
                {std::abs(s[size_t(rp) * W + cp] - s[size_t(rm) * W + cm]) * inv_2diag, sc - s[size_t(rm) * W + cp], sc - s[size_t(rp) * W + cm]},
                {std::abs(s[size_t(rp) * W + cm] - s[size_t(rm) * W + cp]) * inv_2diag, sc - s[size_t(rm) * W + cm], sc - s[size_t(rp) * W + cp]},
            };
            for (int a = 0; a < 4; ++a) {
                double md = std::min(axes[a][1], axes[a][2]);
                if (md > 18.0) {
                    double wp_ax = (1.0 - ss_s(std::atan(axes[a][0]) * rad2deg, 2.8, 6.5)) * ss_s(md, 18.0, 42.0);
                    w_prom = std::max(w_prom, wp_ax);
                }
            }
            w_prom *= ss_s((sc - smin9[k]) / rel9[k], 0.64, 0.80) * (1.0 - ss_s((smin9[k] + rel9[k]) - sc, 95.0, 145.0));
            w_seed[k] = std::max(w_2d, w_prom) * perch;
        }
    }
}

inline void bilateral_caprock_240_cpp(
    const double* s, const double* w_seed, const double* s_ref, const double* smax3, const double* smax5,
    const double* smin9, const double* rel9, int H, int W, double* z_out, double* den_out
) {
    const int R = 7;
    const double inv_sx2 = 1.0 / (2.0 * 3.0 * 3.0);
    const double inv_sz2 = 1.0 / (2.0 * 36.0 * 36.0);
    const double inv_sz2_p = 1.0 / (2.0 * 52.0 * 52.0);
    const double eps = 2.5e-3;
    parallel_for(H, [&](int row0, int row1, int) {
        for (int r = row0; r < row1; ++r) {
            int r0 = std::max(0, r - R), r1 = std::min(H - 1, r + R);
            for (int c = 0; c < W; ++c) {
                size_t k = size_t(r) * W + c;
                double sr3 = s_ref[k], sr5 = smax5[k];
                double num3 = 0.0, den3 = 0.0, num5 = 0.0, den5 = 0.0;
                int c0 = std::max(0, c - R), c1 = std::min(W - 1, c + R);
                for (int rr = r0; rr <= r1; ++rr) {
                    int dy = rr - r, dy2 = dy * dy;
                    for (int cc = c0; cc <= c1; ++cc) {
                        double ws_nb = w_seed[size_t(rr) * W + cc];
                        if (ws_nb <= 1e-5) continue;
                        int d2 = dy2 + (cc - c) * (cc - c);
                        if (d2 > R * R) continue;
                        double s_nb = s[size_t(rr) * W + cc];
                        double w_sp = ws_nb * std::exp(-double(d2) * inv_sx2);
                        double dz3 = s_nb - sr3;
                        double w3 = w_sp * std::exp(-(dz3 * dz3) * inv_sz2);
                        num3 += w3 * s_nb; den3 += w3;
                        double dz5 = s_nb - sr5;
                        double w5 = w_sp * std::exp(-(dz5 * dz5) * inv_sz2_p);
                        num5 += w5 * s_nb; den5 += w5;
                    }
                }
                double z3 = (num3 + eps * smax3[k]) / (den3 + eps);
                double z5 = (num5 + eps * sr5) / (den5 + eps);
                double w_dil = 1.0 - ss_s((s[k] - smin9[k]) / rel9[k], 0.44, 0.60);
                double w_tip = (1.0 - ss_s(den3, 0.015, 0.085)) * w_dil * ss_s(den5, 0.025, 0.12);
                z_out[k] = z3 + w_tip * (z5 - z3);
                den_out[k] = std::max(den3, 0.80 * den5 * w_tip);
            }
        }
    });
}

inline void tukey_240_cpp(double* h_io, int H, int W, int n_iter, double delta0) {
    std::vector<double> nxt(h_io, h_io + size_t(H) * W);
    double inv_d2 = 1.0 / (delta0 * delta0);
    static const int dr4[4] = {-1, 1, 0, 0}, dc4[4] = {0, 0, -1, 1};
    for (int it = 0; it < n_iter; ++it) {
        double* cur = (it & 1) ? nxt.data() : h_io;
        double* dst = (it & 1) ? h_io : nxt.data();
        for (int r = 1; r < H - 1; ++r) {
            for (int c = 1; c < W - 1; ++c) {
                double hc = cur[size_t(r) * W + c];
                double num = 0.0, den = 1.0;
                for (int d = 0; d < 4; ++d) {
                    double dv = cur[size_t(r + dr4[d]) * W + (c + dc4[d])] - hc;
                    double q = dv * dv * inv_d2;
                    if (q < 1.0) { double psi = 0.40 * (1.0 - q) * (1.0 - q); num += psi * dv; den += psi; }
                }
                dst[size_t(r) * W + c] = hc + num / den;
            }
        }
    }
    if (n_iter & 1) std::memcpy(h_io, nxt.data(), size_t(H) * W * sizeof(double));
}

inline void vof_bridge_240_cpp(
    const double* s, const double* z_cap, const double* smin9, const double* den, const double* smax5,
    int H, int W, double* w_br, double* th
) {
    std::fill(w_br, w_br + size_t(H) * W, 0.0);
    std::fill(th, th + size_t(H) * W, 0.0);
    for (int r = 0; r < H; ++r) {
        int rm2 = std::max(0, r - 2), rp2 = std::min(H - 1, r + 2);
        for (int c = 0; c < W; ++c) {
            size_t k = size_t(r) * W + c;
            double zc = z_cap[k], sm9 = smin9[k];
            double w_tier_hi = ss_s(zc - sm9, 205.0, 275.0) * ss_s(den[k], 0.05, 0.20);
            if (w_tier_hi <= 1e-5) continue;
            int cm2 = std::max(0, c - 2), cp2 = std::min(W - 1, c + 2);
            double s_loc = smax5[k];
            if (s_loc < zc - 150.0) continue;
            const int coords[4][4] = {{rp2, c, rm2, c}, {r, cp2, r, cm2}, {rp2, cp2, rm2, cm2}, {rp2, cm2, rm2, cp2}};
            double best = 0.0, z_bot_best = sm9;
            for (int a = 0; a < 4; ++a) {
                double sa = s[size_t(coords[a][0]) * W + coords[a][1]];
                double sb = s[size_t(coords[a][2]) * W + coords[a][3]];
                double drop_both = zc - std::max(sa, sb);
                if (drop_both > 85.0) {
                    double w_ax = ss_s(drop_both, 85.0, 135.0);
                    if (w_ax > best) { best = w_ax; z_bot_best = 0.5 * (sa + sb); }
                }
            }
            if (best > 1e-5) {
                w_br[k] = best * w_tier_hi;
                double denom = std::max(zc - z_bot_best, 90.0);
                double s_eff = 0.52 * s[k] + 0.48 * s_loc;
                th[k] = clampd((s_eff - z_bot_best) / denom, 0.0, 0.88);
            }
        }
    }
}

inline void tukey_tabletop_cpp(double* h_io, const double* mask_top, int H, int W, int n_iter, double delta0) {
    std::vector<double> nxt(h_io, h_io + size_t(H) * W);
    double inv_d2 = 1.0 / (delta0 * delta0);
    static const int dr4[4] = {-1, 1, 0, 0}, dc4[4] = {0, 0, -1, 1};
    for (int it = 0; it < n_iter; ++it) {
        double* cur = (it & 1) ? nxt.data() : h_io;
        double* dst = (it & 1) ? h_io : nxt.data();
        parallel_for(H - 2, [&](int r0, int r1, int) {
            for (int r = 1 + r0; r < 1 + r1; ++r) {
                for (int c = 1; c < W - 1; ++c) {
                    size_t k = size_t(r) * W + c;
                    double wt = mask_top[k];
                    if (wt <= 1e-4) { dst[k] = cur[k]; continue; }
                    double hc = cur[k], num = 0.0, den = 1.0;
                    for (int d = 0; d < 4; ++d) {
                        double dv = cur[size_t(r + dr4[d]) * W + (c + dc4[d])] - hc;
                        double q = dv * dv * inv_d2;
                        if (q < 1.0) { double psi = 0.44 * (1.0 - q) * (1.0 - q); num += psi * dv; den += psi; }
                    }
                    dst[k] = hc + wt * (num / den);
                }
            }
        });
    }
    if (n_iter & 1) std::memcpy(h_io, nxt.data(), size_t(H) * W * sizeof(double));
}

inline void vof_blend_u_cpp(
    const double* h_pt, const double* h_dmax, const double* u_env, const double* z_cap,
    const double* w_br, const double* theta, const double* mu_w, const double* m2_w,
    int H, int W, int blade_step, double* u_out, double* w_vof_col
) {
    int diag_step = std::max(1, int(std::llround(double(blade_step) * 0.70710678)));
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            int rm = std::max(0, i - blade_step), rp = std::min(H - 1, i + blade_step);
            int rdm = std::max(0, i - diag_step), rdp = std::min(H - 1, i + diag_step);
            for (int j = 0; j < W; ++j) {
                size_t k = size_t(i) * W + j;
                double wb = w_br[k], th = theta[k], ue = u_env[k];
                if (wb <= 1e-3 || th <= 0.10) { u_out[k] = ue; w_vof_col[k] = 0.0; continue; }
                double hp = h_pt[k], zc = z_cap[k];
                double wb_eff = wb * ss_s(hp - (zc - 102.0), 0.0, 20.0);
                if (wb_eff <= 1e-3) { u_out[k] = ue; w_vof_col[k] = 0.0; continue; }
                double mu = mu_w[k];
                double sig = std::sqrt(std::max(m2_w[k] - mu * mu, 64.0));
                double z_std = (hp - mu) / sig;
                double r_q = (z_std > 8.0) ? 1.0 : ((z_std < -8.0) ? 0.0 : (1.0 / (1.0 + std::exp(-1.702 * z_std))));
                double r_crit = 1.0 - std::min(0.84, 1.22 * th);
                double u_vof = 0.45 + (r_q - r_crit) / 0.25;
                double u_crest = 0.76 - (h_dmax[k] - hp) / 42.0;

                int cm = std::max(0, j - blade_step), cp = std::min(W - 1, j + blade_step);
                int cdm = std::max(0, j - diag_step), cdp = std::min(W - 1, j + diag_step);
                double m0 = std::min(hp - h_pt[size_t(rm) * W + j], hp - h_pt[size_t(rp) * W + j]);
                double m1 = std::min(hp - h_pt[size_t(i) * W + cm], hp - h_pt[size_t(i) * W + cp]);
                double m2 = std::min(hp - h_pt[size_t(rdm) * W + cdm], hp - h_pt[size_t(rdp) * W + cdp]);
                double m3 = std::min(hp - h_pt[size_t(rdm) * W + cdp], hp - h_pt[size_t(rdp) * W + cdm]);
                double best_drop = std::max({m0, m1, m2, m3});
                double u_blade = (best_drop > 16.0) ? (0.76 * ss_s(best_drop, 16.0, 40.0)) : 0.0;

                double u_target = std::max({ue, u_vof, u_crest, u_blade});
                u_out[k] = ue + wb_eff * (u_target - ue);
                w_vof_col[k] = wb_eff * ss_s(u_out[k], 0.33, 0.43);
            }
        }
    });
}

inline void bond_max_scree_cpp(
    double* h_io, const double* s_crit, const double* gate, const double* w_not_gully,
    int H, int W, double dx, int n_steps, double lam
) {
    std::vector<double> nxt(h_io, h_io + size_t(H) * W);
    const double diag = dx * 1.4142135623730951;
    static const int dr8[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    static const int dc8[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    const double wb8[8] = {0.20, 0.20, 0.20, 0.20, 0.05, 0.05, 0.05, 0.05};
    const double d8[8] = {dx, dx, dx, dx, diag, diag, diag, diag};

    for (int st = 0; st < n_steps; ++st) {
        const double* cur = (st & 1) ? nxt.data() : h_io;
        double* dst = (st & 1) ? h_io : nxt.data();
        parallel_for(H - 2, [&](int r0, int r1, int) {
            for (int r = 1 + r0; r < 1 + r1; ++r) {
                for (int c = 1; c < W - 1; ++c) {
                    size_t k = size_t(r) * W + c;
                    double ga = gate[k];
                    if (ga <= 1e-5) { dst[k] = cur[k]; continue; }
                    double ha = cur[k], sca = s_crit[k], acc = 0.0;
                    for (int d = 0; d < 8; ++d) {
                        size_t nk = size_t(r + dr8[d]) * W + (c + dc8[d]);
                        double hb = cur[nk];
                        double gb = 0.5 * (ga + gate[nk]);
                        double sc = std::max(sca, s_crit[nk]);
                        double diff = hb - ha;
                        double ad = std::abs(diff), thr = sc * d8[d];
                        if (ad > thr) acc += wb8[d] * gb * ((diff > 0.0) ? (ad - thr) : -(ad - thr));
                    }
                    double dh = lam * acc;
                    if (dh > 0.0) dh *= w_not_gully[k];
                    dst[k] = ha + dh;
                }
            }
        });
    }
    if (n_steps & 1) std::memcpy(h_io, nxt.data(), size_t(H) * W * sizeof(double));
}

// ---- 30 m SSPRK2 ENO2 Scarp Retreat ----
inline void run_strata_30m_ssprk2_cpp(
    double* h_io,
    const double* w_can30, const double* g_rel, const double* lap_macro, const double* w_cap_protect, const double* tan_dip,
    const double* wr0, const double* wr1, const double* wr2,
    const double* lut0, const double* lut1, const double* lut2, int n_lut,
    double cyc0, double cyc1, double cyc2,
    int H, int W, double ox_m, double oz_m, double orig_x_m, double orig_z_m,
    double retreat_m, double min_sl_deg, double full_sl_deg, double cap_lo_deg, double cap_hi_deg,
    double shock_lap_thr, double shock_diff_ratio, int n_steps
) {
    const size_t N = size_t(H) * W;
    std::vector<double> datum(N), gate(N);
    double max_gate = 0.0;
    for (int i = 0; i < H; ++i) {
        double yy = oz_m + (double(i) + 0.5) * 30.0 - orig_z_m;
        double cy1500 = std::cos(yy / 1500.0), cy530 = 0.7 * std::cos(yy / 530.0);
        for (int j = 0; j < W; ++j) {
            size_t k = size_t(i) * W + j;
            double xx = ox_m + (double(j) + 0.5) * 30.0 - orig_x_m;
            datum[k] = 8.0 * std::sin(xx / 1500.0) * cy1500 + tan_dip[k] * 0.25 * (xx * 0.001 + yy * 0.001);
            double wc = w_can30[k] * g_rel[k] * (1.0 - w_cap_protect[k]);
            if (wc <= 1e-6) { gate[k] = 0.0; }
            else {
                double g_gul = 1.0 - 0.72 * ss_s(-lap_macro[k], 4.0, 20.0);
                double g_lat = 0.78 + 0.22 * (0.6 * std::sin(xx / 410.0 + cy530) + 0.4 * std::cos((0.8 * xx - 0.6 * yy) / 290.0 + 1.3));
                gate[k] = wc * g_gul * g_lat;
                if (gate[k] > max_gate) max_gate = gate[k];
            }
        }
    }
    if (max_gate <= 1e-5) return;

    const double dx = 30.0, inv_dx = 1.0 / 30.0, inv_dx2 = inv_dx * inv_dx;
    const double min_sl_tan = std::tan(min_sl_deg * PI / 180.0), full_sl_tan = std::tan(full_sl_deg * PI / 180.0);
    const double cap_lo_tan = std::tan(cap_lo_deg * PI / 180.0), cap_hi_tan = std::tan(cap_hi_deg * PI / 180.0);
    const double inv_sl_span = 1.0 / std::max(full_sl_tan - min_sl_tan, 1e-6);
    const double inv_cap_span = 1.0 / std::max(cap_hi_tan - cap_lo_tan, 1e-6);
    const double ic0 = 1.0 / cyc0, ic1 = 1.0 / cyc1, ic2 = 1.0 / cyc2;

    double vmax = 0.25;
    for (int q = 0; q < n_lut; ++q) vmax = std::max({vmax, std::abs(lut0[q]), std::abs(lut1[q]), std::abs(lut2[q])});
    const double shock_diff = shock_diff_ratio * vmax * dx;
    const double dt = retreat_m / double(n_steps);

    std::vector<double> h1(N), k1(N), k2(N);
    auto eval_rhs = [&](const double* h_cur, double* rhs) {
        parallel_for(H, [&](int r0, int r1, int) {
            for (int i = r0; i < r1; ++i) {
                int im2 = std::max(0, i - 2), im1 = std::max(0, i - 1), ip1 = std::min(H - 1, i + 1), ip2 = std::min(H - 1, i + 2);
                for (int j = 0; j < W; ++j) {
                    size_t k = size_t(i) * W + j;
                    double g = gate[k];
                    if (g <= 1e-5) { rhs[k] = 0.0; continue; }
                    double r_0 = wr0[k], r_1 = wr1[k], r_2 = wr2[k], wsum = r_0 + r_1 + r_2;
                    double v = 0.0;
                    if (wsum > 1e-6) {
                        double s = h_cur[k] + datum[k];
                        auto samp_lut = [&](const double* lt, double ic) {
                            double u = s * ic; u -= std::floor(u);
                            double pos = u * double(n_lut);
                            int i0 = int(pos) % n_lut;
                            double f = pos - std::floor(pos);
                            return lt[i0] * (1.0 - f) + lt[(i0 + 1) % n_lut] * f;
                        };
                        if (r_0 > 1e-6) v += r_0 * samp_lut(lut0, ic0);
                        if (r_1 > 1e-6) v += r_1 * samp_lut(lut1, ic1);
                        if (r_2 > 1e-6) v += r_2 * samp_lut(lut2, ic2);
                        v /= wsum;
                    }
                    int jm2 = std::max(0, j - 2), jm1 = std::max(0, j - 1), jp1 = std::min(W - 1, j + 1), jp2 = std::min(W - 1, j + 2);
                    double hc = h_cur[k];
                    double sl_c = std::hypot(0.5 * (h_cur[size_t(i) * W + jp1] - h_cur[size_t(i) * W + jm1]) * inv_dx,
                                             0.5 * (h_cur[size_t(ip1) * W + j] - h_cur[size_t(im1) * W + j]) * inv_dx);
                    double sl_hi = std::hypot(std::max(std::abs(hc - h_cur[size_t(i) * W + jm1]), std::abs(h_cur[size_t(i) * W + jp1] - hc)) * inv_dx,
                                              std::max(std::abs(hc - h_cur[size_t(im1) * W + j]), std::abs(h_cur[size_t(ip1) * W + j] - hc)) * inv_dx);
                    double adv = 0.0;
                    if (v != 0.0 && sl_c > min_sl_tan && sl_hi < cap_hi_tan) {
                        double t = (sl_c - min_sl_tan) * inv_sl_span;
                        double g_sl = (t >= 1.0) ? 1.0 : (t * t * (3.0 - 2.0 * t));
                        if (sl_hi > cap_lo_tan) {
                            double tc = (sl_hi - cap_lo_tan) * inv_cap_span;
                            g_sl *= (1.0 - tc * tc * (3.0 - 2.0 * tc));
                        }
                        if (g_sl > 0.0) {
                            double d2_x0 = h_cur[size_t(i) * W + jp1] - 2.0 * hc + h_cur[size_t(i) * W + jm1];
                            double d2_xm = hc - 2.0 * h_cur[size_t(i) * W + jm1] + h_cur[size_t(i) * W + jm2];
                            double d2_xp = h_cur[size_t(i) * W + jp2] - 2.0 * h_cur[size_t(i) * W + jp1] + hc;
                            double dxm = ((hc - h_cur[size_t(i) * W + jm1]) + 0.5 * minmod_s(d2_xm, d2_x0)) * inv_dx;
                            double dxp = ((h_cur[size_t(i) * W + jp1] - hc) - 0.5 * minmod_s(d2_x0, d2_xp)) * inv_dx;

                            double d2_y0 = h_cur[size_t(ip1) * W + j] - 2.0 * hc + h_cur[size_t(im1) * W + j];
                            double d2_ym = hc - 2.0 * h_cur[size_t(im1) * W + j] + h_cur[size_t(im2) * W + j];
                            double d2_yp = h_cur[size_t(ip2) * W + j] - 2.0 * h_cur[size_t(ip1) * W + j] + hc;
                            double dym = ((hc - h_cur[size_t(im1) * W + j]) + 0.5 * minmod_s(d2_ym, d2_y0)) * inv_dx;
                            double dyp = ((h_cur[size_t(ip1) * W + j] - hc) - 0.5 * minmod_s(d2_y0, d2_yp)) * inv_dx;

                            double a = (v > 0.0) ? std::max(dxm, 0.0) : std::min(dxm, 0.0);
                            double b = (v > 0.0) ? std::min(dxp, 0.0) : std::max(dxp, 0.0);
                            double c = (v > 0.0) ? std::max(dym, 0.0) : std::min(dym, 0.0);
                            double d = (v > 0.0) ? std::min(dyp, 0.0) : std::max(dyp, 0.0);
                            adv = v * g_sl * std::sqrt(a * a + b * b + c * c + d * d);
                        }
                    }
                    double lap = (h_cur[size_t(i) * W + jm1] + h_cur[size_t(i) * W + jp1] + h_cur[size_t(im1) * W + j] + h_cur[size_t(ip1) * W + j] - 4.0 * hc) * inv_dx2;
                    double alap = std::abs(lap);
                    double d_eff = (alap > shock_lap_thr) ? (shock_diff * std::pow(std::min((alap - shock_lap_thr) / shock_lap_thr, 1.0), 2.0)) : 0.0;
                    rhs[k] = g * (adv + d_eff * lap);
                }
            }
        });
    };

    for (int st = 0; st < n_steps; ++st) {
        eval_rhs(h_io, k1.data());
        for (size_t i = 0; i < N; ++i) h1[i] = h_io[i] + dt * k1[i];
        eval_rhs(h1.data(), k2.data());
        for (size_t i = 0; i < N; ++i) h_io[i] += 0.5 * dt * (k1[i] + k2[i]);
    }
}

// ---- 7.5 m Fused 3-Zone Solver ----
inline void run_strata_75m_cpp(
    const double* h_in,
    const double* g_sed, const double* w_plat, const double* w_br75, const double* th75,
    const double* z_cap, const double* d_cap, const double* tan_dip,
    const double* wr0, const double* wr1, const double* wr2,
    const double* phi_lut, int n_phi, double phi_ds, double phi_umax,
    const double* b_lut0, const double* b_lut1, const double* b_lut2, int n_blut,
    double cyc0, double cyc1, double cyc2,
    int H, int W, double ox_m, double oz_m, double orig_x_m, double orig_z_m,
    int caprock_enabled, double strength,
    float* out_f32
) {
    const size_t N = size_t(H) * W;
    const double dx = 7.5, inv_2dx = 0.5 / 7.5, rad2deg = 180.0 / PI, deg2rad = PI / 180.0;
    auto k_mac = make_gauss_kernel_1d(2.2, 2.25);
    auto k_bch = make_gauss_kernel_1d(1.35, 2.0);

    std::vector<double> h_mac(N), lap_mac(N), w_not_gully(N), h1(h_in, h_in + N);
    gauss_1d_sep_2d(h_in, k_mac.data(), int(k_mac.size()), H, W, h_mac.data());
    laplace_2d(h_mac.data(), H, W, lap_mac.data());
    for (size_t i = 0; i < N; ++i) w_not_gully[i] = 1.0 - 0.80 * ss_s(lap_mac[i], 1.4, 6.2);

    bool any_plat = false;
    if (caprock_enabled) {
        for (size_t i = 0; i < N; ++i) if (w_plat[i] > 1e-4) { any_plat = true; break; }
    }
    if (any_plat) {
        auto k_mic = make_gauss_kernel_1d(1.05, 2.0);
        auto k_env = make_gauss_kernel_1d(1.85, 2.15);
        auto k_rim = make_gauss_kernel_1d(4.1, 2.19);
        std::vector<double> h_mid_sm(N), u_cl(N), u_mx1(N), u_dil(N), u_env_raw(N), below_rim(N), u_env(N), w_vof_col(N, 0.0), w_collar(N), mask_top(N, 0.0);
        gauss_1d_sep_2d(h_in, k_mic.data(), int(k_mic.size()), H, W, h_mid_sm.data());
        bool any_br = false;
        for (size_t i = 0; i < N; ++i) {
            double u = (h_mid_sm[i] - (z_cap[i] - d_cap[i])) / d_cap[i];
            u_cl[i] = clampd(u, -0.18, 1.04);
            below_rim[i] = 1.0 - ss_s(u, 0.25, 0.55);
            if (w_br75[i] > 1e-3) any_br = true;
        }
        max_filter_2d_sep(u_cl.data(), 1, H, W, u_mx1.data());
        for (size_t i = 0; i < N; ++i) u_dil[i] = 0.65 * u_cl[i] + 0.35 * u_mx1[i];
        gauss_1d_sep_2d(u_dil.data(), k_env.data(), int(k_env.size()), H, W, u_env_raw.data());

        if (any_br) {
            std::vector<double> h_dmax(N), br_g(N), mu(N), m2(N);
            disk_max_2d(h_mid_sm.data(), 6, H, W, h_dmax.data());
            gauss_3_sep_2d(below_rim.data(), h_mid_sm.data(), k_rim.data(), int(k_rim.size()), H, W, br_g.data(), mu.data(), m2.data());
            vof_blend_u_cpp(h_mid_sm.data(), h_dmax.data(), u_env_raw.data(), z_cap, w_br75, th75, mu.data(), m2.data(), H, W, 7, u_env.data(), w_vof_col.data());
            for (size_t i = 0; i < N; ++i) w_collar[i] = std::max(ss_s(br_g[i], 0.022, 0.16), w_vof_col[i]);
        } else {
            u_env = u_env_raw;
            std::vector<double> br_g(N);
            gauss_1d_sep_2d(below_rim.data(), k_rim.data(), int(k_rim.size()), H, W, br_g.data());
            for (size_t i = 0; i < N; ++i) w_collar[i] = ss_s(br_g[i], 0.022, 0.16);
        }

        const double inv_ds = 1.0 / phi_ds;
        parallel_for(H, [&](int r0, int r1, int) {
            for (int i = r0; i < r1; ++i) {
                int im = std::max(0, i - 1), ip = std::min(H - 1, i + 1);
                double zm = oz_m + (double(i) + 0.5) * dx;
                for (int j = 0; j < W; ++j) {
                    size_t k = size_t(i) * W + j;
                    double wp = w_plat[k], wc = w_collar[k];
                    if (wp <= 1e-4 || wc <= 1e-4) { h1[k] = h_in[k]; continue; }
                    int jm = std::max(0, j - 1), jp = std::min(W - 1, j + 1);
                    double hj = h_in[k], hmid = h_mid_sm[k], hm = h_mac[k], zc = z_cap[k], dc = d_cap[k];
                    double sl_deg = std::atan(std::hypot((h_mac[size_t(i) * W + jp] - h_mac[size_t(i) * W + jm]) * inv_2dx,
                                                         (h_mac[size_t(ip) * W + j] - h_mac[size_t(im) * W + j]) * inv_2dx)) * rad2deg;
                    double u_raw_hi = (hm - (zc - dc)) / dc;
                    double u_base = (u_raw_hi <= 1.02) ? u_env[k] : u_raw_hi;
                    double xm = ox_m + (double(j) + 0.5) * dx;
                    double a1 = 0.819152 * xm + 0.573576 * zm, b1 = -0.573576 * xm + 0.819152 * zm;
                    double a2 = -0.529919 * xm + 0.848048 * zm, b2 = -0.848048 * xm - 0.529919 * zm;
                    double s_a1 = std::abs(std::sin(a1 / 125.0 + 0.38 * std::sin(b1 / 270.0)));
                    double s_a2 = std::abs(std::sin(a2 / 158.0 + 0.38 * std::cos(b2 / 310.0)));
                    double alc1 = std::sqrt(s_a1) * (0.35 + 0.65 * std::sqrt(s_a1));
                    double alc2 = std::sqrt(s_a2) * (0.35 + 0.65 * std::sqrt(s_a2));
                    double s_f1 = std::abs(std::sin(a1 / 21.0 + 0.25 * std::sin(b1 / 92.0)));
                    double s_f2 = std::abs(std::sin(a2 / 28.0 + 0.25 * std::cos(b2 / 112.0)));
                    double fl1 = 1.0 - std::sqrt(s_f1) * (0.40 + 0.60 * std::sqrt(s_f1));
                    double fl2 = 1.0 - std::sqrt(s_f2) * (0.40 + 0.60 * std::sqrt(s_f2));
                    double w_wall_j = ss_s(sl_deg, 15.0, 28.0) * (1.0 - ss_s(u_base, 0.52, 0.64));
                    double u_reg = u_base - w_wall_j * (0.056 * (0.56 * alc1 + 0.44 * alc2 - 0.46) + 0.022 * (0.55 * fl1 + 0.45 * fl2 - 0.36));

                    double phi_u;
                    if (u_reg <= 0.33) phi_u = u_reg;
                    else {
                        double uc = std::min(u_reg, phi_umax - 1e-4);
                        double idx_f = uc * inv_ds;
                        int k0 = std::min(int(idx_f), n_phi - 2);
                        double fr = idx_f - double(k0);
                        phi_u = phi_lut[k0] * (1.0 - fr) + phi_lut[k0 + 1] * fr;
                    }
                    double w_vi = w_vof_col[k];
                    double w_hb = std::max(ss_s(sl_deg, 6.5, 13.5), w_vi);
                    double w_dsh = ss_s(u_reg, 0.47, 0.60) * wc;
                    double w_wb = ss_s(u_reg, 0.34, 0.40) * (1.0 - ss_s(u_reg, 0.54, 0.64)) * ss_s(sl_deg, 16.0, 28.0);
                    double mid_damp = std::max((0.90 + 0.06 * w_vi) * w_dsh, 0.86 * w_wb);
                    double mic_damp = std::max((0.48 + 0.46 * w_hb) * w_dsh, 0.86 * w_wb);
                    double f_res = (1.0 - mid_damp) * (hmid - hm) + (1.0 - mic_damp) * (hj - hmid);
                    if (f_res > 0.0 && u_reg > 0.44) {
                        double lip_h = wc * ss_s(sl_deg, 8.5, 18.0);
                        f_res = std::min(f_res * (1.0 - 0.90 * lip_h), 1.6 - 0.9 * lip_h);
                    }
                    double h_tgt = (zc - dc) + phi_u * dc + f_res;
                    double w_gate = wp * wc * ss_s(u_reg, 0.33, 0.37) * (1.0 - ss_s(hj - zc, 60.0, 84.0));
                    double w_sl_g = (h_tgt > hj) ? (1.0 - 0.85 * ss_s(sl_deg, 74.0, 83.0)) : 1.0;
                    double w_gk = 1.0 - 0.50 * (1.0 - w_not_gully[k]) * (1.0 - ss_s(u_reg, 0.62, 0.80));
                    h1[k] = hj + (w_gate * w_sl_g * w_gk) * (h_tgt - hj);
                    mask_top[k] = wp * w_dsh * w_hb * ss_s(u_reg, 0.54, 0.68);
                }
            }
        });
        tukey_tabletop_cpp(h1.data(), mask_top.data(), H, W, 1, 1.45);
    }

    // Zone 3: Scree
    std::vector<double> s_crit(N);
    const double tan83 = std::tan(83.0 * deg2rad);
    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            int im = std::max(0, i - 1), ip = std::min(H - 1, i + 1);
            for (int j = 0; j < W; ++j) {
                int jm = std::max(0, j - 1), jp = std::min(W - 1, j + 1);
                size_t k = size_t(i) * W + j;
                double sl_deg = std::atan(std::hypot((h1[size_t(i) * W + jp] - h1[size_t(i) * W + jm]) * inv_2dx,
                                                     (h1[size_t(ip) * W + j] - h1[size_t(im) * W + j]) * inv_2dx)) * rad2deg;
                double db = z_cap[k] - h1[k] - d_cap[k];
                double r_cap = (1.0 - ss_s(db, -4.0, 8.0)) * ss_s(w_plat[k], 0.15, 0.50) * ss_s(sl_deg, 50.0, 60.0);
                double r_hard = std::max(r_cap, ss_s(sl_deg, 58.0, 67.0));
                double s_rep = std::tan((31.8 - 6.6 * ss_s(db, 0.0, 165.0)) * deg2rad);
                s_crit[k] = s_rep + (tan83 - s_rep) * r_hard;
            }
        }
    });
    bond_max_scree_cpp(h1.data(), s_crit.data(), g_sed, w_not_gully.data(), H, W, dx, 11, 0.46);

    // Zone 4: Spur benches
    std::vector<double> h_bref(N);
    gauss_1d_sep_2d(h1.data(), k_bch.data(), int(k_bch.size()), H, W, h_bref.data());
    const double ic0 = 1.0 / cyc0, ic1 = 1.0 / cyc1, ic2 = 1.0 / cyc2;

    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            int im = std::max(0, i - 1), ip = std::min(H - 1, i + 1);
            double zm = oz_m + (double(i) + 0.5) * dx, yy = zm - orig_z_m;
            for (int j = 0; j < W; ++j) {
                size_t k = size_t(i) * W + j;
                double gs = g_sed[k];
                if (gs <= 1e-5) { out_f32[k] = float(h1[k]); continue; }
                int jm = std::max(0, j - 1), jp = std::min(W - 1, j + 1);
                double sl_deg = std::atan(std::hypot((h_bref[size_t(i) * W + jp] - h_bref[size_t(i) * W + jm]) * inv_2dx,
                                                     (h_bref[size_t(ip) * W + j] - h_bref[size_t(im) * W + j]) * inv_2dx)) * rad2deg;
                double g_sl = ss_s(sl_deg, 19.0, 25.5) * (1.0 - ss_s(sl_deg, 51.5, 59.0));
                if (g_sl <= 1e-5) { out_f32[k] = float(h1[k]); continue; }
                double hb = h_bref[k];
                double g_below = 1.0 - w_plat[k] * (1.0 - ss_s((z_cap[k] - hb) - d_cap[k], 10.0, 28.0));
                double lm = lap_mac[k];
                double g_spur = (1.0 - 0.90 * ss_s(lm, 0.30, 2.0)) * (1.0 + 0.24 * ss_s(-lm, 0.35, 2.2));
                double xm = ox_m + (double(j) + 0.5) * dx, xx = xm - orig_x_m;
                double g_out = 0.80 + 0.20 * std::sin(xm / 110.0 + 1.1 * std::cos(zm / 135.0));
                double wb = strength * gs * g_sl * g_below * w_not_gully[k] * g_spur * g_out;
                double r_0 = wr0[k], r_1 = wr1[k], r_2 = wr2[k], wsum = r_0 + r_1 + r_2;
                if (wb <= 1e-5 || wsum <= 1e-6) { out_f32[k] = float(h1[k]); continue; }

                double dip = tan_dip[k] * (0.85 * xx + 0.52 * yy);
                double wan = 12.0 * std::sin(xx / 1700.0 + 0.7) * std::cos(yy / 2000.0 - 0.4)
                           + 1.3 * std::sin((xm * 0.819 + zm * 0.574) / 31.0) * std::cos((-xm * 0.530 + zm * 0.848) / 39.0);
                double s = hb + dip + wan;
                auto samp_b = [&](const double* lt, double ic) {
                    double u = s * ic; u = (u - std::floor(u)) * double(n_blut);
                    int k0 = int(u) % n_blut;
                    double f = u - std::floor(u);
                    return lt[k0] * (1.0 - f) + lt[(k0 + 1) % n_blut] * f;
                };
                double b = 0.0;
                if (r_0 > 1e-6) b += r_0 * samp_b(b_lut0, ic0);
                if (r_1 > 1e-6) b += r_1 * samp_b(b_lut1, ic1);
                if (r_2 > 1e-6) b += r_2 * samp_b(b_lut2, ic2);
                out_f32[k] = float(h1[k] + wb * (b / wsum));
            }
        }
    });
}

// ---- Walkable 1.88 m & 0.47 m Fused Cleavage + Scree + MFD Rill Solver ----
inline double hash2_walk_s(int64_t ix, int64_t iz, int64_t seed) {
    uint64_t h = uint64_t(ix) * 0x9E3779B185EBCA87ULL + uint64_t(iz) * 0xC2B2AE3D27D4EB4FULL + uint64_t(seed) * 0x165667B19E3779F9ULL;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return double(h & 0xFFFFFFULL) / double(0x800000ULL) - 1.0;
}

inline double walk_joint_bed_cleavage_scalar(
    double xm, double zm, double z_elev, double dx_m,
    double tan_dip, double orig_x, double orig_z,
    double wr0, double wr1, double wr2
) {
    double xx = xm - orig_x, yy = zm - orig_z;
    double jx = xm + 2.2 * std::sin(xm / 68.0 + 0.7 * std::cos(zm / 83.0));
    double jz = zm + 2.2 * std::cos(zm / 71.0 - 0.7 * std::sin(xm / 79.0));
    double t1 = 0.819152 * jx + 0.573576 * jz, s1 = -0.573576 * jx + 0.819152 * jz;
    double t2 = -0.529919 * jx + 0.848048 * jz, s2 = -0.848048 * jx - 0.529919 * jz;

    const double sets[4][4] = {
        {t1, s1, 18.5, 1.0},
        {t2, s2, 27.0, 0.75},
        {t1, s1, 4.7, (dx_m < 1.0) ? 0.46 : 0.0},
        {t2, s2, 6.9, (dx_m < 1.0) ? 0.36 : 0.0},
    };
    double j_recess = 0.0, j_step = 0.0;
    for (int k = 0; k < 4; ++k) {
        double wt = sets[k][3];
        if (wt <= 0.0) continue;
        double tk = sets[k][0], sk = sets[k][1], sp = sets[k][2];
        int64_t i0 = int64_t(std::floor(tk / sp));
        double off = (0.20 + 0.60 * (0.5 + 0.5 * hash2_walk_s(i0, 17 + k * 31, 42))) * sp;
        double pos = double(i0) * sp + off;
        double d = std::abs(tk - pos);
        int64_t blk = (tk >= pos) ? i0 : (i0 - 1);
        double va = sk / (sp * 2.6);
        int64_t iv = int64_t(std::floor(va));
        double fv = va - double(iv);
        double fv_s = fv * fv * (3.0 - 2.0 * fv);
        double p0 = 0.5 + 0.5 * hash2_walk_s(i0, iv, 1337 + k);
        double p1 = 0.5 + 0.5 * hash2_walk_s(i0, iv + 1, 1337 + k);
        double pres = clampd((p0 + (p1 - p0) * fv_s - 0.22) / 0.78, 0.0, 1.0);
        double jw = std::max(0.85 * dx_m, 0.09 * sp);
        double u = (d * d) / (jw * jw);
        double fiss = wt * pres / (1.0 + u + 0.5 * u * u);
        if (fiss > j_recess) j_recess = fiss;
        int64_t iv_div2 = (iv >= 0) ? (iv / 2) : ((iv - 1) / 2);
        j_step += 0.20 * wt * dx_m * hash2_walk_s(blk, k * 97 + iv_div2, 901);
    }

    double z_strat = z_elev - tan_dip * (0.85 * xx + 0.52 * yy) - 6.0 * std::sin(xx / 950.0) * std::cos(yy / 1100.0);
    double wsum = std::max(wr0 + wr1 + wr2, 1e-6);
    double b_lim = std::sin(2.0 * PI * z_strat / 5.2);
    double b_snd = 0.75 * std::sin(2.0 * PI * z_strat / 7.8) + 0.25 * std::sin(2.0 * PI * z_strat / 3.1);
    double b_shl = 0.65 * std::sin(2.0 * PI * z_strat / 2.4) + 0.35 * std::sin(2.0 * PI * z_strat / 4.8);
    double bed_wave = (wr0 * b_lim + wr1 * b_snd + wr2 * b_shl) / wsum;
    double parting = ss_s(-bed_wave, 0.58, 0.95) * (0.35 + 0.65 * j_recess);
    return 0.65 * j_step - (0.30 * j_recess + 0.11 * parting) * dx_m;
}

inline void run_strata_walk_cpp(
    const double* h_in,
    const double* g_sed, const double* tan_dip,
    const double* wr0, const double* wr1, const double* wr2,
    int H, int W, double ox_m, double oz_m, double orig_x, double orig_z, double dx_m,
    float* out_f32
) {
    const size_t N = size_t(H) * W;
    auto k_mac = make_gauss_kernel_1d(2.9, 2.05);
    auto k_rill = make_gauss_kernel_1d(0.85, 1.15);
    std::vector<double> h_mac(N), lap_mac(N), w_not_gully(N), h_a(N), s_crit(N), h_b_ref(N);

    gauss_1d_sep_2d(h_in, k_mac.data(), int(k_mac.size()), H, W, h_mac.data());
    laplace_2d(h_mac.data(), H, W, lap_mac.data());
    for (size_t i = 0; i < N; ++i) w_not_gully[i] = 1.0 - 0.85 * ss_s(lap_mac[i], 0.30 * dx_m, 1.30 * dx_m);

    const double inv_2dx = 0.5 / dx_m, rad2deg = 180.0 / PI;
    const double tan_rep_lo = std::tan(31.2 * PI / 180.0), tan_rep_hi = std::tan(35.6 * PI / 180.0), tan_cliff = std::tan(84.0 * PI / 180.0);

    parallel_for(H, [&](int r0, int r1, int) {
        for (int i = r0; i < r1; ++i) {
            int im1 = std::max(0, i - 1), ip1 = std::min(H - 1, i + 1);
            double zm = oz_m + (double(i) + 0.5) * dx_m;
            for (int j = 0; j < W; ++j) {
                int jm1 = std::max(0, j - 1), jp1 = std::min(W - 1, j + 1);
                size_t k = size_t(i) * W + j;
                double hj = h_in[k], gs = g_sed[k];
                double gx = (h_mac[size_t(i) * W + jp1] - h_mac[size_t(i) * W + jm1]) * inv_2dx;
                double gy = (h_mac[size_t(ip1) * W + j] - h_mac[size_t(im1) * W + j]) * inv_2dx;
                double gmag = std::hypot(gx, gy);
                double sl_deg = std::atan(gmag) * rad2deg;
                double t_scree = tan_rep_hi - (tan_rep_hi - tan_rep_lo) * ss_s(lap_mac[k], -0.15 * dx_m, 0.55 * dx_m);
                s_crit[k] = t_scree + (tan_cliff - t_scree) * ss_s(sl_deg, 50.0, 58.0);

                if (gs <= 1e-4 || sl_deg < 44.0) {
                    if (gs > 1e-4 && sl_deg < 7.2) {
                        double res_d = hj - h_mac[k], ar = std::abs(res_d);
                        if (ar > 0.16 * dx_m && ar < 2.1 * dx_m) {
                            double w_fd = gs * (1.0 - ss_s(sl_deg, 3.5, 7.2)) * (1.0 - ss_s(ar, 1.35 * dx_m, 2.1 * dx_m));
                            hj -= 0.72 * w_fd * ((res_d > 0.0) ? (ar - 0.16 * dx_m) : -(ar - 0.16 * dx_m));
                        }
                    }
                    h_a[k] = hj;
                    continue;
                }

                double sl_fine = std::atan(std::hypot((h_in[size_t(i) * W + jp1] - h_in[size_t(i) * W + jm1]) * inv_2dx,
                                                      (h_in[size_t(ip1) * W + j] - h_in[size_t(im1) * W + j]) * inv_2dx)) * rad2deg;
                double w_not_sheer = 1.0 - ss_s(sl_fine, 69.0, 76.0);
                double w_not_razor = 1.0 - ss_s(sl_fine, 73.0, 80.0);
                double w_face = gs * ss_s(sl_deg, 46.0, 55.0);
                double ux = (gmag > 1e-5) ? (gx / gmag) : 1.0;
                double uy = (gmag > 1e-5) ? (gy / gmag) : 0.0;

                auto rc = [&](double dy, double dx_o) -> double {
                    int rr = clampi(int(std::llround(double(i) + dy)), 0, H - 1);
                    int cc = clampi(int(std::llround(double(j) + dx_o)), 0, W - 1);
                    return h_in[size_t(rr) * W + cc];
                };
                double h_facet = 0.24 * hj
                               + 0.20 * (rc(uy, ux) + rc(-uy, -ux))
                               + 0.13 * (rc(2.0 * uy, 2.0 * ux) + rc(-2.0 * uy, -2.0 * ux))
                               + 0.05 * (rc(4.0 * uy, 4.0 * ux) + rc(-4.0 * uy, -4.0 * ux));
                double bump = hj - h_facet;
                double qb = std::abs(bump) / (3.4 * dx_m);
                double damp = 0.86 / (1.0 + qb * qb);

                double hm_c = h_mac[k];
                double hxx_m = h_mac[size_t(i) * W + jp1] + h_mac[size_t(i) * W + jm1] - 2.0 * hm_c;
                double hyy_m = h_mac[size_t(ip1) * W + j] + h_mac[size_t(im1) * W + j] - 2.0 * hm_c;
                double hxy_m = 0.25 * (h_mac[size_t(ip1) * W + jp1] - h_mac[size_t(ip1) * W + jm1] - h_mac[size_t(im1) * W + jp1] + h_mac[size_t(im1) * W + jm1]);
                double huu_m = ux * ux * hxx_m + 2.0 * ux * uy * hxy_m + uy * uy * hyy_m;
                double prism_shift = -0.68 * w_face * w_not_sheer * std::tanh(huu_m / (0.28 * dx_m)) * std::min(gmag * dx_m, 2.4 * dx_m);

                double cleave = walk_joint_bed_cleavage_scalar(ox_m + (double(j) + 0.5) * dx_m, zm, hm_c, dx_m, tan_dip[k], orig_x, orig_z, wr0[k], wr1[k], wr2[k]);
                h_a[k] = hj - (w_face * w_not_razor) * damp * bump + prism_shift + w_face * (0.35 + 0.65 * w_not_sheer) * w_not_razor * cleave;
            }
        }
    });

    bond_max_scree_cpp(h_a.data(), s_crit.data(), g_sed, w_not_gully.data(), H, W, dx_m, 8, 0.46);
    gauss_1d_sep_2d(h_a.data(), k_rill.data(), int(k_rill.size()), H, W, h_b_ref.data());

    // Connected MFD rills (`n_sweeps = 3`)
    const double inv_dx = 1.0 / dx_m, inv_diag = 1.0 / (dx_m * 1.4142135623730951);
    static const int dr8[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    static const int dc8[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    const double id8[8] = {inv_dx, inv_dx, inv_dx, inv_dx, inv_diag, inv_diag, inv_diag, inv_diag};

    std::vector<double> inv_s_sum(N, 0.0), q(N, 1.0), q_nxt(N, 1.0);
    parallel_for(H - 2, [&](int r0, int r1, int) {
        for (int r = 1 + r0; r < 1 + r1; ++r) {
            for (int c = 1; c < W - 1; ++c) {
                size_t k = size_t(r) * W + c;
                double z0 = h_b_ref[k], s_sum = 1e-6;
                for (int d = 0; d < 8; ++d) {
                    double dz = z0 - h_b_ref[size_t(r + dr8[d]) * W + (c + dc8[d])];
                    if (dz > 0.0) s_sum += dz * id8[d];
                }
                inv_s_sum[k] = 1.0 / s_sum;
            }
        }
    });
    for (int sw = 0; sw < 3; ++sw) {
        const double* qs = (sw & 1) ? q_nxt.data() : q.data();
        double* qd = (sw & 1) ? q.data() : q_nxt.data();
        parallel_for(H - 2, [&](int r0, int r1, int) {
            for (int r = 1 + r0; r < 1 + r1; ++r) {
                for (int c = 1; c < W - 1; ++c) {
                    double z0 = h_b_ref[size_t(r) * W + c], acc = 1.0;
                    for (int d = 0; d < 8; ++d) {
                        size_t nk = size_t(r + dr8[d]) * W + (c + dc8[d]);
                        double dz = h_b_ref[nk] - z0;
                        if (dz > 0.0) acc += qs[nk] * (dz * id8[d]) * inv_s_sum[nk];
                    }
                    qd[size_t(r) * W + c] = acc;
                }
            }
        });
    }
    const double* q_fin = q_nxt.data();  // 3 sweeps (odd) -> q_nxt

    for (int j = 0; j < W; ++j) { out_f32[j] = float(h_a[j]); out_f32[size_t(H - 1) * W + j] = float(h_a[size_t(H - 1) * W + j]); }
    for (int i = 0; i < H; ++i) { out_f32[size_t(i) * W] = float(h_a[size_t(i) * W]); out_f32[size_t(i) * W + (W - 1)] = float(h_a[size_t(i) * W + (W - 1)]); }

    parallel_for(H - 2, [&](int r0, int r1, int) {
        for (int r = 1 + r0; r < 1 + r1; ++r) {
            for (int c = 1; c < W - 1; ++c) {
                size_t k = size_t(r) * W + c;
                double gs = g_sed[k];
                if (gs <= 1e-4) { out_f32[k] = float(h_a[k]); continue; }
                double sl_deg = std::atan(std::hypot((h_b_ref[k + 1] - h_b_ref[k - 1]) * inv_2dx,
                                                     (h_b_ref[k + W] - h_b_ref[k - W]) * inv_2dx)) * rad2deg;
                double w_talus = gs * ss_s(sl_deg, 17.0, 24.0) * (1.0 - ss_s(sl_deg, 44.0, 51.0));
                if (w_talus <= 1e-4) { out_f32[k] = float(h_a[k]); continue; }
                double dq = q_fin[k] - 0.25 * (q_fin[k - W] + q_fin[k + W] + q_fin[k - 1] + q_fin[k + 1]);
                double lap_f = h_a[k - W] + h_a[k + W] + h_a[k - 1] + h_a[k + 1] - 4.0 * h_a[k];
                double cut = 0.16 * dx_m * std::tanh(dq / 1.80) * (1.0 - 0.75 * ss_s(lap_f, 0.35 * dx_m, 1.25 * dx_m));
                out_f32[k] = float(h_a[k] - w_talus * cut);
            }
        }
    });
}

}  // namespace yomi::rt::strata
