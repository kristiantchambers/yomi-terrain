#pragma once
// Multithreaded C++17 3D Geological Volumetric Evaluator (`runtime/native/yomi_rt_volumetric.h` — v0.2.0).
// Physics-grounded, sharp-creased 3D polyhedral rock architecture with ZERO periodic horizontal pancake ribbing
// and ZERO smooth sinusoidal play-doh blobs:
//   1. Anisotropic 3D Jittered-Voronoi Polyhedral Rock Cleavage (`PolyhedralVoronoiRock3D`):
//      Macro buttress prisms (17x40x17 m) + meso fracture blocks (6x13x6 m) with flat tilted cleavage planes
//      meeting at crisp 0.55 m dihedral rock arrises (`yomi::dual` QEF sharp edges) and deep tectonic V-fissures.
//   2. Aperiodic, joint-terminated formation overhangs (`eval_aperiodic_lenticular_seam`):
//      Bold 4.5-7.5 m caprock overhangs at non-repeating vertical intervals that step & pinch out laterally at
//      vertical buttress joints, with asymmetric downward-overhanging soffits (zero upward-facing grass shelves).
//   3. Sweeping Bruthans (2014) parabolic compressive stress-arch amphitheaters with crisp concentric spall vaults,
//      polyhedral fractured back-walls, and rugged stepped spall-arch brows.
//   4. Slender-span flared catenary natural arches & Tropical Fenglin vertical-karren limestone karst towers.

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
                double y = next_norm() * 0.55;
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

    // Sharp-crested ridged rock fracture relief (1 - |sin| -> crisp stone ridges instead of smooth pillows!)
    inline double eval_ridged(double x, double y, double z) const {
        double s = 0.0;
        for (int i = 0; i < n_waves; ++i) {
            const auto& w = waves[i];
            double r = 1.0 - std::abs(std::sin(w.k * (x * w.dx + y * w.dy + z * w.dz) + w.ph));
            s += w.half_amp * (r * r - 0.38);
        }
        return s;
    }
};

inline uint64_t cell_hash_u64(int64_t a, int64_t b, int64_t c, uint64_t seed) {
    uint64_t h = uint64_t(a) * 0x9E3779B97F4A7C15ULL;
    h ^= uint64_t(b) * 0xBF58476D1CE4E5B9ULL + 0x517CC1B727220A95ULL;
    h ^= uint64_t(c) * 0x94D049BB133111EBULL + seed;
    return splitmix64(h);
}

inline double cell_hash_s11(int64_t a, int64_t b, int64_t c, uint64_t seed) {
    return double(cell_hash_u64(a, b, c, seed) >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

// 3D Anisotropic Jittered-Voronoi Polyhedral Rock Cleavage Evaluator:
// Divides 3D bedrock into irregular, vertically elongated polyhedral rock blocks (`sy_m ~ 2.2 * sx_m`).
// Each polyhedron carries a flat tilted planar rock cleavage face (`ny <= 0.05` so overhangs face downward,
// NEVER creating flat upward-facing green-grass shelves!), meeting neighbor polyhedra at razor-sharp 0.55 m
// dihedral rock arrises and selective deep tectonic V-fissures.
// Zero periodic horizontal rings, zero graph-paper vertical louvers, zero `[ ]` rectangular door-frame stamps!
struct PolyhedralVoronoiRock3D {
    double inv_sx, inv_sy, inv_sz, sx_m;
    double ca, sa;
    uint64_t seed;

    void init(uint64_t sd, double cell_xz_m, double cell_y_m) {
        seed = splitmix64(sd + 0x6A09E667F3BCC908ULL);
        sx_m = std::max(cell_xz_m, 2.0);
        inv_sx = 1.0 / sx_m;
        inv_sy = 1.0 / std::max(cell_y_m, 3.0);
        inv_sz = 1.0 / sx_m;
        double ang = double(splitmix64(seed + 17) >> 11) * (PI / 9007199254740992.0);
        ca = std::cos(ang);
        sa = std::sin(ang);
    }

    inline double eval(
        double x, double y, double z,
        double warp_m,
        double facet_amp_m,
        double crack_depth_m,
        double crack_width_m,
        uint64_t* out_cell_id = nullptr
    ) const {
        double rx = (x * ca + z * sa) + 0.45 * warp_m;
        double rz = (-x * sa + z * ca) - 0.40 * warp_m;
        double ry = y + 0.30 * warp_m;

        double ux = rx * inv_sx;
        double uy = ry * inv_sy;
        double uz = rz * inv_sz;

        int64_t ix = int64_t(std::floor(ux));
        int64_t iy = int64_t(std::floor(uy));
        int64_t iz = int64_t(std::floor(uz));

        double d1 = 1e18, d2 = 1e18;
        double best_dx = 0.0, best_dy = 0.0, best_dz = 0.0;
        uint64_t best_h = 0, second_h = 0;

        for (int dy = -1; dy <= 1; ++dy) {
            int64_t cy_i = iy + dy;
            for (int dx = -1; dx <= 1; ++dx) {
                int64_t cx_i = ix + dx;
                for (int dz = -1; dz <= 1; ++dz) {
                    int64_t cz_i = iz + dz;
                    uint64_t h = cell_hash_u64(cx_i, cy_i, cz_i, seed);
                    // Extract 3 jitter offsets in [-0.38, +0.38] from a single 64-bit hash!
                    double jx = (double(h & 0xFFFFULL) * (1.0 / 32767.5) - 1.0) * 0.38;
                    double jy = (double((h >> 16) & 0xFFFFULL) * (1.0 / 32767.5) - 1.0) * 0.36;
                    double jz = (double((h >> 32) & 0xFFFFULL) * (1.0 / 32767.5) - 1.0) * 0.38;

                    double px = double(cx_i) + 0.5 + jx;
                    double py = double(cy_i) + 0.5 + jy;
                    double pz = double(cz_i) + 0.5 + jz;

                    double ddx = ux - px;
                    double ddy = uy - py;
                    double ddz = uz - pz;
                    double dist2 = ddx * ddx + ddy * ddy + ddz * ddz;
                    if (dist2 < d1) {
                        d2 = d1;
                        second_h = best_h;
                        d1 = dist2;
                        best_h = h;
                        best_dx = ddx;
                        best_dy = ddy;
                        best_dz = ddz;
                    } else if (dist2 < d2) {
                        d2 = dist2;
                        second_h = h;
                    }
                }
            }
        }

        if (out_cell_id) *out_cell_id = best_h;

        double r1 = std::sqrt(d1);
        double r2 = std::sqrt(d2);
        // Approximate physical distance (m) to the shared polyhedral rock cleavage plane:
        double edge_m = 0.5 * (r2 - r1) * sx_m;

        // Planar rock cleavage orientation for the winning 3D rock block:
        uint64_t hf = splitmix64(best_h ^ 0xA5A55A5AF0F00F0FULL);
        double tx = double(hf & 0xFFFFULL) * (2.0 / 65535.0) - 1.0;
        double tz = double((hf >> 16) & 0xFFFFULL) * (2.0 / 65535.0) - 1.0;
        // Bias vertical tilt downward (`[-0.42, +0.06]`) so rock block overhangs face downward into shadow, NEVER upward grass shelves!
        double ty = -0.38 + 0.44 * (double((hf >> 32) & 0xFFFFULL) * (1.0 / 65535.0));
        double step_p = double((hf >> 48) & 0xFFFFULL) * (2.0 / 65535.0) - 1.0;

        // Crisp 0.52 m dihedral rock edge bevel (`edge_w = 1` across the entire flat interior of each rock polyhedron!)
        double edge_w = smoothstep(0.0, 0.52, edge_m);
        double plane_val = facet_amp_m * (0.58 * step_p + 0.68 * (tx * best_dx + ty * best_dy + tz * best_dz));

        // Selective tectonic V-fissure crack along ~48% of polyhedron boundaries:
        uint64_t pair_h = splitmix64((best_h ^ second_h) + 0x13579BDF2468ACE0ULL);
        double open_u = double(pair_h >> 11) * (1.0 / 9007199254740992.0);
        double crack_open = smoothstep(0.46, 0.78, open_u);
        double cw = std::max(crack_width_m, 0.45);
        double crack = crack_depth_m * crack_open * std::pow(std::max(0.0, 1.0 - edge_m / cw), 1.35);

        return edge_w * plane_val + crack;
    }
};

// Aperiodic, joint-terminated formation overhang evaluator (ZERO periodic `floor(z / cyc)` ribbing!):
// Superposes incommensurate vertical formation harmonics AND modulates by macro buttress cell ID so caprock
// overhangs step & terminate cleanly at vertical rock joints instead of wrapping 360 degrees around a hill!
inline double eval_aperiodic_lenticular_seam(
    double x, double y, double z,
    double z_strat,
    double lateral_lens_val,
    uint64_t macro_cell_h,
    uint64_t seed
) {
    auto ph_of = [&](uint64_t k) {
        return (0.5 + 0.5 * cell_hash_s11(int64_t(k), 13, 37, seed)) * 2.0 * PI;
    };
    // Sawtooth-skewed upward (`p + 0.52*sin(p)`): sharp overhanging ceiling soffit at the top (`d(delta)/dY < -1.2`)
    // and gradual 18 m lower ramp (`d(delta)/dY < 0.15` -> stays steep bare rock, NEVER a flat green-grass shelf!)
    double p1 = 2.0 * PI * z_strat / 94.0 + ph_of(1);
    double p2 = 2.0 * PI * z_strat / 39.7 + ph_of(2);
    double w_major = std::sin(p1 + 0.52 * std::sin(p1));
    double w_mid   = std::sin(p2 + 0.44 * std::sin(p2));
    double w_minor = std::sin(2.0 * PI * z_strat / 23.3 + ph_of(3));

    double s_raw = 0.54 * w_major + 0.32 * w_mid + 0.14 * w_minor;
    double horizon = smoothstep(0.24, 0.66, s_raw);
    if (horizon <= 1e-4) return 0.0;

    // Joint-bounded lateral pinch-out: overhangs step & terminate across macro vertical buttresses!
    double cell_mod = double((macro_cell_h >> 21) & 0xFFFFULL) * (1.0 / 65535.0);
    double strike_wave = std::sin(0.043 * x - 0.034 * z + 1.9 * w_major);
    double lens = clampd(0.32 + 0.55 * lateral_lens_val + 0.30 * strike_wave + 0.42 * (cell_mod - 0.35), 0.0, 1.0);
    lens = smoothstep(0.18, 0.68, lens);
    (void)y;
    return horizon * lens;
}

// Packed alcove row: [cx, cy, cz, ix, iz, depth_m, width_m, height_m, arch_power, cavern_throat, seed] (11 doubles)
// Sweeping Bruthans (2014) parabolic compressive stress-arch amphitheater (Mesa Verde / Coyote Gulch / Navajo Sandstone):
// Crisp concentric stress-arch spall steps (`0.18 m` sharp rock edges), 3D Voronoi polyhedral fractured back-wall,
// and stepped outer spall-arch brow!
inline void eval_alcove_void_3d_cpp(
    const double* alcoves_11, int n_alcoves,
    double x0_w, double y0_up, double z0_w,
    int sx, int sy, int sz, double step_m,
    double* void_io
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
        double depth = std::max(a[5], 8.0);
        double width_m = std::max(a[6], 16.0);
        double height = std::max(a[7], 8.0);
        double hw = 0.5 * width_m;
        bool cavern_throat = (a[9] > 0.5);
        int64_t seed = int64_t(std::llround(a[10]));

        double front_reach = std::max(28.0, 0.95 * depth);
        double pad_xy = std::max({hw + 12.0, depth * 1.65, front_reach}) + 14.0;
        int ix0 = std::max(0, int(std::floor((cx - pad_xy - x0_w) / step_m)));
        int ix1 = std::min(sx, int(std::ceil((cx + pad_xy - x0_w) / step_m)) + 1);
        int iy0 = std::max(0, int(std::floor((cy - 14.0 - y0_up) / step_m)));
        int iy1 = std::min(sy, int(std::ceil((cy + height * 1.45 + 16.0 - y0_up) / step_m)) + 1);
        int iz0 = std::max(0, int(std::floor((cz - pad_xy - z0_w) / step_m)));
        int iz1 = std::min(sz, int(std::ceil((cz + pad_xy - z0_w) / step_m)) + 1);
        if (ix1 <= ix0 || iy1 <= iy0 || iz1 <= iz0) continue;

        RockFbm3Bank fbm_warp, fbm_det;
        const double wl_w[2] = {52.0, 22.0}, am_w[2] = {1.35, 0.62};
        const double wl_d[2] = {8.5, 3.4}, am_d[2] = {0.52, 0.24};
        fbm_warp.init(uint64_t(seed + 11), wl_w, am_w, 2);
        fbm_det.init(uint64_t(seed + 29), wl_d, am_d, 2);

        PolyhedralVoronoiRock3D poly_alc;
        poly_alc.init(uint64_t(seed + 53), 7.2, 15.5);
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
                    if (std::abs(w) > hw * 1.32 || u > depth * 1.52 || u < -front_reach - 4.0) continue;

                    double u_pos = std::max(u, 0.0);
                    for (int j = iy0; j < iy1; ++j) {
                        double Y = y0_up + double(j) * step_m;
                        double v = Y - cy;

                        double n_warp = fbm_warp.eval(X, Y * 0.55, Z);
                        double n_rid = fbm_det.eval_ridged(X, Y, Z);
                        double p_blk = poly_alc.eval(X, Y, Z, n_warp, 1.35, 1.45, 0.95);

                        double w_skew = w + 2.1 * n_warp + 0.07 * hw * t_side * (u_pos / depth);
                        double wn = w_skew / hw;
                        double wn2 = wn * wn;

                        // Gently sloping dry sandy/rocky sapping floor that bevels smoothly downward (up to 7.0 m, strictly inside iy0!)
                        // outside `u < 3.0 m` so the alcove threshold blends naturally into the cliff talus with 100% watertight SDF!
                        double lip_drop = std::min(7.0, 0.42 * std::pow(std::max(3.0 - u, 0.0), 1.20));
                        double v_floor = 0.08 * u_pos - lip_drop
                                       + 2.2 * smoothstep(0.55, 0.98, std::abs(wn))
                                       + 0.45 * n_warp + 0.25 * p_blk + 0.25 * n_rid;

                        // Crisp concentric Bruthans stress-arch spall shells + polyhedral cleaved back-wall!
                        double span_arch = std::max(0.0, 1.0 - 0.90 * wn2);
                        double h_vault = height * std::pow(span_arch, 0.72);
                        double d_plan = std::max(depth * std::pow(std::max(0.04, 1.0 - 0.85 * wn2), 0.70) + 1.55 * p_blk + 1.25 * n_warp, 2.5);

                        double u_frac = u_pos / d_plan;
                        double arch_rad = std::sqrt(clampd(1.0 - u_frac * u_frac, 0.0, 1.0));
                        double shell_s = arch_rad * std::pow(span_arch, 0.48) + 0.08 * p_blk;
                        double spall_shell = 1.85 * smoothstep(0.23, 0.27, shell_s)
                                           + 1.65 * smoothstep(0.51, 0.55, shell_s)
                                           + 1.35 * smoothstep(0.75, 0.79, shell_s);
                        double v_ceil = v_floor + h_vault * arch_rad + spall_shell + 0.85 * p_blk;

                        double d_back = (u_pos - d_plan) * 0.86;
                        double d_sides = (std::abs(wn) - 1.0) * std::min(hw * 0.48, 12.0);
                        double d_roof = (v - v_ceil) * 0.88 - 0.32 * n_rid;
                        double d_vault = smax_poly(std::max(d_back, d_sides), d_roof, 0.22);
                        double d_fl = v_floor - v;
                        double d_front = -front_reach - u;
                        double alc_sdf = smax_poly(smax_poly(d_vault, d_fl, 0.22), d_front, 0.35);

                        // Stepped spall-arch brow frame (`u` near mouth): jagged broken rock arches framing the vault!
                        double w_brow = wn * 0.84;
                        if (w_brow * w_brow < 1.0 && u > -11.0 && u < 7.0) {
                            double h_brow = (height * 1.30 + 5.4) * std::pow(1.0 - w_brow * w_brow, 0.72) + 1.45 * p_blk;
                            double d_brow_in = (u - (3.8 + 1.35 * p_blk)) * 0.88;
                            double d_brow_top = (v - (v_floor + h_brow)) * 0.88;
                            double d_brow_bot = (v_floor + 0.52 * h_vault) - v;
                            double brow_sdf = smax_poly(smax_poly(d_brow_in, d_brow_top, 0.25), smax_poly(d_brow_bot, -11.0 - u, 0.45), 0.25);
                            alc_sdf = smin_poly(alc_sdf, brow_sdf, 0.28);
                        }

                        if (cavern_throat) {
                            double w_t = w - (t_side * 0.14 * hw + 1.5 * n_warp);
                            double v_t_fl = v_floor - 0.6 + 0.05 * std::max(u - 0.65 * depth, 0.0);
                            double tw = std::max(0.28 * hw + 0.85 * p_blk, 3.4);
                            double th = std::max(0.42 * height + 0.65 * n_warp, 4.0);
                            double wt_n = w_t / tw;
                            double vt_n = std::max(v - v_t_fl, 0.0) / th;
                            double d_t_vault = (std::sqrt(wt_n * wt_n + vt_n * vt_n * 1.15) - 1.0) * std::min(tw, th)
                                             - 0.65 * p_blk - 0.25 * n_rid;
                            double throat_sdf = smax_poly(
                                smax_poly(d_t_vault, v_t_fl - v, 0.25),
                                smax_poly(u - 1.44 * depth, 0.56 * depth - u, 0.65),
                                0.30
                            );
                            alc_sdf = smin_poly(alc_sdf, throat_sdf, 0.35);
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
// Flared catenary natural bridge/arch (Delicate Arch / Corona Arch / Yangshuo Moon Hill) with crisp 3D Voronoi
// polyhedral stone cleavage facets, curved intrados spall steps, and stepped rock buttress piers!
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
        double hw = std::max(0.5 * a[5], 5.0);
        double hh = std::max(a[6], 6.0);
        double hl = std::max(0.5 * a[7], 12.0);
        bool is_sand = (a[8] > 0.5);
        int64_t seed = int64_t(std::llround(a[9]));
        double pad = std::max(hw * 1.75, hl) + 16.0;

        int ix0 = std::max(0, int(std::floor((cx - pad - x0_w) / step_m)));
        int ix1 = std::min(sx, int(std::ceil((cx + pad - x0_w) / step_m)) + 1);
        int iy0 = std::max(0, int(std::floor((cy - 12.0 - y0_up) / step_m)));
        int iy1 = std::min(sy, int(std::ceil((cy + hh * 1.45 + 16.0 - y0_up) / step_m)) + 1);
        int iz0 = std::max(0, int(std::floor((cz - pad - z0_w) / step_m)));
        int iz1 = std::min(sz, int(std::ceil((cz + pad - z0_w) / step_m)) + 1);
        if (ix1 <= ix0 || iy1 <= iy0 || iz1 <= iz0) continue;

        RockFbm3Bank fbm_m, fbm_f;
        const double wlm[2] = {30.0, 13.0}, amm[2] = {1.25, 0.55};
        const double wlf[2] = {6.2, 2.6}, amf[2] = {0.48, 0.22};
        fbm_m.init(uint64_t(seed + 17), wlm, amm, 2);
        fbm_f.init(uint64_t(seed + 43), wlf, amf, 2);

        PolyhedralVoronoiRock3D poly_arch;
        poly_arch.init(uint64_t(seed + 79), 6.2, 13.5);
        double asym = (seed % 2 == 0) ? 0.12 : -0.12;

        parallel_for(ix1 - ix0, [&](int bi0, int bi1, int) {
            for (int i = ix0 + bi0; i < ix0 + bi1; ++i) {
                double X = x0_w + double(i) * step_m;
                for (int k = iz0; k < iz1; ++k) {
                    double Z = z0_w + double(k) * step_m;
                    double u = (X - cx) * ux + (Z - cz) * uz;
                    double w = (X - cx) * tx + (Z - cz) * tz;
                    double d_ends = std::abs(u) - hl;
                    if (d_ends > 3.0) continue;

                    double u_norm = clampd(u / std::max(hl * 0.62, 5.5), -1.5, 1.5);
                    // Strong bell-mouthed trumpet portal flare so the arch lintel narrows gracefully in the middle!
                    double portal_flare = 1.0 + 0.56 * (u_norm * u_norm);
                    double crown_flare = 1.0 + 0.20 * (u_norm * u_norm);

                    for (int j = iy0; j < iy1; ++j) {
                        double Y = y0_up + double(j) * step_m;
                        double v = Y - cy;
                        double nm = fbm_m.eval(X, Y * 0.55, Z);
                        double n_rid = fbm_f.eval_ridged(X, Y, Z);
                        double p_blk = poly_arch.eval(X, Y, Z, nm, 1.35, 1.30, 0.85);

                        // Basal Dewey-Bridge sapping parting + crisp polyhedral stone facets!
                        double basal_seam = is_sand ? (1.85 * smoothstep(-4.5, 1.2, v - 0.5 * nm) * (1.0 - smoothstep(2.2, 4.5, v - 0.5 * nm))) : 0.0;
                        double hw_local = hw * portal_flare + basal_seam + 1.15 * p_blk;
                        double hh_local = hh * crown_flare + 0.90 * p_blk;

                        double w_skew = w + asym * hw + 1.45 * nm;
                        double wn = w_skew / std::max(hw_local, 2.5);
                        double arch_curve = std::max(0.0, 1.0 - (is_sand ? 0.88 : 0.94) * wn * wn);
                        // Crisp curved exfoliation spall scars parallel to the arch intrados:
                        double ring_spall = 1.45 * smoothstep(0.28, 0.33, arch_curve * (1.0 - 0.32 * std::abs(u_norm)))
                                          + 1.15 * smoothstep(0.62, 0.67, arch_curve);

                        double v_fl = -1.2 + 2.1 * std::min(wn * wn, 1.4) - 0.06 * std::abs(u) + 0.42 * nm + 0.25 * n_rid;
                        double v_crown = v_fl + hh_local * std::pow(arch_curve, 0.84) + ring_spall;

                        double d_sides = (std::abs(wn) - 1.0) * std::min(hw_local * 0.58, 9.5);
                        double d_roof = (v - v_crown) * 0.88 - 0.28 * n_rid;
                        double d_opening = smax_poly(d_sides, d_roof, 0.20);
                        double d_arch = smax_poly(smax_poly(d_opening, v_fl - v, 0.22), d_ends, 0.35);

                        size_t idx = size_t(i) * stride_x + size_t(j) * stride_y + size_t(k);
                        if (d_arch < void_io[idx]) void_io[idx] = d_arch;
                    }
                }
            }
        });
    }
}

// style_id: 0=sedimentary, 1=coastal_notch, 2=karst_tower, 3=columnar_basalt
// Sculpted by two-tier 3D Jittered-Voronoi Polyhedral Rock Cleavage (`18x42 m` macro buttress prows + `6x13.5 m`
// meso angular stone facets + deep tectonic V-fissures) and discontinuous joint-terminated overhangs!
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
    double* natural_sdf_io        // (sx, sy, sz)
) {
    (void)bed_spacing_m;
    const size_t stride_x = size_t(sy) * size_t(sz);
    const size_t stride_y = size_t(sz);
    const size_t n_xz = size_t(sx) * size_t(sz);

    // Single clean bare-rock slope gate (`>= 36..44 deg`, NO double-squaring that kills 40-deg peaks,
    // and ZERO bleed onto <34 deg grassy plains!):
    const double eff_min_sl = std::max(min_slope_deg - 2.0, (style_id == 2) ? 33.0 : 36.0);
    std::vector<double> raw_gate(n_xz, 0.0);
    bool any_gate = false;
    for (size_t m = 0; m < n_xz; ++m) {
        double sg = smoothstep(eff_min_sl, eff_min_sl + 8.5, slope_deg_xz[m]);
        double dg = smoothstep(min_drop_m * 0.75, min_drop_m * 0.75 + 12.0, drop_xz[m]);
        double g = sg * dg;
        // For karst towers & sea-cliffs, also allow basal notch evaluation right at the cliff foot (`slope >= 18 deg` & `drop >= 14 m`)!
        if ((style_id == 1 || style_id == 2) && drop_xz[m] > 13.0 && slope_deg_xz[m] > 18.0) {
            g = std::max(g, 0.35 * smoothstep(18.0, 30.0, slope_deg_xz[m]));
        }
        raw_gate[m] = g;
        if (g > 1e-4) any_gate = true;
    }
    if (!any_gate) return;

    std::vector<double> xz_gate(n_xz, 0.0);
    gauss_blur_2d(raw_gate.data(), xz_gate.data(), sx, sz, std::max(1.0, 2.0 / std::max(step_m, 0.5)));
    for (size_t m = 0; m < n_xz; ++m) {
        double floor_sl = (style_id == 1 || style_id == 2) ? 18.0 : 34.5;
        double hard_sl = smoothstep(floor_sl, floor_sl + 8.0, slope_deg_xz[m]);
        xz_gate[m] *= hard_sl * (edge_f ? edge_f[m] : 1.0);
    }

    // Wide 48 m rim/foot envelope so full cliff faces from footslope to caprock rim get bold 3D sculpture!
    int win_rim = std::max(9, int(std::llround(48.0 / std::max(step_m, 0.5))));
    std::vector<double> h_loc_min(n_xz), h_loc_max(n_xz);
    box_minmax_2d(ht_base, h_loc_min.data(), h_loc_max.data(), sx, sz, win_rim);

    // Local tower-foot plain elevation (`76 m` window minimum) for Tropical Fenglin basal phreatic swamp notches:
    std::vector<double> h_karst_foot;
    if (style_id == 2) {
        int win_ft = std::max(11, int(std::llround(76.0 / std::max(step_m, 0.5))));
        std::vector<double> ft_min(n_xz), ft_max(n_xz);
        box_minmax_2d(ht_base, ft_min.data(), ft_max.data(), sx, sz, win_ft);
        h_karst_foot.resize(n_xz, 0.0);
        gauss_blur_2d(ft_min.data(), h_karst_foot.data(), sx, sz, std::max(2.0, 14.0 / std::max(step_m, 0.5)));
    }

    RockFbm3Bank fbm_lens, fbm_macro, fbm_fine;
    const double w_lens[2] = {110.0, 48.0}, a_lens[2] = {0.90, 0.48};
    const double w_mac[2]  = {62.0, 25.0},  a_mac[2]  = {1.35, 0.58};
    const double w_fin[2]  = {9.5, 3.6},    a_fin[2]  = {0.55, 0.25};
    fbm_lens.init(uint64_t(seed + 61), w_lens, a_lens, 2);
    fbm_macro.init(uint64_t(seed + 13), w_mac, a_mac, 2);
    fbm_fine.init(uint64_t(seed + 37), w_fin, a_fin, 2);

    // Two-scale 3D Jittered-Voronoi Polyhedral Rock Cleavage:
    // 1) Macro Buttress Prows & Deep Vertical Chimneys (`13.5 x 34 m` tall monolith blocks -> breaks up smooth silos!)
    // 2) Meso Angular Rock Facets (`5.5 x 12.5 m` crisp stone cleavage faces & joints!)
    PolyhedralVoronoiRock3D poly_macro, poly_meso;
    poly_macro.init(uint64_t(seed + 109), (style_id == 2) ? 13.5 : 13.8, (style_id == 2) ? 36.0 : 34.0);
    poly_meso.init(uint64_t(seed + 223),  (style_id == 2) ? 5.6  : 5.6,  (style_id == 2) ? 13.5 : 12.5);

    uint64_t st = splitmix64(uint64_t(seed));
    auto u_rng = [&](double lo, double hi) {
        double u = double(splitmix64(st += 0x9E3779B97F4A7C15ULL) >> 11) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * u;
    };
    double a0_col = u_rng(0.0, PI / 3.0);
    // Pure world-coordinate tectonic fold (100% chunk-origin invariant across Pilgrim 32^3 chunks & multi-brick landscapes!)
    auto eval_tectonic_dip = [](double wx, double wz) -> double {
        return 6.5 * std::sin(wx * 0.0021 - wz * 0.0016) + 3.8 * std::cos(wx * 0.0013 + wz * 0.0019);
    };

    parallel_for(sx, [&](int i0, int i1, int) {
        for (int i = i0; i < i1; ++i) {
            double X = x0_w + double(i) * step_m;
            for (int k = 0; k < sz; ++k) {
                size_t m = size_t(i) * size_t(sz) + size_t(k);
                double g_xz = xz_gate[m];
                if (g_xz <= 1e-4) continue;
                double Z = z0_w + double(k) * step_m;
                double rock_wall_g = smoothstep(35.0, 46.0, slope_deg_xz[m]) * (edge_f ? edge_f[m] : 1.0);

                double rim_top = h_loc_max[m] - 1.5;
                int jy0 = std::max(0, int(std::floor((h_loc_min[m] - 14.0 - y0_up) / step_m)));
                int jy1 = std::min(sy, int(std::ceil((h_loc_max[m] + 8.0 - y0_up) / step_m)) + 1);

                double col_step_val = 0.0;
                if (style_id == 3) {
                    const double col_d = 4.6;
                    for (int kj = 0; kj < 3; ++kj) {
                        double ang = a0_col + double(kj) * (PI / 3.0);
                        double cc = (X * std::cos(ang) + Z * std::sin(ang)) / col_d;
                        double cid = std::floor(cc);
                        double fr = cc - cid;
                        double gr = std::exp(-std::pow(std::min(fr, 1.0 - fr) * col_d / 0.38, 2.0));
                        col_step_val += 0.45 * std::sin(cid * 19.13 + double(kj) * 7.7) + 0.68 * gr;
                    }
                    col_step_val = clampd(col_step_val, -0.35, 1.35);
                }

                // Sharp-crested vertical limestone karren blades & solution chimneys (`1 - |sin|` ridged rills!)
                double karst_flute = 0.0;
                if (style_id == 2) {
                    double w_ch = 0.65 * std::sin(X * 0.046 - Z * 0.037) + 0.40 * std::cos(X * 0.021 + Z * 0.029);
                    double s1 = 1.0 - std::abs(std::sin((X * 0.84 + Z * 0.54 + 4.5 * w_ch) * (PI / 7.8)));
                    double s2 = 1.0 - std::abs(std::sin((-X * 0.51 + Z * 0.86 - 3.4 * w_ch) * (PI / 4.3) + 1.4));
                    karst_flute = 1.15 * std::pow(s1, 2.2) + 0.65 * std::pow(s2, 2.4) - 0.35;
                }

                for (int j = jy0; j < jy1; ++j) {
                    size_t idx = size_t(i) * stride_x + size_t(j) * stride_y + size_t(k);
                    double d0 = natural_sdf_io[idx];
                    if (std::abs(d0) > 22.0) continue;
                    double near_3d = std::exp(-(d0 * d0) / (15.5 * 15.5));

                    double Y = y0_up + double(j) * step_m;
                    double rim_p = clampd((rim_top - Y) / 3.2, 0.0, 1.0);
                    if (rim_p <= 1e-4 && style_id != 1 && style_id != 2) continue;

                    double n_lens = fbm_lens.eval(X, Y * 0.22, Z);
                    double n_macro = fbm_macro.eval(X, Y * 0.25, Z);
                    double n_rid = fbm_fine.eval_ridged(X, Y, Z);

                    uint64_t mac_id = 0;
                    double p_mac = poly_macro.eval(X, Y, Z, n_macro, 2.65, 2.85, 1.55, &mac_id);
                    double p_mes = poly_meso.eval(X, Y, Z, n_macro * 0.6, 1.15, 1.10, 0.78, nullptr);
                    double poly_rock = (p_mac + p_mes + 0.42 * n_rid) * rock_wall_g * std::max(rim_p, 0.15);

                    // Optional alcove-hosted master caprock overhang (joint-terminated & asymmetric!)
                    double tec_dip = eval_tectonic_dip(X, Z);
                    double mb_val = 0.0;
                    if (n_master_beds > 0 && master_beds && style_id == 0) {
                        double dip_mb = tec_dip + 1.8 * n_lens;
                        double cell_m = double((mac_id >> 19) & 0xFFFFULL) * (1.0 / 65535.0);
                        double lens_mb = smoothstep(-0.12, 0.48, n_lens + 0.35 * (cell_m - 0.4));
                        for (int b = 0; b < n_master_beds; ++b) {
                            double dy_mb = (Y + dip_mb) - master_beds[b];
                            double seam = smoothstep(-16.0, 0.6, dy_mb) * (1.0 - smoothstep(1.4, 3.8, dy_mb));
                            mb_val = std::max(mb_val, 0.78 * max_recess_m * seam * lens_mb * rock_wall_g);
                        }
                    }

                    double delta = 0.0;
                    if (style_id == 1) {
                        // Wave-cut intertidal coastal notch right at sea level + bold 3D polyhedral sea-cliff buttresses!
                        double h_sea = Y - sea_level;
                        double notch = smoothstep(-5.0, 0.8, h_sea) * (1.0 - smoothstep(1.8, 4.2, h_sea));
                        double z_st = Y + tec_dip + 1.4 * n_macro;
                        double lens_seam = eval_aperiodic_lenticular_seam(X, Y, Z, z_st, n_lens, mac_id, uint64_t(seed + 31));
                        delta = max_recess_m * (1.05 * notch * g_xz + 0.55 * lens_seam * rock_wall_g) + 0.95 * poly_rock;
                    } else if (style_id == 2) {
                        // Tropical Fenglin Reef-Limestone Tower Karst (Yangshuo / Ha Long):
                        // 1) Clean, deep 5.5-7 m basal phreatic swamp corrosion notch right at the tower's valley-floor foot!
                        // 2) Vertical dissolution karren blades & 3D tafoni pockets ABOVE the basal notch (zero jagged foot spikes!)
                        double z_foot = h_karst_foot.empty() ? h_loc_min[m] : h_karst_foot[m];
                        double dy_bas = Y - (z_foot + 2.6);
                        double basal = smoothstep(-4.5, 1.6, dy_bas) * (1.0 - smoothstep(3.4, 7.2, dy_bas));
                        double above_notch = smoothstep(5.5, 13.0, dy_bas);
                        double tafoni = std::max(0.0, fbm_macro.eval(X * 2.0, Y * 1.6, Z * 2.0) - 0.28);
                        double fl_gate = smoothstep(-0.25, 0.38, n_macro) * above_notch;
                        delta = max_recess_m * (1.10 * basal * g_xz + 0.36 * tafoni * rock_wall_g * above_notch)
                              + (0.72 * poly_rock + 1.15 * karst_flute * fl_gate) * rock_wall_g;
                    } else if (style_id == 3) {
                        // Columnar flood-basalt cliffs: crisp hexagonal basalt colonnades + rare lava-flow overhang!
                        double flow_z = Y + tec_dip + 1.1 * n_macro;
                        double flow_seam = eval_aperiodic_lenticular_seam(X, Y, Z, flow_z, n_lens, mac_id, uint64_t(seed + 59));
                        delta = (max_recess_m * (0.55 * flow_seam + 0.45 * col_step_val) + 0.55 * poly_rock) * rock_wall_g;
                    } else {
                        // Massive Canyon & Slickrock Sandstone Monoliths (Dead Horse Point / Zion / Moab):
                        // Towering sharp-edged 3D polyhedral buttress prows, deep vertical chimneys & joint-bounded overhangs!
                        double z_st = Y + tec_dip + 1.6 * n_macro;
                        double lens_seam = eval_aperiodic_lenticular_seam(X, Y, Z, z_st, n_lens, mac_id, uint64_t(seed + 73));
                        double ovh = std::max(0.85 * max_recess_m * lens_seam * rock_wall_g * rim_p, mb_val);
                        delta = ovh + 1.05 * poly_rock;
                    }

                    natural_sdf_io[idx] = d0 + delta * near_3d;
                }
            }
        }
    });
}

// Certified maximum horizontal/vertical overhang reach (in meters) for uniform-block certifiers (e.g. Pilgrim):
inline double max_overhang_reach_m_cpp(int style_id) {
    switch (style_id) {
        case 1: return 10.5;  // coastal_notch
        case 2: return 11.0;  // karst_tower (deep basal swamp notch + karren)
        case 3: return 8.5;   // columnar_basalt
        default: return 11.0; // sedimentary (macro Voronoi buttresses + caprock overhangs)
    }
}

// Deterministic C++17 512 m macro-feature tile planner:
// Scans a coarse height patch `h_grid` (`ny x nx` at spacing `dx_m`, origin `(gx0_m, gz0_m)`) covering core tile
// `[tx0_m, tz0_m, tx1_m, tz1_m]` and outputs packed `alcoves_11` (up to `max_alcoves`) and `arches_10` (up to `max_arches`).
inline void plan_tile_features_cpp(
    const double* h_grid, int ny, int nx, double dx_m,
    double gx0_m, double gz0_m,
    double tx0_m, double tz0_m, double tx1_m, double tz1_m,
    int rock_id, int has_ocean, double sea_level, int64_t seed,
    double* alcoves_11_out, int max_alcoves, int* n_alcoves_out,
    double* arches_10_out, int max_arches, int* n_arches_out
) {
    if (n_alcoves_out) *n_alcoves_out = 0;
    if (n_arches_out) *n_arches_out = 0;
    if (!h_grid || ny < 8 || nx < 8 || (rock_id != 0 && rock_id != 1)) return;

    const size_t N = size_t(ny) * size_t(nx);
    std::vector<double> gx(N, 0.0), gz(N, 0.0), sl_deg(N, 0.0), h_sm(N, 0.0);
    constexpr double kRad2Deg = 57.29577951308232;
    for (int r = 1; r < ny - 1; ++r) {
        for (int c = 1; c < nx - 1; ++c) {
            size_t k = size_t(r) * size_t(nx) + size_t(c);
            double hx = (h_grid[k + 1] - h_grid[k - 1]) / (2.0 * dx_m);
            double hz = (h_grid[k + nx] - h_grid[k - nx]) / (2.0 * dx_m);
            gx[k] = hx;
            gz[k] = hz;
            sl_deg[k] = std::atan(std::hypot(hx, hz)) * kRad2Deg;
        }
    }
    gauss_blur_2d(h_grid, h_sm.data(), ny, nx, std::max(1.0, 18.0 / std::max(dx_m, 1.0)));

    int n_alc = 0;
    if (!has_ocean && alcoves_11_out && max_alcoves > 0) {
        struct Cand { double sc, px, py, pz, ix, iz; };
        std::vector<Cand> cands;
        for (int r = 2; r < ny - 2; ++r) {
            double pz = gz0_m + (double(r) + 0.5) * dx_m;
            if (pz < tz0_m + 36.0 || pz > tz1_m - 36.0) continue;
            for (int c = 2; c < nx - 2; ++c) {
                double px = gx0_m + (double(c) + 0.5) * dx_m;
                if (px < tx0_m + 36.0 || px > tx1_m - 36.0) continue;
                size_t k = size_t(r) * size_t(nx) + size_t(c);
                double sl = sl_deg[k];
                if (sl < 42.0) continue;
                double gn = std::max(std::hypot(gx[k], gz[k]), 1e-6);
                double nix = gx[k] / gn, niz = gz[k] / gn;
                int cu = std::clamp(int(std::floor((px + nix * 28.0 - gx0_m) / dx_m)), 1, nx - 2);
                int ru = std::clamp(int(std::floor((pz + niz * 28.0 - gz0_m) / dx_m)), 1, ny - 2);
                int cd = std::clamp(int(std::floor((px - nix * 26.0 - gx0_m) / dx_m)), 1, nx - 2);
                int rd = std::clamp(int(std::floor((pz - niz * 26.0 - gz0_m) / dx_m)), 1, ny - 2);
                double zh = h_grid[k];
                double rise_up = h_grid[size_t(ru) * size_t(nx) + size_t(cu)] - zh;
                double drop_dn = zh - h_grid[size_t(rd) * size_t(nx) + size_t(cd)];
                if (rise_up >= 15.0 && drop_dn >= 9.0) {
                    cands.push_back({sl + 0.45 * std::min(rise_up, 55.0), px, zh, pz, nix, niz});
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.sc > b.sc; });
        const double sizes[3][3] = {{78.0, 22.0, 17.5}, {58.0, 17.5, 14.0}, {68.0, 19.5, 15.5}};
        for (const auto& cd : cands) {
            if (n_alc >= max_alcoves) break;
            bool clash = false;
            for (int j = 0; j < n_alc; ++j) {
                const double* prev = alcoves_11_out + j * 11;
                if (std::hypot(cd.px - prev[0], cd.pz - prev[2]) < 185.0) { clash = true; break; }
            }
            if (clash) continue;
            const double* sz_p = sizes[n_alc % 3];
            uint64_t h_sd = splitmix64(uint64_t(seed) ^ uint64_t(int64_t(cd.px * 13.0) * 0x9E3779B97F4A7C15ULL) ^ uint64_t(int64_t(cd.pz * 17.0)));
            double* row = alcoves_11_out + n_alc * 11;
            row[0] = cd.px;
            row[1] = cd.py - 0.35 * sz_p[2];
            row[2] = cd.pz;
            row[3] = cd.ix;
            row[4] = cd.iz;
            row[5] = sz_p[1];  // depth_m
            row[6] = sz_p[0];  // width_m
            row[7] = sz_p[2];  // height_m
            row[8] = 1.65;     // arch_power
            row[9] = ((h_sd & 3ULL) == 0ULL) ? 1.0 : 0.0;  // cavern_throat
            row[10] = double(int64_t(h_sd & 0x7FFFFFULL));
            ++n_alc;
        }
        if (n_alcoves_out) *n_alcoves_out = n_alc;
    }

    if (arches_10_out && max_arches > 0) {
        int n_arc = 0;
        double best_sc = -1.0;
        double best_row[10] = {};
        for (int r = 2; r < ny - 2; ++r) {
            double pz = gz0_m + (double(r) + 0.5) * dx_m;
            if (pz < tz0_m + 38.0 || pz > tz1_m - 38.0) continue;
            for (int c = 2; c < nx - 2; ++c) {
                double px = gx0_m + (double(c) + 0.5) * dx_m;
                if (px < tx0_m + 38.0 || px > tx1_m - 38.0) continue;
                size_t k = size_t(r) * size_t(nx) + size_t(c);
                double prom = h_grid[k] - h_sm[k];
                if (prom < 8.5) continue;
                bool near_alc = false;
                for (int j = 0; j < n_alc; ++j) {
                    const double* al = alcoves_11_out + j * 11;
                    if (std::hypot(px - al[0], pz - al[2]) < 120.0) { near_alc = true; break; }
                }
                if (near_alc) continue;
                double zt = h_grid[k];
                for (int az_i = 0; az_i < 5; ++az_i) {
                    double ang = double(az_i) * (PI / 5.0);
                    double ux_a = std::cos(ang), uz_a = std::sin(ang);
                    double tx_a = -uz_a, tz_a = ux_a;
                    auto samp = [&](double wx, double wz) -> double {
                        int cc = std::clamp(int(std::floor((wx - gx0_m) / dx_m)), 0, nx - 1);
                        int rr = std::clamp(int(std::floor((wz - gz0_m) / dx_m)), 0, ny - 1);
                        return h_grid[size_t(rr) * size_t(nx) + size_t(cc)];
                    };
                    double z_spine = std::min({zt, samp(px - tx_a * 16.0, pz - tz_a * 16.0), samp(px + tx_a * 16.0, pz + tz_a * 16.0)});
                    double z_base = std::max(samp(px - ux_a * 26.0, pz - uz_a * 26.0), samp(px + ux_a * 26.0, pz + uz_a * 26.0));
                    if (has_ocean) z_base = std::max(z_base, sea_level - 0.5);
                    double fin_drop = z_spine - z_base;
                    if (fin_drop >= 20.0) {
                        double arch_h = std::clamp(0.46 * fin_drop, 8.5, 17.5);
                        if (z_spine - (z_base + 1.2 + arch_h) >= 8.0) {
                            double sc = fin_drop + 0.65 * prom;
                            if (sc > best_sc) {
                                best_sc = sc;
                                uint64_t h_sd = splitmix64(uint64_t(seed + 306) ^ uint64_t(int64_t(px * 19.0)));
                                best_row[0] = px;
                                best_row[1] = z_base + 1.2;
                                best_row[2] = pz;
                                best_row[3] = ux_a;
                                best_row[4] = uz_a;
                                best_row[5] = std::clamp(1.35 * arch_h, 14.0, 26.0);
                                best_row[6] = arch_h;
                                best_row[7] = 84.0;
                                best_row[8] = (rock_id == 0) ? 0.0 : 1.0;  // is_sandstone
                                best_row[9] = double(int64_t(h_sd & 0x7FFFFFULL));
                            }
                        }
                    }
                }
            }
        }
        if (best_sc > 0.0) {
            std::memcpy(arches_10_out, best_row, 10 * sizeof(double));
            n_arc = 1;
        }
        if (n_arches_out) *n_arches_out = n_arc;
    }
}

// Halo-aware One-Call 3D Chunk Carver (`yomi_rt_carve_chunk_3d`):
// Host engine passes a 2D height patch `ht_padded` of shape `(sx + 2*pad_xz, sz + 2*pad_xz)` with grid step `step_m`
// centered around the `(sx, sy, sz)` voxel chunk at `(x0_w, y0_up, z0_w)`.
// Computes halo-consistent `slope_deg`, `drop_xz`, `h_loc_min/max`, `h_karst_foot`, 3D Voronoi polyhedral rock cleavage,
// discontinuous overhangs, alcoves, arches, and optional cave void intersection in a single multithreaded C++17 call!
inline void carve_chunk_3d_cpp(
    int style_id, double max_recess_m, double sea_level, int64_t seed,
    double x0_w, double y0_up, double z0_w,
    int sx, int sy, int sz, double step_m,
    const double* ht_padded, int pad_xz,
    const double* alcoves_11_opt, int n_alcoves,
    const double* arches_10_opt, int n_arches,
    const float* cave_void_f32_opt,
    float* sdf_out_f32
) {
    if (!ht_padded || !sdf_out_f32 || sx <= 0 || sy <= 0 || sz <= 0) return;
    pad_xz = std::max(0, pad_xz);
    const int px_n = sx + 2 * pad_xz;
    const int pz_n = sz + 2 * pad_xz;
    const size_t n_pad = size_t(px_n) * size_t(pz_n);

    // 1. Smooth padded heightfield slightly for clean gradient/slope computation & compute halo-exact drop_xz:
    std::vector<double> ht_sm(n_pad, 0.0), sl_pad(n_pad, 0.0), invn_core(size_t(sx) * size_t(sz), 1.0);
    gauss_blur_2d(ht_padded, ht_sm.data(), px_n, pz_n, std::max(0.85, 1.3 / std::max(step_m, 0.3)));
    constexpr double kRad2Deg = 57.29577951308232;
    for (int i = 0; i < px_n; ++i) {
        int i0 = std::max(0, i - 1), i1 = std::min(px_n - 1, i + 1);
        double dx_i = double(i1 - i0) * step_m;
        for (int k = 0; k < pz_n; ++k) {
            int k0 = std::max(0, k - 1), k1 = std::min(pz_n - 1, k + 1);
            double dz_k = double(k1 - k0) * step_m;
            double gx = (ht_sm[size_t(i1) * pz_n + k] - ht_sm[size_t(i0) * pz_n + k]) / std::max(dx_i, 1e-6);
            double gz = (ht_sm[size_t(i) * pz_n + k1] - ht_sm[size_t(i) * pz_n + k0]) / std::max(dz_k, 1e-6);
            double gr = std::hypot(gx, gz);
            sl_pad[size_t(i) * pz_n + k] = std::atan(gr) * kRad2Deg;
            if (i >= pad_xz && i < pad_xz + sx && k >= pad_xz && k < pad_xz + sz) {
                invn_core[size_t(i - pad_xz) * sz + size_t(k - pad_xz)] = 1.0 / std::sqrt(1.0 + gr * gr);
            }
        }
    }

    int win_drop = std::max(5, int(std::llround(22.0 / std::max(step_m, 0.5))));
    std::vector<double> d_min(n_pad), d_max(n_pad);
    box_minmax_2d(ht_padded, d_min.data(), d_max.data(), px_n, pz_n, win_drop);

    std::vector<double> ht_core(size_t(sx) * size_t(sz));
    std::vector<double> sl_core(size_t(sx) * size_t(sz));
    std::vector<double> drop_core(size_t(sx) * size_t(sz));
    for (int i = 0; i < sx; ++i) {
        for (int k = 0; k < sz; ++k) {
            size_t mp = size_t(i + pad_xz) * pz_n + size_t(k + pad_xz);
            size_t mc = size_t(i) * sz + size_t(k);
            ht_core[mc] = ht_padded[mp];
            sl_core[mc] = sl_pad[mp];
            drop_core[mc] = d_max[mp] - d_min[mp];
        }
    }

    // 2. Initialize 3D natural SDF & apply 3D Voronoi polyhedral rock cleavage + overhangs:
    const size_t total = size_t(sx) * size_t(sy) * size_t(sz);
    std::vector<double> nat_sdf(total, 0.0);
    const size_t stride_x = size_t(sy) * size_t(sz);
    parallel_for(sx, [&](int i0, int i1, int) {
        for (int i = i0; i < i1; ++i) {
            for (int k = 0; k < sz; ++k) {
                size_t mc = size_t(i) * sz + size_t(k);
                double h_v = ht_core[mc];
                double inv_v = invn_core[mc];
                for (int j = 0; j < sy; ++j) {
                    double Y = y0_up + double(j) * step_m;
                    nat_sdf[size_t(i) * stride_x + size_t(j) * sz + size_t(k)] = (Y - h_v) * inv_v;
                }
            }
        }
    });

    std::vector<double> master_beds;
    if (alcoves_11_opt && n_alcoves > 0) {
        master_beds.reserve(size_t(n_alcoves));
        for (int a = 0; a < n_alcoves; ++a) master_beds.push_back(alcoves_11_opt[a * 11 + 1] + 2.0);
    }
    double def_recess = (max_recess_m > 0.0) ? max_recess_m : ((style_id == 3) ? 4.6 : 6.2);
    double min_sl = (style_id == 2) ? 35.0 : 38.0;
    double min_dr = (style_id == 1) ? 12.0 : 14.0;

    add_overhang_recess_3d_cpp(
        style_id, def_recess, min_sl, min_dr, 36.0, sea_level, seed,
        master_beds.empty() ? nullptr : master_beds.data(), int(master_beds.size()),
        x0_w, y0_up, z0_w, sx, sy, sz, step_m,
        ht_core.data(), sl_core.data(), drop_core.data(), nullptr, nat_sdf.data()
    );

    // 3. Evaluate 3D voids (cave_void_f32_opt + alcoves + arches) and intersect crisply (`smax_poly(..., 0.18)`):
    const bool has_voids = (cave_void_f32_opt != nullptr) || (alcoves_11_opt && n_alcoves > 0) || (arches_10_opt && n_arches > 0);
    if (has_voids) {
        std::vector<double> void_buf(total, 1e9);
        if (cave_void_f32_opt) {
            for (size_t idx = 0; idx < total; ++idx) void_buf[idx] = double(cave_void_f32_opt[idx]);
        }
        if (alcoves_11_opt && n_alcoves > 0) {
            eval_alcove_void_3d_cpp(alcoves_11_opt, n_alcoves, x0_w, y0_up, z0_w, sx, sy, sz, step_m, void_buf.data());
        }
        if (arches_10_opt && n_arches > 0) {
            eval_arch_void_3d_cpp(arches_10_opt, n_arches, x0_w, y0_up, z0_w, sx, sy, sz, step_m, void_buf.data());
        }
        parallel_for(sx, [&](int i0, int i1, int) {
            for (int i = i0; i < i1; ++i) {
                size_t base = size_t(i) * stride_x;
                for (size_t m = 0; m < stride_x; ++m) {
                    sdf_out_f32[base + m] = float(smax_poly(nat_sdf[base + m], -void_buf[base + m], 0.18));
                }
            }
        });
    } else {
        for (size_t idx = 0; idx < total; ++idx) sdf_out_f32[idx] = float(nat_sdf[idx]);
    }
}

}  // namespace yomi::rt
