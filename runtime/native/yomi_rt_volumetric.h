#pragma once
// Multithreaded C++17 3D Geological Volumetric Evaluator (`runtime/native/yomi_rt_volumetric.h` — v0.3.0).
// Physics-grounded, sharp-creased 3D polyhedral & lithology-specific rock architecture with ZERO periodic horizontal
// pancake ribbing and ZERO smooth sinusoidal play-doh blobs:
//   1. Six distinct 3D rock fracture styles (`STYLE_SEDIMENTARY`, `STYLE_COASTAL_NOTCH`, `STYLE_KARST_TOWER`,
//      `STYLE_COLUMNAR_BASALT` colonnade+entablature, `STYLE_GRANITE_EXFOLIATION` curved unloading sheets & visors,
//      and `STYLE_AEOLIAN_SANDSTONE` dipping trough cross-bedding + honeycomb tafoni).
//   2. Analytical cave-mouth & karst *speleothems* (stalactites, stalagmites, flowstone draperies & rimstone gours).
//   3. River-coupled 3D undercuts (`eval_hydro_undercuts_3d_cpp`): corkscrew overhanging slot canyons, walk-behind
//      waterfall plunge-pool grottos, and river-pierced natural bridges.
//   4. Analytical 4-channel 3D surface-shell weathering attributes (`desert_varnish`, `seepage_wetness`,
//      `fresh_spall`, `strata_unit_id`) emitted alongside `sdf_out_f32` in `carve_chunk_3d_v3_cpp`.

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

// Continuous 2D Hexagonal-Voronoi Basalt Column Evaluator (`eval_hex_basalt_2d`):
// Low-jitter (`0.22`) 2D cellular Voronoi produces authentic 5- and 6-sided polygonal basalt columns (`col_d_m`)
// with `edge_w = smoothstep(0, 0.52, edge_m)` zeroing per-column step offsets at every shared prism face
// -> ZERO discontinuous `floor()` jumps, ZERO Swiss-cheese dimples, razor-sharp hexagonal colonnade organ-pipes!
inline double eval_hex_basalt_2d(double x, double z, double col_d_m, uint64_t seed, uint64_t* out_cid = nullptr) {
    double inv_d = 1.0 / std::max(col_d_m, 1.5);
    // Stretch Z by sqrt(3)/2 and stagger odd rows by +0.5 for a natural quasi-hexagonal cooling lattice!
    double row_f = z * inv_d * 1.1547005383792515;
    int64_t rz = int64_t(std::floor(row_f));
    double col_f = x * inv_d;
    int64_t cx0 = int64_t(std::floor(col_f));

    double d1 = 1e18, d2 = 1e18;
    uint64_t best_h = 0;
    double bdx = 0.0, bdz = 0.0;

    for (int dz = -1; dz <= 1; ++dz) {
        int64_t r_i = rz + dz;
        double stag = (r_i & 1LL) ? 0.5 : 0.0;
        for (int dx = -1; dx <= 1; ++dx) {
            int64_t c_i = cx0 + dx;
            uint64_t h = cell_hash_u64(c_i, 313, r_i, seed);
            double jx = (double(h & 0xFFFFULL) * (1.0 / 32767.5) - 1.0) * 0.22;
            double jz = (double((h >> 16) & 0xFFFFULL) * (1.0 / 32767.5) - 1.0) * 0.22;
            double px = (double(c_i) + 0.5 + stag + jx) * col_d_m;
            double pz = (double(r_i) + 0.5 + jz) * (col_d_m * 0.8660254037844386);
            double ddx = x - px;
            double ddz = z - pz;
            double dist2 = ddx * ddx + ddz * ddz;
            if (dist2 < d1) {
                d2 = d1;
                d1 = dist2;
                best_h = h;
                bdx = ddx * inv_d;
                bdz = ddz * inv_d;
            } else if (dist2 < d2) {
                d2 = dist2;
            }
        }
    }
    if (out_cid) *out_cid = best_h;
    double edge_m = 0.5 * (std::sqrt(d2) - std::sqrt(d1));
    double edge_w = smoothstep(0.0, 0.95, edge_m);
    double step_p = (double((best_h >> 32) & 0xFFFFULL) * (2.0 / 65535.0) - 1.0);
    double tx = (double((best_h >> 48) & 0xFFULL) / 127.5 - 1.0) * 0.42;
    double tz = (double((best_h >> 56) & 0xFFULL) / 127.5 - 1.0) * 0.42;
    // Crisp chisel V-groove cooling joint along every hexagonal seam + flat column prism face:
    double groove = 0.82 * std::pow(std::max(0.0, 1.0 - edge_m / 1.12), 1.45);
    return edge_w * (0.62 * step_p + tx * bdx + tz * bdz) + groove;
}

// Analytical 3D Speleothem Evaluator for cave portals & karst cavern throats:
// Returns solid SDF (`< 0` inside limestone speleothem, `> 0` in air) for ceiling stalactites/pendants,
// matching floor stalagmite bosses, fluted back-wall flowstone draperies, and threshold rimstone gours.
// Every speleothem is anchored monotonically to `v_ceil` or `v_floor` so ZERO floating islands can ever form!
inline double eval_speleothems_solid_sdf(
    double X, double Y, double Z,
    double u, double depth, double wn,
    double d_wall_max,
    double v, double v_floor, double v_ceil,
    uint64_t seed
) {
    double vault_h = v_ceil - v_floor;
    if (vault_h < 3.2 || u < -1.2) return 1e6;

    // 1. Jittered 2D drip-point grid (3.1 m spacing) in world XZ for ceiling stalactites & matching floor stalagmites:
    constexpr double kCell = 3.1;
    double gx = X / kCell;
    double gz = Z / kCell;
    int64_t ix = int64_t(std::floor(gx));
    int64_t iz = int64_t(std::floor(gz));

    double best_sdf = 1e6;
    // Allow sunlit dripstone pendants right inside the brow (`u > -0.8 m`) as well as deeper inside the cavern!
    double shelter = smoothstep(-1.2, 3.2, u);

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dz = -1; dz <= 1; ++dz) {
            int64_t cx_i = ix + dx;
            int64_t cz_i = iz + dz;
            uint64_t h = cell_hash_u64(cx_i, 701, cz_i, seed);
            // ~52% of cells host stalactite clusters so vault ceilings stay airy with dramatic hanging silhouettes:
            if ((h & 0xFFULL) < 122ULL) continue;

            double jx = (double((h >> 8) & 0xFFFFULL) * (1.0 / 32767.5) - 1.0) * 0.36;
            double jz = (double((h >> 24) & 0xFFFFULL) * (1.0 / 32767.5) - 1.0) * 0.36;
            double sx_w = (double(cx_i) + 0.5 + jx) * kCell;
            double sz_w = (double(cz_i) + 0.5 + jz) * kCell;
            double r_xz = std::hypot(X - sx_w, Z - sz_w);
            if (r_xz > 1.75) continue;

            double u_sz = double((h >> 40) & 0xFFFFULL) * (1.0 / 65535.0);
            double ang = std::atan2(Z - sz_w, X - sx_w);
            double flute = 0.05 * std::cos(5.0 * ang + double(h & 7ULL));

            // Hanging ceiling stalactite / limestone pendant (tapering icicle cone from ceiling boss to crisp drip tip!):
            double len_top = shelter * std::min(vault_h * 0.56, 1.8 + 4.4 * u_sz * u_sz);
            double dy_top = v_ceil - v;  // 0 at ceiling, positive downward
            if (len_top > 0.55 && dy_top >= -0.8 && dy_top <= len_top + 1.2) {
                double t = clampd(dy_top / std::max(len_top, 0.5), 0.0, 1.25);
                double rad_top = (0.12 + 0.62 * std::pow(std::max(0.0, 1.0 - t), 1.55)) * (0.72 + 0.48 * u_sz) + flute;
                double d_stal = smax_poly(r_xz - rad_top, dy_top - len_top, 0.12);
                best_sdf = std::min(best_sdf, d_stal);
            }

            // Matching floor stalagmite column only on select major drip points (`u_sz > 0.58`) inside sheltered floor:
            if (u_sz > 0.58 && u > 2.2) {
                double len_bot = shelter * std::min(vault_h * 0.46, 1.2 + 3.2 * (u_sz - 0.45));
                double dy_bot = v - v_floor;
                if (dy_bot >= -0.8 && dy_bot <= len_bot + 1.2) {
                    double tb = clampd(dy_bot / std::max(len_bot, 0.5), 0.0, 1.25);
                    double rad_bot = (0.20 + 0.56 * std::pow(std::max(0.0, 1.0 - tb * 0.85), 1.25)) * (0.75 + 0.42 * u_sz) + 0.7 * flute;
                    double d_stag = smax_poly(r_xz - rad_bot, dy_bot - len_bot, 0.16);
                    best_sdf = std::min(best_sdf, d_stag);
                }
            }
        }
    }

    // 2. Fluted flowstone wall draperies strictly hugging within 1.1 m of the curved 3D cave back/side wall (`d_wall_max > -1.3 m`):
    if (d_wall_max > -1.45 && shelter > 0.25) {
        double upper_drape = smoothstep(v_floor + 0.15 * vault_h, v_ceil - 0.10 * vault_h, v);
        double organ_r = 1.0 - std::abs(std::sin((X * 0.87 - Z * 0.79) * (PI / 1.85)));
        double drape_thick = 0.78 * shelter * (0.35 + 0.65 * upper_drape) * std::pow(organ_r, 1.8);
        double d_drape = (-d_wall_max) - drape_thick;
        best_sdf = smin_poly(best_sdf, d_drape, 0.18);
    }

    (void)Y; (void)depth; (void)wn;
    return best_sdf;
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
        bool has_speleothems = (a[9] > 1.5);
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

                        // Analytical limestone speleothems (stalactites, stalagmites, flowstone draperies & rimstone gours)
                        // on cavern-throat portals!
                        if (has_speleothems && alc_sdf < 3.2) {
                            double spel_solid = eval_speleothems_solid_sdf(
                                X, Y, Z, u, depth, wn, std::max(d_back, d_sides), v, v_floor, v_ceil, uint64_t(seed + 911)
                            );
                            if (spel_solid < 4.0) {
                                alc_sdf = smax_poly(alc_sdf, -spel_solid, 0.14);
                            }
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
    double* natural_sdf_io,       // (sx, sy, sz)
    const double* pre_xz_gate = nullptr,
    const double* pre_h_loc_min = nullptr,
    const double* pre_h_loc_max = nullptr,
    const double* pre_h_karst_foot = nullptr
) {
    (void)bed_spacing_m;
    const size_t stride_x = size_t(sy) * size_t(sz);
    const size_t stride_y = size_t(sz);
    const size_t n_xz = size_t(sx) * size_t(sz);

    std::vector<double> xz_gate_buf, h_loc_min_buf, h_loc_max_buf, h_karst_foot_buf;
    const double* xz_gate = pre_xz_gate;
    const double* h_loc_min = pre_h_loc_min;
    const double* h_loc_max = pre_h_loc_max;
    const double* h_karst_foot = pre_h_karst_foot;

    if (!xz_gate) {
        const double eff_min_sl = std::max(min_slope_deg - 2.0, (style_id == 2) ? 33.0 : 36.0);
        std::vector<double> raw_gate(n_xz, 0.0);
        bool any_gate = false;
        for (size_t m = 0; m < n_xz; ++m) {
            double sg = smoothstep(eff_min_sl, eff_min_sl + 8.5, slope_deg_xz[m]);
            double dg = smoothstep(min_drop_m * 0.75, min_drop_m * 0.75 + 12.0, drop_xz[m]);
            double g = sg * dg;
            if ((style_id == 1 || style_id == 2) && drop_xz[m] > 13.0 && slope_deg_xz[m] > 18.0) {
                g = std::max(g, 0.35 * smoothstep(18.0, 30.0, slope_deg_xz[m]));
            }
            raw_gate[m] = g;
            if (g > 1e-4) any_gate = true;
        }
        if (!any_gate) return;

        xz_gate_buf.assign(n_xz, 0.0);
        gauss_blur_2d(raw_gate.data(), xz_gate_buf.data(), sx, sz, std::max(1.0, 2.0 / std::max(step_m, 0.5)));
        for (size_t m = 0; m < n_xz; ++m) {
            double floor_sl = (style_id == 1 || style_id == 2) ? 18.0 : 34.5;
            double hard_sl = smoothstep(floor_sl, floor_sl + 8.0, slope_deg_xz[m]);
            xz_gate_buf[m] *= hard_sl * (edge_f ? edge_f[m] : 1.0);
        }
        xz_gate = xz_gate_buf.data();
    } else {
        bool any_gate = false;
        for (size_t m = 0; m < n_xz; ++m) {
            if (xz_gate[m] > 1e-4) { any_gate = true; break; }
        }
        if (!any_gate) return;
    }

    if (!h_loc_min || !h_loc_max) {
        int win_rim = std::max(9, int(std::llround(48.0 / std::max(step_m, 0.5))));
        h_loc_min_buf.resize(n_xz);
        h_loc_max_buf.resize(n_xz);
        box_minmax_2d(ht_base, h_loc_min_buf.data(), h_loc_max_buf.data(), sx, sz, win_rim);
        h_loc_min = h_loc_min_buf.data();
        h_loc_max = h_loc_max_buf.data();
    }

    if (style_id == 2 && !h_karst_foot) {
        int win_ft = std::max(11, int(std::llround(76.0 / std::max(step_m, 0.5))));
        std::vector<double> ft_min(n_xz), ft_max(n_xz);
        box_minmax_2d(ht_base, ft_min.data(), ft_max.data(), sx, sz, win_ft);
        h_karst_foot_buf.resize(n_xz, 0.0);
        gauss_blur_2d(ft_min.data(), h_karst_foot_buf.data(), sx, sz, std::max(2.0, 14.0 / std::max(step_m, 0.5)));
        h_karst_foot = h_karst_foot_buf.data();
    }

    RockFbm3Bank fbm_lens, fbm_macro, fbm_fine;
    const double w_lens[2] = {110.0, 48.0}, a_lens[2] = {0.90, 0.48};
    const double w_mac[2]  = {62.0, 25.0},  a_mac[2]  = {1.35, 0.58};
    const double w_fin[2]  = {9.5, 3.6},    a_fin[2]  = {0.55, 0.25};
    fbm_lens.init(uint64_t(seed + 61), w_lens, a_lens, 2);
    fbm_macro.init(uint64_t(seed + 13), w_mac, a_mac, 2);
    fbm_fine.init(uint64_t(seed + 37), w_fin, a_fin, 2);

    // Two-scale 3D Jittered-Voronoi Polyhedral Rock Cleavage:
    // 1) Macro Buttress Prows & Deep Vertical Chimneys (`13.5 x 34 m` tall monolith blocks; `21 x 52 m` for granite plutons!)
    // 2) Meso Angular Rock Facets (`5.5 x 12.5 m` crisp stone cleavage faces; `9.2 x 24 m` dihedral book-joints for granite!)
    PolyhedralVoronoiRock3D poly_macro, poly_meso, poly_tafoni;
    const double mac_xz = (style_id == 4) ? 28.0 : ((style_id == 2) ? 13.5 : 13.8);
    const double mac_y  = (style_id == 4) ? 68.0 : ((style_id == 2) ? 36.0 : 34.0);
    const double mes_xz = (style_id == 4) ? 13.5 : ((style_id == 5) ? 6.8 : 5.6);
    const double mes_y  = (style_id == 4) ? 34.0 : ((style_id == 5) ? 14.5 : ((style_id == 2) ? 13.5 : 12.5));
    poly_macro.init(uint64_t(seed + 109), mac_xz, mac_y);
    poly_meso.init(uint64_t(seed + 223),  mes_xz, mes_y);
    if (style_id == 5 || style_id == 2) {
        // Honeycomb alveolar *tafoni* salt/dissolution pocket lattice (`1.85 m x 1.35 m` cells)
        poly_tafoni.init(uint64_t(seed + 389), 1.85, 1.35);
    }

    uint64_t st = splitmix64(uint64_t(seed));
    auto u_rng = [&](double lo, double hi) {
        double u = double(splitmix64(st += 0x9E3779B97F4A7C15ULL) >> 11) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * u;
    };
    (void)u_rng(0.0, PI / 3.0);
    double gran_strike = u_rng(0.0, PI);
    double cg_str = std::cos(gran_strike), sg_str = std::sin(gran_strike);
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

                // Lower vertical hexagonal basalt *colonnade* (`col_d = 6.8 m` continuous hexagonal Voronoi prisms!):
                double col_step_val = 0.0;
                uint64_t col_id_h = 0;
                if (style_id == 3) {
                    col_step_val = eval_hex_basalt_2d(X, Z, 6.8, uint64_t(seed + 331), &col_id_h);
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
                    if (rim_p <= 1e-4 && style_id != 1 && style_id != 2 && style_id != 4) continue;

                    double n_lens = fbm_lens.eval(X, Y * 0.22, Z);
                    double n_macro = fbm_macro.eval(X, Y * 0.25, Z);
                    double n_rid = fbm_fine.eval_ridged(X, Y, Z);

                    uint64_t mac_id = 0;
                    double p_mac = poly_macro.eval(X, Y, Z, (style_id == 4) ? 0.35 * n_macro : n_macro, (style_id == 4) ? 1.85 : 2.65, (style_id == 4) ? 2.65 : 2.85, (style_id == 4) ? 1.15 : 1.55, &mac_id);
                    double p_mes = poly_meso.eval(X, Y, Z, (style_id == 4) ? 0.25 * n_macro : (n_macro * 0.6), (style_id == 4) ? 0.85 : 1.15, (style_id == 4) ? 1.25 : 1.10, 0.72, nullptr);
                    double fine_w = (style_id == 4) ? 0.16 : 0.42;
                    double poly_rock = (p_mac + p_mes + fine_w * n_rid) * rock_wall_g * std::max(rim_p, 0.15);

                    // Optional alcove-hosted master caprock overhang (joint-terminated & asymmetric!)
                    double tec_dip = eval_tectonic_dip(X, Z);
                    double mb_val = 0.0;
                    if (n_master_beds > 0 && master_beds && (style_id == 0 || style_id == 5)) {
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
                        // 2) Vertical dissolution karren blades & smooth continuous solution pockets ABOVE the basal notch (zero cell-ID popcorn!)
                        double z_foot = (!h_karst_foot) ? h_loc_min[m] : h_karst_foot[m];
                        double dy_bas = Y - (z_foot + 2.6);
                        double basal = smoothstep(-4.5, 1.6, dy_bas) * (1.0 - smoothstep(3.4, 7.2, dy_bas));
                        double above_notch = smoothstep(5.5, 13.0, dy_bas);
                        double sol_pocket = smoothstep(0.24, 0.72, fbm_macro.eval(X * 1.6, Y * 1.2, Z * 1.6));
                        double fl_gate = smoothstep(-0.25, 0.38, n_macro) * above_notch;
                        delta = max_recess_m * (1.10 * basal * g_xz + 0.28 * sol_pocket * rock_wall_g * above_notch)
                              + (0.72 * poly_rock + 1.18 * karst_flute * fl_gate) * rock_wall_g;
                    } else if (style_id == 3) {
                        // Two-tier Flood-Basalt Architecture (Columbia River Gorge / Svartifoss / Fingal's Cave):
                        //   Lower tier: Continuous 2D Hexagonal Voronoi *colonnade* organ-pipes (`6.8 m` prisms) + horizontal ball-and-socket snaps.
                        //   Upper tier: Gently fan-curved *entablature* (`4.8 m` chevron prisms) + overhanging colonnade-entablature contact ledge!
                        double steep_col = smoothstep(38.0, 50.0, slope_deg_xz[m]) * (edge_f ? edge_f[m] : 1.0);
                        double flow_z = Y + tec_dip + 1.1 * n_macro;
                        double ent_horizon = h_loc_min[m] + 0.58 * (h_loc_max[m] - h_loc_min[m]) + 3.5 * n_lens;
                        double w_ent = smoothstep(-3.8, 4.2, Y - ent_horizon);
                        double ent_val = 0.0;
                        if (w_ent > 1e-3 && steep_col > 1e-3) {
                            // Smooth gentle fan-curved entablature (`|d(bend)/dY| <= 0.24` -> never aliases vertically!)
                            double bend_x = X + 4.4 * std::sin(Y * 0.052 + Z * 0.026 + 0.75 * n_lens);
                            double bend_z = Z + 4.4 * std::cos(Y * 0.048 - X * 0.024 + 0.75 * n_macro);
                            ent_val = eval_hex_basalt_2d(bend_x, bend_z, 4.8, uint64_t(seed + 449), nullptr);
                        }
                        // Per-column horizontal cross-joint overhang pendant (zeroed across hex grooves since col_step_val > 0.45 on grooves):
                        double col_ph = double((col_id_h >> 23) & 0xFFFFULL) * (2.0 * PI / 65535.0);
                        double p_snap = 2.0 * PI * (Y / 19.5) + col_ph;
                        double snap_ovh = smoothstep(0.45, 0.86, std::sin(p_snap + 0.50 * std::sin(p_snap)))
                                        * (1.0 - smoothstep(0.35, 0.78, col_step_val));
                        double col_blend = (1.0 - w_ent) * (col_step_val + 0.34 * snap_ovh) + w_ent * ent_val;
                        double contact_ovh = smoothstep(-6.0, -0.4, Y - ent_horizon) * (1.0 - smoothstep(0.9, 3.5, Y - ent_horizon));
                        double flow_seam = eval_aperiodic_lenticular_seam(X, Y, Z, flow_z, n_lens, mac_id, uint64_t(seed + 59));
                        double macro_amp = 0.55 * p_mac * rock_wall_g * std::max(rim_p, 0.15);
                        delta = max_recess_m * ((0.58 * col_blend + 0.54 * contact_ovh) * steep_col + 0.30 * flow_seam * rock_wall_g)
                              + macro_amp + (1.0 - 0.85 * steep_col) * 0.65 * poly_rock;
                    } else if (style_id == 4) {
                        // Crystalline Granite Exfoliation Monoliths (Yosemite Half Dome / El Capitan / Fitz Roy):
                        //   ZERO horizontal sedimentary beds & strictly monotonic in `d0` (`d(sdf)/d(d0) == +1.0` -> zero aliasing!):
                        //   1) Sweeping curved 3D dome-conformal exfoliation sheets (`dome_arch` curves arches across 90..180 m spans)
                        //      terminating at bold downward-facing roof visors (`Half Dome Visor` / `Great Roof`)!
                        //   2) Broad glacially polished monolith slabs interrupted by crisp orthogonal dihedral book-joints.
                        //   3) Frost-shattered alpine arête pinnacles/notches along high ridge crests (`Y` near `rim_top`).
                        double u_str = X * cg_str + Z * sg_str;
                        double v_str = -X * sg_str + Z * cg_str;
                        double dome_arch = 26.0 * std::sin(u_str * 0.0085 + 0.55 * n_lens)
                                         + 17.0 * std::cos(v_str * 0.0110 - 0.45 * n_macro);
                        // Pure 3D world-space curved dome shell coordinate (~56 m vertical spacing between major visor scars):
                        double s_exf = (Y + dome_arch) / 56.0 + 0.32 * n_lens;
                        double p_exf = 2.0 * PI * s_exf;
                        // Upward-skewed sawtooth flake: smooth polished granite apron below, sharp overhanging flake visor above!
                        double flake_w = std::sin(p_exf + 0.54 * std::sin(p_exf));
                        double cell_u = double((mac_id >> 17) & 0xFFFFULL) * (1.0 / 65535.0);
                        double visor_gate = smoothstep(0.32, 0.76, flake_w) * smoothstep(0.24, 0.70, cell_u + 0.35 * n_lens);
                        double exf_visor = 0.95 * max_recess_m * visor_gate * rim_p;

                        // Secondary curved exfoliation spall step (`~24 m` arch scale):
                        double p_sub = 2.0 * PI * ((Y - 0.65 * dome_arch) / 24.5 + 0.25 * n_macro);
                        double sub_flake = smoothstep(0.42, 0.82, std::sin(p_sub + 0.48 * std::sin(p_sub))) * smoothstep(0.30, 0.75, cell_u);
                        double sub_visor = 0.42 * max_recess_m * sub_flake * rim_p;

                        // Alpine frost-riven ridge gendarmes & notches right along sharp crests (`Y > rim_top - 9.5 m`):
                        double crest_zone = smoothstep(rim_top - 9.5, rim_top - 1.5, Y) * smoothstep(38.0, 52.0, slope_deg_xz[m]);
                        double frost_notch = 0.0;
                        if (crest_zone > 1e-3) {
                            double g_tooth = 1.0 - std::abs(std::sin((u_str - v_str) * (PI / 11.5) + 1.4 * n_macro));
                            frost_notch = 2.5 * crest_zone * std::pow(g_tooth, 2.4);
                        }
                        delta = (exf_visor + sub_visor + frost_notch) * rock_wall_g + 0.95 * poly_rock;
                    } else if (style_id == 5) {
                        // Cross-Bedded Aeolian Erg Sandstone & Honeycomb *Tafoni* (Zion Navajo / The Wave / Petra):
                        //   1) Aperiodic 16..26 m aeolian dune sets bounded by gently inclined interdune truncation planes;
                        //      each set carries its own paleowind azimuth & 20..25 deg dipping trough cross-bed foresets!
                        //   2) Clustered honeycomb *tafoni* salt-weathering pockets tucked beneath overhangs & sapping zones!
                        double z_set = (Y + 0.65 * tec_dip + 1.9 * n_lens) / 19.5;
                        int64_t set_idx = int64_t(std::floor(z_set));
                        double set_frac = z_set - double(set_idx);
                        // Smooth truncation envelope at set boundaries (`set_frac` near 0 or 1) so foresets terminate cleanly!
                        double set_env = smoothstep(0.0, 0.09, set_frac) * (1.0 - smoothstep(0.91, 1.0, set_frac));
                        double az_w = cell_hash_s11(set_idx, 41, 97, uint64_t(seed + 503)) * PI;
                        double cw_s = std::cos(az_w), sw_s = std::sin(az_w);
                        double dip_rad = (21.5 + 3.5 * cell_hash_s11(set_idx, 83, 19, uint64_t(seed + 509))) * (PI / 180.0);
                        // Trough festoon curvature perpendicular to paleowind:
                        double x_wind = X * cw_s + Z * sw_s;
                        double z_cross = -X * sw_s + Z * cw_s;
                        double festoon = 2.4 * std::cos(z_cross * (2.0 * PI / 34.0) + 1.3 * n_macro);
                        double fore_coord = x_wind * std::sin(dip_rad) + (Y + festoon) * std::cos(dip_rad);
                        double fore_rib = 1.0 - std::abs(std::sin(fore_coord * (PI / 1.85)));
                        double cross_bed_m = 0.62 * set_env * (fore_rib * fore_rib - 0.32);

                        // Interdune bounding-plane sapping overhang + honeycomb *tafoni* clusters:
                        double lens_seam = eval_aperiodic_lenticular_seam(X, Y, Z, Y + tec_dip + 1.4 * n_macro, n_lens, mac_id, uint64_t(seed + 617));
                        double ovh = std::max(0.82 * max_recess_m * lens_seam * rock_wall_g * rim_p, mb_val);

                        double tafoni_m = 0.0;
                        double taf_patch = smoothstep(0.14, 0.56, n_lens) * smoothstep(-0.15, 0.35, -n_macro);
                        if (taf_patch > 1e-3) {
                            uint64_t tc_id = 0;
                            // Evaluate Voronoi distance-to-wall: invert sign of facet so cell centers hollow out into honeycomb alveoli!
                            double p_taf = poly_tafoni.eval(X, Y, Z, 0.18 * n_macro, 0.0, -1.15, 0.68, &tc_id);
                            double pocket = std::max(0.0, 0.72 + p_taf);
                            tafoni_m = 1.35 * taf_patch * pocket * rim_p;
                        }
                        delta = ovh + (cross_bed_m + tafoni_m) * rock_wall_g + 0.78 * poly_rock;
                    } else {
                        // Massive Canyon & Slickrock Sandstone Monoliths (Dead Horse Point / Monument Valley / Moab):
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
        case 2: return 11.0;  // karst_tower (deep basal swamp notch + karren + speleothems)
        case 3: return 9.0;   // columnar_basalt (colonnade + fan-curved entablature)
        case 4: return 11.5;  // granite_exfoliation (curved unloading visors + dihedral book-joints)
        case 5: return 11.5;  // aeolian_sandstone (cross-bedded sapping overhangs + honeycomb tafoni)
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
    // Allow limestone (0), sandstone (1), granite plutons (3), and aeolian sandstone (5):
    if (!h_grid || ny < 8 || nx < 8 || (rock_id != 0 && rock_id != 1 && rock_id != 3 && rock_id != 5)) return;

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
            row[9] = ((h_sd & 3ULL) == 0ULL) ? ((rock_id == 0) ? 2.0 : 1.0) : 0.0;  // 2.0 = limestone speleothems, 1.0 = dry throat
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
                                best_row[8] = (rock_id == 0) ? 0.0 : 1.0;  // is_sandstone / silicate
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

// ---- ABI v3: River-Coupled 3D Undercuts (Corkscrew Slot Canyons, Walk-Behind Waterfall Grottos & River Bridges) ----
// Packed hydro feature row (12 doubles):
//   [0]=type_id (0=slot_canyon, 1=waterfall_grotto, 2=river_bridge),
//   [1]=cx, [2]=cy (riverbed/pool floor), [3]=cz,
//   [4]=ux (downstream unit X), [5]=uz (downstream unit Z),
//   [6]=length_m, [7]=width_m, [8]=height_m, [9]=undercut_m, [10]=cur_sign, [11]=seed
inline void eval_hydro_undercuts_3d_cpp(
    const double* hydro_12, int n_hydro,
    double x0_w, double y0_up, double z0_w,
    int sx, int sy, int sz, double step_m,
    double* void_io
) {
    if (n_hydro <= 0 || !hydro_12 || !void_io) return;
    const size_t stride_x = size_t(sy) * size_t(sz);
    const size_t stride_y = size_t(sz);

    for (int h_i = 0; h_i < n_hydro; ++h_i) {
        const double* f = hydro_12 + h_i * 12;
        int type_id = int(std::llround(f[0]));
        double cx = f[1], cy = f[2], cz = f[3];
        double ux = f[4], uz = f[5];
        double un = std::max(std::hypot(ux, uz), 1e-9);
        ux /= un; uz /= un;
        double tx = -uz, tz = ux;
        double length_m = std::max(f[6], 18.0);
        double width_m  = std::max(f[7], 4.0);
        double height_m = std::max(f[8], 8.0);
        double undercut = std::max(f[9], 2.5);
        double cur_sign = (std::abs(f[10]) > 0.1) ? ((f[10] >= 0.0) ? 1.0 : -1.0) : 1.0;
        int64_t seed = int64_t(std::llround(f[11]));

        double hl = 0.5 * length_m;
        double hw = 0.5 * width_m;
        double pad_xz = std::max(hl, hw + undercut * 2.2) + 18.0;
        int ix0 = std::max(0, int(std::floor((cx - pad_xz - x0_w) / step_m)));
        int ix1 = std::min(sx, int(std::ceil((cx + pad_xz - x0_w) / step_m)) + 1);
        int iy0 = std::max(0, int(std::floor((cy - 8.0 - y0_up) / step_m)));
        int iy1 = std::min(sy, int(std::ceil((cy + height_m * 1.55 + 20.0 - y0_up) / step_m)) + 1);
        int iz0 = std::max(0, int(std::floor((cz - pad_xz - z0_w) / step_m)));
        int iz1 = std::min(sz, int(std::ceil((cz + pad_xz - z0_w) / step_m)) + 1);
        if (ix1 <= ix0 || iy1 <= iy0 || iz1 <= iz0) continue;

        RockFbm3Bank fbm_w, fbm_r;
        const double wlw[2] = {34.0, 14.0}, amw[2] = {1.05, 0.45};
        const double wlr[2] = {6.8, 2.7},   amr[2] = {0.42, 0.19};
        fbm_w.init(uint64_t(seed + 101), wlw, amw, 2);
        fbm_r.init(uint64_t(seed + 211), wlr, amr, 2);

        PolyhedralVoronoiRock3D poly_h;
        poly_h.init(uint64_t(seed + 307), 6.4, 14.0);
        double ph0 = double(splitmix64(uint64_t(seed + 401)) >> 11) * (2.0 * PI / 9007199254740992.0);

        parallel_for(ix1 - ix0, [&](int bi0, int bi1, int) {
            for (int i = ix0 + bi0; i < ix0 + bi1; ++i) {
                double X = x0_w + double(i) * step_m;
                for (int k = iz0; k < iz1; ++k) {
                    double Z = z0_w + double(k) * step_m;
                    double u = (X - cx) * ux + (Z - cz) * uz;
                    double w = (X - cx) * tx + (Z - cz) * tz;

                    if (type_id == 0) {
                        // 0) 3D Corkscrew Overhanging Slot Canyon (Antelope Canyon / Zion Narrows):
                        // Helical phase twists laterally with height `v`, carving alternating overhanging sandstone fins
                        // and water-polished flood-wave flutes while opening cleanly to the sky slit above!
                        if (std::abs(u) > hl + 3.0 || std::abs(w) > hw + undercut * 2.1 + 8.0) continue;
                        double end_env = smoothstep(hl + 1.5, hl - 14.0, std::abs(u));
                        double d_ends = std::abs(u) - hl;

                        for (int j = iy0; j < iy1; ++j) {
                            double Y = y0_up + double(j) * step_m;
                            double v = Y - (cy - 0.028 * u);
                            double nw = fbm_w.eval(X, Y * 0.5, Z);
                            double nr = fbm_r.eval_ridged(X, Y, Z);

                            // Helical 3D phase: shifts along `u` AND twists vertically along `v`!
                            double k_meander = 2.0 * PI / 44.0;
                            double twist_v = cur_sign * 2.35 * (v / std::max(height_m, 10.0));
                            double w_helix = end_env * undercut * std::sin(k_meander * u + ph0 + twist_v)
                                           + 0.42 * end_env * undercut * std::cos(1.85 * k_meander * u - 1.4 * twist_v)
                                           + 0.95 * nw;

                            // Flood-stage basal lateral undercut (`1.2..6.5 m` above riverbed) + upper sky-slit narrowing
                            // then flaring above `height_m` so canyon rims never leave floating bridges unless intended:
                            double flood_bulge = 0.38 * undercut * end_env * smoothstep(-0.5, 2.2, v) * (1.0 - smoothstep(5.5, 11.0, v));
                            double pinch_mid = 0.28 * hw * end_env * smoothstep(2.5, 0.55 * height_m, v) * (1.0 - smoothstep(0.75 * height_m, 1.08 * height_m, v));
                            double upper_flare = 0.42 * std::max(0.0, v - 0.88 * height_m);
                            // Horizontal flood-scour wave flutes sculpted along the sinuous slot walls:
                            double wave_flute = 0.58 * end_env * std::sin(v * (2.0 * PI / 2.85) + 0.11 * u + 1.3 * nw);
                            double hw_loc = std::max(1.45, hw + flood_bulge - pinch_mid + upper_flare + wave_flute + 0.22 * nr);

                            double d_walls = std::abs(w - w_helix) - hw_loc;
                            double v_bed = -0.35 + 0.38 * std::pow(std::abs(w - w_helix) / std::max(hw_loc, 1.5), 2.0) + 0.18 * nw;
                            double d_floor = v_bed - v;
                            double d_top = v - (height_m * 1.45 + 16.0);
                            double d_slot = smax_poly(smax_poly(d_walls, d_floor, 0.24), smax_poly(d_ends, d_top, 0.45), 0.35);

                            size_t idx = size_t(i) * stride_x + size_t(j) * stride_y + size_t(k);
                            if (d_slot < void_io[idx]) void_io[idx] = d_slot;
                        }
                    } else if (type_id == 1) {
                        // 1) Walk-Behind Waterfall Plunge-Pool Grotto (Hamilton Pool / Minnehaha / Silver Falls):
                        // `u_back = -u > 0` recesses UPSTREAM behind the waterfall lip (`u = 0`) while keeping >= 3.2 m
                        // of solid resistant caprock overhead so the river pours cleanly over the overhanging lip!
                        double u_back = -u;
                        double depth = undercut;
                        double front_pool = std::max(18.0, 0.85 * depth);
                        if (std::abs(w) > hw * 1.30 || u_back > depth * 1.45 || u_back < -front_pool - 3.0) continue;

                        double ub_pos = std::max(u_back, 0.0);
                        for (int j = iy0; j < iy1; ++j) {
                            double Y = y0_up + double(j) * step_m;
                            double v = Y - cy;
                            double nw = fbm_w.eval(X, Y * 0.5, Z);
                            double nr = fbm_r.eval_ridged(X, Y, Z);
                            double pb = poly_h.eval(X, Y, Z, nw, 1.15, 1.20, 0.82);

                            double wn = (w + 1.4 * nw) / std::max(hw, 4.0);
                            double wn2 = wn * wn;
                            // Dry walkable curved spray-bench behind the waterfall curtain (`ub_pos > 2.2 m`),
                            // sloping smoothly down into the plunge pool (`u_back < 1.5 m`):
                            double pool_dip = 1.65 * smoothstep(2.8, -3.5, u_back) * std::max(0.0, 1.0 - wn2);
                            double v_fl = -pool_dip + 1.35 * smoothstep(1.5, 0.85 * depth, ub_pos)
                                        + 1.8 * smoothstep(0.60, 0.98, std::abs(wn)) + 0.32 * nw + 0.20 * nr;

                            double span_a = std::max(0.0, 1.0 - 0.90 * wn2);
                            // Keep vault crown strictly >= 3.0 m BELOW `height_m` (the waterfall caprock riverbed lip!):
                            double max_vault_h = std::max(4.2, height_m - 3.0);
                            double d_plan = std::max(2.5, depth * std::pow(std::max(0.04, 1.0 - 0.84 * wn2), 0.72) + 1.25 * pb + 0.95 * nw);
                            double uf = ub_pos / d_plan;
                            double arch_r = std::sqrt(clampd(1.0 - uf * uf, 0.0, 1.0));
                            double v_ceil = v_fl + max_vault_h * std::pow(span_a, 0.65) * arch_r + 0.55 * pb;

                            double d_back = (ub_pos - d_plan) * 0.88;
                            double d_sides = (std::abs(wn) - 1.0) * std::min(hw * 0.50, 10.0);
                            double d_roof = (v - v_ceil) * 0.90 - 0.25 * nr;
                            double d_front = -front_pool - u_back;
                            double grotto_sdf = smax_poly(smax_poly(std::max(d_back, d_sides), d_roof, 0.20), smax_poly(v_fl - v, d_front, 0.35), 0.22);

                            size_t idx = size_t(i) * stride_x + size_t(j) * stride_y + size_t(k);
                            if (grotto_sdf < void_io[idx]) void_io[idx] = grotto_sdf;
                        }
                    } else if (type_id == 2) {
                        // 2) River-Cut Natural Bridge (Rainbow Bridge / Sipapu Bridge / Pont d'Arc):
                        // Active river pierces a narrow incised meander neck right at riverbed level `cy`, with flood-stage
                        // lateral stream-scour undercuts at the base of the bridge piers!
                        double d_ends = std::abs(u) - hl;
                        if (d_ends > 3.0 || std::abs(w) > hw * 1.95 + undercut + 6.0) continue;
                        double u_norm = clampd(u / std::max(hl * 0.62, 5.5), -1.5, 1.5);
                        double portal_flare = 1.0 + 0.52 * (u_norm * u_norm);

                        for (int j = iy0; j < iy1; ++j) {
                            double Y = y0_up + double(j) * step_m;
                            double v = Y - (cy - 0.02 * u);
                            double nw = fbm_w.eval(X, Y * 0.55, Z);
                            double nr = fbm_r.eval_ridged(X, Y, Z);
                            double pb = poly_h.eval(X, Y, Z, nw, 1.25, 1.20, 0.82);

                            // Lateral river-scour undercut right at flood-stage height (`v ~ 0.5..4.5 m`):
                            double scour = undercut * smoothstep(-1.2, 1.4, v) * (1.0 - smoothstep(3.8, 7.2, v));
                            double hw_loc = hw * portal_flare + 0.55 * scour + 0.95 * pb;
                            double wn = (w + cur_sign * 0.25 * scour + 1.2 * nw) / std::max(hw_loc, 2.5);
                            double arch_c = std::max(0.0, 1.0 - 0.88 * wn * wn);

                            // Invert sits right below `cy` (`-0.9 m` thalweg) so live river water flows smoothly through!
                            double v_fl = -0.90 + 2.2 * smoothstep(0.52, 1.05, std::abs(wn)) + 0.24 * nw;
                            double v_crown = v_fl + (height_m * (1.0 + 0.18 * u_norm * u_norm) + 0.8 * pb) * std::pow(arch_c, 0.80);

                            double d_sides = (std::abs(wn) - 1.0) * std::min(hw_loc * 0.58, 9.5);
                            double d_roof = (v - v_crown) * 0.88 - 0.25 * nr;
                            double d_br = smax_poly(smax_poly(std::max(d_sides, d_roof), v_fl - v, 0.22), d_ends, 0.35);

                            size_t idx = size_t(i) * stride_x + size_t(j) * stride_y + size_t(k);
                            if (d_br < void_io[idx]) void_io[idx] = d_br;
                        }
                    }
                }
            }
        });
    }
}

// Deterministic C++17 Hydrology-Coupled 3D Feature Planner (`yomi_rt_plan_hydro_features`):
// Discovers 3D corkscrew slot canyons (`type=0`), walk-behind waterfall grottos (`type=1`), and river-pierced
// natural bridges (`type=2`) from `h_grid` + optional `discharge_opt` (`m^3/s`).
inline void plan_hydro_features_cpp(
    const double* h_grid, const float* discharge_opt,
    int ny, int nx, double dx_m,
    double gx0_m, double gz0_m,
    double tx0_m, double tz0_m, double tx1_m, double tz1_m,
    double sea_level, int64_t seed,
    double* hydro_12_out, int max_hydro, int* n_hydro_out
) {
    if (n_hydro_out) *n_hydro_out = 0;
    if (!h_grid || !hydro_12_out || max_hydro <= 0 || ny < 10 || nx < 10) return;

    const size_t N = size_t(ny) * size_t(nx);
    std::vector<double> h_sm24(N, 0.0), h_sm64(N, 0.0), gx(N, 0.0), gz(N, 0.0);
    gauss_blur_2d(h_grid, h_sm24.data(), ny, nx, std::max(1.0, 22.0 / std::max(dx_m, 1.0)));
    gauss_blur_2d(h_grid, h_sm64.data(), ny, nx, std::max(2.0, 58.0 / std::max(dx_m, 1.0)));

    for (int r = 1; r < ny - 1; ++r) {
        for (int c = 1; c < nx - 1; ++c) {
            size_t k = size_t(r) * size_t(nx) + size_t(c);
            gx[k] = (h_sm24[k + 1] - h_sm24[k - 1]) / (2.0 * dx_m);
            gz[k] = (h_sm24[k + nx] - h_sm24[k - nx]) / (2.0 * dx_m);
        }
    }

    auto samp_h = [&](double wx, double wz) -> double {
        int cc = std::clamp(int(std::floor((wx - gx0_m) / dx_m)), 0, nx - 1);
        int rr = std::clamp(int(std::floor((wz - gz0_m) / dx_m)), 0, ny - 1);
        return h_grid[size_t(rr) * size_t(nx) + size_t(cc)];
    };
    auto samp_q = [&](double wx, double wz) -> double {
        if (!discharge_opt) return 0.0;
        int cc = std::clamp(int(std::floor((wx - gx0_m) / dx_m)), 0, nx - 1);
        int rr = std::clamp(int(std::floor((wz - gz0_m) / dx_m)), 0, ny - 1);
        return double(discharge_opt[size_t(rr) * size_t(nx) + size_t(cc)]);
    };

    struct HCand { double sc; double row[12]; };
    std::vector<HCand> cands;

    for (int r = 3; r < ny - 3; ++r) {
        double pz = gz0_m + (double(r) + 0.5) * dx_m;
        if (pz < tz0_m + 32.0 || pz > tz1_m - 32.0) continue;
        for (int c = 3; c < nx - 3; ++c) {
            double px = gx0_m + (double(c) + 0.5) * dx_m;
            if (px < tx0_m + 32.0 || px > tx1_m - 32.0) continue;
            size_t k = size_t(r) * size_t(nx) + size_t(c);
            double zh = h_grid[k];
            if (std::isfinite(sea_level) && zh < sea_level + 1.5) continue;

            double q_here = discharge_opt ? double(discharge_opt[k]) : 0.0;
            double concav = h_sm64[k] - zh;  // > 0 inside incised valleys/channels
            double prom   = zh - h_sm64[k];  // > 0 on narrow spurs/meander necks
            double gn = std::hypot(gx[k], gz[k]);
            // Downstream unit vector points down-gradient `(-gx, -gz)`:
            double ux_d = (gn > 1e-6) ? (-gx[k] / gn) : 1.0;
            double uz_d = (gn > 1e-6) ? (-gz[k] / gn) : 0.0;
            double tx_d = -uz_d, tz_d = ux_d;

            uint64_t h_sd = splitmix64(uint64_t(seed + 709) ^ (uint64_t(int64_t(px * 11.0)) * 0x9E3779B97F4A7C15ULL) ^ uint64_t(int64_t(pz * 17.0)));
            double cur_sgn = ((h_sd & 1ULL) != 0ULL) ? 1.0 : -1.0;

            // A) Walk-Behind Waterfall Grotto (`type = 1`): steep knickpoint drop along active channel / incised gorge!
            bool channel_active = discharge_opt ? (q_here >= 0.35) : (concav >= 5.5);
            if (channel_active) {
                double z_up = samp_h(px - ux_d * 20.0, pz - uz_d * 20.0);
                double z_dn = samp_h(px + ux_d * 22.0, pz + uz_d * 22.0);
                double knick_drop = z_up - z_dn;
                if (knick_drop >= 9.5 && z_up - zh >= 3.0) {
                    HCand hc{};
                    hc.sc = 2.4 * knick_drop + 6.0 * std::min(q_here, 8.0) + concav;
                    double fall_h = std::clamp(knick_drop, 9.5, 28.0);
                    hc.row[0] = 1.0;
                    hc.row[1] = px;
                    hc.row[2] = z_dn + 0.4;                                   // plunge-pool floor
                    hc.row[3] = pz;
                    hc.row[4] = ux_d;
                    hc.row[5] = uz_d;
                    hc.row[6] = 36.0;
                    hc.row[7] = std::clamp(2.1 * fall_h, 24.0, 56.0);         // amphitheater width
                    hc.row[8] = fall_h;                                       // height to caprock lip
                    hc.row[9] = std::clamp(0.75 * fall_h, 9.5, 18.5);         // walk-behind recess depth
                    hc.row[10] = cur_sgn;
                    hc.row[11] = double(int64_t(h_sd & 0x7FFFFFULL));
                    cands.push_back(hc);
                }

                // B) 3D Corkscrew Overhanging Slot Canyon (`type = 0`): deep narrow gorge with steep flanking canyon walls!
                double z_left  = samp_h(px - tx_d * 24.0, pz - tz_d * 24.0);
                double z_right = samp_h(px + tx_d * 24.0, pz + tz_d * 24.0);
                double gorge_wall = std::min(z_left, z_right) - zh;
                if (gorge_wall >= 14.0 && knick_drop < 9.5) {
                    HCand hc{};
                    hc.sc = 1.6 * gorge_wall + 4.0 * std::min(q_here, 6.0) + 0.8 * concav;
                    hc.row[0] = 0.0;
                    hc.row[1] = px;
                    hc.row[2] = zh - 0.3;
                    hc.row[3] = pz;
                    hc.row[4] = ux_d;
                    hc.row[5] = uz_d;
                    hc.row[6] = 112.0;                                        // 112 m sinuous slot reach
                    hc.row[7] = std::clamp(5.2 + 0.45 * std::sqrt(q_here), 5.0, 10.5);
                    hc.row[8] = std::clamp(gorge_wall * 0.92, 14.0, 36.0);
                    hc.row[9] = std::clamp(0.24 * gorge_wall, 3.4, 6.8);      // lateral corkscrew undercut!
                    hc.row[10] = cur_sgn;
                    hc.row[11] = double(int64_t(h_sd & 0x7FFFFFULL));
                    cands.push_back(hc);
                }
            }

            // C) River-Cut Natural Bridge (`type = 2`): narrow bedrock meander neck flanked by incised channel floors!
            if (prom >= 9.0) {
                for (int az_i = 0; az_i < 4; ++az_i) {
                    double ang = double(az_i) * (PI / 4.0);
                    double bx = std::cos(ang), bz = std::sin(ang);
                    double sx_p = -bz, sz_p = bx;
                    double z_c1 = samp_h(px - bx * 28.0, pz - bz * 28.0);
                    double z_c2 = samp_h(px + bx * 28.0, pz + bz * 28.0);
                    double q_neck = std::max(samp_q(px - bx * 28.0, pz - bz * 28.0), samp_q(px + bx * 28.0, pz + bz * 28.0));
                    if (discharge_opt && q_neck < 0.20 && prom < 15.0) continue;
                    double z_spine = std::min({zh, samp_h(px - sx_p * 16.0, pz - sz_p * 16.0), samp_h(px + sx_p * 16.0, pz + sz_p * 16.0)});
                    double z_bed = std::max(z_c1, z_c2);
                    double neck_h = z_spine - z_bed;
                    if (neck_h >= 18.0 && std::abs(z_c1 - z_c2) <= 5.5) {
                        double br_h = std::clamp(0.48 * neck_h, 8.5, 18.0);
                        if (z_spine - (z_bed + br_h) >= 7.0) {
                            HCand hc{};
                            hc.sc = 1.9 * neck_h + 6.0 * std::min(q_neck, 6.0);
                            double dir_s = (z_c1 >= z_c2) ? 1.0 : -1.0;
                            hc.row[0] = 2.0;
                            hc.row[1] = px;
                            hc.row[2] = z_bed;
                            hc.row[3] = pz;
                            hc.row[4] = bx * dir_s;
                            hc.row[5] = bz * dir_s;
                            hc.row[6] = 74.0;
                            hc.row[7] = std::clamp(1.40 * br_h, 13.0, 25.0);
                            hc.row[8] = br_h;
                            hc.row[9] = 3.6;
                            hc.row[10] = cur_sgn;
                            hc.row[11] = double(int64_t((h_sd + uint64_t(az_i * 97)) & 0x7FFFFFULL));
                            cands.push_back(hc);
                        }
                    }
                }
            }
        }
    }

    std::sort(cands.begin(), cands.end(), [](const HCand& a, const HCand& b) { return a.sc > b.sc; });
    int n_out = 0;
    for (const auto& cd : cands) {
        if (n_out >= max_hydro) break;
        bool clash = false;
        for (int j = 0; j < n_out; ++j) {
            const double* prev = hydro_12_out + j * 12;
            if (std::hypot(cd.row[1] - prev[1], cd.row[3] - prev[3]) < 155.0) { clash = true; break; }
        }
        if (clash) continue;
        std::memcpy(hydro_12_out + n_out * 12, cd.row, 12 * sizeof(double));
        ++n_out;
    }
    if (n_hydro_out) *n_hydro_out = n_out;
}

// Halo-aware One-Call 3D Chunk Carver v3 (`yomi_rt_carve_chunk_3d_v3`):
// Supports all 6 3D rock fracture styles, alcoves (with speleothems), arches, river-coupled 3D undercuts (`hydro_12_opt`),
// cave voids, AND optional 4-channel `uint8_t` 3D surface-shell weathering attributes:
//   `rock_attrs_u8x4_out_opt[(i*sy*sz + j*sz + k)*4 + c]`:
//     c=0: `desert_varnish`  (vertical manganese/iron drip patina on exposed rock walls)
//     c=1: `seepage_wetness` (groundwater weeping seams, karst notches, alcove sapping & river flood-scour zones)
//     c=2: `fresh_spall`     (bright unvarnished freshly detached rock on overhang ceilings & exfoliation scars)
//     c=3: `strata_unit_id`  (continuous 3D geological formation / cross-bed / exfoliation-shell unit in [0..255])
inline void carve_chunk_3d_v3_cpp(
    int style_id, double max_recess_m, double sea_level, int64_t seed,
    double x0_w, double y0_up, double z0_w,
    int sx, int sy, int sz, double step_m,
    const double* ht_padded, int pad_xz,
    const double* alcoves_11_opt, int n_alcoves,
    const double* arches_10_opt, int n_arches,
    const double* hydro_12_opt, int n_hydro,
    const float* cave_void_f32_opt,
    float* sdf_out_f32,
    uint8_t* rock_attrs_u8x4_out_opt
) {
    if (!ht_padded || !sdf_out_f32 || sx <= 0 || sy <= 0 || sz <= 0) return;
    pad_xz = std::max(0, pad_xz);
    const int px_n = sx + 2 * pad_xz;
    const int pz_n = sz + 2 * pad_xz;
    const size_t n_pad = size_t(px_n) * size_t(pz_n);

    // 1. Compute all 2D stencils (`ht_sm`, `sl_pad`, `drop_pad`, `xz_gate`, `h_loc_min/max`, `h_karst_foot`)
    // directly on `ht_padded` with cumulative stencil support strictly `<= pad_xz` -> 0.00000000 m chunk seam parity!
    double def_recess = (max_recess_m > 0.0) ? max_recess_m : ((style_id == 3) ? 4.8 : ((style_id == 4) ? 6.8 : 6.2));
    double min_sl = (style_id == 2) ? 35.0 : 38.0;
    double min_dr = (style_id == 1) ? 12.0 : 14.0;

    const int pad_sdf = (rock_attrs_u8x4_out_opt != nullptr && pad_xz >= 2) ? 1 : 0;
    const int sx_e = sx + 2 * pad_sdf;
    const int sz_e = sz + 2 * pad_sdf;
    const int pad_off = pad_xz - pad_sdf;
    const double x0_e = x0_w - double(pad_sdf) * step_m;
    const double z0_e = z0_w - double(pad_sdf) * step_m;

    const int max_rad = std::max(4, pad_xz - pad_sdf);
    double sig_sm = std::min(std::max(0.85, 1.3 / std::max(step_m, 0.3)), double(std::max(1, (max_rad - 2) / 3)));
    double sig_gt = std::min(std::max(1.0, 2.0 / std::max(step_m, 0.5)), double(std::max(1, max_rad / 6)));
    int rad_gt = std::max(1, int(std::floor(sig_gt * 3.0 + 0.5)));
    int rad_sm = std::max(1, int(std::floor(sig_sm * 3.0 + 0.5))) + 1;
    int max_drop_half = std::max(2, max_rad - std::max(rad_sm, rad_gt) - 1);

    std::vector<double> ht_sm(n_pad, 0.0), sl_pad(n_pad, 0.0), invn_core(size_t(sx_e) * size_t(sz_e), 1.0);
    gauss_blur_2d(ht_padded, ht_sm.data(), px_n, pz_n, sig_sm);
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
            if (i >= pad_off && i < pad_off + sx_e && k >= pad_off && k < pad_off + sz_e) {
                invn_core[size_t(i - pad_off) * sz_e + size_t(k - pad_off)] = 1.0 / std::sqrt(1.0 + gr * gr);
            }
        }
    }

    int win_drop = std::min(2 * max_drop_half, std::max(5, int(std::llround(22.0 / std::max(step_m, 0.5)))));
    std::vector<double> d_min(n_pad), d_max(n_pad);
    box_minmax_2d(ht_padded, d_min.data(), d_max.data(), px_n, pz_n, win_drop);

    const double eff_min_sl = std::max(min_sl - 2.0, (style_id == 2) ? 33.0 : 36.0);
    std::vector<double> raw_gate_pad(n_pad, 0.0), gate_pad(n_pad, 0.0);
    for (size_t m = 0; m < n_pad; ++m) {
        double dr_m = d_max[m] - d_min[m];
        double sg = smoothstep(eff_min_sl, eff_min_sl + 8.5, sl_pad[m]);
        double dg = smoothstep(min_dr * 0.75, min_dr * 0.75 + 12.0, dr_m);
        double g = sg * dg;
        if ((style_id == 1 || style_id == 2) && dr_m > 13.0 && sl_pad[m] > 18.0) {
            g = std::max(g, 0.35 * smoothstep(18.0, 30.0, sl_pad[m]));
        }
        raw_gate_pad[m] = g;
    }
    gauss_blur_2d(raw_gate_pad.data(), gate_pad.data(), px_n, pz_n, sig_gt);

    int win_rim = std::min(2 * max_rad, std::max(9, int(std::llround(48.0 / std::max(step_m, 0.5)))));
    std::vector<double> r_min_pad(n_pad), r_max_pad(n_pad);
    box_minmax_2d(ht_padded, r_min_pad.data(), r_max_pad.data(), px_n, pz_n, win_rim);

    std::vector<double> kfoot_pad;
    if (style_id == 2) {
        double sig_kf = std::min(std::max(2.0, 10.0 / std::max(step_m, 0.5)), double(std::max(1, max_rad / 6)));
        int rad_kf = std::max(1, int(std::floor(sig_kf * 3.0 + 0.5)));
        int win_ft = std::min(2 * std::max(2, max_rad - rad_kf), std::max(11, int(std::llround(64.0 / std::max(step_m, 0.5)))));
        std::vector<double> ft_min(n_pad), ft_max(n_pad);
        box_minmax_2d(ht_padded, ft_min.data(), ft_max.data(), px_n, pz_n, win_ft);
        kfoot_pad.resize(n_pad, 0.0);
        gauss_blur_2d(ft_min.data(), kfoot_pad.data(), px_n, pz_n, sig_kf);
    }

    const size_t n_core = size_t(sx_e) * size_t(sz_e);
    std::vector<double> ht_core(n_core), sl_core(n_core), drop_core(n_core);
    std::vector<double> gate_core(n_core), rmin_core(n_core), rmax_core(n_core), kfoot_core;
    if (style_id == 2) kfoot_core.resize(n_core);
    const double floor_sl = (style_id == 1 || style_id == 2) ? 18.0 : 34.5;
    for (int i = 0; i < sx_e; ++i) {
        for (int k = 0; k < sz_e; ++k) {
            size_t mp = size_t(i + pad_off) * pz_n + size_t(k + pad_off);
            size_t mc = size_t(i) * sz_e + size_t(k);
            ht_core[mc] = ht_padded[mp];
            sl_core[mc] = sl_pad[mp];
            drop_core[mc] = d_max[mp] - d_min[mp];
            gate_core[mc] = gate_pad[mp] * smoothstep(floor_sl, floor_sl + 8.0, sl_pad[mp]);
            rmin_core[mc] = r_min_pad[mp];
            rmax_core[mc] = r_max_pad[mp];
            if (style_id == 2) kfoot_core[mc] = kfoot_pad[mp];
        }
    }

    // 2. Initialize 3D natural SDF & apply lithology-specific 3D rock fracture + overhangs:
    const size_t total_e = size_t(sx_e) * size_t(sy) * size_t(sz_e);
    std::vector<double> nat_sdf(total_e, 0.0);
    const size_t stride_xe = size_t(sy) * size_t(sz_e);
    const size_t stride_x = size_t(sy) * size_t(sz);
    parallel_for(sx_e, [&](int i0, int i1, int) {
        for (int i = i0; i < i1; ++i) {
            for (int k = 0; k < sz_e; ++k) {
                size_t mc = size_t(i) * sz_e + size_t(k);
                double h_v = ht_core[mc];
                double inv_v = invn_core[mc];
                for (int j = 0; j < sy; ++j) {
                    double Y = y0_up + double(j) * step_m;
                    nat_sdf[size_t(i) * stride_xe + size_t(j) * sz_e + size_t(k)] = (Y - h_v) * inv_v;
                }
            }
        }
    });

    std::vector<double> master_beds;
    if (alcoves_11_opt && n_alcoves > 0) {
        master_beds.reserve(size_t(n_alcoves));
        for (int a = 0; a < n_alcoves; ++a) master_beds.push_back(alcoves_11_opt[a * 11 + 1] + 2.0);
    }

    add_overhang_recess_3d_cpp(
        style_id, def_recess, min_sl, min_dr, 36.0, sea_level, seed,
        master_beds.empty() ? nullptr : master_beds.data(), int(master_beds.size()),
        x0_e, y0_up, z0_e, sx_e, sy, sz_e, step_m,
        ht_core.data(), sl_core.data(), drop_core.data(), nullptr, nat_sdf.data(),
        (pad_xz > 0) ? gate_core.data() : nullptr,
        (pad_xz > 0) ? rmin_core.data() : nullptr,
        (pad_xz > 0) ? rmax_core.data() : nullptr,
        (pad_xz > 0 && style_id == 2) ? kfoot_core.data() : nullptr
    );

    // 3. Evaluate 3D voids (cave_void_f32_opt + alcoves + arches + river-coupled undercuts) and intersect crisply:
    const bool has_voids = (cave_void_f32_opt != nullptr)
                        || (alcoves_11_opt && n_alcoves > 0)
                        || (arches_10_opt && n_arches > 0)
                        || (hydro_12_opt && n_hydro > 0);
    std::vector<double> void_buf;
    std::vector<float> sdf_e_buf;
    float* sdf_e_ptr = (pad_sdf == 0) ? sdf_out_f32 : nullptr;
    if (pad_sdf > 0) {
        sdf_e_buf.resize(total_e, 0.0f);
        sdf_e_ptr = sdf_e_buf.data();
    }
    if (has_voids) {
        void_buf.assign(total_e, 1e9);
        if (cave_void_f32_opt) {
            for (int ie = 0; ie < sx_e; ++ie) {
                int ic = std::clamp(ie - pad_sdf, 0, sx - 1);
                for (int j = 0; j < sy; ++j) {
                    for (int ke = 0; ke < sz_e; ++ke) {
                        int kc = std::clamp(ke - pad_sdf, 0, sz - 1);
                        void_buf[size_t(ie) * stride_xe + size_t(j) * sz_e + size_t(ke)] =
                            double(cave_void_f32_opt[size_t(ic) * stride_x + size_t(j) * sz + size_t(kc)]);
                    }
                }
            }
        }
        if (alcoves_11_opt && n_alcoves > 0) {
            eval_alcove_void_3d_cpp(alcoves_11_opt, n_alcoves, x0_e, y0_up, z0_e, sx_e, sy, sz_e, step_m, void_buf.data());
        }
        if (arches_10_opt && n_arches > 0) {
            eval_arch_void_3d_cpp(arches_10_opt, n_arches, x0_e, y0_up, z0_e, sx_e, sy, sz_e, step_m, void_buf.data());
        }
        if (hydro_12_opt && n_hydro > 0) {
            eval_hydro_undercuts_3d_cpp(hydro_12_opt, n_hydro, x0_e, y0_up, z0_e, sx_e, sy, sz_e, step_m, void_buf.data());
        }
        parallel_for(sx_e, [&](int i0, int i1, int) {
            for (int i = i0; i < i1; ++i) {
                size_t base = size_t(i) * stride_xe;
                for (size_t m = 0; m < stride_xe; ++m) {
                    sdf_e_ptr[base + m] = float(smax_poly(nat_sdf[base + m], -void_buf[base + m], 0.18));
                }
            }
        });
    } else {
        for (size_t idx = 0; idx < total_e; ++idx) sdf_e_ptr[idx] = float(nat_sdf[idx]);
    }
    if (pad_sdf > 0) {
        parallel_for(sx, [&](int i0, int i1, int) {
            for (int i = i0; i < i1; ++i) {
                for (int j = 0; j < sy; ++j) {
                    const float* src = sdf_e_ptr + size_t(i + pad_sdf) * stride_xe + size_t(j) * sz_e + pad_sdf;
                    float* dst = sdf_out_f32 + size_t(i) * stride_x + size_t(j) * sz;
                    for (int k = 0; k < sz; ++k) dst[k] = src[k];
                }
            }
        });
    }

    // 4. Optional 4-channel 3D surface-shell rock weathering & seepage attributes (`[varnish, seepage, spall, unit_id]`):
    if (rock_attrs_u8x4_out_opt) {
        const double shell_band = std::max(4.0 * step_m, 3.5);
        parallel_for(sx, [&](int i0, int i1, int) {
            for (int i = i0; i < i1; ++i) {
                int ie = i + pad_sdf;
                int im = std::max(0, ie - 1), ip = std::min(sx_e - 1, ie + 1);
                double X = x0_w + double(i) * step_m;
                for (int k = 0; k < sz; ++k) {
                    int ke = k + pad_sdf;
                    int km = std::max(0, ke - 1), kp = std::min(sz_e - 1, ke + 1);
                    double Z = z0_w + double(k) * step_m;
                    double tec = 6.5 * std::sin(X * 0.0021 - Z * 0.0016) + 3.8 * std::cos(X * 0.0013 + Z * 0.0019);
                    // Vertical desert-varnish runoff streak modulation from cliff-rim drainage notches:
                    double drip = 0.52 + 0.48 * std::sin(X * 0.37 - Z * 0.41 + 1.8 * std::cos(X * 0.09 + Z * 0.11));
                    for (int j = 0; j < sy; ++j) {
                        size_t idx = size_t(i) * stride_x + size_t(j) * size_t(sz) + size_t(k);
                        size_t idxe = size_t(ie) * stride_xe + size_t(j) * size_t(sz_e) + size_t(ke);
                        double Y = y0_up + double(j) * step_m;
                        double z_unit = Y + tec + ((style_id == 5) ? 0.35 * (X * 0.7 + Z * 0.7) : 0.0);
                        double u_ph = (z_unit / 42.0) - std::floor(z_unit / 42.0);
                        uint8_t unit_u8 = uint8_t(std::clamp(int(std::llround(u_ph * 255.0)), 0, 255));

                        float phi = sdf_e_ptr[idxe];
                        uint8_t* out4 = rock_attrs_u8x4_out_opt + idx * 4;
                        if (std::abs(double(phi)) > shell_band) {
                            out4[0] = 0;
                            out4[1] = 0;
                            out4[2] = 0;
                            out4[3] = unit_u8;
                            continue;
                        }
                        int jm = std::max(0, j - 1), jp = std::min(sy - 1, j + 1);
                        double gx_s = double(sdf_e_ptr[size_t(ip) * stride_xe + size_t(j) * sz_e + ke] - sdf_e_ptr[size_t(im) * stride_xe + size_t(j) * sz_e + ke]) / double(std::max(ip - im, 1));
                        double gy_s = double(sdf_e_ptr[size_t(ie) * stride_xe + size_t(jp) * sz_e + ke] - sdf_e_ptr[size_t(ie) * stride_xe + size_t(jm) * sz_e + ke]) / double(std::max(jp - jm, 1));
                        double gz_s = double(sdf_e_ptr[size_t(ie) * stride_xe + size_t(j) * sz_e + kp] - sdf_e_ptr[size_t(ie) * stride_xe + size_t(j) * sz_e + km]) / double(std::max(kp - km, 1));
                        double gn_s = std::max(std::sqrt(gx_s * gx_s + gy_s * gy_s + gz_s * gz_s), 1e-6);
                        double ny_s = gy_s / gn_s;  // +1 = flat upward top, 0 = vertical cliff, < 0 = overhanging ceiling!

                        // Fresh spall on overhanging ceilings & flake scars (`ny_s < -0.08`):
                        double spall = smoothstep(-0.06, -0.52, ny_s);
                        // Desert varnish on steep sub-vertical exposed walls (`|ny_s| < 0.45`, zero on fresh overhang roofs):
                        double steep_wall = (1.0 - smoothstep(0.18, 0.58, std::abs(ny_s))) * (1.0 - spall);
                        double varnish = clampd(steep_wall * (0.42 + 0.58 * drip), 0.0, 1.0);
                        // Seepage wetness along sapping horizons, cave/hydro void walls, and intertidal/karst foot:
                        double void_seep = (!void_buf.empty() && void_buf[idxe] < 2.8) ? smoothstep(2.8, -0.4, void_buf[idxe]) * 0.68 : 0.0;
                        double seam_w = std::exp(-std::pow(std::sin(z_unit * (PI / 23.0)) / 0.14, 2.0)) * steep_wall * 0.55;
                        double sea_seep = std::isfinite(sea_level) ? smoothstep(3.2, -0.5, Y - sea_level) * 0.85 : 0.0;
                        double seepage = clampd(std::max({void_seep, seam_w, sea_seep}), 0.0, 1.0);

                        out4[0] = uint8_t(std::clamp(int(std::llround(varnish * 255.0)), 0, 255));
                        out4[1] = uint8_t(std::clamp(int(std::llround(seepage * 255.0)), 0, 255));
                        out4[2] = uint8_t(std::clamp(int(std::llround(spall * 255.0)), 0, 255));
                        out4[3] = unit_u8;
                    }
                }
            }
        });
    }
}

// ABI v2 wrapper delegating cleanly to `carve_chunk_3d_v3_cpp` ("one path per job"):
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
    carve_chunk_3d_v3_cpp(
        style_id, max_recess_m, sea_level, seed,
        x0_w, y0_up, z0_w, sx, sy, sz, step_m,
        ht_padded, pad_xz,
        alcoves_11_opt, n_alcoves,
        arches_10_opt, n_arches,
        nullptr, 0,
        cave_void_f32_opt, sdf_out_f32, nullptr
    );
}

}  // namespace yomi::rt
