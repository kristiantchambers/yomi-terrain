#pragma once
// Multithreaded C++17 3D Geological Volumetric Evaluator (`runtime/native/yomi_rt_volumetric.h` — v0.2.0).
// Physics-grounded 3D rock architecture (Bruthans et al. 2014 *Nature Geoscience* stress-locked arches & alcoves,
// Oberlander 1977 shale-contact groundwater sapping, Cruikshank & Aydin 1994 conjugate tectonic joint blocks,
// Ford & Williams 2007 tropical tower-karst speleogens & basal phreatic notches):
//   1. Piecewise-planar 3D conjugate tectonic joint blocks (angular fractured facets + V-crack fissures, zero melted wax)
//   2. Multi-scale stratigraphic column (bold cliff-forming caprock cornices + deep recessive shale/marl undercuts)
//      gated by true 3D surface distance `natural_sdf` across the ENTIRE height of 200 m sheer monoliths
//   3. Corbelled parabolic stress-arch amphitheater alcoves with stepped exfoliation ceiling vaults & flat sapping floors
//   4. Bell-mouthed flared catenary natural bridges & arches with stepped buttress piers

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
};

inline double cell_hash_s11(int64_t a, int64_t b, int64_t c, uint64_t seed) {
    uint64_t h = uint64_t(a) * 0x9E3779B97F4A7C15ULL;
    h ^= uint64_t(b) * 0xBF58476D1CE4E5B9ULL + 0x517CC1B727220A95ULL;
    h ^= uint64_t(c) * 0x94D049BB133111EBULL + seed;
    h = splitmix64(h);
    return double(h >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

// Piecewise-planar 3D conjugate tectonic joint-block field:
// Evaluates angular rock block step-outs, planar facet tilts, and sharp V-groove joint cracks
// across two steep conjugate strike families + vertical bed tiering (zero sinusoidal Play-Doh roundness!).
struct ConjugateJointBlocks3D {
    double ca0, sa0, ca1, sa1;
    double dip0, dip1;
    double sp0, sp1, bed_h;
    uint64_t seed;

    void init(uint64_t sd, double spacing0_m, double spacing1_m, double bed_tier_m) {
        seed = splitmix64(sd + 0xA341316CULL);
        auto u01 = [&](uint64_t k) {
            return double(splitmix64(seed + k * 0x9E3779B97F4A7C15ULL) >> 11) * (1.0 / 9007199254740992.0);
        };
        double a0 = -0.65 + 1.30 * u01(1);
        double a1 = a0 + 1.18 + 0.55 * u01(2);  // 68..99 deg conjugate intersection angle
        ca0 = std::cos(a0); sa0 = std::sin(a0);
        ca1 = std::cos(a1); sa1 = std::sin(a1);
        dip0 = 0.06 + 0.08 * (u01(3) - 0.5);    // sub-vertical 84..89 deg tectonic dip
        dip1 = -0.06 + 0.08 * (u01(4) - 0.5);
        sp0 = std::max(spacing0_m, 2.5);
        sp1 = std::max(spacing1_m, 2.5);
        bed_h = std::max(bed_tier_m, 2.0);
    }

    // Returns positive values to RECESS rock inward (carving missing fallen joint blocks & sharp joint cracks).
    inline double eval_recess(double x, double y, double z, double warp_m, double crack_w_m) const {
        double u0 = (x * ca0 + z * sa0 + y * dip0 + 0.35 * warp_m) / sp0;
        double u1 = (x * ca1 + z * sa1 + y * dip1 - 0.30 * warp_m) / sp1;
        double vb = (y + 0.18 * warp_m) / bed_h;

        int64_t i0 = int64_t(std::floor(u0));
        int64_t i1 = int64_t(std::floor(u1));
        int64_t ib = int64_t(std::floor(vb));
        double f0 = u0 - double(i0);
        double f1 = u1 - double(i1);

        // Distance to nearest conjugate joint plane in metres -> crisp angular V-notch fissure
        double d0_m = std::min(f0, 1.0 - f0) * sp0;
        double d1_m = std::min(f1, 1.0 - f1) * sp1;
        double c0 = std::max(0.0, 1.0 - d0_m / std::max(crack_w_m, 0.25));
        double c1 = std::max(0.0, 1.0 - d1_m / std::max(crack_w_m, 0.25));
        double crack = 0.78 * std::max(c0, c1) + 0.28 * (c0 * c1);

        // Smooth C^0 bevel across joint boundary (~0.28 m) so blocks have sharp flat facets without disconnected overhangs
        double s0 = smoothstep(0.0, std::min(0.18, 0.35 / sp0), f0) * (1.0 - smoothstep(1.0 - std::min(0.18, 0.35 / sp0), 1.0, f0));
        double s1 = smoothstep(0.0, std::min(0.18, 0.35 / sp1), f1) * (1.0 - smoothstep(1.0 - std::min(0.18, 0.35 / sp1), 1.0, f1));
        double face_interior = s0 * s1;

        // Per-block rockfall step-out + planar facet tilt (adjacent blocks catch light at crisp angular planes!)
        double h_blk = cell_hash_s11(i0, i1, ib, seed);
        double h_tilt0 = cell_hash_s11(i0 + 19, i1 - 7, ib * 3, seed ^ 0x1234ULL);
        double h_tilt1 = cell_hash_s11(i0 - 11, i1 + 23, ib * 5, seed ^ 0x5678ULL);
        double missing_block = (h_blk > 0.32) ? (0.55 + 0.65 * (h_blk - 0.32) / 0.68) : (0.18 * (h_blk + 1.0));
        double planar_tilt = 0.24 * (h_tilt0 * (f0 - 0.5) + h_tilt1 * (f1 - 0.5));

        return face_interior * std::max(0.0, missing_block + planar_tilt) + crack;
    }
};

// Multi-scale 1D stratigraphic column: alternating thick cliff-forming sandstone/limestone caprock ledges
// and crisp recessive friable shale/marl interbeds (returns recess in [0, 1.25]: 0 = bold protruding caprock cornice,
// ~1.0 = deeply undercut recessive shale parting!).
inline double eval_stratigraphic_recess_1d(double z_strat, double cycle_m, uint64_t seed) {
    double cyc = std::max(cycle_m, 9.0);
    double u = z_strat / cyc;
    int64_t tier = int64_t(std::floor(u));
    double ph = u - double(tier);  // [0, 1) within major depositional parasequence

    // Vary shale thickness & double-ledge sub-beds deterministically per geological tier!
    double h1 = 0.5 + 0.5 * cell_hash_s11(tier, 3, 11, seed);
    double h2 = 0.5 + 0.5 * cell_hash_s11(tier, 17, 29, seed);
    double shale_hi = 0.22 + 0.16 * h1;  // lower 22..38% of parasequence is recessive slope/undercut shale!

    // Primary basal shale undercut under massive caprock overhang brow (`ph == shale_hi` is a sharp horizontal cornice!)
    double under_primary = smoothstep(0.02, 0.07, ph) * (1.0 - smoothstep(shale_hi - 0.045, shale_hi + 0.018, ph));

    // Secondary thin parting seam inside upper massive bed (`ph ~ 0.68`)
    double seam_pos = 0.62 + 0.14 * h2;
    double under_seam = 0.48 * smoothstep(seam_pos - 0.035, seam_pos - 0.008, ph)
                      * (1.0 - smoothstep(seam_pos + 0.035, seam_pos + 0.065, ph));

    // Fine 1.8..2.6 m cross-bedding / lamina ledges on the caprock face itself
    double sub_ph = (z_strat / (0.22 * cyc)) - std::floor(z_strat / (0.22 * cyc));
    double lamina = 0.16 * smoothstep(0.08, 0.22, sub_ph) * (1.0 - smoothstep(0.35, 0.52, sub_ph));

    return clampd(1.05 * under_primary + under_seam + lamina, 0.0, 1.25);
}

// Packed alcove row: [cx, cy, cz, ix, iz, depth_m, width_m, height_m, arch_power, cavern_throat, seed] (11 doubles)
// Upgraded in v0.2.0 to Bruthans (2014) parabolic stress-arch amphitheaters with corbelled horizontal bedding vaults,
// flat groundwater-sapping shale floors, and conjugate angular joint-block back-walls!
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
        double depth = std::max(a[5], 8.0);
        double width_m = std::max(a[6], 16.0);
        double height = std::max(a[7], 8.0);
        double hw = 0.5 * width_m;
        bool cavern_throat = (a[9] > 0.5);
        int64_t seed = int64_t(std::llround(a[10]));

        double front_reach = std::max(26.0, 0.90 * depth);
        double pad_xy = std::max({hw + 10.0, depth * 1.65, front_reach}) + 12.0;
        int ix0 = std::max(0, int(std::floor((cx - pad_xy - x0_w) / step_m)));
        int ix1 = std::min(sx, int(std::ceil((cx + pad_xy - x0_w) / step_m)) + 1);
        int iy0 = std::max(0, int(std::floor((cy - 14.0 - y0_up) / step_m)));
        int iy1 = std::min(sy, int(std::ceil((cy + height + 16.0 - y0_up) / step_m)) + 1);
        int iz0 = std::max(0, int(std::floor((cz - pad_xy - z0_w) / step_m)));
        int iz1 = std::min(sz, int(std::ceil((cz + pad_xy - z0_w) / step_m)) + 1);
        if (ix1 <= ix0 || iy1 <= iy0 || iz1 <= iz0) continue;

        RockFbm3Bank fbm_warp, fbm_det;
        const double wl_w[2] = {46.0, 21.0}, am_w[2] = {1.15, 0.52};
        const double wl_d[2] = {8.5, 3.6}, am_d[2] = {0.42, 0.18};
        fbm_warp.init(uint64_t(seed + 11), wl_w, am_w, 2);
        fbm_det.init(uint64_t(seed + 29), wl_d, am_d, 2);

        ConjugateJointBlocks3D joints;
        joints.init(uint64_t(seed + 53), 6.8, 9.4, 3.1);

        // Corbelled roof bed thickness (`2.4..3.8 m` per exfoliation arch ring, like Mesa Verde / Coyote Gulch!)
        double bed_tier_m = clampd(height / 5.5, 2.2, 3.8);
        double t_side = (seed % 2 == 0) ? 1.0 : -1.0;

        parallel_for(ix1 - ix0, [&](int bi0, int bi1, int) {
            for (int i = ix0 + bi0; i < ix0 + bi1; ++i) {
                double X = x0_w + double(i) * step_m;
                double dx = X - cx;
                for (int k = iz0; k < iz1; ++k) {
                    double Z = z0_w + double(k) * step_m;
                    double dz = Z - cz;
                    double u = dx * ix + dz * iz;   // inward into cliff
                    double w = dx * tx + dz * tz;   // lateral along cliff wall
                    if (std::abs(w) > hw * 1.28 || u > depth * 1.48 || u < -front_reach - 4.0) continue;

                    double u_pos = std::max(u, 0.0);
                    for (int j = iy0; j < iy1; ++j) {
                        double Y = y0_up + double(j) * step_m;
                        double v = Y - cy;

                        double n_warp = fbm_warp.eval(X, Y * 0.45, Z);
                        double n_det = fbm_det.eval(X, Y, Z);
                        double j_blk = joints.eval_recess(X, Y, Z, n_warp, 0.42);

                        // Asymmetric planform curve with stepped joint-block buttresses at ±hw
                        double w_skew = w + 1.8 * n_warp + 0.08 * hw * t_side * (u_pos / depth);
                        double wn = w_skew / hw;
                        double wn2 = wn * wn;

                        // Flat/stepped horizontal shale-contact sapping floor (rises gently toward back-wall + side benches)
                        double side_bench = 2.4 * smoothstep(0.62, 0.96, std::abs(wn));
                        double back_step = 1.1 * std::floor(clampd(u_pos / (0.38 * depth), 0.0, 2.0));
                        double v_floor = 0.08 * u_pos - 0.10 * std::max(-u, 0.0) + side_bench + 0.45 * back_step
                                       + 0.28 * n_warp + 0.18 * n_det;

                        // Bruthans (2014) parabolic compressive stress-arch ceiling + corbelled horizontal bedding steps!
                        double span_arch = std::max(0.0, 1.0 - 0.92 * wn2);
                        // Corbelled exfoliation tiers: quantize arch span softly into concentric stepped sandstone beds!
                        double h_cont = height * std::pow(span_arch, 0.78);
                        double h_stepped = bed_tier_m * (std::floor(h_cont / bed_tier_m)
                                         + smoothstep(0.18, 0.62, (h_cont / bed_tier_m) - std::floor(h_cont / bed_tier_m)));
                        double h_vault = 0.58 * h_cont + 0.42 * h_stepped;

                        // Back-wall depth profile: deeper along recessive horizontal shale beds + angular joint blocks!
                        double strat_rec = eval_stratigraphic_recess_1d(Y + 0.012 * w + 0.65 * n_warp, bed_tier_m * 2.6, uint64_t(seed + 91));
                        double d_plan = depth * std::pow(std::max(0.04, 1.0 - 0.86 * wn2), 0.72)
                                      + 2.4 * strat_rec + 1.55 * j_blk + 0.95 * n_warp;
                        d_plan = std::max(d_plan, 2.2);

                        // Vertical vault closure as u approaches back-wall d_plan (corbelled amphitheater dome, NOT a bubble!)
                        double u_frac = u_pos / d_plan;
                        double v_ceil = v_floor + h_vault * std::sqrt(clampd(1.0 - u_frac * u_frac, 0.0, 1.0))
                                      + 0.65 * j_blk - 0.45 * strat_rec;

                        // Signed distance inside amphitheater void (< 0 = carved air):
                        // Crisp horizontal floor intersection (`k = 0.22 m`) + crisp stepped arch vault + back-wall!
                        double d_back = (u_pos - d_plan) * 0.82;
                        double d_sides = (std::abs(wn) - 1.0) * std::min(hw * 0.45, 12.0);
                        double d_roof = (v - v_ceil) * 0.85 + 0.25 * n_det;
                        double d_vault = smax_poly(std::max(d_back, d_sides), d_roof, 0.65);
                        double d_fl = v_floor - v;
                        double d_front = -front_reach - u;
                        double alc_sdf = smax_poly(smax_poly(d_vault, d_fl, 0.28), d_front, 0.45);

                        if (cavern_throat) {
                            // Phreatic/vadose karst resurgence passage continuing deep into the mountain from back-wall!
                            double w_t = w - (t_side * 0.14 * hw + 1.5 * n_warp);
                            double v_t_fl = v_floor - 0.6 + 0.05 * std::max(u - 0.65 * depth, 0.0);
                            double tw = std::max(0.28 * hw + 0.85 * j_blk, 3.2);
                            double th = std::max(0.42 * height + 0.65 * strat_rec, 3.8);
                            double wt_n = w_t / tw;
                            double vt_n = std::max(v - v_t_fl, 0.0) / th;
                            double d_t_vault = (std::sqrt(wt_n * wt_n + vt_n * vt_n * 1.15) - 1.0) * std::min(tw, th)
                                             - 0.55 * j_blk + 0.22 * n_det;
                            double throat_sdf = smax_poly(
                                smax_poly(d_t_vault, v_t_fl - v, 0.35),
                                smax_poly(u - 1.42 * depth, 0.58 * depth - u, 0.85),
                                0.55
                            );
                            alc_sdf = smin_poly(alc_sdf, throat_sdf, 0.85);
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
// Upgraded in v0.2.0 to flared bell-mouthed catenary natural bridges & arches (Delicate Arch / Landscape Arch / Moon Hill)
// with stepped horizontal strata buttress piers and angular fractured intrados ribs!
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
        double pad = std::max(hw * 1.6, hl) + 14.0;

        int ix0 = std::max(0, int(std::floor((cx - pad - x0_w) / step_m)));
        int ix1 = std::min(sx, int(std::ceil((cx + pad - x0_w) / step_m)) + 1);
        int iy0 = std::max(0, int(std::floor((cy - 12.0 - y0_up) / step_m)));
        int iy1 = std::min(sy, int(std::ceil((cy + hh * 1.35 + 14.0 - y0_up) / step_m)) + 1);
        int iz0 = std::max(0, int(std::floor((cz - pad - z0_w) / step_m)));
        int iz1 = std::min(sz, int(std::ceil((cz + pad - z0_w) / step_m)) + 1);
        if (ix1 <= ix0 || iy1 <= iy0 || iz1 <= iz0) continue;

        RockFbm3Bank fbm_m, fbm_f;
        const double wlm[2] = {28.0, 12.0}, amm[2] = {0.95, 0.42};
        const double wlf[2] = {6.0, 2.6}, amf[2] = {0.42, 0.18};
        fbm_m.init(uint64_t(seed + 17), wlm, amm, 2);
        fbm_f.init(uint64_t(seed + 43), wlf, amf, 2);

        ConjugateJointBlocks3D joints;
        joints.init(uint64_t(seed + 79), 5.6, 8.2, 2.8);

        parallel_for(ix1 - ix0, [&](int bi0, int bi1, int) {
            for (int i = ix0 + bi0; i < ix0 + bi1; ++i) {
                double X = x0_w + double(i) * step_m;
                for (int k = iz0; k < iz1; ++k) {
                    double Z = z0_w + double(k) * step_m;
                    double u = (X - cx) * ux + (Z - cz) * uz;  // through-fin axis
                    double w = (X - cx) * tx + (Z - cz) * tz;  // span axis between piers
                    double d_ends = std::abs(u) - hl;
                    if (d_ends > 3.0) continue;

                    // Bell-mouthed portal flare: narrowest at throat (u=0), flaring gracefully outward toward daylight portals!
                    double u_norm = clampd(u / std::max(hl * 0.65, 6.0), -1.4, 1.4);
                    double portal_flare = 1.0 + 0.46 * (u_norm * u_norm);
                    double crown_flare = 1.0 + 0.16 * (u_norm * u_norm);

                    for (int j = iy0; j < iy1; ++j) {
                        double Y = y0_up + double(j) * step_m;
                        double v = Y - cy;
                        double nm = fbm_m.eval(X, Y * 0.5, Z);
                        double nf = fbm_f.eval(X, Y, Z);
                        double j_blk = joints.eval_recess(X, Y, Z, nm, 0.36);

                        // Stepped horizontal strata ledges along both arch piers
                        double strat_pier = eval_stratigraphic_recess_1d(Y + 0.010 * w + 0.45 * nm, is_sand ? 7.5 : 9.5, uint64_t(seed + 107));
                        double hw_local = hw * portal_flare + 1.35 * strat_pier + 0.85 * j_blk;
                        double hh_local = hh * crown_flare + 0.65 * j_blk;

                        double w_skew = w + 1.15 * nm;
                        double wn = w_skew / std::max(hw_local, 2.5);

                        // Catenary / parabolic compressive stress-arch intrados (`v_crown(w) = hh * (1 - wn^2)`)
                        // plus stepped rocky canyon-wash sill floor at base of opening!
                        double v_fl = -1.0 + 1.8 * std::min(wn * wn, 1.4) - 0.06 * std::abs(u) + 0.35 * nm;
                        double v_crown = v_fl + hh_local * std::max(0.0, 1.0 - (is_sand ? 0.92 : 0.96) * wn * wn);

                        double d_sides = (std::abs(wn) - 1.0) * std::min(hw_local * 0.55, 9.0);
                        double d_roof = (v - v_crown) * 0.85 + 0.25 * nf;
                        double d_opening = smax_poly(d_sides, d_roof, 0.45);
                        double d_arch = smax_poly(smax_poly(d_opening, v_fl - v, 0.30), d_ends, 0.55);

                        size_t idx = size_t(i) * stride_x + size_t(j) * stride_y + size_t(k);
                        if (d_arch < void_io[idx]) void_io[idx] = d_arch;
                    }
                }
            }
        });
    }
}

// style_id: 0=sedimentary, 1=coastal_notch, 2=karst_tower, 3=columnar_basalt
// Upgraded in v0.2.0: gates by true 3D surface proximity `natural_sdf_io` (NOT `(ht - Y) / 18`, which died on sheer
// >30 m cliffs!), carving bold horizontal caprock cornices, deep shale undercuts, 3D conjugate angular joint blocks,
// and vertical tropical karst speleogen flutes across the ENTIRE height of 200 m vertical cliffs and towers!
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
    double* natural_sdf_io        // (sx, sy, sz) += recess (positive carves inward, negative protrudes caprock cornice!)
) {
    const size_t stride_x = size_t(sy) * size_t(sz);
    const size_t stride_y = size_t(sz);
    const size_t n_xz = size_t(sx) * size_t(sz);

    // Dilate steep-cliff & drop gates across a ~14 m horizontal collar around sheer cliff walls so recessed
    // undercuts & protruding caprock ledges evaluate cleanly across the full 3D cliff shell!
    std::vector<double> raw_gate(n_xz, 0.0);
    bool any_gate = false;
    for (size_t m = 0; m < n_xz; ++m) {
        double sg = smoothstep(min_slope_deg - 4.0, min_slope_deg + 10.0, slope_deg_xz[m]);
        double dg = smoothstep(min_drop_m * 0.75, min_drop_m + 14.0, drop_xz[m]);
        double g = sg * dg;
        raw_gate[m] = g;
        if (g > 1e-4) any_gate = true;
    }
    if (!any_gate) return;

    int win_dil = std::max(3, int(std::llround(10.0 / std::max(step_m, 0.5))));
    std::vector<double> dil_gate(n_xz, 0.0);
    box_minmax_2d(raw_gate.data(), nullptr, dil_gate.data(), sx, sz, win_dil);
    std::vector<double> xz_gate(n_xz, 0.0);
    gauss_blur_2d(dil_gate.data(), xz_gate.data(), sx, sz, std::max(1.5, 3.0 / std::max(step_m, 0.5)));
    for (size_t m = 0; m < n_xz; ++m) {
        xz_gate[m] *= (edge_f ? edge_f[m] : 1.0);
    }

    int win_rim = std::max(5, int(std::llround(18.0 / std::max(step_m, 0.5))));
    std::vector<double> h_loc_min(n_xz), h_loc_max(n_xz);
    box_minmax_2d(ht_base, h_loc_min.data(), h_loc_max.data(), sx, sz, win_rim);

    // Backing thickness guard so thin < 12 m knife-edge fins aren't severed completely in two by deep recesses
    std::vector<double> backing(n_xz, 1.0);
    if (style_id == 0 || style_id == 2) {
        double sig_b = std::max(2.0, 7.5 / std::max(step_m, 0.5));
        std::vector<double> h_sm(n_xz);
        gauss_blur_2d(ht_base, h_sm.data(), sx, sz, sig_b);
        for (size_t m = 0; m < n_xz; ++m) {
            backing[m] = clampd((h_sm[m] - (h_loc_min[m] + 4.0)) / 10.0, 0.25, 1.0);
        }
    }

    double z_plain_base = 0.0;
    if (style_id == 2) {
        std::vector<double> h_copy(ht_base, ht_base + n_xz);
        size_t idx18 = std::min(n_xz - 1, size_t(0.18 * double(n_xz)));
        std::nth_element(h_copy.begin(), h_copy.begin() + idx18, h_copy.end());
        z_plain_base = h_copy[idx18];
    }

    RockFbm3Bank fbm_mb, fbm_1, fbm_2;
    const double wmb[2] = {90.0, 34.0}, amb[2] = {0.95, 0.38};
    fbm_mb.init(uint64_t(seed + 61), wmb, amb, 2);
    const double w1[2] = {72.0, 29.0}, a1[2] = {1.10, 0.45};
    const double w2[2] = {14.0, 5.5}, a2[2] = {0.42, 0.18};
    fbm_1.init(uint64_t(seed + 13), w1, a1, 2);
    fbm_2.init(uint64_t(seed + 37), w2, a2, 2);

    ConjugateJointBlocks3D joints_cliff;
    joints_cliff.init(
        uint64_t(seed + 109),
        (style_id == 2) ? 7.5 : 9.2,
        (style_id == 2) ? 10.5 : 12.8,
        std::max(bed_spacing_m * 0.32, 3.6)
    );

    uint64_t st = splitmix64(uint64_t(seed));
    auto u_rng = [&](double lo, double hi) {
        double u = double(splitmix64(st += 0x9E3779B97F4A7C15ULL) >> 11) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * u;
    };
    double a0_col = u_rng(0.0, PI / 3.0);
    double x_mid = x0_w + 0.5 * double(sx - 1) * step_m;
    double z_mid = z0_w + 0.5 * double(sz - 1) * step_m;

    parallel_for(sx, [&](int i0, int i1, int) {
        for (int i = i0; i < i1; ++i) {
            double X = x0_w + double(i) * step_m;
            for (int k = 0; k < sz; ++k) {
                size_t m = size_t(i) * size_t(sz) + size_t(k);
                double g_xz = xz_gate[m] * backing[m];
                if (g_xz <= 1e-4) continue;
                double Z = z0_w + double(k) * step_m;

                // Full vertical range of the local cliff face `[h_loc_min - 16, h_loc_max + 8]`!
                double rim_top = h_loc_max[m] - 2.2;
                int jy0 = std::max(0, int(std::floor((h_loc_min[m] - 18.0 - y0_up) / step_m)));
                int jy1 = std::min(sy, int(std::ceil((h_loc_max[m] + 8.0 - y0_up) / step_m)) + 1);

                double col_step_val = 0.0;
                if (style_id == 3) {
                    const double col_d = 4.6;
                    for (int kj = 0; kj < 3; ++kj) {
                        double ang = a0_col + double(kj) * (PI / 3.0);
                        double cc = (X * std::cos(ang) + Z * std::sin(ang)) / col_d;
                        double cid = std::floor(cc);
                        double fr = cc - cid;
                        double gr = std::exp(-std::pow(std::min(fr, 1.0 - fr) * col_d / 0.36, 2.0));
                        col_step_val += 0.42 * std::sin(cid * 19.13 + double(kj) * 7.7) + 0.62 * gr;
                    }
                    col_step_val = clampd(col_step_val, -0.35, 1.30);
                }

                // Vertical tropical karst dissolution flutes (`speleogens` / mega-karren) along tower walls
                double karst_flute = 0.0;
                if (style_id == 2) {
                    double kf1 = std::sin((X * 0.86 + Z * 0.51) * (2.0 * PI / 4.4));
                    double kf2 = std::sin((-X * 0.48 + Z * 0.88) * (2.0 * PI / 2.9) + 1.7);
                    karst_flute = 0.55 * std::pow(0.5 + 0.5 * kf1, 2.2) + 0.35 * std::pow(0.5 + 0.5 * kf2, 2.4);
                }

                for (int j = jy0; j < jy1; ++j) {
                    size_t idx = size_t(i) * stride_x + size_t(j) * stride_y + size_t(k);
                    double d0 = natural_sdf_io[idx];
                    // Narrow-band 3D surface shell: works identically from base to rim on sheer 200 m cliffs!
                    if (std::abs(d0) > 26.0) continue;
                    double near_3d = std::exp(-(d0 * d0) / (13.5 * 13.5));

                    double Y = y0_up + double(j) * step_m;
                    // Preserve flat walkable tabletop plateau above `rim_top`, while sculpting 100% of the vertical wall below!
                    double rim_p = clampd((rim_top - Y) / 3.8, 0.0, 1.0);
                    if (rim_p <= 1e-4) continue;
                    // Don't dig underground caves beneath valley floor `h_loc_min`
                    double base_p = clampd((Y - (h_loc_min[m] - 2.5)) / 4.5, 0.0, 1.0);
                    if (base_p <= 1e-4) continue;

                    double n_macro = fbm_1.eval(X, Y * 0.18, Z);
                    double n_fine = fbm_2.eval(X, Y, Z);
                    double j_recess = joints_cliff.eval_recess(X, Y, Z, n_macro, (style_id == 2) ? 0.34 : 0.44);

                    double mb_val = 0.0;
                    if (n_master_beds > 0 && master_beds && style_id != 1) {
                        double dip_mb = 0.011 * (X - x_mid) - 0.008 * (Z - z_mid) + fbm_mb.eval(X, Y * 0.14, Z);
                        for (int b = 0; b < n_master_beds; ++b) {
                            double dy_mb = (Y + dip_mb) - master_beds[b];
                            // Sharp overhanging caprock lip at `dy_mb == 4.2 m` above recessed shale seam!
                            double seam = smoothstep(-2.4, 0.2, dy_mb) * (1.0 - smoothstep(3.8, 4.9, dy_mb));
                            mb_val = std::max(mb_val, 0.82 * max_recess_m * seam);
                        }
                    }

                    double delta = 0.0;
                    if (style_id == 1) {
                        // Wave-cut intertidal coastal notch + stratified sea-cliff ledges + joint blocks
                        double h_sea = Y - sea_level;
                        double notch = std::exp(-std::pow((h_sea - 1.5) / 2.4, 2.0));
                        double strat = eval_stratigraphic_recess_1d(Y + 0.012 * X - 0.009 * Z + 0.55 * n_macro, 11.5, uint64_t(seed + 31));
                        delta = max_recess_m * (0.95 * notch * (0.88 + 0.22 * n_fine) + 0.34 * strat) + 0.95 * j_recess;
                    } else if (style_id == 2) {
                        // Tropical Fenglin tower karst: deep basal phreatic swamp notch + limestone bedding shelves
                        // + vertical dissolution speleogen ribs + scalloped tafoni pockets + fracture blocks!
                        double basal = std::exp(-std::pow(((Y - z_plain_base) - 2.4) / 3.0, 2.0));
                        double z_bed = Y + 0.011 * (X - x_mid) - 0.008 * (Z - z_mid) + 0.85 * n_macro;
                        double strat = eval_stratigraphic_recess_1d(z_bed, std::max(bed_spacing_m, 13.0), uint64_t(seed + 47));
                        // Protrude resistant limestone beds slightly (-0.12) while deeply undercutting marl partings & basal notch!
                        double bed_term = max_recess_m * (0.88 * basal + 0.52 * strat - 0.10);
                        delta = std::max(bed_term, mb_val) + 0.85 * j_recess + 0.68 * karst_flute + 0.25 * n_fine;
                    } else if (style_id == 3) {
                        // Flood-basalt colonnade & entablature tiers: sharp overhanging lava-flow tops + hexagonal columns
                        double flow_z = Y + 0.014 * (X - x_mid) - 0.010 * (Z - z_mid) + 0.35 * n_macro;
                        double sp_b = std::max(bed_spacing_m, 14.0);
                        double ph_b = (flow_z / sp_b) - std::floor(flow_z / sp_b);
                        double vesicular_undercut = smoothstep(0.03, 0.10, ph_b) * (1.0 - smoothstep(0.24, 0.34, ph_b));
                        delta = std::max(max_recess_m * (0.78 * vesicular_undercut + 0.36 * col_step_val - 0.08), mb_val) + 0.45 * j_recess;
                    } else {
                        // Colorado Plateau / Mesa Verde / Zion sedimentary cliffs:
                        // Alternating bold protruding sandstone caprock cornices (-0.16 * max_recess_m) and
                        // deeply recessed friable shale undercuts (+0.92 * max_recess_m) + crisp 3D angular joint blocks!
                        double z_bed = Y + 0.014 * (X - x_mid) - 0.010 * (Z - z_mid) + 0.72 * n_macro;
                        double strat = eval_stratigraphic_recess_1d(z_bed, std::max(bed_spacing_m, 11.0), uint64_t(seed + 73));
                        double sed_term = max_recess_m * (0.86 * strat - 0.15);
                        delta = std::max(sed_term, mb_val) + 1.15 * j_recess + 0.22 * n_fine;
                    }

                    natural_sdf_io[idx] = d0 + delta * g_xz * near_3d * rim_p * base_p;
                }
            }
        }
    });
}

}  // namespace yomi::rt
