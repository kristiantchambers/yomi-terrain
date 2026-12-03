#pragma once
// Pillar 1: 3D Structural Geology & Lithology Volume (`physics/native/yomi_lithology.h`).
//
// Evaluates a world-consistent 3D deformed geological crust R(x, y, z) across ALL scales (960 m -> 0.35 m):
//   1. Regional tilted/dipping strata + multi-wavelength anticline/syncline folding
//   2. Explicit 3D Normal & Thrust/Reverse Fault planes with discontinuous vertical throws & fault-zone damage
//   3. Aperiodic alternating sedimentary lithology column (hard sandstone/limestone caprocks vs. recessive shale)
//   4. Conjugate intersecting aperiodic tectonic joint sets (fracture zones + vertical joint-block throws)
//   5. Embedded high-hardness subsurface magmatic intrusions (batholiths, doming laccoliths, volcanic necks & radial dikes)

#include "yomi_common.h"

namespace yomi::phys {

struct FaultPlane {
    double x0, y0;          // World anchor point on fault trace (m)
    double strike_rad;      // Fault strike azimuth (rad)
    double dip_rad;         // Fault dip angle from horizontal (rad, ~60 deg normal, ~30 deg thrust)
    double throw_m;         // Vertical throw (+ hanging wall up = thrust, - = normal)
    double half_len_m;      // Finite fault strike half-length (elliptical displacement taper -> zero infinite seams!)
    double damage_width_m;  // Fractured damage zone half-width (m)
};

struct MagmaIntrusion {
    int kind;               // 0=batholith dome, 1=laccolith (domes strata!), 2=volcanic neck, 3=radial dike
    double cx, cy, cz;      // World center (m)
    double rx, ry, rz;      // Ellipsoid / cylinder / dike semi-axes (m)
    double strike_rad;      // Orientation for dikes / elongated plutons
    double hardness;        // Igneous rock hardness (typically 0.92..0.98)
    double dome_lift_m;     // Strata up-doming amplitude for laccoliths/batholiths (m)
};

struct LithologyParams {
    uint64_t seed = 42;
    double dip_x = 0.035;            // Regional strata dip tan(dip) along X
    double dip_y = 0.015;            // Regional strata dip tan(dip) along Y
    double fold_amp_m = 48.0;        // Anticline/syncline folding amplitude (m)
    double fold_wl_m = 4800.0;       // Primary fold wavelength (m)
    double fold_az_rad = 0.45;       // Fold axis strike orientation (rad)
    double bed_period_m = 28.0;      // Mean sedimentary bed formation thickness (m)
    double strata_contrast = 0.85;   // 0..1 hardness contrast between hard caprocks & soft shales
    double joint_spacing_m = 42.0;   // Primary tectonic joint spacing (m)
    double joint_az_rad = 0.32;      // Primary joint set strike (rad)
    double joint_throw_m = 0.35;     // Vertical block throw across joints (m)
    double joint_weakness = 0.48;    // Fracture erodibility enhancement [0..1]
    double solubility_base = 0.0;    // 0 = siliciclastic sandstone, 1 = soluble karst carbonate
};

struct LithologySample {
    double hardness;        // [0.08, 1.0]: 1 = granite/caprock, 0.1 = soft recessive shale / fault gouge
    double solubility;      // [0.0, 1.0]: carbonate dissolution susceptibility
    double joint_damage;    // [0.0, 1.0]: proximity to tectonic joint or fault damage zone
    double z_strat;         // Deformed stratigraphic coordinate (constant along a folded/faulted bed!)
    int bed_id;             // Integer sedimentary formation ID (or -1 inside igneous intrusion)
    int is_intrusion;       // 1 if inside an intrusive batholith / laccolith / volcanic neck / dike
};

struct LithologyVolume {
    LithologyParams p;
    std::vector<FaultPlane> faults;
    std::vector<MagmaIntrusion> intrusions;

    inline LithologySample eval(double wx, double wy, double wz) const {
        LithologySample out{};
        // 1) Intrusions first, and the lift of the beds over a laccolith.
        // lithology: ellipsoids, a neck and a dike at fixed world positions. The lift falls off as a Gaussian of
        // distance and the outlines are roughened with value noise. Invented structure, from no source.
        double dome_lift = 0.0;
        for (const auto& m : intrusions) {
            double dx = wx - m.cx;
            double dy = wy - m.cy;
            double dz = wz - m.cz;
            double ca = std::cos(m.strike_rad), sa = std::sin(m.strike_rad);
            double lx = dx * ca + dy * sa;
            double ly = -dx * sa + dy * ca;
            if (m.kind == 0 || m.kind == 1) {
                // Batholith or laccolith dome
                double r2_h = (lx * lx) / std::max(m.rx * m.rx, 1.0) +
                              (ly * ly) / std::max(m.ry * m.ry, 1.0);
                // Smoothly dome overlying sedimentary beds above laccolith/pluton!
                if (m.dome_lift_m > 0.0 && r2_h < 4.0) {
                    dome_lift += m.dome_lift_m * std::exp(-0.85 * r2_h);
                }
                double r2_3d = r2_h + (dz * dz) / std::max(m.rz * m.rz, 1.0);
                double warp = 0.10 * fbm3(wx, wy, wz, std::max(m.rx * 0.45, 25.0), 3, p.seed + 911);
                if (r2_3d + warp <= 1.0 && (m.kind == 0 ? wz <= m.cz + m.rz : true)) {
                    out.hardness = m.hardness;
                    out.solubility = 0.0;
                    out.joint_damage = 0.08;
                    out.z_strat = wz;
                    out.bed_id = -1;
                    out.is_intrusion = 1;
                    return out;
                }
            } else if (m.kind == 2) {
                // Steep vertical volcanic neck / diatreme conduit (Shiprock-style!)
                double r2_h = (lx * lx) / std::max(m.rx * m.rx, 1.0) +
                              (ly * ly) / std::max(m.ry * m.ry, 1.0);
                double taper = 1.0 + 0.25 * clampd((m.cz - wz) / std::max(m.rz, 100.0), -0.4, 1.2);
                double fluting = 0.14 * fbm2(wx, wy, std::max(m.rx * 0.35, 18.0), 3, p.seed + 733);
                if (r2_h <= taper * taper + fluting && wz <= m.cz + m.rz) {
                    out.hardness = m.hardness;
                    out.solubility = 0.0;
                    out.joint_damage = 0.10;
                    out.z_strat = wz;
                    out.bed_id = -2;
                    out.is_intrusion = 1;
                    return out;
                }
            } else if (m.kind == 3) {
                // Sheet-like vertical radial feeder dike (razor-sharp intrusive wall!)
                double warp_lat = 0.18 * m.ry * fbm2(lx, wz, std::max(m.rx * 0.35, 60.0), 2, p.seed + 521);
                double along = std::fabs(lx) / std::max(m.rx, 1.0);
                double across = std::fabs(ly + warp_lat) / std::max(m.ry * (1.0 - 0.35 * along), 1.0);
                if (along <= 1.0 && across <= 1.0 && wz <= m.cz + m.rz * (1.0 - 0.25 * along)) {
                    out.hardness = m.hardness;
                    out.solubility = 0.0;
                    out.joint_damage = 0.12;
                    out.z_strat = wz;
                    out.bed_id = -3;
                    out.is_intrusion = 1;
                    return out;
                }
            }
        }

        // 2) Regional dip and folds.
        // lithology: two sine folds across the fold axis, their phase shifted by value noise. Invented structure.
        const double cf = std::cos(p.fold_az_rad), sf = std::sin(p.fold_az_rad);
        const double u_fold = wx * cf + wy * sf;
        const double v_fold = -wx * sf + wy * cf;
        const double phase_warp = 0.55 * fbm2(wx, wy, p.fold_wl_m * 1.4, 3, p.seed + 107);
        const double fold_z = p.fold_amp_m * (
            0.75 * std::sin(2.0 * PI * u_fold / std::max(p.fold_wl_m, 100.0) + phase_warp) +
            0.25 * std::sin(2.0 * PI * (u_fold * 2.1 + 0.35 * v_fold) / std::max(p.fold_wl_m, 100.0) - 0.7 * phase_warp)
        );

        // lithology: each fault offsets the beds by its throw, tapering to zero at its ends. A tanh sets the width
        // of the step across the fault plane and a Gaussian the width of the damage zone. Invented structure.
        double fault_z = 0.0;
        double f_damage = 0.0;
        for (const auto& f : faults) {
            double cs = std::cos(f.strike_rad), ss = std::sin(f.strike_rad);
            double along = (wx - f.x0) * cs + (wy - f.y0) * ss;
            double across = -(wx - f.x0) * ss + (wy - f.y0) * cs;
            double len_t = clampd(1.0 - (along * along) / std::max(f.half_len_m * f.half_len_m, 1.0), 0.0, 1.0);
            if (len_t <= 0.0) continue;
            // Curved 3D fault surface: signed normal distance accounting for dip angle
            double cot_dip = 1.0 / std::max(std::tan(f.dip_rad), 0.18);
            double d_plane = across - wz * cot_dip;
            double trans_w = std::max(f.damage_width_m * 0.45, 2.5);
            double side = 0.5 * (1.0 + std::tanh(d_plane / trans_w));
            fault_z += f.throw_m * len_t * len_t * (side - 0.5);
            double dmg = len_t * std::exp(-(d_plane * d_plane) / std::max(f.damage_width_m * f.damage_width_m, 4.0));
            if (dmg > f_damage) f_damage = dmg;
        }

        // 3) Two joint sets and a small vertical throw of each joint block.
        // lithology: fixed azimuths; the position, persistence and throw of each joint come from a hash of its
        // number, and value noise bends the lines. Invented structure, from no source.
        double j_dmg = 0.0;
        double j_throw = 0.0;
        if (p.joint_spacing_m > 0.5) {
            const double j_warp_x = 0.16 * p.joint_spacing_m * fbm2(wx, wy, p.joint_spacing_m * 3.5, 2, p.seed + 311);
            const double j_warp_y = 0.16 * p.joint_spacing_m * fbm2(wx + 97.3, wy - 41.7, p.joint_spacing_m * 3.5, 2, p.seed + 317);
            const double jx = wx + j_warp_x, jy = wy + j_warp_y;
            int64_t blk[2] = {0, 0};
            const double azs[2] = {p.joint_az_rad, p.joint_az_rad + 1.42};  // ~81 deg conjugate set
            const double sps[2] = {p.joint_spacing_m, p.joint_spacing_m * 1.45};
            const double wts[2] = {1.0, 0.62};
            for (int k = 0; k < 2; ++k) {
                const double c = std::cos(azs[k]), s = std::sin(azs[k]);
                const double t = jx * c + jy * s;
                const double along = -jx * s + jy * c;
                const double sp = sps[k];
                const int64_t i0 = int64_t(std::floor(t / sp));
                int64_t b = i0;
                const uint64_t ks = p.seed ^ (uint64_t(k + 1) * 0xBF58476D1CE4E5B9ULL);
                double d_min = 1e9;
                double pres_best = 0.0;
                for (int64_t ci = i0 - 1; ci <= i0 + 1; ++ci) {
                    const double off = (0.18 + 0.64 * (0.5 + 0.5 * hash2_signed(ci, 13, ks))) * sp;
                    const double pos = double(ci) * sp + off;
                    const double d = std::fabs(t - pos);
                    if (ci == i0 && t < pos) b = i0 - 1;
                    if (d < d_min) {
                        d_min = d;
                        // Finite strike persistence along each joint (zero infinite stripes!)
                        const double v_along = along / (sp * 2.8);
                        const int64_t iv = int64_t(std::floor(v_along));
                        const double fv = smoothstep(0.0, 1.0, v_along - double(iv));
                        const double p0 = 0.5 + 0.5 * hash2_signed(ci, iv, ks ^ 0x1337ULL);
                        const double p1 = 0.5 + 0.5 * hash2_signed(ci, iv + 1, ks ^ 0x1337ULL);
                        pres_best = clampd((p0 + (p1 - p0) * fv - 0.25) / 0.75, 0.0, 1.0);
                    }
                }
                blk[k] = b;
                const double jw = std::max(0.11 * sp, 1.2);
                const double val = wts[k] * pres_best * std::exp(-(d_min * d_min) / (jw * jw));
                if (val > j_dmg) j_dmg = val;
            }
            j_throw = p.joint_throw_m * hash2_signed(blk[0], blk[1], p.seed + 409);
        }

        // 4) Stratigraphic height, then hardness from repeating beds.
        // lithology: every bed_period_m a hard band over a soft one, each with hashed position, thickness and
        // hardness. Invented. The frozen 960 m world was built with this hardness. The plateau province's named
        // units (PLATEAU_COLUMN in physics/engine.py) are looked up from z_strat and do not use these beds.
        const double z_strat = wz - p.dip_x * wx - p.dip_y * wy - fold_z - dome_lift - fault_z + j_throw;
        const double bp = std::max(p.bed_period_m, 2.0);
        const double u_b = z_strat / bp;
        const int bid = int(std::floor(u_b));
        const double f_b = u_b - double(bid);
        const uint64_t bs = p.seed ^ 0x7F4A7C159E3779B9ULL;

        // lithology: the hard band of each repeating bed and a thinner second one, positions and hardness hashed
        // from the bed number, edges eased with smoothstep. Invented.
        const double cap_lo = 0.54 + 0.16 * (0.5 + 0.5 * hash2_signed(bid, 11, bs));
        const double cap_thick = 0.20 + 0.14 * (0.5 + 0.5 * hash2_signed(bid, 29, bs));
        const double cap_hi = std::min(0.95, cap_lo + cap_thick);
        const double r_cap = 0.78 + 0.20 * (0.5 + 0.5 * hash2_signed(bid, 53, bs));
        const double r_shale = 0.14 + 0.18 * (0.5 + 0.5 * hash2_signed(bid, 89, bs));
        const double edge = 0.08;
        const double cap_w = smoothstep(cap_lo - edge, cap_lo + edge, f_b) *
                             (1.0 - smoothstep(cap_hi - edge, cap_hi + edge, f_b));
        // Secondary thin resistant ledger bed inside some shales
        const double sub_cap = (hash2_signed(bid, 131, bs) > 0.15)
            ? 0.45 * smoothstep(0.18, 0.24, f_b) * (1.0 - smoothstep(0.30, 0.36, f_b))
            : 0.0;
        const double bed_h = r_shale + (r_cap - r_shale) * clampd(cap_w + sub_cap, 0.0, 1.0);
        double hard = 0.55 + p.strata_contrast * (bed_h - 0.55);

        // Rock near a fault or a joint is made weaker.
        const double total_dmg = clampd(std::max(f_damage, j_dmg * p.joint_weakness), 0.0, 0.92);
        hard = clampd(hard * (1.0 - 0.72 * total_dmg), 0.08, 1.0);

        out.hardness = hard;
        out.solubility = clampd(p.solubility_base * (0.55 + 0.45 * cap_w + 0.35 * total_dmg), 0.0, 1.0);
        out.joint_damage = total_dmg;
        out.z_strat = z_strat;
        out.bed_id = bid;
        out.is_intrusion = 0;
        return out;
    }
};

}  // namespace yomi::phys
