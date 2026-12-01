// The giant chambers (giants.py's rows of 20): the floor (a breakdown mound, a debris cone under the shaft) and the signed
// distance (one void: a dome stepping in at a few big ledges, three forms, the shaft's funnel; a hall of pillars, a
// chasm with a natural bridge), shared by the carve and the passage step (which seats the shafts in the ground and finds
// the vehicle routes into the chambers).
#pragma once
#include "caves_noise.h"

namespace caves {

// a giant chamber's row: x y zb a b theta height mound sx sy sr cap seed stage form gtop, then the chasm's floor and
// width (0: none) and the pillars' spacing and radius (0: none)
struct GiantRow { double x, y, zb, a, b, th, H, mound, sx, sy, sr, cap, seed, stage, form, gtop, chasm_z, chasm_w, pillar_d, pillar_r; };

// a giant chamber's floor: the breakdown mound, and under a shaft the debris cone rising toward its opening
inline double giant_floor(const GiantRow& g, double qx, double qy) {
    uint64_t sd = uint64_t(g.seed) * 7919ULL + 3;
    double c = std::cos(g.th), s = std::sin(g.th);
    double dx = qx - g.x, dy = qy - g.y;
    double u = dx * c + dy * s, v = -dx * s + dy * c;
    double rho = std::sqrt((u / g.a) * (u / g.a) + (v / g.b) * (v / g.b));
    double fl = g.zb + g.mound * std::pow(clamp(1.0 - rho * rho, 0.0, 1.0), 0.7) + 1.5 * fbm2(qx, qy, 6.0, sd + 5, 2);
    if (g.sr > 0) {
        double ds = std::hypot(qx - g.sx, qy - g.sy);
        double cone = clamp(1.0 - ds / (1.7 * g.sr), 0.0, 1.0);
        fl += 0.42 * g.H * std::pow(cone, 1.3);
    }
    return fl;
}

// the chasm's course across the hall (v at u, the hall's frame) and the natural bridge over it: (u, v, width, top,
// the rift's half width there)
inline double giant_chasm_v(const GiantRow& g, double u) {
    return 0.3 * g.b * std::sin(u / (0.5 * g.a) + double(uint64_t(g.seed) % 628) / 100.0);
}
struct GiantBridge { double u, v, w, top; };
inline GiantBridge giant_bridge(const GiantRow& g) {
    const uint64_t bs = 0xB21D6EULL;
    double c = std::cos(g.th), s = std::sin(g.th);
    double ub = 0.3 * g.a * hash3(int64_t(g.seed), 3, 77, bs);
    double vb = giant_chasm_v(g, ub);
    double bw = 8.0 + 6.0 * (0.5 + 0.5 * hash3(int64_t(g.seed), 4, 77, bs));
    return {ub, vb, bw, giant_floor(g, g.x + ub * c - vb * s, g.y + ub * s + vb * c)};
}
// pillar (i, j) of the hall: false if it fell; else its centre (u, v) in the hall's frame and its radius's scale
inline bool giant_pillar(const GiantRow& g, int i, int j, double* ui, double* vj, double* rs) {
    if (hash3(i, j, 91, uint64_t(g.seed)) < -0.45) return false;
    *ui = (i + 0.5 * j + 0.25) * g.pillar_d + 0.15 * g.pillar_d * hash3(i, j, 92, uint64_t(g.seed));
    *vj = (j ? 1.0 : -1.0) * 0.34 * g.b * (1.0 + 0.1 * hash3(i, j, 93, uint64_t(g.seed)));
    *rs = 1.0 + 0.15 * hash3(i, j, 94, uint64_t(g.seed));
    return std::fabs(*ui) <= 0.78 * g.a;
}

// ground_z: the ground over (qx, qy), when known (the carve): the roof stopes up to `cover` under it and no further
inline double giant_sdf(const GiantRow& g, double qx, double qy, double qz, const double* part, int np, bool shaft,
                        double ground_z = 1e18, double cover = 30.0) {
    uint64_t sd = uint64_t(g.seed) * 7919ULL + 3;
    double c = std::cos(g.th), s = std::sin(g.th);
    double dx = qx - g.x, dy = qy - g.y;
    double u = dx * c + dy * s, v = -dx * s + dy * c;
    double rho = std::sqrt((u / g.a) * (u / g.a) + (v / g.b) * (v / g.b));
    double w = qz - g.zb;
    // the plan's outline wanders (+-10 % at ~60 m), a little differently up the height
    double wob = 0.10 * fbm3(qx, qy, qz * 0.3, 60.0, sd, 2);
    // the profile by form: a hall along a joint (upright walls to half its height, a low dome), a collapse dome (walls
    // to a quarter, a tall dome), a river hall (walls to 0.7, then a flat roof)
    double w_wall = g.form == 1 ? 0.25 : (g.form == 2 ? 0.70 : 0.60);
    w_wall *= g.H;
    double rf;
    if (w < w_wall) rf = 1.0;
    else {
        double t = clamp((w - w_wall) / std::max(g.H - w_wall, 1e-6), 0.0, 1.0);
        // (the river hall's roof flatter, its shoulders still rounded: a sixth power read as a box)
        rf = g.form != 1 ? std::sqrt(std::max(1.0 - std::pow(t, 3.0), 0.0)) : std::sqrt(std::max(1.0 - t * t, 0.0));
    }
    // a few big ledges: at up to five partings above the walls' top (chosen by the chamber's seed), the dome steps in
    // by 3-10 m, each ledge its own depth and outline
    double step_in = 0.0;
    if (np > 0 && w > w_wall) {
        int b0 = int(std::upper_bound(part, part + np, g.zb + w_wall) - part);
        int taken = 0;
        for (int i = b0; i < np && taken < 5; ++i) {
            if (part[i] > g.zb + g.H) break;
            double hpick = hash3(i, int64_t(g.seed), 31, 0xC0FFEEULL);
            if (hpick < 0.35) continue;   // (most partings are no ledge)
            ++taken;
            if (qz >= part[i]) {
                double depth = 3.0 + 7.0 * (hash3(i, int64_t(g.seed), 37, 0xBEEFULL) * 0.5 + 0.5);
                step_in += depth * (1.0 + 0.3 * fbm2(qx, qy, 25.0, sd + uint64_t(i), 2));
            }
        }
    }
    double R = g.b * (rf * (1.0 + wob)) - step_in;
    double f_plan = rho * g.b - R;
    double fl = giant_floor(g, qx, qy);
    double f = std::max(std::max(f_plan, fl - qz), qz - g.cap);
    // (the roof stoped up through the beds until `cover` under the ground, no further: under a valley it comes down;
    // shrinking a whole hall to its lowest ground made 450 m halls 58 m tall)
    f = -smin(-f, -(qz - (ground_z - cover)), 8.0);
    // the chasm: where the river cut down from the hall's level to a younger one, a rift along the hall, wandering
    // across it, ending at its walls; and across it a natural bridge, a hard bed's slab whose underside is an arch
    if (g.chasm_w > 0 && g.chasm_z < g.zb - 5.0) {
        // (its walls step in and out bed by bed and wander, as the river cut them: +-25 % along it, +-2 m up them)
        double hw = 0.5 * g.chasm_w * (1.0 + 0.25 * fbm2(qx, qy, 35.0, sd + 21, 2)) + 2.0 * fbm3(qx, qy, qz, 9.0, sd + 23, 2);
        double f_r = std::max(std::fabs(v - giant_chasm_v(g, u)) - hw, g.chasm_z - qz);
        f_r = std::max(f_r, (rho - 0.97) * g.b);
        f_r = std::max(f_r, qz - (g.zb + 0.5 * g.H));
        f = std::min(f, f_r);
        GiantBridge br = giant_bridge(g);
        double sb = clamp(std::fabs(v - br.v) / std::max(hw, 1.0), 0.0, 1.5);
        double thick = (5.0 + 3.0 * (0.5 + 0.5 * hash3(int64_t(g.seed), 5, 77, 0xB21D6EULL))) * (1.0 + 2.5 * sb * sb);
        // (a natural arch: its sides and underside rough at a few metres, wider at its feet)
        double bw = 0.5 * br.w * (1.0 + 0.6 * sb * sb) + 1.5 * fbm3(qx, qy, qz, 6.0, sd + 25, 2);
        double f_br = std::max(std::max(std::fabs(u - br.u) - bw, std::fabs(v - br.v) - (0.5 * g.chasm_w * 1.3 + 4.0)),
                               std::max((br.top - thick + 1.5 * fbm3(qx, qy, qz, 5.0, sd + 27, 2)) - qz, qz - br.top));
        f = std::max(f, -f_br);
    }
    // pillars: where the roof's beds held over a joint block while the blocks round them fell, two staggered rows down
    // the hall, a few gone to rubble; thickest at the floor and the roof, their sides rough
    if (g.pillar_d > 0 && g.pillar_r > 0) {
        double t = clamp((qz - g.zb) / std::max(g.H, 1.0), 0.0, 1.0), e = 2.0 * t - 1.0;
        double rz = g.pillar_r * (0.85 + 0.6 * e * e * e * e) * (1.0 + 0.1 * fbm3(qx, qy, qz * 0.5, 12.0, sd + 31, 2));
        int i0 = int(std::floor(u / g.pillar_d));
        for (int j = 0; j < 2; ++j) for (int i = i0 - 1; i <= i0 + 1; ++i) {
            double ui, vj, rs;
            if (giant_pillar(g, i, j, &ui, &vj, &rs)) f = std::max(f, rz * rs - std::hypot(u - ui, v - vj));
        }
    }
    if (shaft && g.sr > 0) {
        double ds = std::hypot(qx - g.sx, qy - g.sy);
        double ang = std::atan2(qy - g.sy, qx - g.sx);
        double rs = g.sr * (1.0 + 0.12 * fbm2(std::cos(ang) * 3.0 + 50.0, std::sin(ang) * 3.0 + qz / 40.0, 1.0, sd + 9, 2));
        // the rim worn back into a funnel over its last 25 m
        double top = g.gtop;
        rs += 0.6 * g.sr * smooth01(clamp((qz - (top - 25.0)) / 25.0, 0.0, 1.0));
        double f_sh = std::max(ds - rs, g.zb + 0.45 * g.H - qz);
        f = std::min(f, f_sh);
    }
    return f;
}

}  // namespace caves
