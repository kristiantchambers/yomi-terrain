#pragma once
// Pillar 8: Subsurface Magmatism & Post-Eruptive Collapse (`physics/native/yomi_magmatism.h`).
//
// Models real plutonic & volcanic geomorphology beyond simple cones:
//   1. Ring-Fault Piston / Trapdoor Caldera Collapse (elliptical ring fracture, terraced inner caldera scarps,
//      central resurgent lava dome, and parasitic flank cinder cones)
//   2. Exhumed Magmatic Intrusions via Differential Erosion of Soft Host Country Rock:
//      - Granitic Batholith / Exfoliation Dome (Half Dome / Enchanted Rock style)
//      - Laccolith (doming overlying strata!)
//      - Shiprock-style Exhumed Volcanic Neck (steep fluted diatreme tower) + Radiating Razor-Sharp Feeder Dikes!
//   3. True 3D Polygonal Hexagonal Voronoi Columnar Basalt Cooling Joint Field for volumetric basalt cliffs!

#include "yomi_common.h"
#include "yomi_lithology.h"

namespace yomi::phys {

struct CalderaSpec {
    double cx, cy;             // World center (m)
    double rx, ry;             // Elliptical ring-fault semi-axes (m)
    double angle_rad = 0.25;   // Ellipse orientation
    double drop_m = 480.0;     // Ring-fault piston subsidence depth (m)
    double rim_uplift_m = 160.0;// Pre-collapse tumescence / ignimbrite rim apron (m)
    double trapdoor_tilt = 0.28;// Asymmetric trapdoor subsidence factor [0..0.6]
    double resurgent_m = 140.0;// Post-collapse central resurgent magma dome height (m)
    int n_benches = 2;         // Concentric inner ring-fault slump terraces
    uint64_t seed = 42;
};

struct VolcanicNeckSpec {
    double cx, cy;             // World center (m)
    double neck_radius_m = 420.0;
    double neck_height_m = 520.0;
    int n_dikes = 4;           // Radiating vertical basalt feeder dikes (Shiprock-style!)
    double dike_len_m = 4200.0;// Length of radiating dike walls (m)
    double dike_width_m = 110.0;// Dike crest thickness at macro scale (m)
    double dike_height_m = 210.0;
    double base_angle_rad = 0.4;
    uint64_t seed = 108;
};

// Apply physically grounded ring-fault caldera collapse (terraced slump walls + trapdoor tilt + resurgent dome)
inline void apply_ring_fault_caldera(
    double* h_bed,
    int H, int W, double ox_m, double oy_m, double dx_m,
    const CalderaSpec& c
) {
    const double ca = std::cos(c.angle_rad), sa = std::sin(c.angle_rad);
    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            double wy = oy_m + (double(r) + 0.5) * dx_m;
            for (int col = 0; col < W; ++col) {
                double wx = ox_m + (double(col) + 0.5) * dx_m;
                double dx = wx - c.cx, dy = wy - c.cy;
                double lx = dx * ca + dy * sa;
                double ly = -dx * sa + dy * ca;
                double rn_raw = std::hypot(lx / std::max(c.rx, 1.0), ly / std::max(c.ry, 1.0));
                if (rn_raw > 3.2) continue;

                // Irregular ring-fault scalloped collapse margin (real calderas collapse in arcuate fault blocks!)
                double ang = std::atan2(ly, lx);
                double scallop = 0.08 * fbm2(std::cos(ang) * 3.0, std::sin(ang) * 3.0, 1.4, 3, c.seed + 17)
                               + 0.04 * std::sin(5.0 * ang + 0.7);
                double rn = rn_raw + scallop;

                // Pre-collapse tumescence rim & outer ignimbrite sheet
                double rim = c.rim_uplift_m * std::exp(-std::pow((rn - 1.06) / 0.30, 2.0));

                // Multi-step concentric ring-fault piston subsidence with asymmetric trapdoor tilt
                double tilt = 1.0 + c.trapdoor_tilt * clampd(lx / std::max(c.rx, 1.0), -1.0, 1.0);
                double drop = 0.0;
                if (c.n_benches <= 1) {
                    drop = c.drop_m * tilt * (1.0 - smoothstep(0.84, 1.04, rn));
                } else {
                    // Outer slump bench (r ~ 0.92..1.05) + deep inner piston floor (r < 0.78)
                    double outer_step = 0.42 * (1.0 - smoothstep(0.90, 1.05, rn));
                    double inner_step = 0.58 * (1.0 - smoothstep(0.68, 0.84, rn));
                    drop = c.drop_m * tilt * (outer_step + inner_step);
                }

                // Post-collapse central resurgent magma dome inside caldera floor
                // Clamp base >= 0.0 so negative scallop near rn_raw ~ 0 never triggers std::pow(neg, 2.2) -> NaN!
                double rn_dome = std::max(rn_raw + 0.35 * scallop, 0.0);
                double resurgent = c.resurgent_m * std::exp(-std::pow(rn_dome / 0.38, 2.2)) *
                                   (0.88 + 0.24 * fbm2(wx, wy, std::max(c.rx * 0.35, 60.0), 3, c.seed + 53));

                h_bed[size_t(r) * W + size_t(col)] += rim - drop + resurgent;
            }
        }
    });
}

// Apply exhumed Shiprock-style volcanic neck + radiating feeder dikes (registering high hardness in hardness_out!)
inline void apply_exhumed_volcanic_neck_and_dikes(
    double* h_bed,
    double* hardness_opt,
    int H, int W, double ox_m, double oy_m, double dx_m,
    const VolcanicNeckSpec& v
) {
    // Deterministic irregular dike azimuths (not robotic equal spokes!)
    std::vector<double> dike_az(size_t(v.n_dikes));
    std::vector<double> dike_len(size_t(v.n_dikes));
    for (int k = 0; k < v.n_dikes; ++k) {
        double jitter = 0.32 * hash2_signed(k, 19, v.seed + 211);
        dike_az[size_t(k)] = v.base_angle_rad + (2.0 * PI * double(k) / std::max(v.n_dikes, 1)) + jitter;
        dike_len[size_t(k)] = v.dike_len_m * (0.68 + 0.55 * (0.5 + 0.5 * hash2_signed(k, 37, v.seed + 223)));
    }

    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            double wy = oy_m + (double(r) + 0.5) * dx_m;
            for (int c = 0; c < W; ++c) {
                double wx = ox_m + (double(c) + 0.5) * dx_m;
                double dx = wx - v.cx, dy = wy - v.cy;
                double dist = std::hypot(dx, dy);
                if (dist > v.dike_len_m * 1.45) continue;

                // 1) Central cragged Shiprock diatreme monolith (angular volcanic breccia plug, NOT pleated radial tent!)
                double ang = std::atan2(dy, dx);
                double crag = 1.0 + 0.28 * fbm2(wx, wy, std::max(v.neck_radius_m * 0.75, 40.0), 4, v.seed + 71)
                            + 0.10 * std::cos(3.0 * ang + 0.9);
                double rn = dist / std::max(v.neck_radius_m * clampd(crag, 0.55, 1.55), 1.0);
                double neck_lift = v.neck_height_m * std::exp(-std::pow(rn, 3.4));
                double neck_mask = std::exp(-std::pow(rn / 1.12, 3.2));

                // 2) Radiating vertical feeder dike walls (sharp fin ridges radiating out across eroded plains!)
                double dike_lift = 0.0;
                double dike_mask = 0.0;
                for (int k = 0; k < v.n_dikes; ++k) {
                    double ca = std::cos(dike_az[size_t(k)]), sa = std::sin(dike_az[size_t(k)]);
                    double along = dx * ca + dy * sa;
                    double across = -dx * sa + dy * ca;
                    if (along < 0.0 || along > dike_len[size_t(k)]) continue;
                    // Gentle natural tectonic sinuosity along dike strike
                    double bend = 0.06 * dike_len[size_t(k)] *
                                  fbm2(along, double(k) * 1000.0, dike_len[size_t(k)] * 0.45, 2, v.seed + 307);
                    double d_lat = std::fabs(across + bend);
                    double t_along = along / dike_len[size_t(k)];
                    double w_eff = v.dike_width_m * (1.0 - 0.55 * t_along);
                    // Segmented en-echelon gaps & crest undulations along the dike wall
                    double crest_mod = 0.72 + 0.42 * fbm2(along, double(k) * 333.0, dike_len[size_t(k)] * 0.18, 3, v.seed + 419);
                    double env_along = smoothstep(0.0, 0.08, t_along) * (1.0 - smoothstep(0.72, 1.0, t_along));
                    double wall = std::exp(-std::pow(d_lat / std::max(w_eff, 1.0), 2.2)) * env_along;
                    double dl = v.dike_height_m * wall * clampd(crest_mod, 0.15, 1.25);
                    if (dl > dike_lift) dike_lift = dl;
                    if (wall > dike_mask) dike_mask = wall;
                }

                size_t idx = size_t(r) * W + size_t(c);
                double lift = std::max(neck_lift, dike_lift);
                if (lift > 1e-3) {
                    h_bed[idx] += lift;
                    if (hardness_opt) {
                        double ig = clampd(std::max(neck_mask, dike_mask), 0.0, 1.0);
                        hardness_opt[idx] = std::max(hardness_opt[idx], 0.96 * ig);
                    }
                }
            }
        }
    });
}

// Exact 3D Voronoi Polygonal Hexagonal Columnar Basalt Cooling Joint SDF Displacement
// (Fingal's Cave / Giant's Causeway / Svartifoss vertical prismatic basalt columns!)
inline double columnar_basalt_sdf_delta(double wx, double wy, double wz,
                                        double col_dia_m, double amp_m, uint64_t seed) {
    // 2D jittered hexagonal lattice -> exact Voronoi cell edge distance (d2 - d1) + quantized vertical column steps!
    const double s = std::max(col_dia_m, 0.6);
    const double inv_s = 1.0 / s;
    // Skew to triangular/hexagonal grid coordinates
    const double gx = wx * inv_s;
    const double gy = wy * (inv_s * 1.15470053838);  // 2 / sqrt(3)
    const int64_t ix0 = int64_t(std::floor(gx));
    const int64_t iy0 = int64_t(std::floor(gy));

    double d1 = 1e18, d2 = 1e18;
    int64_t best_ix = 0, best_iy = 0;
    for (int64_t dy = -1; dy <= 1; ++dy) {
        for (int64_t dx = -1; dx <= 1; ++dx) {
            int64_t cx = ix0 + dx;
            int64_t cy = iy0 + dy;
            double ox = (double(cx) + ((cy & 1) ? 0.5 : 0.0)) * s;
            double oy = double(cy) * (s * 0.86602540378);
            // Controlled 16% Voronoi jitter -> natural 5/6/7-sided polygonal basalt prisms!
            ox += 0.16 * s * hash2_signed(cx, cy, seed + 17);
            oy += 0.16 * s * hash2_signed(cx, cy, seed + 59);
            double d = std::hypot(wx - ox, wy - oy);
            if (d < d1) {
                d2 = d1;
                d1 = d;
                best_ix = cx;
                best_iy = cy;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    // Distance to nearest hexagonal column fracture wall (crisp flat prismatic walls, well-resolved on voxel grid!)
    double edge_d = 0.5 * (d2 - d1);
    double crack_w = 0.12 * s;
    double crack = std::exp(-(edge_d * edge_d) / std::max(crack_w * crack_w, 1e-4));

    // Per-column height/depth offset & SPARSE irregular horizontal chisel cross-joints (NO "corn-on-the-cob" stacked barrels!)
    double col_off = hash2_signed(best_ix, best_iy, seed + 131);
    double j_period = s * (3.6 + 2.8 * (0.5 + 0.5 * hash2_signed(best_ix, best_iy, seed + 251)));
    double j_phase = 0.5 + 0.5 * hash2_signed(best_ix, best_iy, seed + 389);
    double j_frac = std::fmod(wz / j_period + j_phase + 100.0, 1.0);
    double j_dist = std::min(j_frac, 1.0 - j_frac) * j_period;
    double cross_crack = std::exp(-std::pow(j_dist / (0.07 * s), 2.0));

    // Positive = sharp inward cooling-joint groove, negative = clean protruding flat polygonal basalt prism face!
    return amp_m * (-0.42 * col_off + 0.54 * crack + 0.13 * cross_crack);
}

}  // namespace yomi::phys
