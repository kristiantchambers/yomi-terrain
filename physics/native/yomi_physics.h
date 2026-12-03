#pragma once
// Clean C ABI for Yomi-Terrain's 2026 SOTA Native C++17 Physical World-Building Library (`build/physics/libyomi_physics.dylib`).

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Pillar 1: 3D Structural Geology & Lithology Volume ----
// `faults_flat`: [n_faults * 7] -> (x0, y0, strike_rad, dip_rad, throw_m, half_len_m, damage_width_m)
// `intrusions_flat`: [n_intrusions * 10] -> (kind, cx, cy, cz, rx, ry, rz, strike_rad, hardness, dome_lift_m)
// `params_13`: (seed, dip_x, dip_y, fold_amp_m, fold_wl_m, fold_az_rad, bed_period_m, strata_contrast,
//               joint_spacing_m, joint_az_rad, joint_throw_m, joint_weakness, solubility_base)
void yomi_litho_eval_surface(
    const double* h_surface, int H, int W,
    double ox_m, double oy_m, double dx_m,
    const double* params_13,
    const double* faults_flat, int n_faults,
    const double* intrusions_flat, int n_intrusions,
    double* hardness_out,     // [H*W]
    double* solubility_out,   // [H*W] optional (NULL ok)
    double* joint_dmg_out,    // [H*W] optional (NULL ok)
    double* z_strat_out       // [H*W] optional (NULL ok)
);

void yomi_litho_eval_volume(
    int nx, int ny, int nz,
    double x0_m, double y0_m, double z0_m, double step_m,
    const double* params_13,
    const double* faults_flat, int n_faults,
    const double* intrusions_flat, int n_intrusions,
    float* hardness_3d_out,   // [nx*ny*nz]
    float* joint_dmg_3d_out   // [nx*ny*nz] optional (NULL ok)
);

// ---- Pillar 2: Momentum-Conserving Stochastic Geomorphological Transport + Mass Wasting ----
// `params_18`: (n_particles, max_steps, dt, inertia, gravity, drag, evap, k_capacity,
//               k_erode_sed, k_erode_bed, k_deposit, meander_bias, sea_level, delta_decel,
//               talus_iters, rock_crit_tan, sed_repose_tan, root_slope_bonus)
void yomi_sgt_run(
    double* h_bed, double* h_sed,
    const double* hardness_opt,
    const double* precip_opt,
    const double* root_coh_opt,
    double* flow_accum_out,
    int H, int W, double dx_m,
    const double* params_18,
    uint64_t seed
);

// ---- Pillar 2B: Exact O(N) Braun-Willett (2013) / Cordonnier (2016) Implicit Fastscape Stream Power + Uplift ----
// `params_10`: (steps, dt_yr, k_erode, m_area, uplift_rate, sea_level, talus_tan, talus_substeps, max_elev_m, uplift_fade_border)
void yomi_spl_run(
    double* h_bed,
    double* h_sed_opt,
    const double* uplift_opt,
    const double* hardness_opt,
    const double* precip_opt,
    double* area_out,
    int H, int W, double dx_m,
    const double* params_10
);

// ---- Pillar 4: Glacial & Periglacial Ice Dynamics (Glen's Flow Law SIA + Cirques + Moraines) ----
// `params_13`: (steps, dt_yr, ela_m, accum_max, ablation_grad, glen_A, slide_B,
//               k_quarry, k_frost, moraine_ratio, sea_level, calving_rate, sun_south_bias)
void yomi_glacial_run(
    double* h_bed, double* h_moraine, double* h_ice,
    const double* hardness_opt, const double* mask_opt,
    int H, int W, double dx_m,
    const double* params_13
);

// ---- Pillar 5: Coastal Wave Refraction, Cliff Retreat & Longshore Drift ----
// `params_9`: (n_rays, morph_steps, sea_level, wave_dir_rad, wave_spread_rad,
//              k_cliff, platform_depth_m, k_longshore, beach_slope_tan)
void yomi_coastal_run(
    double* h_bed, double* h_sand, double* wave_power_out,
    const double* hardness_opt,
    int H, int W, double dx_m,
    const double* params_9,
    uint64_t seed
);

// ---- Pillar 6: 3D Voxel-FEM Stress-Coupled Rock Mechanics & Differential Weathering ----
// `params_20`: (n_steps, stress_every, wos_every, redistance_every, fem_downsample, fem_cg_init, fem_cg_warm,
//               poisson, rho_g, sigma_lock_pa, lock_power, sigma_tens_pa, dt_step, bed_contrast,
//               sap_y_world, sap_band_m, sap_boost, curv_smooth, border_fade_m, wos_walks)
void yomi_stress_weathering_run(
    float* phi_io,
    const float* hardness_3d,
    float* stress_out,
    float* wos_out,
    int nx, int ny, int nz,
    double x0_world, double y0_world, double z0_world,
    double step_m,
    const double* params_20,
    uint64_t seed
);

// ---- Pillar 7: Aeolian (Wind) Dune Saltation/Avalanching & Bedrock Yardangs ----
// `params_12`: (steps, wind_dir_rad, wind_speed, bimodal_star, saltation_hop_cells, q_salt,
//               q_rept, shadow_tan, sand_repose_tan, k_yardang, avalanche_substeps, periodic_bc)
void yomi_aeolian_run(
    double* h_bed, double* h_sand,
    const double* hardness_opt, const double* mask_opt,
    int H, int W, double dx_m,
    const double* params_12
);

// ---- Pillar 8: Subsurface Magmatism, Ring-Fault Caldera, Exhumed Neck/Dikes & Hex Columnar Basalt ----
// `caldera_10`: (cx, cy, rx, ry, angle_rad, drop_m, rim_uplift_m, trapdoor_tilt, resurgent_m, n_benches)
void yomi_magma_caldera(
    double* h_bed, int H, int W, double ox_m, double oy_m, double dx_m,
    const double* caldera_10, uint64_t seed
);
// `neck_9`: (cx, cy, neck_radius_m, neck_height_m, n_dikes, dike_len_m, dike_width_m, dike_height_m, base_angle_rad)
void yomi_magma_neck_dikes(
    double* h_bed, double* hardness_opt, int H, int W, double ox_m, double oy_m, double dx_m,
    const double* neck_9, uint64_t seed
);
void yomi_magma_columnar_basalt_3d(
    int nx, int ny, int nz,
    double x0_m, double y0_m, double z0_m, double step_m,
    double col_dia_m, double amp_m, uint64_t seed,
    float* delta_out
);

// ---- Pillar 9: Regolith Production, Orographic Rain-Shadow & Biogeomorphology ----
// `params_12`: (steps, wind_dir_rad, sea_level, base_precip, orog_lift_gain, rain_shadow_decay,
//               treeline_m, p0_weather, h_star_m, creep_coeff, peat_rate, max_regolith_m)
void yomi_biogeomorph_run(
    double* h_bed, double* h_reg,
    double* precip_out, double* biomass_out, double* root_cohesion_out,
    const double* hardness_opt, const double* flow_opt,
    int H, int W, double dx_m,
    const double* params_12
);

// ---- Pillar 10: Grid-Free 3D Walk-on-Spheres (WoS) Laplace / Screened-Poisson PDE Solver ----
// `params_7`: (mode, n_walks, max_steps, eps_hit, sigma, wet_y_world, wet_band_m)
void yomi_wos_solve_volume(
    const float* phi, float* out_u,
    int nx, int ny, int nz,
    double step_m, double y0_world, double narrow_band_m,
    const double* params_7, uint64_t seed
);

// ---- Unified Stratigraphic Column + Cliff-and-Bench Evolution (Howard-Selby / Roering / Glade / Yuan 2019) ----
// `units_flat`: [n_units * 9] -> (z_bot_m, z_top_m, log10_k, is_cliff, w0_m_yr, joint_spacing_m, parting_m, solubility, boulder_frac)
// `params_23`: (steps, dt_yr, m_area, g_dep, k_sed_mult, h_star_m, w_boulder_rate, d_creep, sc_debris, sc_boulder,
//               undercut_thresh_m, debris_buttress_m, cliff_retreat_k, joint_erode_boost, sea_level,
//               dip_x, dip_y, fold_amp_m, fold_wl_m, fold_az_rad, joint_az_rad, creep_substeps, fix_border)
void yomi_cliff_bench_run(
    double* h_bed, double* h_deb, double* h_blk,
    const double* uplift_opt, const double* inflow_area_opt, const double* precip_opt,
    double* area_out, double* unit_id_out,
    int H, int W,
    double ox_m, double oy_m, double dx_m,
    const double* units_flat, int n_units,
    const double* params_23,
    uint64_t seed
);

#ifdef __cplusplus
}
#endif
