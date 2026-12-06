#pragma once
// Clean Standalone C ABI for the Yomi-Terrain Real-Time Gameplay Runtime (`runtime/native/yomi_runtime.h`).
// Ready to link directly into Pilgrim (`tdrt`), Godot GDExtension, Unreal Engine 5, Unity P/Invoke, or Python ctypes.
// Zero Python/NumPy/SciPy/Numba dependencies; worker threads strictly capped <= 6 so GPU/render threads stay free.

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define YOMI_TERRAIN_VERSION "0.3.0"
#define YOMI_RUNTIME_ABI_VERSION 3

const char* yomi_rt_version(void);
int32_t yomi_rt_abi_version(void);

typedef struct YomiMeshHandle YomiMeshHandle;

// ---- Mesh Buffer Lifecycle (Dual Contouring & 3D Water Surfaces) ----
int32_t yomi_rt_mesh_num_verts(const YomiMeshHandle* h);
int32_t yomi_rt_mesh_num_faces(const YomiMeshHandle* h);
int32_t yomi_rt_mesh_has_colors(const YomiMeshHandle* h);
void yomi_rt_mesh_copy(const YomiMeshHandle* h, float* verts_xyz_out, int32_t* faces_ijk_out, uint8_t* colors_rgb_opt);
void yomi_rt_mesh_free(YomiMeshHandle* h);

// ---- 1) 3D Fast-Sweeping Redistance & Sharp Hermite QEF Dual Contouring (Ju et al. 2002) ----
void yomi_rt_redistance_sdf_3d(
    const float* phi_in, float* phi_out,
    int32_t nx, int32_t ny, int32_t nz,
    float step_m, int32_t n_sweeps
);

YomiMeshHandle* yomi_rt_dual_contour(
    const float* phi_in,
    int32_t nx, int32_t ny, int32_t nz,
    double ox_m, double oy_m, double oz_m,
    double step_m, float iso, double svd_trunc, int32_t do_redistance
);

// ---- 2) 3D Volumetric Overhangs, Master-Bed Seams, Cliff Alcoves & Daylight Arches ----
void yomi_rt_eval_alcoves_3d(
    const double* alcoves_11, int32_t n_alcoves,
    double x0_w, double y0_up, double z0_w,
    int32_t sx, int32_t sy, int32_t sz, double step_m,
    double* void_io
);

void yomi_rt_eval_arches_3d(
    const double* arches_10, int32_t n_arches,
    double x0_w, double y0_up, double z0_w,
    int32_t sx, int32_t sy, int32_t sz, double step_m,
    double* void_io
);

void yomi_rt_add_overhang_recess_3d(
    int32_t style_id,
    double max_recess_m, double min_slope_deg, double min_drop_m,
    double bed_spacing_m, double sea_level, int64_t seed,
    const double* master_beds, int32_t n_master_beds,
    double x0_w, double y0_up, double z0_w,
    int32_t sx, int32_t sy, int32_t sz, double step_m,
    const double* ht_base, const double* slope_deg_xz, const double* drop_xz, const double* edge_f_opt,
    double* natural_sdf_io
);

// Plug-and-play ABI v2 Engine Helpers (1-call tile feature discovery, certified reach & halo-aware chunk carver):
double yomi_rt_max_overhang_reach_m(int32_t style_id);

void yomi_rt_plan_tile_features(
    const double* h_grid, int32_t ny, int32_t nx, double dx_m,
    double gx0_m, double gz0_m,
    double tx0_m, double tz0_m, double tx1_m, double tz1_m,
    int32_t rock_id, int32_t has_ocean, double sea_level, int64_t seed,
    double* alcoves_11_out, int32_t max_alcoves, int32_t* n_alcoves_out,
    double* arches_10_out, int32_t max_arches, int32_t* n_arches_out
);

void yomi_rt_carve_chunk_3d(
    int32_t style_id, double max_recess_m, double sea_level, int64_t seed,
    double x0_w, double y0_up, double z0_w,
    int32_t sx, int32_t sy, int32_t sz, double step_m,
    const double* ht_padded, int32_t pad_xz,
    const double* alcoves_11_opt, int32_t n_alcoves,
    const double* arches_10_opt, int32_t n_arches,
    const float* cave_void_f32_opt,
    float* sdf_out_f32
);

// ABI v3: River-Coupled 3D Undercuts (Corkscrew Slot Canyons, Walk-Behind Waterfall Grottos & River Bridges)
// + 6 Rock Fracture Styles (`STYLE_GRANITE_EXFOLIATION=4`, `STYLE_AEOLIAN_SANDSTONE=5`) + 4-ch 3D Weathering Attributes:
void yomi_rt_eval_hydro_undercuts_3d(
    const double* hydro_12, int32_t n_hydro,
    double x0_w, double y0_up, double z0_w,
    int32_t sx, int32_t sy, int32_t sz, double step_m,
    double* void_io
);

void yomi_rt_plan_hydro_features(
    const double* h_grid, const float* discharge_opt,
    int32_t ny, int32_t nx, double dx_m,
    double gx0_m, double gz0_m,
    double tx0_m, double tz0_m, double tx1_m, double tz1_m,
    double sea_level, int64_t seed,
    double* hydro_12_out, int32_t max_hydro, int32_t* n_hydro_out
);

void yomi_rt_carve_chunk_3d_v3(
    int32_t style_id, double max_recess_m, double sea_level, int64_t seed,
    double x0_w, double y0_up, double z0_w,
    int32_t sx, int32_t sy, int32_t sz, double step_m,
    const double* ht_padded, int32_t pad_xz,
    const double* alcoves_11_opt, int32_t n_alcoves,
    const double* arches_10_opt, int32_t n_arches,
    const double* hydro_12_opt, int32_t n_hydro,
    const float* cave_void_f32_opt,
    float* sdf_out_f32,
    uint8_t* rock_attrs_u8x4_out_opt
);

// ---- 3) Coupled Surface-Subsurface Hydrology, Meanders, Plunge Pools & 3D Water Mesh ----
void yomi_rt_priority_flood(
    const double* h_in, const uint8_t* sea_mask_opt,
    int32_t H, int32_t W,
    double* spill_out, int64_t* parent_out, int64_t* order_out
);

void yomi_rt_solve_hydrology(
    const double* h_in, int32_t ny, int32_t nx,
    double dx_m, double x0_m, double z0_m,
    const double* area_up_m2_opt,
    const double* precip_grid, const double* hard_grid, const double* strata_beds_opt,
    double sea_level, int32_t has_sea_level,
    const uint8_t* lake_mask_opt, const double* lake_z_opt,
    const double* sinks_5_opt, int32_t n_sinks,
    const double* springs_5_opt, int32_t n_springs,
    int32_t carve_channels, int32_t deposit_alluvium, double min_river_q_m3s,
    float* h_eroded_out, float* water_depth_out, float* water_z_out, uint8_t* water_mask_out,
    float* discharge_out, float* velocity_out, float* stream_power_out,
    float* erosion_out, float* deposition_out, double* stats_out_4
);

// ABI v2 extended hydrology with live weather `rain_multiplier`, `catchment_km2_out` & `sediment_load_out`
void yomi_rt_solve_hydrology_v2(
    const double* h_in, int32_t ny, int32_t nx,
    double dx_m, double x0_m, double z0_m,
    const double* area_up_m2_opt,
    const double* precip_grid, const double* hard_grid, const double* strata_beds_opt,
    double sea_level, int32_t has_sea_level,
    const uint8_t* lake_mask_opt, const double* lake_z_opt,
    const double* sinks_5_opt, int32_t n_sinks,
    const double* springs_5_opt, int32_t n_springs,
    int32_t carve_channels, int32_t deposit_alluvium, double min_river_q_m3s,
    double rain_multiplier,
    float* h_eroded_out, float* water_depth_out, float* water_z_out, uint8_t* water_mask_out,
    float* discharge_out, float* velocity_out, float* stream_power_out,
    float* erosion_out, float* deposition_out,
    float* catchment_km2_out_opt, float* sediment_load_out_opt,
    double* stats_out_4
);

YomiMeshHandle* yomi_rt_build_water_mesh(
    const float* h_eroded, const float* water_depth, const float* water_z, const float* velocity_ms,
    int32_t ny, int32_t nx, double dx_m, double ox_loc, double oz_loc,
    double min_depth_m, double z_bias_m
);

// ---- 4) Multi-Biome Walkable Geomorphic Process Engine (Dunes, Two-Phase Rock/Scree, Slickrock & Karst) ----
void yomi_rt_biome_run(
    double* h_io, int32_t H, int32_t W,
    int64_t ix_pad, int64_t iy_pad, double dx_m, int64_t seed,
    int32_t has_dune, const double* w_dune, const double* w_erg_pure,
    int32_t has_twophase, const double* w_volc, const double* w_glac, const double* w_gran, const double* w_br,
    int32_t has_slick, const double* w_slick, const double* w_karst
);

// ---- 6) ABI v2 Physical Surface Material Splat Masks & Live Coastal/Fan/Lava Biomes ----
void yomi_rt_surface_materials(
    const float* h_m, int32_t H, int32_t W, double dx_m,
    const float* hard_opt, const float* precip_mm_opt,
    const float* water_depth_opt, const float* discharge_opt,
    const float* erosion_opt, const float* deposition_opt,
    double sea_level, int32_t has_sea_level,
    float* bare_rock_out, float* talus_depth_out, float* soil_depth_out,
    float* alluvium_out, float* wetness_out
);

void yomi_rt_biome_extras_run(
    double* h_io, int32_t H, int32_t W,
    int64_t ix_pad, int64_t iy_pad, double dx_m, int64_t seed,
    int32_t has_coast, const double* w_coast, double sea_level,
    int32_t has_fan, const double* w_fan,
    int32_t has_lava, const double* w_lava
);

// ABI v3 Stateless Macro Geomorphic Solvers (Glacial U-Troughs, Planetary Impact Craters & Braided Distributaries):
void yomi_rt_biome_v3_run(
    double* h_io, int32_t H, int32_t W,
    int64_t ix_pad, int64_t iy_pad, double dx_m, int64_t seed,
    int32_t has_glacial_trough, const double* w_glacial,
    int32_t has_craters, const double* w_crater,
    int32_t has_braided, const double* w_braided
);

// ---- 5) 4-Tier Sedimentary Strata, Sub-Cell VOF Mesas & Walkable Cleavage/Rills ----
void yomi_rt_strata_gauss_2d(const double* a, const double* k, int32_t k_len, int32_t H, int32_t W, double* out);
void yomi_rt_strata_gauss_3_2d(const double* a0, const double* a1, const double* k, int32_t k_len, int32_t H, int32_t W, double* o0, double* o1, double* o2);
void yomi_rt_strata_max_filter_2d(const double* a, int32_t rad, int32_t H, int32_t W, double* out);
void yomi_rt_strata_disk_max_2d(const double* a, int32_t rad, int32_t H, int32_t W, double* out);
void yomi_rt_strata_bilerp_2_240(const double* f0, const double* f1, int32_t H2, int32_t W2, double ox_m, double oz_m, double dx_m, int32_t gx0, int32_t gz0, int32_t H, int32_t W, double* o0, double* o1);
void yomi_rt_strata_bilerp_6_240(const double* f0, const double* f1, const double* f_wbr, const double* f_th, const double* f_zcap, const double* f_dcap, const double* f_ref, int32_t H2, int32_t W2, double ox_m, double oz_m, double dx_m, int32_t gx0, int32_t gz0, int32_t H, int32_t W, double* o0, double* o1, double* owb, double* oth, double* ozc, double* odc);
void yomi_rt_strata_bilerp_geo_5(const double* r0_g, const double* r1_g, const double* r2_g, const double* pl_g, const double* dp_g, int32_t Wg, const int64_t* lz, const int64_t* lx, const double* fz_1d, const double* fx_1d, int32_t H, int32_t W, double* wr0, double* wr1, double* wr2, double* w_geo, double* w_plat, double* tan_dip);
void yomi_rt_strata_promontory_seed_240(const double* s, const double* smin9, const double* rel9, int32_t H, int32_t W, double* w_seed);
void yomi_rt_strata_bilateral_caprock_240(const double* s, const double* w_seed, const double* s_ref, const double* smax3, const double* smax5, const double* smin9, const double* rel9, int32_t H, int32_t W, double* z_out, double* den_out);
void yomi_rt_strata_tukey_240(double* h_io, int32_t H, int32_t W, int32_t n_iter, double delta0);
void yomi_rt_strata_vof_bridge_240(const double* s, const double* z_cap, const double* smin9, const double* den, const double* smax5, int32_t H, int32_t W, double* w_br, double* th);
void yomi_rt_strata_vof_blend_u(const double* h_pt, const double* h_dmax, const double* u_env, const double* z_cap, const double* w_br, const double* theta, const double* mu_w, const double* m2_w, int32_t H, int32_t W, int32_t blade_step, double* u_out, double* w_vof_col);
void yomi_rt_strata_tukey_tabletop(double* h_io, const double* mask_top, int32_t H, int32_t W, int32_t n_iter, double delta0);

void yomi_rt_strata_30m_ssprk2(
    double* h_io,
    const double* w_can30, const double* g_rel, const double* lap_macro, const double* w_cap_protect, const double* tan_dip,
    const double* wr0, const double* wr1, const double* wr2,
    const double* lut0, const double* lut1, const double* lut2, int32_t n_lut,
    double cyc0, double cyc1, double cyc2,
    int32_t H, int32_t W, double ox_m, double oz_m, double orig_x_m, double orig_z_m,
    double retreat_m, double min_sl_deg, double full_sl_deg, double cap_lo_deg, double cap_hi_deg,
    double shock_lap_thr, double shock_diff_ratio, int32_t n_steps
);

void yomi_rt_strata_75m(
    const double* h_in,
    const double* g_sed, const double* w_plat, const double* w_br75, const double* th75,
    const double* z_cap, const double* d_cap, const double* tan_dip,
    const double* wr0, const double* wr1, const double* wr2,
    const double* phi_lut, int32_t n_phi, double phi_ds, double phi_umax,
    const double* b_lut0, const double* b_lut1, const double* b_lut2, int32_t n_blut,
    double cyc0, double cyc1, double cyc2,
    int32_t H, int32_t W, double ox_m, double oz_m, double orig_x_m, double orig_z_m,
    int32_t caprock_enabled, double strength,
    float* out_f32
);

void yomi_rt_strata_walk(
    const double* h_in,
    const double* g_sed, const double* tan_dip,
    const double* wr0, const double* wr1, const double* wr2,
    int32_t H, int32_t W, double ox_m, double oz_m, double orig_x, double orig_z, double dx_m,
    float* out_f32
);

#ifdef __cplusplus
}  // extern "C"
#endif
