// Native C++17 Gameplay Runtime Entry Points (`runtime/native/yomi_runtime.cpp`).
// Compile: clang++ -O3 -mcpu=native -std=c++17 -ffp-contract=off -pthread -shared -fPIC yomi_runtime.cpp -o build/runtime/libyomi_runtime.dylib

#include "yomi_runtime.h"
#include "yomi_rt_common.h"
#include "yomi_rt_dual.h"
#include "yomi_rt_volumetric.h"
#include "yomi_rt_hydrology.h"
#include "yomi_rt_biome.h"
#include "yomi_rt_strata.h"
#include "yomi_rt_materials.h"

struct YomiMeshHandle {
    std::vector<float> verts;
    std::vector<int32_t> faces;
    std::vector<uint8_t> colors;
};

extern "C" {

const char* yomi_rt_version(void) {
    return YOMI_TERRAIN_VERSION;
}

int32_t yomi_rt_abi_version(void) {
    return YOMI_RUNTIME_ABI_VERSION;
}

int32_t yomi_rt_mesh_num_verts(const YomiMeshHandle* h) {
    return h ? int32_t(h->verts.size() / 3u) : 0;
}

int32_t yomi_rt_mesh_num_faces(const YomiMeshHandle* h) {
    return h ? int32_t(h->faces.size() / 3u) : 0;
}

int32_t yomi_rt_mesh_has_colors(const YomiMeshHandle* h) {
    return (h && !h->colors.empty()) ? 1 : 0;
}

void yomi_rt_mesh_copy(const YomiMeshHandle* h, float* verts_xyz_out, int32_t* faces_ijk_out, uint8_t* colors_rgb_opt) {
    if (!h) return;
    if (verts_xyz_out && !h->verts.empty()) {
        std::memcpy(verts_xyz_out, h->verts.data(), h->verts.size() * sizeof(float));
    }
    if (faces_ijk_out && !h->faces.empty()) {
        std::memcpy(faces_ijk_out, h->faces.data(), h->faces.size() * sizeof(int32_t));
    }
    if (colors_rgb_opt && !h->colors.empty()) {
        std::memcpy(colors_rgb_opt, h->colors.data(), h->colors.size() * sizeof(uint8_t));
    }
}

void yomi_rt_mesh_free(YomiMeshHandle* h) {
    delete h;
}

void yomi_rt_redistance_sdf_3d(
    const float* phi_in, float* phi_out,
    int32_t nx, int32_t ny, int32_t nz,
    float step_m, int32_t n_sweeps
) {
    yomi::rt::redistance_sdf_3d_cpp(phi_in, phi_out, nx, ny, nz, step_m, n_sweeps);
}

YomiMeshHandle* yomi_rt_dual_contour(
    const float* phi_in,
    int32_t nx, int32_t ny, int32_t nz,
    double ox_m, double oy_m, double oz_m,
    double step_m, float iso, double svd_trunc, int32_t do_redistance
) {
    auto* h = new YomiMeshHandle();
    yomi::rt::extract_dual_contour_cpp(
        phi_in, nx, ny, nz, ox_m, oy_m, oz_m, step_m, iso, svd_trunc, do_redistance != 0,
        h->verts, h->faces
    );
    return h;
}

void yomi_rt_eval_alcoves_3d(
    const double* alcoves_11, int32_t n_alcoves,
    double x0_w, double y0_up, double z0_w,
    int32_t sx, int32_t sy, int32_t sz, double step_m,
    double* void_io
) {
    yomi::rt::eval_alcove_void_3d_cpp(alcoves_11, n_alcoves, x0_w, y0_up, z0_w, sx, sy, sz, step_m, void_io);
}

void yomi_rt_eval_arches_3d(
    const double* arches_10, int32_t n_arches,
    double x0_w, double y0_up, double z0_w,
    int32_t sx, int32_t sy, int32_t sz, double step_m,
    double* void_io
) {
    yomi::rt::eval_arch_void_3d_cpp(arches_10, n_arches, x0_w, y0_up, z0_w, sx, sy, sz, step_m, void_io);
}

void yomi_rt_add_overhang_recess_3d(
    int32_t style_id,
    double max_recess_m, double min_slope_deg, double min_drop_m,
    double bed_spacing_m, double sea_level, int64_t seed,
    const double* master_beds, int32_t n_master_beds,
    double x0_w, double y0_up, double z0_w,
    int32_t sx, int32_t sy, int32_t sz, double step_m,
    const double* ht_base, const double* slope_deg_xz, const double* drop_xz, const double* edge_f_opt,
    double* natural_sdf_io
) {
    yomi::rt::add_overhang_recess_3d_cpp(
        style_id, max_recess_m, min_slope_deg, min_drop_m, bed_spacing_m, sea_level, seed,
        master_beds, n_master_beds, x0_w, y0_up, z0_w, sx, sy, sz, step_m,
        ht_base, slope_deg_xz, drop_xz, edge_f_opt, natural_sdf_io
    );
}

double yomi_rt_max_overhang_reach_m(int32_t style_id) {
    return yomi::rt::max_overhang_reach_m_cpp(style_id);
}

void yomi_rt_plan_tile_features(
    const double* h_grid, int32_t ny, int32_t nx, double dx_m,
    double gx0_m, double gz0_m,
    double tx0_m, double tz0_m, double tx1_m, double tz1_m,
    int32_t rock_id, int32_t has_ocean, double sea_level, int64_t seed,
    double* alcoves_11_out, int32_t max_alcoves, int32_t* n_alcoves_out,
    double* arches_10_out, int32_t max_arches, int32_t* n_arches_out
) {
    int na = 0, nr = 0;
    yomi::rt::plan_tile_features_cpp(
        h_grid, ny, nx, dx_m, gx0_m, gz0_m, tx0_m, tz0_m, tx1_m, tz1_m,
        rock_id, has_ocean, sea_level, seed,
        alcoves_11_out, max_alcoves, &na, arches_10_out, max_arches, &nr
    );
    if (n_alcoves_out) *n_alcoves_out = int32_t(na);
    if (n_arches_out) *n_arches_out = int32_t(nr);
}

void yomi_rt_carve_chunk_3d(
    int32_t style_id, double max_recess_m, double sea_level, int64_t seed,
    double x0_w, double y0_up, double z0_w,
    int32_t sx, int32_t sy, int32_t sz, double step_m,
    const double* ht_padded, int32_t pad_xz,
    const double* alcoves_11_opt, int32_t n_alcoves,
    const double* arches_10_opt, int32_t n_arches,
    const float* cave_void_f32_opt,
    float* sdf_out_f32
) {
    yomi::rt::carve_chunk_3d_cpp(
        style_id, max_recess_m, sea_level, seed,
        x0_w, y0_up, z0_w, sx, sy, sz, step_m,
        ht_padded, pad_xz, alcoves_11_opt, n_alcoves, arches_10_opt, n_arches,
        cave_void_f32_opt, sdf_out_f32
    );
}

void yomi_rt_eval_hydro_undercuts_3d(
    const double* hydro_12, int32_t n_hydro,
    double x0_w, double y0_up, double z0_w,
    int32_t sx, int32_t sy, int32_t sz, double step_m,
    double* void_io
) {
    yomi::rt::eval_hydro_undercuts_3d_cpp(hydro_12, n_hydro, x0_w, y0_up, z0_w, sx, sy, sz, step_m, void_io);
}

void yomi_rt_plan_hydro_features(
    const double* h_grid, const float* discharge_opt,
    int32_t ny, int32_t nx, double dx_m,
    double gx0_m, double gz0_m,
    double tx0_m, double tz0_m, double tx1_m, double tz1_m,
    double sea_level, int64_t seed,
    double* hydro_12_out, int32_t max_hydro, int32_t* n_hydro_out
) {
    int nh = 0;
    yomi::rt::plan_hydro_features_cpp(
        h_grid, discharge_opt, ny, nx, dx_m, gx0_m, gz0_m,
        tx0_m, tz0_m, tx1_m, tz1_m, sea_level, seed,
        hydro_12_out, max_hydro, &nh
    );
    if (n_hydro_out) *n_hydro_out = int32_t(nh);
}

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
) {
    yomi::rt::carve_chunk_3d_v3_cpp(
        style_id, max_recess_m, sea_level, seed,
        x0_w, y0_up, z0_w, sx, sy, sz, step_m,
        ht_padded, pad_xz,
        alcoves_11_opt, n_alcoves,
        arches_10_opt, n_arches,
        hydro_12_opt, n_hydro,
        cave_void_f32_opt, sdf_out_f32, rock_attrs_u8x4_out_opt
    );
}

void yomi_rt_priority_flood(
    const double* h_in, const uint8_t* sea_mask_opt,
    int32_t H, int32_t W,
    double* spill_out, int64_t* parent_out, int64_t* order_out
) {
    yomi::rt::priority_flood_spill_and_parent(h_in, sea_mask_opt, H, W, spill_out, parent_out, order_out);
}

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
) {
    yomi::rt::solve_coupled_hydrology_cpp(
        h_in, ny, nx, dx_m, x0_m, z0_m, area_up_m2_opt,
        precip_grid, hard_grid, strata_beds_opt, sea_level, has_sea_level,
        lake_mask_opt, lake_z_opt, sinks_5_opt, n_sinks, springs_5_opt, n_springs,
        carve_channels, deposit_alluvium, min_river_q_m3s,
        h_eroded_out, water_depth_out, water_z_out, water_mask_out,
        discharge_out, velocity_out, stream_power_out, erosion_out, deposition_out, stats_out_4
    );
}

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
) {
    yomi::rt::solve_coupled_hydrology_cpp(
        h_in, ny, nx, dx_m, x0_m, z0_m, area_up_m2_opt,
        precip_grid, hard_grid, strata_beds_opt, sea_level, has_sea_level,
        lake_mask_opt, lake_z_opt, sinks_5_opt, n_sinks, springs_5_opt, n_springs,
        carve_channels, deposit_alluvium, min_river_q_m3s,
        h_eroded_out, water_depth_out, water_z_out, water_mask_out,
        discharge_out, velocity_out, stream_power_out, erosion_out, deposition_out, stats_out_4,
        rain_multiplier, catchment_km2_out_opt, sediment_load_out_opt
    );
}

YomiMeshHandle* yomi_rt_build_water_mesh(
    const float* h_eroded, const float* water_depth, const float* water_z, const float* velocity_ms,
    int32_t ny, int32_t nx, double dx_m, double ox_loc, double oz_loc,
    double min_depth_m, double z_bias_m
) {
    auto res = yomi::rt::build_water_mesh_cpp(h_eroded, water_depth, water_z, velocity_ms, ny, nx, dx_m, ox_loc, oz_loc, min_depth_m, z_bias_m);
    auto* h = new YomiMeshHandle();
    h->verts = std::move(res.verts);
    h->faces = std::move(res.faces);
    h->colors = std::move(res.colors);
    return h;
}

void yomi_rt_biome_run(
    double* h_io, int32_t H, int32_t W,
    int64_t ix_pad, int64_t iy_pad, double dx_m, int64_t seed,
    int32_t has_dune, const double* w_dune, const double* w_erg_pure,
    int32_t has_twophase, const double* w_volc, const double* w_glac, const double* w_gran, const double* w_br,
    int32_t has_slick, const double* w_slick, const double* w_karst
) {
    yomi::rt::biome::run_biome_solvers_cpp(
        h_io, H, W, ix_pad, iy_pad, dx_m, seed,
        has_dune, w_dune, w_erg_pure,
        has_twophase, w_volc, w_glac, w_gran, w_br,
        has_slick, w_slick, w_karst
    );
}

void yomi_rt_strata_gauss_2d(const double* a, const double* k, int32_t k_len, int32_t H, int32_t W, double* out) {
    yomi::rt::strata::gauss_1d_sep_2d(a, k, k_len, H, W, out);
}

void yomi_rt_strata_gauss_3_2d(const double* a0, const double* a1, const double* k, int32_t k_len, int32_t H, int32_t W, double* o0, double* o1, double* o2) {
    yomi::rt::strata::gauss_3_sep_2d(a0, a1, k, k_len, H, W, o0, o1, o2);
}

void yomi_rt_strata_max_filter_2d(const double* a, int32_t rad, int32_t H, int32_t W, double* out) {
    yomi::rt::strata::max_filter_2d_sep(a, rad, H, W, out);
}

void yomi_rt_strata_disk_max_2d(const double* a, int32_t rad, int32_t H, int32_t W, double* out) {
    yomi::rt::strata::disk_max_2d(a, rad, H, W, out);
}

void yomi_rt_strata_bilerp_2_240(const double* f0, const double* f1, int32_t H2, int32_t W2, double ox_m, double oz_m, double dx_m, int32_t gx0, int32_t gz0, int32_t H, int32_t W, double* o0, double* o1) {
    yomi::rt::strata::bilerp_2_240(f0, f1, H2, W2, ox_m, oz_m, dx_m, gx0, gz0, H, W, o0, o1);
}

void yomi_rt_strata_bilerp_6_240(const double* f0, const double* f1, const double* f_wbr, const double* f_th, const double* f_zcap, const double* f_dcap, const double* f_ref, int32_t H2, int32_t W2, double ox_m, double oz_m, double dx_m, int32_t gx0, int32_t gz0, int32_t H, int32_t W, double* o0, double* o1, double* owb, double* oth, double* ozc, double* odc) {
    yomi::rt::strata::bilerp_6_240(f0, f1, f_wbr, f_th, f_zcap, f_dcap, f_ref, H2, W2, ox_m, oz_m, dx_m, gx0, gz0, H, W, o0, o1, owb, oth, ozc, odc);
}

void yomi_rt_strata_bilerp_geo_5(const double* r0_g, const double* r1_g, const double* r2_g, const double* pl_g, const double* dp_g, int32_t Wg, const int64_t* lz, const int64_t* lx, const double* fz_1d, const double* fx_1d, int32_t H, int32_t W, double* wr0, double* wr1, double* wr2, double* w_geo, double* w_plat, double* tan_dip) {
    yomi::rt::strata::bilerp_geo_5(r0_g, r1_g, r2_g, pl_g, dp_g, Wg, lz, lx, fz_1d, fx_1d, H, W, wr0, wr1, wr2, w_geo, w_plat, tan_dip);
}

void yomi_rt_strata_promontory_seed_240(const double* s, const double* smin9, const double* rel9, int32_t H, int32_t W, double* w_seed) {
    yomi::rt::strata::promontory_seed_240(s, smin9, rel9, H, W, w_seed);
}

void yomi_rt_strata_bilateral_caprock_240(const double* s, const double* w_seed, const double* s_ref, const double* smax3, const double* smax5, const double* smin9, const double* rel9, int32_t H, int32_t W, double* z_out, double* den_out) {
    yomi::rt::strata::bilateral_caprock_240_cpp(s, w_seed, s_ref, smax3, smax5, smin9, rel9, H, W, z_out, den_out);
}

void yomi_rt_strata_tukey_240(double* h_io, int32_t H, int32_t W, int32_t n_iter, double delta0) {
    yomi::rt::strata::tukey_240_cpp(h_io, H, W, n_iter, delta0);
}

void yomi_rt_strata_vof_bridge_240(const double* s, const double* z_cap, const double* smin9, const double* den, const double* smax5, int32_t H, int32_t W, double* w_br, double* th) {
    yomi::rt::strata::vof_bridge_240_cpp(s, z_cap, smin9, den, smax5, H, W, w_br, th);
}

void yomi_rt_strata_vof_blend_u(const double* h_pt, const double* h_dmax, const double* u_env, const double* z_cap, const double* w_br, const double* theta, const double* mu_w, const double* m2_w, int32_t H, int32_t W, int32_t blade_step, double* u_out, double* w_vof_col) {
    yomi::rt::strata::vof_blend_u_cpp(h_pt, h_dmax, u_env, z_cap, w_br, theta, mu_w, m2_w, H, W, blade_step, u_out, w_vof_col);
}

void yomi_rt_strata_tukey_tabletop(double* h_io, const double* mask_top, int32_t H, int32_t W, int32_t n_iter, double delta0) {
    yomi::rt::strata::tukey_tabletop_cpp(h_io, mask_top, H, W, n_iter, delta0);
}

void yomi_rt_strata_30m_ssprk2(
    double* h_io,
    const double* w_can30, const double* g_rel, const double* lap_macro, const double* w_cap_protect, const double* tan_dip,
    const double* wr0, const double* wr1, const double* wr2,
    const double* lut0, const double* lut1, const double* lut2, int32_t n_lut,
    double cyc0, double cyc1, double cyc2,
    int32_t H, int32_t W, double ox_m, double oz_m, double orig_x_m, double orig_z_m,
    double retreat_m, double min_sl_deg, double full_sl_deg, double cap_lo_deg, double cap_hi_deg,
    double shock_lap_thr, double shock_diff_ratio, int32_t n_steps
) {
    yomi::rt::strata::run_strata_30m_ssprk2_cpp(
        h_io, w_can30, g_rel, lap_macro, w_cap_protect, tan_dip,
        wr0, wr1, wr2, lut0, lut1, lut2, n_lut, cyc0, cyc1, cyc2,
        H, W, ox_m, oz_m, orig_x_m, orig_z_m,
        retreat_m, min_sl_deg, full_sl_deg, cap_lo_deg, cap_hi_deg,
        shock_lap_thr, shock_diff_ratio, n_steps
    );
}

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
) {
    yomi::rt::strata::run_strata_75m_cpp(
        h_in, g_sed, w_plat, w_br75, th75, z_cap, d_cap, tan_dip,
        wr0, wr1, wr2, phi_lut, n_phi, phi_ds, phi_umax,
        b_lut0, b_lut1, b_lut2, n_blut, cyc0, cyc1, cyc2,
        H, W, ox_m, oz_m, orig_x_m, orig_z_m, caprock_enabled, strength, out_f32
    );
}

void yomi_rt_strata_walk(
    const double* h_in,
    const double* g_sed, const double* tan_dip,
    const double* wr0, const double* wr1, const double* wr2,
    int32_t H, int32_t W, double ox_m, double oz_m, double orig_x, double orig_z, double dx_m,
    float* out_f32
) {
    yomi::rt::strata::run_strata_walk_cpp(h_in, g_sed, tan_dip, wr0, wr1, wr2, H, W, ox_m, oz_m, orig_x, orig_z, dx_m, out_f32);
}

void yomi_rt_surface_materials(
    const float* h_m, int32_t H, int32_t W, double dx_m,
    const float* hard_opt, const float* precip_mm_opt,
    const float* water_depth_opt, const float* discharge_opt,
    const float* erosion_opt, const float* deposition_opt,
    double sea_level, int32_t has_sea_level,
    float* bare_rock_out, float* talus_depth_out, float* soil_depth_out,
    float* alluvium_out, float* wetness_out
) {
    yomi::rt::eval_surface_materials_cpp(
        h_m, H, W, dx_m, hard_opt, precip_mm_opt, water_depth_opt, discharge_opt,
        erosion_opt, deposition_opt, sea_level, has_sea_level,
        bare_rock_out, talus_depth_out, soil_depth_out, alluvium_out, wetness_out
    );
}

void yomi_rt_biome_extras_run(
    double* h_io, int32_t H, int32_t W,
    int64_t ix_pad, int64_t iy_pad, double dx_m, int64_t seed,
    int32_t has_coast, const double* w_coast, double sea_level,
    int32_t has_fan, const double* w_fan,
    int32_t has_lava, const double* w_lava
) {
    yomi::rt::biome_extras_run_cpp(
        h_io, H, W, ix_pad, iy_pad, dx_m, seed,
        has_coast, w_coast, sea_level, has_fan, w_fan, has_lava, w_lava
    );
}

void yomi_rt_biome_v3_run(
    double* h_io, int32_t H, int32_t W,
    int64_t ix_pad, int64_t iy_pad, double dx_m, int64_t seed,
    int32_t has_glacial_trough, const double* w_glacial,
    int32_t has_craters, const double* w_crater,
    int32_t has_braided, const double* w_braided
) {
    yomi::rt::biome_v3_run_cpp(
        h_io, H, W, ix_pad, iy_pad, dx_m, seed,
        has_glacial_trough, w_glacial, has_craters, w_crater, has_braided, w_braided
    );
}

}  // extern "C"
