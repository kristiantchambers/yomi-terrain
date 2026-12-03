// Native C++17 Implementation of Yomi-Terrain's 10-Pillar Physical World-Building Library (`yomi_physics.cpp`).
// Compile: clang++ -O3 -mcpu=native -std=c++17 -pthread -shared -fPIC yomi_physics.cpp -o build/physics/libyomi_physics.dylib

#include "yomi_physics.h"
#include "yomi_lithology.h"
#include "yomi_sgt.h"
#include "yomi_cliff_bench.h"
#include "yomi_glacial.h"
#include "yomi_coastal.h"
#include "yomi_aeolian.h"
#include "yomi_magmatism.h"
#include "yomi_biogeomorph.h"
#include "yomi_stress_weathering.h"
#include "yomi_wos.h"

using namespace yomi::phys;

namespace {

LithologyVolume build_litho(
    const double* params_13,
    const double* faults_flat, int n_faults,
    const double* intrusions_flat, int n_intrusions
) {
    LithologyVolume vol;
    if (params_13) {
        vol.p.seed = uint64_t(params_13[0]);
        vol.p.dip_x = params_13[1];
        vol.p.dip_y = params_13[2];
        vol.p.fold_amp_m = params_13[3];
        vol.p.fold_wl_m = params_13[4];
        vol.p.fold_az_rad = params_13[5];
        vol.p.bed_period_m = params_13[6];
        vol.p.strata_contrast = params_13[7];
        vol.p.joint_spacing_m = params_13[8];
        vol.p.joint_az_rad = params_13[9];
        vol.p.joint_throw_m = params_13[10];
        vol.p.joint_weakness = params_13[11];
        vol.p.solubility_base = params_13[12];
    }
    if (faults_flat && n_faults > 0) {
        vol.faults.reserve(size_t(n_faults));
        for (int i = 0; i < n_faults; ++i) {
            const double* f = faults_flat + size_t(i) * 7;
            vol.faults.push_back(FaultPlane{f[0], f[1], f[2], f[3], f[4], f[5], f[6]});
        }
    }
    if (intrusions_flat && n_intrusions > 0) {
        vol.intrusions.reserve(size_t(n_intrusions));
        for (int i = 0; i < n_intrusions; ++i) {
            const double* m = intrusions_flat + size_t(i) * 10;
            vol.intrusions.push_back(MagmaIntrusion{int(m[0]), m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9]});
        }
    }
    return vol;
}

}  // namespace

extern "C" {

void yomi_litho_eval_surface(
    const double* h_surface, int H, int W,
    double ox_m, double oy_m, double dx_m,
    const double* params_13,
    const double* faults_flat, int n_faults,
    const double* intrusions_flat, int n_intrusions,
    double* hardness_out,
    double* solubility_out,
    double* joint_dmg_out,
    double* z_strat_out
) {
    LithologyVolume vol = build_litho(params_13, faults_flat, n_faults, intrusions_flat, n_intrusions);
    parallel_for(H, [&](int r0, int r1, int) {
        for (int r = r0; r < r1; ++r) {
            double wy = oy_m + (double(r) + 0.5) * dx_m;
            for (int c = 0; c < W; ++c) {
                size_t i = size_t(r) * W + size_t(c);
                double wx = ox_m + (double(c) + 0.5) * dx_m;
                LithologySample s = vol.eval(wx, wy, h_surface[i]);
                if (hardness_out) hardness_out[i] = s.hardness;
                if (solubility_out) solubility_out[i] = s.solubility;
                if (joint_dmg_out) joint_dmg_out[i] = s.joint_damage;
                if (z_strat_out) z_strat_out[i] = s.z_strat;
            }
        }
    });
}

void yomi_litho_eval_volume(
    int nx, int ny, int nz,
    double x0_m, double y0_m, double z0_m, double step_m,
    const double* params_13,
    const double* faults_flat, int n_faults,
    const double* intrusions_flat, int n_intrusions,
    float* hardness_3d_out,
    float* joint_dmg_3d_out
) {
    LithologyVolume vol = build_litho(params_13, faults_flat, n_faults, intrusions_flat, n_intrusions);
    parallel_for(nx, [&](int ix0, int ix1, int) {
        for (int ix = ix0; ix < ix1; ++ix) {
            double wx = x0_m + double(ix) * step_m;
            for (int iy = 0; iy < ny; ++iy) {
                double wz_up = y0_m + double(iy) * step_m;
                for (int iz = 0; iz < nz; ++iz) {
                    double wy_north = z0_m + double(iz) * step_m;
                    LithologySample s = vol.eval(wx, wy_north, wz_up);
                    size_t idx = (size_t(ix) * size_t(ny) + size_t(iy)) * size_t(nz) + size_t(iz);
                    if (hardness_3d_out) hardness_3d_out[idx] = float(s.hardness);
                    if (joint_dmg_3d_out) joint_dmg_3d_out[idx] = float(s.joint_damage);
                }
            }
        }
    }, 4);
}

void yomi_sgt_run(
    double* h_bed, double* h_sed,
    const double* hardness_opt,
    const double* precip_opt,
    const double* root_coh_opt,
    double* flow_accum_out,
    int H, int W, double dx_m,
    const double* params_18,
    uint64_t seed
) {
    SGTParams p;
    p.seed = seed;
    if (params_18) {
        p.n_particles = int(params_18[0]);
        p.max_steps = int(params_18[1]);
        p.dt = params_18[2];
        p.inertia = params_18[3];
        p.gravity = params_18[4];
        p.drag = params_18[5];
        p.evap = params_18[6];
        p.k_capacity = params_18[7];
        p.k_erode_sed = params_18[8];
        p.k_erode_bed = params_18[9];
        p.k_deposit = params_18[10];
        p.meander_bias = params_18[11];
        p.sea_level = params_18[12];
        p.delta_decel = params_18[13];
        p.talus_iters = int(params_18[14]);
        p.rock_crit_tan = params_18[15];
        p.sed_repose_tan = params_18[16];
        p.root_slope_bonus = params_18[17];
    }
    run_sgt_transport_and_mass_wasting(h_bed, h_sed, hardness_opt, precip_opt, root_coh_opt, flow_accum_out, H, W, dx_m, p);
}

void yomi_spl_run(
    double* h_bed,
    double* h_sed_opt,
    const double* uplift_opt,
    const double* hardness_opt,
    const double* precip_opt,
    double* area_out,
    int H, int W, double dx_m,
    const double* params_10
) {
    SPLParams p;
    if (params_10) {
        p.steps = int(params_10[0]);
        p.dt_yr = params_10[1];
        p.k_erode = params_10[2];
        p.m_area = params_10[3];
        p.uplift_rate = params_10[4];
        p.sea_level = params_10[5];
        p.talus_tan = params_10[6];
        p.talus_substeps = int(params_10[7]);
        p.max_elev_m = params_10[8];
        p.uplift_fade_border = int(params_10[9]);
    }
    run_braun_willett_spl(h_bed, h_sed_opt, uplift_opt, hardness_opt, precip_opt, area_out, H, W, dx_m, p);
}

void yomi_glacial_run(
    double* h_bed, double* h_moraine, double* h_ice,
    const double* hardness_opt, const double* mask_opt,
    int H, int W, double dx_m,
    const double* params_13
) {
    GlacialParams p;
    if (params_13) {
        p.steps = int(params_13[0]);
        p.dt_yr = params_13[1];
        p.ela_m = params_13[2];
        p.accum_max = params_13[3];
        p.ablation_grad = params_13[4];
        p.glen_A = params_13[5];
        p.slide_B = params_13[6];
        p.k_quarry = params_13[7];
        p.k_frost = params_13[8];
        p.moraine_ratio = params_13[9];
        p.sea_level = params_13[10];
        p.calving_rate = params_13[11];
        p.sun_south_bias = params_13[12];
    }
    run_glacial_ice_dynamics(h_bed, h_moraine, h_ice, hardness_opt, mask_opt, H, W, dx_m, p);
}

void yomi_coastal_run(
    double* h_bed, double* h_sand, double* wave_power_out,
    const double* hardness_opt,
    int H, int W, double dx_m,
    const double* params_9,
    uint64_t seed
) {
    CoastalParams p;
    p.seed = seed;
    if (params_9) {
        p.n_rays = int(params_9[0]);
        p.morph_steps = int(params_9[1]);
        p.sea_level = params_9[2];
        p.wave_dir_rad = params_9[3];
        p.wave_spread_rad = params_9[4];
        p.k_cliff = params_9[5];
        p.platform_depth_m = params_9[6];
        p.k_longshore = params_9[7];
        p.beach_slope_tan = params_9[8];
    }
    run_coastal_wave_mechanics(h_bed, h_sand, wave_power_out, hardness_opt, H, W, dx_m, p);
}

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
) {
    StressWeatheringParams p;
    p.seed = seed;
    if (params_20) {
        p.n_steps = int(params_20[0]);
        p.stress_every = int(params_20[1]);
        p.wos_every = int(params_20[2]);
        p.redistance_every = int(params_20[3]);
        p.fem_downsample = int(params_20[4]);
        p.fem_cg_init = int(params_20[5]);
        p.fem_cg_warm = int(params_20[6]);
        p.poisson = params_20[7];
        p.rho_g = params_20[8];
        p.sigma_lock_pa = params_20[9];
        p.lock_power = params_20[10];
        p.sigma_tens_pa = params_20[11];
        p.dt_step = params_20[12];
        p.bed_contrast = params_20[13];
        p.sap_y_world = params_20[14];
        p.sap_band_m = params_20[15];
        p.sap_boost = params_20[16];
        p.curv_smooth = params_20[17];
        p.border_fade_m = params_20[18];
        p.wos_walks = int(params_20[19]);
    }
    run_stress_coupled_weathering(phi_io, hardness_3d, stress_out, wos_out, nx, ny, nz, x0_world, y0_world, z0_world, step_m, p);
}

void yomi_aeolian_run(
    double* h_bed, double* h_sand,
    const double* hardness_opt, const double* mask_opt,
    int H, int W, double dx_m,
    const double* params_12
) {
    AeolianParams p;
    if (params_12) {
        p.steps = int(params_12[0]);
        p.wind_dir_rad = params_12[1];
        p.wind_speed = params_12[2];
        p.bimodal_star = int(params_12[3]);
        p.saltation_hop_cells = params_12[4];
        p.q_salt = params_12[5];
        p.q_rept = params_12[6];
        p.shadow_tan = params_12[7];
        p.sand_repose_tan = params_12[8];
        p.k_yardang = params_12[9];
        p.avalanche_substeps = int(params_12[10]);
        p.periodic_bc = int(params_12[11]);
    }
    run_aeolian_dunes_and_yardangs(h_bed, h_sand, hardness_opt, mask_opt, H, W, dx_m, p);
}

void yomi_magma_caldera(
    double* h_bed, int H, int W, double ox_m, double oy_m, double dx_m,
    const double* caldera_10, uint64_t seed
) {
    CalderaSpec c{};
    c.seed = seed;
    if (caldera_10) {
        c.cx = caldera_10[0];
        c.cy = caldera_10[1];
        c.rx = caldera_10[2];
        c.ry = caldera_10[3];
        c.angle_rad = caldera_10[4];
        c.drop_m = caldera_10[5];
        c.rim_uplift_m = caldera_10[6];
        c.trapdoor_tilt = caldera_10[7];
        c.resurgent_m = caldera_10[8];
        c.n_benches = int(caldera_10[9]);
    }
    apply_ring_fault_caldera(h_bed, H, W, ox_m, oy_m, dx_m, c);
}

void yomi_magma_neck_dikes(
    double* h_bed, double* hardness_opt, int H, int W, double ox_m, double oy_m, double dx_m,
    const double* neck_9, uint64_t seed
) {
    VolcanicNeckSpec v{};
    v.seed = seed;
    if (neck_9) {
        v.cx = neck_9[0];
        v.cy = neck_9[1];
        v.neck_radius_m = neck_9[2];
        v.neck_height_m = neck_9[3];
        v.n_dikes = int(neck_9[4]);
        v.dike_len_m = neck_9[5];
        v.dike_width_m = neck_9[6];
        v.dike_height_m = neck_9[7];
        v.base_angle_rad = neck_9[8];
    }
    apply_exhumed_volcanic_neck_and_dikes(h_bed, hardness_opt, H, W, ox_m, oy_m, dx_m, v);
}

void yomi_magma_columnar_basalt_3d(
    int nx, int ny, int nz,
    double x0_m, double y0_m, double z0_m, double step_m,
    double col_dia_m, double amp_m, uint64_t seed,
    float* delta_out
) {
    parallel_for(nx, [&](int ix0, int ix1, int) {
        for (int ix = ix0; ix < ix1; ++ix) {
            double wx = x0_m + double(ix) * step_m;
            for (int iy = 0; iy < ny; ++iy) {
                double wz_up = y0_m + double(iy) * step_m;
                for (int iz = 0; iz < nz; ++iz) {
                    double wy_north = z0_m + double(iz) * step_m;
                    size_t idx = (size_t(ix) * size_t(ny) + size_t(iy)) * size_t(nz) + size_t(iz);
                    delta_out[idx] = float(columnar_basalt_sdf_delta(wx, wy_north, wz_up, col_dia_m, amp_m, seed));
                }
            }
        }
    }, 4);
}

void yomi_biogeomorph_run(
    double* h_bed, double* h_reg,
    double* precip_out, double* biomass_out, double* root_cohesion_out,
    const double* hardness_opt, const double* flow_opt,
    int H, int W, double dx_m,
    const double* params_12
) {
    BiogeomorphParams p;
    if (params_12) {
        p.steps = int(params_12[0]);
        p.wind_dir_rad = params_12[1];
        p.sea_level = params_12[2];
        p.base_precip = params_12[3];
        p.orog_lift_gain = params_12[4];
        p.rain_shadow_decay = params_12[5];
        p.treeline_m = params_12[6];
        p.p0_weather = params_12[7];
        p.h_star_m = params_12[8];
        p.creep_coeff = params_12[9];
        p.peat_rate = params_12[10];
        p.max_regolith_m = params_12[11];
    }
    run_biogeomorphology(h_bed, h_reg, precip_out, biomass_out, root_cohesion_out, hardness_opt, flow_opt, H, W, dx_m, p);
}

void yomi_wos_solve_volume(
    const float* phi, float* out_u,
    int nx, int ny, int nz,
    double step_m, double y0_world, double narrow_band_m,
    const double* params_7, uint64_t seed
) {
    WoSParams p;
    p.seed = seed;
    if (params_7) {
        p.mode = int(params_7[0]);
        p.n_walks = int(params_7[1]);
        p.max_steps = int(params_7[2]);
        p.eps_hit = params_7[3];
        p.sigma = params_7[4];
        p.wet_y_world = params_7[5];
        p.wet_band_m = params_7[6];
    }
    solve_wos_sdf_volume(phi, out_u, nx, ny, nz, step_m, y0_world, narrow_band_m, p);
}

void yomi_cliff_bench_run(
    double* h_bed, double* h_deb, double* h_blk,
    const double* uplift_opt, const double* inflow_area_opt, const double* precip_opt,
    double* area_out, double* unit_id_out,
    int H, int W,
    double ox_m, double oy_m, double dx_m,
    const double* units_flat, int n_units,
    const double* params_23,
    uint64_t seed
) {
    std::vector<StratUnit> units;
    if (units_flat && n_units > 0) {
        units.reserve(size_t(n_units));
        for (int i = 0; i < n_units; ++i) {
            const double* u = units_flat + size_t(i) * 9;
            units.push_back(StratUnit{u[0], u[1], u[2], int(std::round(u[3])), u[4], u[5], u[6], u[7], u[8]});
        }
    }
    CliffBenchParams p;
    p.seed = seed;
    if (params_23) {
        p.steps = int(std::round(params_23[0]));
        p.dt_yr = params_23[1];
        p.m_area = params_23[2];
        p.g_dep = params_23[3];
        p.k_sed_mult = params_23[4];
        p.h_star_m = params_23[5];
        p.w_boulder_rate = params_23[6];
        p.d_creep = params_23[7];
        p.sc_debris = params_23[8];
        p.sc_boulder = params_23[9];
        p.undercut_thresh_m = params_23[10];
        p.debris_buttress_m = params_23[11];
        p.cliff_retreat_k = params_23[12];
        p.joint_erode_boost = params_23[13];
        p.sea_level = params_23[14];
        p.dip_x = params_23[15];
        p.dip_y = params_23[16];
        p.fold_amp_m = params_23[17];
        p.fold_wl_m = params_23[18];
        p.fold_az_rad = params_23[19];
        p.joint_az_rad = params_23[20];
        p.creep_substeps = int(std::round(params_23[21]));
        p.fix_border = int(std::round(params_23[22]));
    }
    run_cliff_bench_evolution(
        h_bed, h_deb, h_blk, uplift_opt, inflow_area_opt, precip_opt, area_out, unit_id_out,
        H, W, ox_m, oy_m, dx_m, units.data(), int(units.size()), p
    );
}

}  // extern "C"
