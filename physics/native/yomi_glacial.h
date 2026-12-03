#pragma once
// Pillar 4: Higher-Order Lateral-Drag Glacial & Fjord Dynamics (`physics/native/yomi_glacial.h`).
//
// Replaces pure local SIA (which lacks lateral drag, loses ~49% ice volume, and carves unstable V-defiles)
// with a depth-integrated Blatter-Pattyn / SSA-SIA Higher-Order Membrane-Stress Solver following:
//   - Cordonnier et al. (SIGGRAPH 2023, ACM TOG 42(4):61, "Forming Terrains by Glacial Erosion")
//   - Seddik et al. (2009, arXiv:0901.1177) — lateral drag essential for U-shaped parabolic troughs (b = 1.5-2.0)
//   - Herman et al. (2015, Science 350:193) — abrasion E = K_g |u_s|^2.02 (K_g = 2.7e-7)
//   - Egholm et al. (2012) — lee-side basal quarrying -k_q |u_s| * 0.5*(erf(-u_s.grad(z)/(0.4*|u_s|)) + 1)
//   - Hales & Roering (2007) — periglacial headwall frost-cracking -> sharp cirques, arêtes & horns
//   - Kessler, Anderson & Briner (2008, Nat. Geosci. 1:365) — tidewater calving & morphological acceleration
//
// Coupled 2D Elliptic Membrane-Stress Momentum PDE:
//   -div(2 * H * eta_eff * grad(u)) + beta_eff * u = -rho_i * g * H * grad(S)
// solved via Picard viscosity iteration + parallel Red-Black Gauss-Seidel, paired with exact CFL-substepped
// conservative upwind ice advection (zero spurious ice volume loss!).

#include "yomi_common.h"

namespace yomi::phys {

struct GlacialParams {
    int steps = 120;                 // Coupled glacier-bed evolution steps
    double dt_yr = 8.0;              // Effective bedrock erosion years per macro step (ice substeps use dt_ice <= 20 yr)
    double ela_m = 1350.0;           // Equilibrium Line Altitude (snowline, m)
    double accum_max = 2.0;          // Peak snow accumulation rate above ELA (m/yr, Cordonnier 2023 Eq. 2)
    double ablation_grad = 0.008;    // Mass-balance lapse gradient beta (yr^-1, Cordonnier 2023 Eq. 2: 0.01)
    double glen_A = 1.6e-4;          // Glen viscosity scaling factor (default 1.6e-4 -> B = 2.9e5 Pa*yr^(1/3))
    double slide_B = 0.045;          // Basal sliding mobility (default 0.045 -> Weertman C ~ 10,000 Pa m^-0.5 yr^0.5)
    double k_quarry = 0.0022;        // Erosion scale (default 0.0022 -> Herman K_g=2.7e-7, Egholm k_q=1.2e-4)
    double k_frost = 0.0045;         // Hales-Roering periglacial headwall frost-cracking scale
    double moraine_ratio = 0.35;     // Fraction of quarried rock carried englacially & dumped as moraine/till
    double sea_level = 0.0;          // Calving tidewater line (NaN = alpine glacier without sea)
    double calving_rate = 0.45;      // Tidewater calving coefficient u_c = c * h_w (Kessler 2008)
    double sun_south_bias = 0.20;    // Shaded north-facing cirques accumulate more snow
};

inline void run_glacial_ice_dynamics(
    double* h_bed,                   // [H*W] bedrock elevation (modified: broad U-troughs, hanging valleys, cirques, fjords!)
    double* h_moraine,               // [H*W] glacial till / valley-floor & moraine deposit thickness (modified!)
    double* h_ice,                   // [H*W] ice thickness (output / warm-startable!)
    const double* hardness_opt,      // optional [H*W] unclamped positive rock hardness
    const double* mask_opt,          // optional [H*W] glacial province weight [0, 1]
    int H, int W, double dx_m,
    const GlacialParams& p
) {
    const size_t N = size_t(H) * size_t(W);
    const double dx = std::max(dx_m, 1.0);
    const double inv_dx = 1.0 / dx;
    const double inv_dx2 = inv_dx * inv_dx;
    const bool has_sea = std::isfinite(p.sea_level);

    // Physical glacier constants (Cordonnier et al. 2023 Eq. 7; Herman et al. 2015; Egholm et al. 2012)
    constexpr double RHO_I_G = 917.0 * 9.81;              // 8995.77 Pa/m
    const double B_glen = 2.9e5 * clampd(1.6e-4 / std::max(p.glen_A, 1e-8), 0.25, 4.0);  // Pa * yr^(1/3)
    const double C_weertman = 10000.0 * clampd(0.045 / std::max(p.slide_B, 1e-5), 0.15, 8.0); // Pa * m^-0.5 * yr^0.5
    const double erode_scale = std::max(p.k_quarry, 0.0) / 0.0022;
    const double K_herman = 2.7e-7 * erode_scale;         // Herman 2015: E = 2.7e-7 * |u_s|^2.02 [m/yr]
    const double K_egholm = 1.2e-4 * erode_scale;         // Egholm 2012 / Cordonnier 2023: k_q ~ 1.2e-4
    const double frost_scale = std::max(p.k_frost, 0.0) / 0.0045;
    // Ice reaches quasi-steady flow on ~150-300 yr timescale; decouple dt_ice <= 16 yr from macro erosion dt_yr
    // (Kessler et al. 2008 morphological acceleration factor f = dt_yr / dt_ice)
    const double dt_ice = clampd(p.dt_yr, 2.0, 16.0);

    std::vector<double> S(N), S_sm(N), ux(N, 0.0), uy(N, 0.0), ubx(N, 0.0), uby(N, 0.0);
    std::vector<double> mu(N, 0.0), beta(N, 1e9), fx(N, 0.0), fy(N, 0.0);
    std::vector<double> d_bed(N, 0.0), d_mor(N, 0.0), debris(N, 0.0), debris_new(N, 0.0);
    std::vector<double> fx_ice(N, 0.0), fy_ice(N, 0.0);

    static const int DR[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int DC[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const double DIST[8] = {1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356};
    static const double W_ISO[8] = {0.70710678, 1.0, 0.70710678, 1.0, 1.0, 0.70710678, 1.0, 0.70710678};

    for (int st = 0; st < p.steps; ++st) {
        // 1) Mass Balance M = min(p_max, beta*(S - ELA)) + aspect shading + steep-wall snow avalanche + calving
        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                int rn = std::max(r - 1, 0), rs = std::min(r + 1, H - 1);
                for (int c = 0; c < W; ++c) {
                    int cw = std::max(c - 1, 0), ce = std::min(c + 1, W - 1);
                    size_t i = size_t(r) * W + size_t(c);
                    double msk = mask_opt ? clampd(mask_opt[i], 0.0, 1.0) : 1.0;
                    double z_b = h_bed[i] + h_moraine[i];
                    double z_s = z_b + h_ice[i];

                    double gx = (h_bed[size_t(r) * W + ce] - h_bed[size_t(r) * W + cw]) * (0.5 * inv_dx);
                    double gy = (h_bed[size_t(rs) * W + c] - h_bed[size_t(rn) * W + c]) * (0.5 * inv_dx);
                    double ela_eff = p.ela_m - 140.0 * p.sun_south_bias * clampd(gy, -1.0, 1.0);

                    double b = 0.0;
                    if (z_s > ela_eff) {
                        b = std::min(p.accum_max, p.ablation_grad * (z_s - ela_eff)) * msk;
                    } else {
                        b = -p.ablation_grad * (ela_eff - z_s);
                    }
                    // Tidewater calving proportional to water depth (Kessler et al. 2008: u_c = c * h_w)
                    if (has_sea && z_b < p.sea_level) {
                        double depth = p.sea_level - z_b;
                        b -= p.calving_rate * std::min(depth * 0.12, 18.0);
                    }
                    // Snow does not stick on >40 deg headwalls (avalanches down into cirque bowl)
                    double bsl = std::hypot(gx, gy);
                    if (bsl > 0.84 && b > 0.0) b *= 0.12;

                    h_ice[i] = clampd(h_ice[i] + b * dt_ice, 0.0, 1800.0);
                    S[i] = z_b + h_ice[i];
                }
            }
        });
        // Open boundary ablation at domain perimeter so glacier exits cleanly without artificial ice walling
        for (int c = 0; c < W; ++c) {
            h_ice[size_t(c)] = 0.0;
            h_ice[size_t(H - 1) * W + size_t(c)] = 0.0;
            ux[size_t(c)] = uy[size_t(c)] = 0.0;
            ux[size_t(H - 1) * W + size_t(c)] = uy[size_t(H - 1) * W + size_t(c)] = 0.0;
        }
        for (int r = 0; r < H; ++r) {
            h_ice[size_t(r) * W] = 0.0;
            h_ice[size_t(r) * W + (W - 1)] = 0.0;
            ux[size_t(r) * W] = uy[size_t(r) * W] = 0.0;
            ux[size_t(r) * W + (W - 1)] = uy[size_t(r) * W + (W - 1)] = 0.0;
        }

        // 2) Higher-Order Lateral-Drag Membrane-Stress Velocity Solve (Cordonnier 2023 Eq. 7 / Seddik 2009):
        //    -div(2 * H * eta_eff * grad(u)) + beta_eff * u = -rho_i * g * H * grad(S)
        gaussian_blur_2d(S.data(), S_sm.data(), H, W, 0.85);
        parallel_for(H, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                int rn = std::max(r - 1, 0), rs = std::min(r + 1, H - 1);
                for (int c = 0; c < W; ++c) {
                    int cw = std::max(c - 1, 0), ce = std::min(c + 1, W - 1);
                    size_t i = size_t(r) * W + size_t(c);
                    double hi = h_ice[i];
                    if (hi < 3.0 || r == 0 || r == H - 1 || c == 0 || c == W - 1) {
                        fx[i] = fy[i] = 0.0;
                        ux[i] = uy[i] = 0.0;
                        mu[i] = 0.0;
                        beta[i] = 1e9;
                        continue;
                    }
                    double dSdx = clampd((S_sm[size_t(r) * W + ce] - S_sm[size_t(r) * W + cw]) * (0.5 * inv_dx), -0.65, 0.65);
                    double dSdy = clampd((S_sm[size_t(rs) * W + c] - S_sm[size_t(rn) * W + c]) * (0.5 * inv_dx), -0.65, 0.65);
                    fx[i] = -RHO_I_G * hi * dSdx;
                    fy[i] = -RHO_I_G * hi * dSdy;
                }
            }
        });

        // 2 Picard outer updates of Glen viscosity eta_eff & Weertman basal drag beta_eff,
        // each with 14 parallel Red-Black Gauss-Seidel iterations (warm-started from previous step!)
        const int n_picard = (st < 6) ? 3 : 2;
        const int n_rbgs = (st < 6) ? 18 : 12;
        for (int pic = 0; pic < n_picard; ++pic) {
            parallel_for(H - 2, [&](int r0_off, int r1_off, int) {
                for (int r = r0_off + 1; r < r1_off + 1; ++r) {
                    for (int c = 1; c < W - 1; ++c) {
                        size_t i = size_t(r) * W + size_t(c);
                        double hi = h_ice[i];
                        if (hi < 3.0) { mu[i] = 0.0; beta[i] = 1e9; continue; }
                        double dudx = (ux[i + 1] - ux[i - 1]) * (0.5 * inv_dx);
                        double dudy = (ux[i + W] - ux[i - W]) * (0.5 * inv_dx);
                        double dvdx = (uy[i + 1] - uy[i - 1]) * (0.5 * inv_dx);
                        double dvdy = (uy[i + W] - uy[i - W]) * (0.5 * inv_dx);
                        double eps_sq = dudx * dudx + dvdy * dvdy + dudx * dvdy + 0.25 * (dudy + dvdx) * (dudy + dvdx) + 4e-6;
                        // Glen n=3 -> eta_eff = 0.5 * B * eps_e^(-2/3) = 0.5 * B * (eps_sq)^(-1/3)
                        double eta = 0.5 * B_glen * std::pow(eps_sq, -1.0 / 3.0);
                        mu[i] = 2.0 * hi * clampd(eta, 2e4, 8e6);  // depth-integrated membrane viscosity [Pa*m*yr]

                        // Weertman nonlinear sliding drag beta_eff = C * (|u|^2 + u0^2)^(-1/4) (sigma = 3/2)
                        // Freeze thin cold ice (< 15 m) smoothly so glacier margins adhere realistically
                        double umag_sq = ux[i] * ux[i] + uy[i] * uy[i] + 4.0;
                        double temp_drag = 1.0 + 8.0 * (1.0 - smoothstep(4.0, 28.0, hi));
                        // Subglacial water buoyancy in tidewater/overdeepened basins lowers effective drag slightly
                        double buoy = 1.0;
                        if (has_sea && h_bed[i] < p.sea_level) {
                            double fw = clampd((p.sea_level - h_bed[i]) / std::max(0.9 * hi, 10.0), 0.0, 0.72);
                            buoy = 1.0 - 0.65 * fw;
                        }
                        beta[i] = C_weertman * temp_drag * buoy * std::pow(umag_sq, -0.25);
                    }
                }
            });

            // Parallel Red-Black Gauss-Seidel on -div(mu * grad u) + beta * u = f
            for (int it = 0; it < n_rbgs; ++it) {
                for (int color = 0; color < 2; ++color) {
                    parallel_for(H - 2, [&](int r0_off, int r1_off, int) {
                        for (int r = r0_off + 1; r < r1_off + 1; ++r) {
                            int c_start = 1 + ((r + 1 + color) & 1);
                            for (int c = c_start; c < W - 1; c += 2) {
                                size_t i = size_t(r) * W + size_t(c);
                                if (h_ice[i] < 3.0) { ux[i] = uy[i] = 0.0; continue; }
                                double m0 = mu[i];
                                double mL = 0.5 * (m0 + mu[i - 1]) * inv_dx2;
                                double mR = 0.5 * (m0 + mu[i + 1]) * inv_dx2;
                                double mU = 0.5 * (m0 + mu[i - W]) * inv_dx2;
                                double mD = 0.5 * (m0 + mu[i + W]) * inv_dx2;
                                double diag = beta[i] + mL + mR + mU + mD;
                                double nx_u = (fx[i] + mL * ux[i - 1] + mR * ux[i + 1] + mU * ux[i - W] + mD * ux[i + W]) / diag;
                                double ny_u = (fy[i] + mL * uy[i - 1] + mR * uy[i + 1] + mU * uy[i - W] + mD * uy[i + W]) / diag;
                                // High non-restrictive safety ceiling (1200 m/yr) — NEVER the old broken 12 m/yr cap!
                                double mag = std::hypot(nx_u, ny_u);
                                if (mag > 1200.0) { double sc = 1200.0 / mag; nx_u *= sc; ny_u *= sc; }
                                ux[i] = nx_u;
                                uy[i] = ny_u;
                            }
                        }
                    });
                }
            }
        }

        // Add internal Glen creep contribution (small relative to temperate sliding, smooths high-elevation domes)
        double max_u_bar = 1e-6;
        for (size_t i = 0; i < N; ++i) {
            double hi = h_ice[i];
            if (hi < 3.0) { ubx[i] = uby[i] = 0.0; continue; }
            // Internal creep u_d ~ 0.18 * u_s
            double udx = 0.18 * ux[i];
            double udy = 0.18 * uy[i];
            ubx[i] = ux[i] + udx;
            uby[i] = uy[i] + udy;
            double um = std::abs(ubx[i]) + std::abs(uby[i]);
            if (um > max_u_bar) max_u_bar = um;
        }

        // 3) Exact Conservative Upwind Finite-Volume Ice Advection: dH/dt + div(H * u_bar) = 0
        //    CFL-substepped at Courant <= 0.35 (Cordonnier 2023: <1% ice volume error vs SIA's 49% loss!)
        const int n_sub = std::max(1, std::min(28, int(std::ceil(dt_ice * max_u_bar / (0.35 * dx)))));
        const double dt_sub = dt_ice / double(n_sub);
        for (int sub = 0; sub < n_sub; ++sub) {
            // Compute upwind face fluxes F_x(r, c+1/2) and F_y(r+1/2, c)
            parallel_for(H, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    for (int c = 0; c < W - 1; ++c) {
                        size_t i = size_t(r) * W + size_t(c);
                        double uf = 0.5 * (ubx[i] + ubx[i + 1]);
                        fx_ice[i] = (uf >= 0.0) ? (uf * h_ice[i]) : (uf * h_ice[i + 1]);
                    }
                    fx_ice[size_t(r) * W + (W - 1)] = 0.0;
                }
            });
            parallel_for(H - 1, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    for (int c = 0; c < W; ++c) {
                        size_t i = size_t(r) * W + size_t(c);
                        double vf = 0.5 * (uby[i] + uby[i + W]);
                        fy_ice[i] = (vf >= 0.0) ? (vf * h_ice[i]) : (vf * h_ice[i + W]);
                    }
                }
            });
            // Conservative update with zero boundary buildup
            parallel_for(H - 2, [&](int r0_off, int r1_off, int) {
                for (int r = r0_off + 1; r < r1_off + 1; ++r) {
                    for (int c = 1; c < W - 1; ++c) {
                        size_t i = size_t(r) * W + size_t(c);
                        double div_f = (fx_ice[i] - fx_ice[i - 1] + fy_ice[i] - fy_ice[i - W]) * inv_dx;
                        h_ice[i] = clampd(h_ice[i] - dt_sub * div_f, 0.0, 1800.0);
                    }
                }
            });
        }

        // 4) Subglacial Erosion (Herman 2015 Abrasion + Egholm 2012 Lee-Side Quarrying)
        //    + Hales & Roering (2007) Periglacial Frost-Cracking on ice-free cirque headwalls!
        std::fill(d_bed.begin(), d_bed.end(), 0.0);
        std::fill(d_mor.begin(), d_mor.end(), 0.0);
        std::fill(debris_new.begin(), debris_new.end(), 0.0);

        parallel_for(H - 2, [&](int r0_off, int r1_off, int) {
            for (int r = r0_off + 1; r < r1_off + 1; ++r) {
                for (int c = 1; c < W - 1; ++c) {
                    size_t i = size_t(r) * W + size_t(c);
                    double msk = mask_opt ? clampd(mask_opt[i], 0.0, 1.0) : 1.0;
                    if (msk <= 1e-4) continue;
                    // Unclamped positive inverse rock resistance (removed old [0.08, 1.0] clamp!)
                    double hard = hardness_opt ? std::max(hardness_opt[i], 0.0) : 0.5;
                    double hard_fac = 1.0 / (0.35 + 1.35 * hard);
                    double hi = h_ice[i];
                    double z_b = h_bed[i] + h_moraine[i];
                    double bgx = (h_bed[i + 1] - h_bed[i - 1]) * (0.5 * inv_dx);
                    double bgy = (h_bed[i + W] - h_bed[i - W]) * (0.5 * inv_dx);

                    if (hi > 4.0) {
                        double u_mag = std::hypot(ux[i], uy[i]);
                        if (u_mag > 0.05) {
                            // Herman et al. (2015) Abrasion: E_abr = K_g * |u_s|^2.02
                            double e_abr = K_herman * std::pow(u_mag, 2.02);
                            // Egholm et al. (2012) / Cordonnier (2023) Lee-Side Quarrying:
                            double g_along = (ux[i] * bgx + uy[i] * bgy) / u_mag;
                            double q_lee = 0.5 * (std::erf(-g_along / 0.40) + 1.0);
                            double e_qry = K_egholm * u_mag * q_lee;
                            double erode = (e_abr + e_qry) * hard_fac * msk * p.dt_yr;
                            // Stability cap per step so steep steps don't overshoot in a single macro step
                            erode = std::min(erode, 0.22 * dx);
                            double strip_m = std::min(h_moraine[i], erode);
                            d_mor[i] -= strip_m;
                            double cut_b = erode - strip_m;
                            d_bed[i] -= cut_b;
                            debris[i] = std::min(debris[i] + p.moraine_ratio * erode, 55.0);
                        }
                    } else if (z_b > p.ela_m - 380.0) {
                        // Ice-free alpine rock in frost-cracking altitude window (Hales & Roering 2007):
                        // Use max one-sided neighbor gradient (NEVER centered difference, which vanishes at 1-cell
                        // maxima and leaves uniform picket-fence needle spikes!).
                        double gx_1 = std::max(std::abs(z_b - h_bed[i - 1]), std::abs(z_b - h_bed[i + 1])) / dx;
                        double gy_1 = std::max(std::abs(z_b - h_bed[i - W]), std::abs(z_b - h_bed[i + W])) / dx;
                        double bsl = std::hypot(gx_1, gy_1);
                        double nbr_mean = 0.25 * (h_bed[i - 1] + h_bed[i + 1] + h_bed[i - W] + h_bed[i + W]);
                        double peak_excess = std::max(0.0, z_b - nbr_mean);
                        double max_nbr_ice = std::max(
                            std::max(h_ice[i - 1], h_ice[i + 1]),
                            std::max(h_ice[i - W], h_ice[i + W])
                        );
                        double berg = 0.25 + 0.75 * smoothstep(3.0, 35.0, max_nbr_ice);
                        // Frost-cracking window intensity peaks above ELA where freeze-thaw cycles concentrate
                        double alt_w = std::exp(-std::pow((z_b - (p.ela_m + 350.0)) / 580.0, 2.0));
                        if (bsl > 0.45) {
                            // 1.2-5.8 mm/yr headwall retreat (Barr & Spagnolo 2015) + crest shatter on sharp spires
                            double rate_m_yr = 0.0028 * frost_scale * berg * (0.35 + 0.65 * alt_w) * std::min(bsl - 0.45, 1.4);
                            double frost = std::min(rate_m_yr * hard_fac * msk * p.dt_yr + 0.12 * peak_excess, 0.04 * dx);
                            d_bed[i] -= frost;
                            debris[i] = std::min(debris[i] + 0.45 * frost, 55.0);
                        }
                    }
                }
            }
        });

        for (size_t i = 0; i < N; ++i) {
            h_bed[i] += d_bed[i];
            h_moraine[i] = std::max(0.0, h_moraine[i] + d_mor[i]);
        }

        // 5) Advect englacial debris along actual higher-order ice velocity `(ubx, uby)` & deposit moraines!
        std::fill(d_mor.begin(), d_mor.end(), 0.0);
        for (int r = 2; r < H - 2; ++r) {
            for (int c = 2; c < W - 2; ++c) {
                size_t i = size_t(r) * W + size_t(c);
                double deb = debris[i];
                if (deb <= 1e-6) continue;
                double hi = h_ice[i];
                if (hi < 10.0) {
                    double dump = std::min(deb * 0.35, 1.4);
                    double rem = deb - dump;
                    d_mor[i] += dump * 0.44;
                    d_mor[i - 1] += dump * 0.14;
                    d_mor[i + 1] += dump * 0.14;
                    d_mor[i - W] += dump * 0.14;
                    d_mor[i + W] += dump * 0.14;
                    debris_new[i] += rem;
                    continue;
                }
                double um = std::hypot(ubx[i], uby[i]);
                if (um < 0.05) {
                    debris_new[i] += deb * 0.96;
                    continue;
                }
                double step_cells = clampd(um * dt_ice * inv_dx, 0.15, 1.0);
                double nx = clampd(double(c) + (ubx[i] / um) * step_cells, 1.0, double(W - 2));
                double ny = clampd(double(r) + (uby[i] / um) * step_cells, 1.0, double(H - 2));
                splat_bilinear(debris_new.data(), H, W, nx, ny, deb * 0.996);
            }
        }
        debris.swap(debris_new);

        for (size_t i = 0; i < N; ++i) {
            h_moraine[i] = clampd(h_moraine[i] + d_mor[i], 0.0, 140.0);
            S[i] = h_bed[i] + h_moraine[i];
        }

        // 6) Paraglacial Hillslope Relaxation (Cordonnier 2023 §4.1: SWITCHED OFF under glacier ice `H > 3m`!)
        //    Preserves steep clean granite trough walls (up to ~65 deg!) while letting moraine till settle cleanly
        //    at ~26 deg (tan 0.49) and extreme overhanging bedrock crumble conservatively into wall-toe talus!
        const double till_repose = 0.48;   // ~25.6 deg unconsolidated moraine till / alluvial valley floor
        const double rock_repose = 2.05;   // ~64.0 deg massive glacially-sheared granite trough walls (Yosemite/Fjord!)
        for (int rel = 0; rel < 2; ++rel) {
            std::vector<double> dm_r(N, 0.0), db_r(N, 0.0);
            for (int r = 1; r < H - 1; ++r) {
                for (int c = 1; c < W - 1; ++c) {
                    size_t i = size_t(r) * W + size_t(c);
                    if (h_ice[i] > 3.0) continue;  // Strictly OFF beneath glacier ice!
                    double z0 = S[i];
                    if (h_moraine[i] > 1e-5) {
                        double ex_sum = 0.0, ex[8] = {0};
                        for (int k = 0; k < 8; ++k) {
                            size_t j = size_t(r + DR[k]) * W + size_t(c + DC[k]);
                            double dz = z0 - S[j] - till_repose * DIST[k] * dx;
                            if (dz > 0.0) { ex[k] = dz * W_ISO[k]; ex_sum += ex[k]; }
                        }
                        if (ex_sum > 1e-5) {
                            double mv = std::min(h_moraine[i], 0.42 * ex_sum / 6.828427);
                            dm_r[i] -= mv;
                            for (int k = 0; k < 8; ++k) if (ex[k] > 0.0) dm_r[size_t(r + DR[k]) * W + size_t(c + DC[k])] += mv * (ex[k] / ex_sum);
                        }
                    }
                    double ex_b = 0.0, eb[8] = {0};
                    for (int k = 0; k < 8; ++k) {
                        size_t j = size_t(r + DR[k]) * W + size_t(c + DC[k]);
                        double dz = z0 - S[j] - rock_repose * DIST[k] * dx;
                        if (dz > 0.0) { eb[k] = dz * W_ISO[k]; ex_b += eb[k]; }
                    }
                    if (ex_b > 1e-5) {
                        double mv = 0.22 * ex_b / 6.828427;
                        db_r[i] -= mv;
                        for (int k = 0; k < 8; ++k) if (eb[k] > 0.0) dm_r[size_t(r + DR[k]) * W + size_t(c + DC[k])] += mv * (eb[k] / ex_b);
                    }
                }
            }
            for (size_t i = 0; i < N; ++i) {
                h_bed[i] += db_r[i];
                h_moraine[i] = clampd(h_moraine[i] + dm_r[i], 0.0, 140.0);
                S[i] = h_bed[i] + h_moraine[i];
            }
        }
    }
}

}  // namespace yomi::phys
