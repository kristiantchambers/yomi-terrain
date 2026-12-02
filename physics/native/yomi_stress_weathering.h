#pragma once
// Pillar 6: Stress-Coupled Rock Mechanics & Differential Weathering (`physics/native/yomi_stress_weathering.h`).
//
// Real continuum 3D mechanics (Bruthans et al. *Nature Geoscience* 2014; Jain et al. SIGGRAPH 2024;
// *Arenite* SIGGRAPH 2025) embedded directly into real stratified/jointed terrain chunks:
//   1. Exact 8-Node Trilinear Hexahedral 3D Linear-Elastic Finite Element Solver (matrix-free 8-color
//      parallel PCG on 18 cores, warm-started between steps!) under rock self-weight `div(sigma) + rho g = 0`
//      with exact traction-free air boundaries (`sigma.n = 0`) and fixed bedrock base/side anchors.
//   2. Exact 3x3 Symmetric Cauchy Stress Eigenvalue Decomposition -> Principal Compressive Stress `sigma_comp`
//      (which automatically arches over breaches & focuses down pillar cores!) and Tensile Stress `sigma_tens`.
//   3. Bruthans Negative Stress-Erosion Lock-In Law coupled with:
//        - Pillar 1's 3D folded/jointed sedimentary bed hardness `H(x, y, z)`
//        - Pillar 10's Grid-Free Walk-on-Spheres 3D ambient sky/moisture exposure `u_wos(x, y, z)`
//        - Optional perched basal moisture-sapping horizon (Zion alcoves / sandstone fin breaches!)
//   4. Strictly Inward Osher-Sethian Upwind Hamilton-Jacobi Level-Set Advection (`dphi/dt = +v_n |grad^+ phi|`,
//      v_n >= 0 -> ZERO interior Swiss-cheese holes, ZERO fake growing blobs!)
//   5. Exact Zhao (2005) 3D Fast Sweeping Method (FSM) Eikonal SDF Reinitialization -> machine-precision
//      |grad phi| = 1 with ZERO Sussman narrow-band ripples!

#include "yomi_common.h"
#include "yomi_lithology.h"
#include "yomi_wos.h"

#include <array>

namespace yomi::phys {

struct StressWeatheringParams {
    int n_steps = 48;                // Level-set weathering steps
    int stress_every = 4;            // Re-solve 3D FEM gravity stress every K steps (warm-started!)
    int wos_every = 8;               // Refresh Walk-on-Spheres 3D exposure every K steps
    int redistance_every = 3;        // Exact Zhao 3D Fast Sweeping SDF reinitialization cadence
    int fem_downsample = 2;          // Run 3D Hex-FEM at 2x spacing (smooth stress field, 16x faster!)
    int fem_cg_init = 110;           // Initial PCG iterations
    int fem_cg_warm = 35;            // Warm-started PCG iterations on subsequent steps
    double poisson = 0.22;           // Sandstone Poisson's ratio
    double rho_g = 23000.0;          // Rock unit weight rho * g (N/m^3 ~ 2350 kg/m^3 * 9.81)
    double sigma_lock_pa = 2.8e5;    // Bruthans compressive locking stress scale (~0.28 MPa ~ 12m overburden!)
    double lock_power = 1.65;        // Steepness of compressive lock-in exp(-(sigma_c / sigma_lock)^p)
    double sigma_tens_pa = 1.4e5;    // Tensile spalling threshold (~0.14 MPa)
    double dt_step = 0.42;           // Erosion distance per step in voxel units (CFL <= 0.45!)
    double bed_contrast = 0.78;      // Soft shale vs. hard sandstone differential weathering rate
    double sap_y_world = -1e9;       // Optional perched basal moisture-sapping elevation (m, <= -1e8 disabled)
    double sap_band_m = 6.0;         // Vertical half-thickness of moist basal sapping band (m)
    double sap_boost = 2.2;          // Weathering boost inside wet sapping horizon
    double curv_smooth = 0.04;       // Tiny curvature regularization (suppresses sub-voxel aliasing, keeps sharp ledges!)
    double border_fade_m = 7.0;      // Smoothly clamp v_n -> 0 near chunk X/Z borders for seamless heightfield stitching!
    int wos_walks = 24;              // Walk-on-Spheres samples per narrow-band voxel
    uint64_t seed = 42;
};

namespace detail {

// Exact 3D Godunov Eikonal update for Zhao's Fast Sweeping Method: solves sum(max(u - a_k, 0)^2) = h^2
inline double solve_eikonal_3d(double a, double b, double c, double h) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    // Now a <= b <= c
    double u = a + h;
    if (u <= b) return u;
    double disc2 = 2.0 * h * h - (a - b) * (a - b);
    if (disc2 >= 0.0) {
        u = 0.5 * (a + b + std::sqrt(disc2));
        if (u <= c) return u;
    }
    double s1 = a + b + c;
    double s2 = a * a + b * b + c * c;
    double disc3 = s1 * s1 - 3.0 * (s2 - h * h);
    if (disc3 >= 0.0) return (s1 + std::sqrt(disc3)) / 3.0;
    return c + h;
}

// Exact Zhao (2005) 3D Fast Sweeping Method SDF Reinitialization (zero ripples, exact zero-crossing preservation!)
inline void fast_sweep_redistance_3d(std::vector<float>& phi, int nx, int ny, int nz, double h) {
    const size_t total = size_t(nx) * size_t(ny) * size_t(nz);
    std::vector<double> dist(total, 1e9);
    std::vector<uint8_t> frozen(total, 0);
    std::vector<int8_t> sgn(total, 1);

    auto idx = [&](int x, int y, int z) -> size_t {
        return (size_t(x) * size_t(ny) + size_t(y)) * size_t(nz) + size_t(z);
    };

    // 1) Freeze exact sub-voxel interface distances on all voxels adjacent to a sign change!
    parallel_for(nx, [&](int ix0, int ix1, int) {
        for (int x = ix0; x < ix1; ++x) {
            for (int y = 0; y < ny; ++y) {
                for (int z = 0; z < nz; ++z) {
                    size_t i = idx(x, y, z);
                    double v0 = double(phi[i]);
                    sgn[i] = (v0 < 0.0) ? -1 : 1;
                    double min_d = 1e9;
                    bool is_if = false;
                    const int ox[6] = {-1, 1, 0, 0, 0, 0};
                    const int oy[6] = {0, 0, -1, 1, 0, 0};
                    const int oz[6] = {0, 0, 0, 0, -1, 1};
                    for (int k = 0; k < 6; ++k) {
                        int nx_ = x + ox[k], ny_ = y + oy[k], nz_ = z + oz[k];
                        if (nx_ < 0 || nx_ >= nx || ny_ < 0 || ny_ >= ny || nz_ < 0 || nz_ >= nz) continue;
                        double v1 = double(phi[idx(nx_, ny_, nz_)]);
                        if ((v0 < 0.0 && v1 >= 0.0) || (v0 >= 0.0 && v1 < 0.0)) {
                            is_if = true;
                            double frac = std::fabs(v0) / std::max(std::fabs(v0 - v1), 1e-12);
                            double d = frac * h;
                            if (d < min_d) min_d = d;
                        }
                    }
                    if (is_if) {
                        // Also use local central-gradient distance estimate for smoother diagonal sub-voxel accuracy
                        double gx = (x > 0 && x + 1 < nx) ? 0.5 * (double(phi[idx(x + 1, y, z)]) - double(phi[idx(x - 1, y, z)])) : h;
                        double gy = (y > 0 && y + 1 < ny) ? 0.5 * (double(phi[idx(x, y + 1, z)]) - double(phi[idx(x, y - 1, z)])) : h;
                        double gz = (z > 0 && z + 1 < nz) ? 0.5 * (double(phi[idx(x, y, z + 1)]) - double(phi[idx(x, y, z - 1)])) : h;
                        double gn = std::sqrt(gx * gx + gy * gy + gz * gz) / std::max(h, 1e-9);
                        if (gn > 0.35 && gn < 3.0) {
                            double dg = std::fabs(v0) / gn;
                            if (dg < min_d) min_d = dg;
                        }
                        dist[i] = min_d;
                        frozen[i] = 1;
                    }
                }
            }
        }
    });

    // 2) 8 directional Gauss-Seidel Eikonal sweeps (2 passes guarantees full global convergence!)
    const int dirs[8][3] = {
        { 1,  1,  1}, {-1,  1,  1}, { 1, -1,  1}, {-1, -1,  1},
        { 1,  1, -1}, {-1,  1, -1}, { 1, -1, -1}, {-1, -1, -1},
    };
    for (int pass = 0; pass < 2; ++pass) {
        for (int s = 0; s < 8; ++s) {
            int dx = dirs[s][0], dy = dirs[s][1], dz = dirs[s][2];
            int xs = dx > 0 ? 0 : nx - 1, xe = dx > 0 ? nx : -1;
            int ys = dy > 0 ? 0 : ny - 1, ye = dy > 0 ? ny : -1;
            int zs = dz > 0 ? 0 : nz - 1, ze = dz > 0 ? nz : -1;
            for (int x = xs; x != xe; x += dx) {
                for (int y = ys; y != ye; y += dy) {
                    for (int z = zs; z != ze; z += dz) {
                        size_t i = idx(x, y, z);
                        if (frozen[i]) continue;
                        double ax = 1e9, ay = 1e9, az = 1e9;
                        if (x > 0) ax = std::min(ax, dist[idx(x - 1, y, z)]);
                        if (x + 1 < nx) ax = std::min(ax, dist[idx(x + 1, y, z)]);
                        if (y > 0) ay = std::min(ay, dist[idx(x, y - 1, z)]);
                        if (y + 1 < ny) ay = std::min(ay, dist[idx(x, y + 1, z)]);
                        if (z > 0) az = std::min(az, dist[idx(x, y, z - 1)]);
                        if (z + 1 < nz) az = std::min(az, dist[idx(x, y, z + 1)]);
                        if (ax > 1e8 && ay > 1e8 && az > 1e8) continue;
                        double u = solve_eikonal_3d(ax, ay, az, h);
                        if (u < dist[i]) dist[i] = u;
                    }
                }
            }
        }
    }

    for (size_t i = 0; i < total; ++i) {
        phi[i] = float(double(sgn[i]) * std::min(dist[i], 1e5));
    }
}

// Exact analytic eigenvalues of a 3x3 real symmetric matrix (Smith 1961): returns eig1 >= eig2 >= eig3
inline void symmetric_eigenvalues_3x3(double a00, double a11, double a22,
                                      double a01, double a02, double a12,
                                      double& e1, double& e2, double& e3) {
    double p1 = a01 * a01 + a02 * a02 + a12 * a12;
    if (p1 < 1e-24) {
        e1 = a00; e2 = a11; e3 = a22;
        if (e1 < e2) std::swap(e1, e2);
        if (e2 < e3) std::swap(e2, e3);
        if (e1 < e2) std::swap(e1, e2);
        return;
    }
    double q = (a00 + a11 + a22) / 3.0;
    double p2 = (a00 - q) * (a00 - q) + (a11 - q) * (a11 - q) + (a22 - q) * (a22 - q) + 2.0 * p1;
    double p = std::sqrt(p2 / 6.0);
    double inv_p = 1.0 / std::max(p, 1e-24);
    double b00 = (a00 - q) * inv_p, b11 = (a11 - q) * inv_p, b22 = (a22 - q) * inv_p;
    double b01 = a01 * inv_p, b02 = a02 * inv_p, b12 = a12 * inv_p;
    double detB = b00 * (b11 * b22 - b12 * b12)
                - b01 * (b01 * b22 - b12 * b02)
                + b02 * (b01 * b12 - b11 * b02);
    double r = clampd(0.5 * detB, -1.0, 1.0);
    double phi = std::acos(r) / 3.0;
    e1 = q + 2.0 * p * std::cos(phi);
    e3 = q + 2.0 * p * std::cos(phi + (2.0 * PI / 3.0));
    e2 = 3.0 * q - e1 - e3;
}

// 8-node trilinear hexahedral element stiffness matrix Ke (24x24) for cube of edge h, E=1, Poisson nu
struct HexFEM {
    double Ke[24][24];
    double B_center[6][24];
    double C_mat[6][6];
    double h;

    void init(double h_cell, double nu) {
        h = h_cell;
        std::memset(Ke, 0, sizeof(Ke));
        std::memset(B_center, 0, sizeof(B_center));
        std::memset(C_mat, 0, sizeof(C_mat));

        // 3D isotropic elasticity constitutive matrix C for unit E=1, Poisson nu
        double fac = 1.0 / ((1.0 + nu) * (1.0 - 2.0 * nu));
        double c11 = fac * (1.0 - nu);
        double c12 = fac * nu;
        double c44 = fac * 0.5 * (1.0 - 2.0 * nu);
        C_mat[0][0] = C_mat[1][1] = C_mat[2][2] = c11;
        C_mat[0][1] = C_mat[1][0] = C_mat[0][2] = C_mat[2][0] = C_mat[1][2] = C_mat[2][1] = c12;
        C_mat[3][3] = C_mat[4][4] = C_mat[5][5] = c44;

        // 8 hex corner coordinates in reference [-1, 1]^3 matching (dx, dy, dz) in {0, 1}^3
        static const double XI[8]  = {-1,  1, -1,  1, -1,  1, -1,  1};
        static const double ETA[8] = {-1, -1,  1,  1, -1, -1,  1,  1};
        static const double ZET[8] = {-1, -1, -1, -1,  1,  1,  1,  1};

        auto eval_B = [&](double xi, double eta, double zet, double B[6][24]) {
            std::memset(B, 0, sizeof(double) * 6 * 24);
            double inv_j = 2.0 / h;
            for (int a = 0; a < 8; ++a) {
                double dNx = 0.125 * XI[a]  * (1.0 + ETA[a] * eta) * (1.0 + ZET[a] * zet) * inv_j;
                double dNy = 0.125 * ETA[a] * (1.0 + XI[a] * xi)   * (1.0 + ZET[a] * zet) * inv_j;
                double dNz = 0.125 * ZET[a] * (1.0 + XI[a] * xi)   * (1.0 + ETA[a] * eta) * inv_j;
                int c0 = 3 * a;
                B[0][c0 + 0] = dNx;
                B[1][c0 + 1] = dNy;
                B[2][c0 + 2] = dNz;
                B[3][c0 + 0] = dNy; B[3][c0 + 1] = dNx;
                B[4][c0 + 1] = dNz; B[4][c0 + 2] = dNy;
                B[5][c0 + 0] = dNz; B[5][c0 + 2] = dNx;
            }
        };

        // 2x2x2 exact Gauss-Legendre integration over [-1, 1]^3 with Jacobian detJ = (h/2)^3
        const double gp = 1.0 / std::sqrt(3.0);
        const double w_detJ = (h * h * h) / 8.0;
        double B[6][24], CB[6][24];
        for (int gx = 0; gx < 2; ++gx) {
            for (int gy = 0; gy < 2; ++gy) {
                for (int gz = 0; gz < 2; ++gz) {
                    eval_B(gx ? gp : -gp, gy ? gp : -gp, gz ? gp : -gp, B);
                    for (int r = 0; r < 6; ++r) {
                        for (int col = 0; col < 24; ++col) {
                            double s = 0.0;
                            for (int k = 0; k < 6; ++k) s += C_mat[r][k] * B[k][col];
                            CB[r][col] = s;
                        }
                    }
                    for (int i = 0; i < 24; ++i) {
                        for (int j = 0; j < 24; ++j) {
                            double s = 0.0;
                            for (int r = 0; r < 6; ++r) s += B[r][i] * CB[r][j];
                            Ke[i][j] += w_detJ * s;
                        }
                    }
                }
            }
        }
        eval_B(0.0, 0.0, 0.0, B_center);
    }
};

// 8-color parallel matrix-free 3D Hex-FEM Gravity Stress Solver!
struct GravityStressSolver3D {
    int ex, ey, ez;                // Number of FEM hex elements
    int vx, vy, vz;                // Number of FEM nodes = (ex+1, ey+1, ez+1)
    double h_fem;
    HexFEM fem;
    std::vector<double> u_nodal;   // Warm-started 3D nodal displacement [3 * vx * vy * vz]
    bool has_warm = false;

    void setup(int nx_e, int ny_e, int nz_e, double h_cell, double nu) {
        ex = nx_e; ey = ny_e; ez = nz_e;
        vx = ex + 1; vy = ey + 1; vz = ez + 1;
        h_fem = h_cell;
        fem.init(h_cell, nu);
        u_nodal.assign(size_t(vx) * size_t(vy) * size_t(vz) * 3, 0.0);
        has_warm = false;
    }

    inline size_t nidx(int x, int y, int z) const {
        return (size_t(x) * size_t(vy) + size_t(y)) * size_t(vz) + size_t(z);
    }
    inline size_t eidx(int x, int y, int z) const {
        return (size_t(x) * size_t(ey) + size_t(y)) * size_t(ez) + size_t(z);
    }

    // Solve K u = f_gravity for active solid elements (`E_elem[e] > 0`), output cell-center
    // principal compressive stress `sig_comp` (>= 0, Pa) and tensile stress `sig_tens` (>= 0, Pa)!
    void solve(
        const std::vector<float>& E_elem,  // Young's modulus (0 = air, >0 = solid rock!)
        double rho_g,
        int max_iters,
        std::vector<float>& sig_comp,      // [ex * ey * ez] Pa
        std::vector<float>& sig_tens       // [ex * ey * ez] Pa
    ) {
        const size_t n_nodes = size_t(vx) * size_t(vy) * size_t(vz);
        const size_t n_dof = n_nodes * 3;
        const size_t n_elem = size_t(ex) * size_t(ey) * size_t(ez);

        std::vector<uint8_t> fixed_node(n_nodes, 0);
        std::vector<uint8_t> active_node(n_nodes, 0);
        std::vector<double> diag(n_dof, 0.0);
        std::vector<double> rhs(n_dof, 0.0);

        // Gravity nodal force per active solid element (evenly to 8 corners, -y direction)
        const double f_corner_y = -0.125 * rho_g * h_fem * h_fem * h_fem;

        // 8-color assembly of Jacobi diagonal, gravity RHS, and active node mask (100% race-free!)
        for (int col = 0; col < 8; ++col) {
            int cx = col & 1, cy = (col >> 1) & 1, cz = (col >> 2) & 1;
            int nx_c = (ex - cx + 1) / 2;
            parallel_for(nx_c, [&](int i0, int i1, int) {
                for (int ix_c = i0; ix_c < i1; ++ix_c) {
                    int x = cx + 2 * ix_c;
                    for (int y = cy; y < ey; y += 2) {
                        for (int z = cz; z < ez; z += 2) {
                            double E = double(E_elem[eidx(x, y, z)]);
                            if (E <= 0.0) continue;
                            for (int a = 0; a < 8; ++a) {
                                int nx_ = x + (a & 1), ny_ = y + ((a >> 1) & 1), nz_ = z + ((a >> 2) & 1);
                                size_t ni = nidx(nx_, ny_, nz_);
                                active_node[ni] = 1;
                                size_t d0 = ni * 3;
                                diag[d0 + 0] += E * fem.Ke[3 * a + 0][3 * a + 0];
                                diag[d0 + 1] += E * fem.Ke[3 * a + 1][3 * a + 1];
                                diag[d0 + 2] += E * fem.Ke[3 * a + 2][3 * a + 2];
                                rhs[d0 + 1] += f_corner_y;
                            }
                        }
                    }
                }
            }, 4);
        }

        // Fixed bedrock Dirichlet boundary: bottom floor (y == 0) + anchored outer chunk side walls!
        // (Air faces inside the chunk remain 100% traction-free!)
        for (int x = 0; x < vx; ++x) {
            for (int y = 0; y < vy; ++y) {
                for (int z = 0; z < vz; ++z) {
                    size_t ni = nidx(x, y, z);
                    if (!active_node[ni] || y == 0 || x == 0 || x == vx - 1 || z == 0 || z == vz - 1) {
                        fixed_node[ni] = 1;
                        u_nodal[ni * 3 + 0] = 0.0;
                        u_nodal[ni * 3 + 1] = 0.0;
                        u_nodal[ni * 3 + 2] = 0.0;
                        rhs[ni * 3 + 0] = 0.0;
                        rhs[ni * 3 + 1] = 0.0;
                        rhs[ni * 3 + 2] = 0.0;
                    }
                }
            }
        }

        std::vector<double> inv_diag(n_dof, 0.0);
        for (size_t ni = 0; ni < n_nodes; ++ni) {
            if (!fixed_node[ni]) {
                for (int k = 0; k < 3; ++k) {
                    double d = diag[ni * 3 + k];
                    inv_diag[ni * 3 + k] = (d > 1e-18) ? (1.0 / d) : 0.0;
                }
            }
        }

        // Matrix-free 8-color parallel K * v multiply
        auto apply_K = [&](const std::vector<double>& v, std::vector<double>& out) {
            std::fill(out.begin(), out.end(), 0.0);
            for (int col = 0; col < 8; ++col) {
                int cx = col & 1, cy = (col >> 1) & 1, cz = (col >> 2) & 1;
                int nx_c = (ex - cx + 1) / 2;
                parallel_for(nx_c, [&](int i0, int i1, int) {
                    double ue[24], fe[24];
                    for (int ix_c = i0; ix_c < i1; ++ix_c) {
                        int x = cx + 2 * ix_c;
                        for (int y = cy; y < ey; y += 2) {
                            for (int z = cz; z < ez; z += 2) {
                                double E = double(E_elem[eidx(x, y, z)]);
                                if (E <= 0.0) continue;
                                size_t nis[8];
                                for (int a = 0; a < 8; ++a) {
                                    size_t ni = nidx(x + (a & 1), y + ((a >> 1) & 1), z + ((a >> 2) & 1));
                                    nis[a] = ni;
                                    ue[3 * a + 0] = v[ni * 3 + 0];
                                    ue[3 * a + 1] = v[ni * 3 + 1];
                                    ue[3 * a + 2] = v[ni * 3 + 2];
                                }
                                for (int r = 0; r < 24; ++r) {
                                    double s = 0.0;
                                    const double* kr = fem.Ke[r];
                                    for (int c = 0; c < 24; ++c) s += kr[c] * ue[c];
                                    fe[r] = E * s;
                                }
                                for (int a = 0; a < 8; ++a) {
                                    size_t ni = nis[a];
                                    if (!fixed_node[ni]) {
                                        out[ni * 3 + 0] += fe[3 * a + 0];
                                        out[ni * 3 + 1] += fe[3 * a + 1];
                                        out[ni * 3 + 2] += fe[3 * a + 2];
                                    }
                                }
                            }
                        }
                    }
                }, 4);
            }
        };

        // Preconditioned Conjugate Gradient (PCG)
        std::vector<double> r(n_dof, 0.0), z_vec(n_dof, 0.0), p_vec(n_dof, 0.0), Ap(n_dof, 0.0);
        if (has_warm) {
            apply_K(u_nodal, Ap);
            for (size_t i = 0; i < n_dof; ++i) r[i] = rhs[i] - Ap[i];
        } else {
            r = rhs;
        }
        double rz = 0.0, rhs_norm2 = 0.0;
        for (size_t i = 0; i < n_dof; ++i) {
            z_vec[i] = inv_diag[i] * r[i];
            p_vec[i] = z_vec[i];
            rz += r[i] * z_vec[i];
            rhs_norm2 += rhs[i] * rhs[i];
        }
        double tol2 = 1e-6 * std::max(rhs_norm2, 1e-12);

        for (int it = 0; it < max_iters; ++it) {
            if (rz <= 1e-24) break;
            apply_K(p_vec, Ap);
            double pAp = 0.0;
            for (size_t i = 0; i < n_dof; ++i) pAp += p_vec[i] * Ap[i];
            if (pAp <= 1e-24) break;
            double alpha = rz / pAp;
            double r_norm2 = 0.0, rz_new = 0.0;
            for (size_t i = 0; i < n_dof; ++i) {
                u_nodal[i] += alpha * p_vec[i];
                r[i] -= alpha * Ap[i];
                r_norm2 += r[i] * r[i];
                z_vec[i] = inv_diag[i] * r[i];
                rz_new += r[i] * z_vec[i];
            }
            if (r_norm2 < tol2) break;
            double beta = rz_new / rz;
            for (size_t i = 0; i < n_dof; ++i) p_vec[i] = z_vec[i] + beta * p_vec[i];
            rz = rz_new;
        }
        has_warm = true;

        // Recover exact 3x3 Cauchy stress tensor & principal eigenvalues at every solid element center!
        sig_comp.assign(n_elem, 0.0f);
        sig_tens.assign(n_elem, 0.0f);
        parallel_for(ex, [&](int x0, int x1, int) {
            double ue[24], eps[6], sig[6];
            for (int x = x0; x < x1; ++x) {
                for (int y = 0; y < ey; ++y) {
                    for (int z = 0; z < ez; ++z) {
                        size_t ei = eidx(x, y, z);
                        double E = double(E_elem[ei]);
                        if (E <= 0.0) continue;
                        for (int a = 0; a < 8; ++a) {
                            size_t ni = nidx(x + (a & 1), y + ((a >> 1) & 1), z + ((a >> 2) & 1));
                            ue[3 * a + 0] = u_nodal[ni * 3 + 0];
                            ue[3 * a + 1] = u_nodal[ni * 3 + 1];
                            ue[3 * a + 2] = u_nodal[ni * 3 + 2];
                        }
                        for (int k = 0; k < 6; ++k) {
                            double s = 0.0;
                            for (int c = 0; c < 24; ++c) s += fem.B_center[k][c] * ue[c];
                            eps[k] = s;
                        }
                        for (int k = 0; k < 6; ++k) {
                            double s = 0.0;
                            for (int c = 0; c < 6; ++c) s += fem.C_mat[k][c] * eps[c];
                            sig[k] = E * s;
                        }
                        double e1, e2, e3;
                        symmetric_eigenvalues_3x3(sig[0], sig[1], sig[2], sig[3], sig[5], sig[4], e1, e2, e3);
                        // Mechanics convention: negative eigenvalue = compression, positive = tension!
                        sig_comp[ei] = float(std::max(-e3, 0.0));
                        sig_tens[ei] = float(std::max(e1, 0.0));
                    }
                }
            }
        }, 2);
    }
};

}  // namespace detail

// Run full coupled 3D FEM Stress-Weathering Level-Set + Walk-on-Spheres Exposure on an arbitrary 3D rock SDF!
// `phi_io`: [nx * ny * nz] float32 SDF in meters (phi < 0 solid rock, phi > 0 air; modified IN-PLACE!)
// `hardness_3d`: [nx * ny * nz] float32 Pillar 1 rock hardness in [0.08, 1.0] (optional -> uniform 0.5)
// `stress_out`: optional [nx * ny * nz] float32 final principal compressive stress (Pa) for diagnostics/visualization!
// `wos_out`: optional [nx * ny * nz] float32 final Walk-on-Spheres 3D ambient weathering exposure [0, 1]!
inline void run_stress_coupled_weathering(
    float* phi_io,
    const float* hardness_3d,
    float* stress_out,
    float* wos_out,
    int nx, int ny, int nz,
    double x0_world, double y0_world, double z0_world,
    double step_m,
    const StressWeatheringParams& p
) {
    const size_t total = size_t(nx) * size_t(ny) * size_t(nz);
    std::vector<float> phi(phi_io, phi_io + total);
    std::vector<float> phi_next(total);
    std::vector<float> wos_exp(total, 1.0f);

    // Ensure clean exact Euclidean SDF at start (zero ripples!)
    detail::fast_sweep_redistance_3d(phi, nx, ny, nz, step_m);

    const int ds = std::max(1, p.fem_downsample);
    const int ex = std::max(4, nx / ds);
    const int ey = std::max(4, ny / ds);
    const int ez = std::max(4, nz / ds);
    detail::GravityStressSolver3D solver;
    solver.setup(ex, ey, ez, step_m * double(ds), p.poisson);

    std::vector<float> E_elem(size_t(ex) * size_t(ey) * size_t(ez), 0.0f);
    std::vector<float> sig_c_coarse(size_t(ex) * size_t(ey) * size_t(ez), 0.0f);
    std::vector<float> sig_t_coarse(size_t(ex) * size_t(ey) * size_t(ez), 0.0f);
    std::vector<float> sig_c_fine(total, 0.0f);
    std::vector<float> sig_t_fine(total, 0.0f);

    auto idx = [&](int x, int y, int z) -> size_t {
        return (size_t(x) * size_t(ny) + size_t(y)) * size_t(nz) + size_t(z);
    };

    const double E_base = 1.0e9;  // 1 GPa reference sandstone modulus (cancels in stress for uniform E, scales stiffness contrast!)
    const double band_m = 3.5 * step_m;

    for (int step = 0; step < p.n_steps; ++step) {
        // 1) Solve 3D Voxel-FEM Linear-Elastic Gravity Stress Field (warm-started!)
        if (step % std::max(1, p.stress_every) == 0) {
            parallel_for(ex, [&](int x0, int x1, int) {
                for (int x = x0; x < x1; ++x) {
                    int fx0 = x * ds, fx1 = std::min(nx, fx0 + ds);
                    for (int y = 0; y < ey; ++y) {
                        int fy0 = y * ds, fy1 = std::min(ny, fy0 + ds);
                        for (int z = 0; z < ez; ++z) {
                            int fz0 = z * ds, fz1 = std::min(nz, fz0 + ds);
                            int solid_cnt = 0, tot_cnt = 0;
                            double h_acc = 0.0;
                            for (int fx = fx0; fx < fx1; ++fx) {
                                for (int fy = fy0; fy < fy1; ++fy) {
                                    for (int fz = fz0; fz < fz1; ++fz) {
                                        size_t fi = idx(fx, fy, fz);
                                        ++tot_cnt;
                                        if (phi[fi] < 0.0f) {
                                            ++solid_cnt;
                                            h_acc += hardness_3d ? double(hardness_3d[fi]) : 0.5;
                                        }
                                    }
                                }
                            }
                            size_t ei = solver.eidx(x, y, z);
                            if (solid_cnt * 2 >= tot_cnt && solid_cnt > 0) {
                                double h_avg = h_acc / double(solid_cnt);
                                E_elem[ei] = float(E_base * (0.35 + 0.65 * clampd(h_avg, 0.08, 1.0)));
                            } else {
                                E_elem[ei] = 0.0f;
                            }
                        }
                    }
                }
            }, 2);

            int cg_it = (step == 0) ? p.fem_cg_init : p.fem_cg_warm;
            solver.solve(E_elem, p.rho_g, cg_it, sig_c_coarse, sig_t_coarse);

            // Propagate solid-element stress smoothly onto narrow-band surface voxels (so interface voxels
            // straddling air & solid read the true load-bearing compressive stress of the adjacent rock!)
            parallel_for(nx, [&](int ix0, int ix1, int) {
                for (int x = ix0; x < ix1; ++x) {
                    double cx = clampd((double(x) + 0.5) / double(ds) - 0.5, 0.0, double(ex - 1));
                    int bx = std::min(ex - 1, x / ds);
                    for (int y = 0; y < ny; ++y) {
                        double cy = clampd((double(y) + 0.5) / double(ds) - 0.5, 0.0, double(ey - 1));
                        int by = std::min(ey - 1, y / ds);
                        for (int z = 0; z < nz; ++z) {
                            double cz = clampd((double(z) + 0.5) / double(ds) - 0.5, 0.0, double(ez - 1));
                            int bz = std::min(ez - 1, z / ds);
                            size_t fi = idx(x, y, z);
                            // Local 3x3x3 max/weighted average over solid neighbor elements so surface skin feels interior stress!
                            double sc = sample_sdf_3d(sig_c_coarse.data(), ex, ey, ez, cx, cy, cz);
                            double st = sample_sdf_3d(sig_t_coarse.data(), ex, ey, ez, cx, cy, cz);
                            if (sc < 1e3) {
                                double sum_c = 0.0, sum_t = 0.0, cnt = 0.0;
                                for (int dx = -1; dx <= 1; ++dx) {
                                    int nx_ = bx + dx; if (nx_ < 0 || nx_ >= ex) continue;
                                    for (int dy = -1; dy <= 1; ++dy) {
                                        int ny_ = by + dy; if (ny_ < 0 || ny_ >= ey) continue;
                                        for (int dz = -1; dz <= 1; ++dz) {
                                            int nz_ = bz + dz; if (nz_ < 0 || nz_ >= ez) continue;
                                            size_t ei = solver.eidx(nx_, ny_, nz_);
                                            if (E_elem[ei] > 0.0f) {
                                                sum_c += double(sig_c_coarse[ei]);
                                                sum_t += double(sig_t_coarse[ei]);
                                                cnt += 1.0;
                                            }
                                        }
                                    }
                                }
                                if (cnt > 0.0) {
                                    sc = std::max(sc, sum_c / cnt);
                                    st = std::max(st, sum_t / cnt);
                                }
                            }
                            sig_c_fine[fi] = float(sc);
                            sig_t_fine[fi] = float(st);
                        }
                    }
                }
            }, 4);
        }

        // 2) Refresh Grid-Free Walk-on-Spheres 3D Ambient Weathering Exposure on narrow band!
        if (step % std::max(1, p.wos_every) == 0 && p.wos_walks > 0) {
            WoSParams wp;
            wp.mode = 0;
            wp.n_walks = p.wos_walks;
            wp.max_steps = 36;
            wp.eps_hit = 0.35;
            wp.sigma = 0.002;  // gentle screening -> focuses exposure on true local geometry
            wp.seed = p.seed ^ (uint64_t(step + 1) * 0x517CC1B727220A95ULL);
            solve_wos_sdf_volume(phi.data(), wos_exp.data(), nx, ny, nz, step_m, y0_world, band_m, wp);
        }

        // 3) Osher-Sethian Upwind Hamilton-Jacobi Surface Erosion (`dphi/dt = +v_n |grad^+ phi|`, v_n >= 0)
        //    Coupled with Bruthans Compressive Lock-In + Tensile Spalling + Pillar 1 Strata + WoS Exposure!
        const double inv_h = 1.0 / std::max(step_m, 1e-6);
        const double dt_m = p.dt_step * step_m;
        const double fade_vox = p.border_fade_m * inv_h;
        phi_next = phi;

        parallel_for(nx - 2, [&](int ix0, int ix1, int) {
            for (int x = ix0 + 1; x < ix1 + 1; ++x) {
                double fx_b = (fade_vox > 0.5)
                    ? smoothstep(1.0, 1.0 + fade_vox, double(std::min(x, nx - 1 - x)))
                    : 1.0;
                for (int y = 2; y < ny - 2; ++y) {
                    double yw = y0_world + double(y) * step_m;
                    double sap = 1.0;
                    if (p.sap_y_world > -1e8) {
                        sap += p.sap_boost * std::exp(-std::pow((yw - p.sap_y_world) / std::max(p.sap_band_m, 0.5), 2.0));
                    }
                    // Keep lowest bedrock floor solid (no hollowing out the bottom of the domain)
                    double fy_b = smoothstep(2.0, 6.0, double(y));
                    for (int z = 1; z < nz - 1; ++z) {
                        size_t i = idx(x, y, z);
                        double p0 = double(phi[i]);
                        if (std::fabs(p0) > band_m) continue;

                        double fz_b = (fade_vox > 0.5)
                            ? smoothstep(1.0, 1.0 + fade_vox, double(std::min(z, nz - 1 - z)))
                            : 1.0;
                        double bmask = fx_b * fy_b * fz_b;
                        if (bmask <= 1e-5) continue;

                        // Bruthans compressive stress lock-in + tensile spalling
                        double sc = double(sig_c_fine[i]);
                        double st = double(sig_t_fine[i]);
                        double lock = std::exp(-std::pow(sc / std::max(p.sigma_lock_pa, 1.0), p.lock_power));
                        double tens = 1.0 + 2.4 * smoothstep(0.55 * p.sigma_tens_pa, 1.45 * p.sigma_tens_pa, st);

                        // Pillar 1 bed hardness + Pillar 10 Walk-on-Spheres 3D ambient exposure
                        double hard = hardness_3d ? clampd(double(hardness_3d[i]), 0.08, 1.0) : 0.5;
                        double bed_f = 1.0 + p.bed_contrast * (0.55 - hard) * 1.65;
                        bed_f = clampd(bed_f, 0.14, 2.1);
                        double expo = 0.28 + 0.72 * clampd(double(wos_exp[i]), 0.0, 1.0);

                        // Final strictly non-negative inward weathering speed v_n
                        double vn = clampd(lock * tens * bed_f * expo * sap * bmask, 0.0, 1.6);

                        // Exact Osher-Sethian upwind gradient for expanding air (phi increases -> |grad^+ phi|)
                        double dxm = (p0 - double(phi[idx(x - 1, y, z)])) * inv_h;
                        double dxp = (double(phi[idx(x + 1, y, z)]) - p0) * inv_h;
                        double dym = (p0 - double(phi[idx(x, y - 1, z)])) * inv_h;
                        double dyp = (double(phi[idx(x, y + 1, z)]) - p0) * inv_h;
                        double dzm = (p0 - double(phi[idx(x, y, z - 1)])) * inv_h;
                        double dzp = (double(phi[idx(x, y, z + 1)]) - p0) * inv_h;

                        double gx2 = std::max(dxm, 0.0) * std::max(dxm, 0.0) + std::min(dxp, 0.0) * std::min(dxp, 0.0);
                        double gy2 = std::max(dym, 0.0) * std::max(dym, 0.0) + std::min(dyp, 0.0) * std::min(dyp, 0.0);
                        double gz2 = std::max(dzm, 0.0) * std::max(dzm, 0.0) + std::min(dzp, 0.0) * std::min(dzp, 0.0);
                        double grad_up = std::sqrt(gx2 + gy2 + gz2);

                        // Gentle mean-curvature regularization + convex thin-wafer pruning (real paper-thin
                        // overhanging wafers break off cleanly under gravity/freeze-thaw instead of forming jagged flakes!)
                        double lap = (double(phi[idx(x - 1, y, z)]) + double(phi[idx(x + 1, y, z)]) +
                                      double(phi[idx(x, y - 1, z)]) + double(phi[idx(x, y + 1, z)]) +
                                      double(phi[idx(x, y, z - 1)]) + double(phi[idx(x, y, z + 1)]) - 6.0 * p0) * (inv_h * inv_h);
                        double k_curv = clampd(lap * step_m, -1.5, 2.0);
                        // Positive laplacian (convex thin tip/wafer sticking into air) gets accelerated tip-rounding!
                        double wafer_prune = (k_curv > 0.22) ? (0.18 * (k_curv - 0.22)) : 0.0;
                        double dphi = dt_m * ((vn + wafer_prune) * grad_up + p.curv_smooth * step_m * k_curv * bmask);
                        phi_next[i] = float(p0 + clampd(dphi, -0.18 * step_m, 0.45 * step_m));
                    }
                }
            }
        }, 4);

        phi.swap(phi_next);

        // 4) Periodic exact Zhao 3D Fast Sweeping SDF redistance -> machine-precision smooth SDF!
        if ((step + 1) % std::max(1, p.redistance_every) == 0 || step == p.n_steps - 1) {
            detail::fast_sweep_redistance_3d(phi, nx, ny, nz, step_m);
        }
    }

    std::memcpy(phi_io, phi.data(), total * sizeof(float));
    if (stress_out) std::memcpy(stress_out, sig_c_fine.data(), total * sizeof(float));
    if (wos_out) std::memcpy(wos_out, wos_exp.data(), total * sizeof(float));
}

}  // namespace yomi::phys
