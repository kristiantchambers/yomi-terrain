#pragma once
// Pillar 10: Grid-Free 3D Walk-on-Spheres (WoS) Monte Carlo Laplace / Screened-Poisson PDE Solver
// (`physics/native/yomi_wos.h`), following Sawhney & Crane (SIGGRAPH 2020–2026).
//
// Solves (Delta - sigma) u = 0 directly on arbitrary 3D volumetric Signed Distance Fields `phi(x, y, z)`
// with ZERO tetrahedral meshing:
//   - Mode 0 (Exterior Air, phi > 0): 3D Harmonic Ambient Sky / Rain-Wind Weathering Exposure!
//       u = 1 on open sky / outer air boundary, u = 0 on absorbing occluded rock crevices -> physically
//       modulates weathering speed in Pillar 6 (open faces weather rapidly; deep overhangs/caves stay sheltered).
//   - Mode 1 (Interior Rock, phi < 0): 3D Subsurface Hydraulic / Seepage Potential!
//       u = 1 along perched wet shale/aquifer horizon, u = 0 on dry exterior rock faces -> physically
//       drives groundwater seepage sapping in Zion alcoves & karst rock faces.

#include "yomi_common.h"

namespace yomi::phys {

struct WoSParams {
    int mode = 0;               // 0 = exterior air exposure (phi > 0), 1 = interior rock seepage (phi < 0)
    int n_walks = 48;           // Monte Carlo walks per query point
    int max_steps = 48;         // Max WoS sphere steps per walk
    double eps_hit = 0.35;      // Boundary absorption shell in voxel units (e.g. 0.35 * step_m)
    double sigma = 0.0;         // Screened Poisson attenuation coefficient (>= 0; 0 = pure Laplace!)
    double wet_y_world = 0.0;   // Mode 1: perched aquifer elevation (m) where u = 1
    double wet_band_m = 4.0;    // Mode 1: thickness of wet seepage horizon (m)
    uint64_t seed = 42;
};

// Fast trilinear SDF evaluation on (nx, ny, nz) grid stored as [((ix * ny) + iy) * nz + iz]
// (matches `volumetric/caves/engine.py` layout: x=east, y=up, z=north!)
inline double sample_sdf_3d(const float* phi, int nx, int ny, int nz,
                            double gx, double gy, double gz) {
    gx = clampd(gx, 0.0, double(nx - 1) - 1e-6);
    gy = clampd(gy, 0.0, double(ny - 1) - 1e-6);
    gz = clampd(gz, 0.0, double(nz - 1) - 1e-6);
    int x0 = int(std::floor(gx)), y0 = int(std::floor(gy)), z0 = int(std::floor(gz));
    int x1 = std::min(x0 + 1, nx - 1), y1 = std::min(y0 + 1, ny - 1), z1 = std::min(z0 + 1, nz - 1);
    double tx = gx - double(x0), ty = gy - double(y0), tz = gz - double(z0);
    auto at = [&](int x, int y, int z) -> double {
        return double(phi[(size_t(x) * size_t(ny) + size_t(y)) * size_t(nz) + size_t(z)]);
    };
    double c00 = at(x0, y0, z0) * (1.0 - tx) + at(x1, y0, z0) * tx;
    double c10 = at(x0, y1, z0) * (1.0 - tx) + at(x1, y1, z0) * tx;
    double c01 = at(x0, y0, z1) * (1.0 - tx) + at(x1, y0, z1) * tx;
    double c11 = at(x0, y1, z1) * (1.0 - tx) + at(x1, y1, z1) * tx;
    double c0 = c00 * (1.0 - ty) + c10 * ty;
    double c1 = c01 * (1.0 - ty) + c11 * ty;
    return c0 * (1.0 - tz) + c1 * tz;
}

inline void sample_sdf_grad_3d(const float* phi, int nx, int ny, int nz,
                               int ix, int iy, int iz,
                               double& gx, double& gy, double& gz) {
    auto at = [&](int x, int y, int z) -> double {
        x = std::min(std::max(x, 0), nx - 1);
        y = std::min(std::max(y, 0), ny - 1);
        z = std::min(std::max(z, 0), nz - 1);
        return double(phi[(size_t(x) * size_t(ny) + size_t(y)) * size_t(nz) + size_t(z)]);
    };
    gx = 0.5 * (at(ix + 1, iy, iz) - at(ix - 1, iy, iz));
    gy = 0.5 * (at(ix, iy + 1, iz) - at(ix, iy - 1, iz));
    gz = 0.5 * (at(ix, iy, iz + 1) - at(ix, iy, iz - 1));
    double n = std::sqrt(gx * gx + gy * gy + gz * gz);
    if (n > 1e-8) { gx /= n; gy /= n; gz /= n; }
    else { gx = 0.0; gy = 1.0; gz = 0.0; }
}

// Uniform unit sphere direction sample (exact Archimedes projection)
inline void uniform_sphere(Rng& rng, double& dx, double& dy, double& dz) {
    double z = rng.uniform(-1.0, 1.0);
    double r = std::sqrt(std::max(0.0, 1.0 - z * z));
    double phi = rng.uniform(0.0, 2.0 * PI);
    dx = r * std::cos(phi);
    dy = z;
    dz = r * std::sin(phi);
}

// Evaluate Walk-on-Spheres at a single point `(px, py, pz)` in grid coordinates [0..nx-1, 0..ny-1, 0..nz-1]
inline double eval_wos_point(
    const float* phi, int nx, int ny, int nz,
    double step_m, double y0_world,
    double sx, double sy, double sz,
    const WoSParams& p,
    uint64_t pt_seed
) {
    Rng rng(pt_seed);
    const double eps_m = std::max(p.eps_hit * step_m, 0.05);
    const double inv_step = 1.0 / std::max(step_m, 1e-6);
    const double sqrt_sig = (p.sigma > 1e-12) ? std::sqrt(p.sigma) : 0.0;
    double acc = 0.0;

    for (int w = 0; w < p.n_walks; ++w) {
        double x = sx, y = sy, z = sz;
        double wt = 1.0;
        double val = 0.0;

        for (int st = 0; st < p.max_steps; ++st) {
            // Check outer domain escape
            if (x <= 0.5 || x >= double(nx) - 1.5 ||
                y <= 0.5 || y >= double(ny) - 1.5 ||
                z <= 0.5 || z >= double(nz) - 1.5) {
                if (p.mode == 0) {
                    // Exterior air escaped to open sky / sides -> full exposure!
                    val = (y > 1.5) ? 1.0 : 0.25;
                } else {
                    // Interior rock reached outer domain anchor -> wet if inside seepage band
                    double yw = y0_world + y * step_m;
                    val = std::exp(-std::pow((yw - p.wet_y_world) / std::max(p.wet_band_m, 0.5), 2.0));
                }
                break;
            }

            double d_m = sample_sdf_3d(phi, nx, ny, nz, x, y, z);
            double R_m = (p.mode == 0) ? d_m : -d_m;

            if (R_m <= eps_m) {
                if (p.mode == 0) {
                    // Absorbed on another rock surface (occluded wall/overhang ceiling!)
                    val = 0.0;
                } else {
                    // Interior walk reached rock-air face -> Dirichlet u = 0 on dry face, 1 on wet seep band
                    double yw = y0_world + y * step_m;
                    val = 0.15 * std::exp(-std::pow((yw - p.wet_y_world) / std::max(p.wet_band_m, 0.5), 2.0));
                }
                break;
            }

            // Screened Poisson exact 3D ball survival weight: (sqrt(sigma)*R) / sinh(sqrt(sigma)*R)
            if (sqrt_sig > 0.0) {
                double a = sqrt_sig * R_m;
                if (a > 0.01) wt *= (a / std::sinh(a));
                if (wt < 1e-4) break;
            }

            double dx, dy, dz;
            uniform_sphere(rng, dx, dy, dz);
            double r_vox = R_m * inv_step;
            x += r_vox * dx;
            y += r_vox * dy;
            z += r_vox * dz;

            // Mode 1: hitting the wet perched aquifer layer inside solid rock acts as a Dirichlet source (u = 1)!
            if (p.mode == 1) {
                double yw = y0_world + y * step_m;
                if (std::fabs(yw - p.wet_y_world) <= 0.5 * p.wet_band_m) {
                    val = 1.0;
                    break;
                }
            }
        }
        acc += wt * val;
    }
    return clampd(acc / std::max(double(p.n_walks), 1.0), 0.0, 1.0);
}

// Compute Walk-on-Spheres 3D field across narrow band (or full volume if band_m <= 0) on 18 cores!
inline void solve_wos_sdf_volume(
    const float* phi,            // [nx * ny * nz] SDF in meters (phi < 0 solid, phi > 0 air)
    float* out_u,                // [nx * ny * nz] solved harmonic/screened-Poisson field in [0, 1]
    int nx, int ny, int nz,
    double step_m, double y0_world,
    double narrow_band_m,        // <= 0 evaluates everywhere; > 0 evaluates |phi| <= narrow_band_m (10x faster!)
    const WoSParams& p
) {
    const size_t total = size_t(nx) * size_t(ny) * size_t(nz);
    std::fill(out_u, out_u + total, (p.mode == 0) ? 1.0f : 0.0f);

    parallel_for(nx, [&](int ix0, int ix1, int) {
        for (int ix = ix0; ix < ix1; ++ix) {
            for (int iy = 0; iy < ny; ++iy) {
                for (int iz = 0; iz < nz; ++iz) {
                    size_t idx = (size_t(ix) * size_t(ny) + size_t(iy)) * size_t(nz) + size_t(iz);
                    double d = double(phi[idx]);
                    if (narrow_band_m > 0.0 && std::fabs(d) > narrow_band_m) {
                        out_u[idx] = (p.mode == 0) ? (d > 0.0 ? 1.0f : 0.0f) : 0.0f;
                        continue;
                    }
                    double sx = double(ix), sy = double(iy), sz = double(iz);
                    // Nudge boundary voxels slightly onto the valid side of the surface along exact SDF normal!
                    if ((p.mode == 0 && d <= p.eps_hit * step_m * 1.2) ||
                        (p.mode == 1 && d >= -p.eps_hit * step_m * 1.2)) {
                        double ngx, ngy, ngz;
                        sample_sdf_grad_3d(phi, nx, ny, nz, ix, iy, iz, ngx, ngy, ngz);
                        double sign = (p.mode == 0) ? 1.0 : -1.0;
                        double push = std::max(1.25, (std::fabs(d) / std::max(step_m, 1e-6)) + 0.9);
                        sx = clampd(sx + sign * push * ngx, 0.5, double(nx) - 1.5);
                        sy = clampd(sy + sign * push * ngy, 0.5, double(ny) - 1.5);
                        sz = clampd(sz + sign * push * ngz, 0.5, double(nz) - 1.5);
                    }
                    uint64_t pseed = p.seed ^ splitmix64(uint64_t(idx) + 1ULL);
                    out_u[idx] = float(eval_wos_point(phi, nx, ny, nz, step_m, y0_world, sx, sy, sz, p, pseed));
                }
            }
        }
    }, 4);
}

}  // namespace yomi::phys
