#pragma once
// Multithreaded C++17 Hermite QEF Dual Contouring (Ju et al. 2002) + 3D Fast-Sweeping Eikonal Redistance (Zhao 2005).
// Zero per-voxel heap allocations: exact register-resident 3x3 symmetric Jacobi eigensolver + parallel cell compaction.

#include "yomi_rt_common.h"

namespace yomi::rt {

inline float eikonal_update_1(float a, float b, float c, float h) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    float d = a + h;
    if (d <= b) return d;
    float s2 = a + b;
    float disc2 = 2.0f * h * h - (a - b) * (a - b);
    if (disc2 >= 0.0f) {
        d = 0.5f * (s2 + std::sqrt(disc2));
        if (d <= c) return d;
    }
    float s3 = a + b + c;
    float disc3 = s3 * s3 - 3.0f * (a * a + b * b + c * c - h * h);
    if (disc3 >= 0.0f) {
        return (s3 + std::sqrt(disc3)) * (1.0f / 3.0f);
    }
    return a + h;
}

inline void redistance_sdf_3d_cpp(
    const float* phi_in,
    float* phi_out,
    int nx, int ny, int nz,
    float step_m,
    int n_sweeps
) {
    const size_t N = size_t(nx) * size_t(ny) * size_t(nz);
    const size_t stride_x = size_t(ny) * size_t(nz);
    const size_t stride_y = size_t(nz);
    const float INF = 1e9f;

    std::vector<float> dist(N, INF);
    std::vector<int8_t> sgn(N, 1);
    std::vector<uint8_t> fixed_v(N, 0);

    parallel_for(nx, [&](int i0, int i1, int) {
        for (int i = i0; i < i1; ++i) {
            for (int j = 0; j < ny; ++j) {
                size_t base = size_t(i) * stride_x + size_t(j) * stride_y;
                for (int k = 0; k < nz; ++k) {
                    sgn[base + k] = (phi_in[base + k] >= 0.0f) ? int8_t(1) : int8_t(-1);
                }
            }
        }
    });

    // Sub-voxel zero-level-set locking across all 6-connected sign changes
    parallel_for(nx, [&](int i0, int i1, int) {
        const int di6[6] = {1, -1, 0, 0, 0, 0};
        const int dj6[6] = {0, 0, 1, -1, 0, 0};
        const int dk6[6] = {0, 0, 0, 0, 1, -1};
        for (int i = i0; i < i1; ++i) {
            for (int j = 0; j < ny; ++j) {
                size_t base = size_t(i) * stride_x + size_t(j) * stride_y;
                for (int k = 0; k < nz; ++k) {
                    size_t idx = base + size_t(k);
                    float v0 = phi_in[idx];
                    int8_t s0 = sgn[idx];
                    float best = INF;
                    for (int nb = 0; nb < 6; ++nb) {
                        int ii = i + di6[nb], jj = j + dj6[nb], kk = k + dk6[nb];
                        if (ii >= 0 && ii < nx && jj >= 0 && jj < ny && kk >= 0 && kk < nz) {
                            size_t nidx = size_t(ii) * stride_x + size_t(jj) * stride_y + size_t(kk);
                            if (sgn[nidx] != s0) {
                                float v1 = phi_in[nidx];
                                float denom = std::max(std::abs(v0 - v1), 1e-9f);
                                float d_loc = step_m * (std::abs(v0) / denom);
                                if (d_loc < best) best = d_loc;
                            }
                        }
                    }
                    if (best < INF * 0.5f) {
                        dist[idx] = best;
                        fixed_v[idx] = 1;
                    }
                }
            }
        }
    });

    const int dirs[8][9] = {
        {0, nx, 1, 0, ny, 1, 0, nz, 1},
        {nx - 1, -1, -1, 0, ny, 1, 0, nz, 1},
        {0, nx, 1, ny - 1, -1, -1, 0, nz, 1},
        {nx - 1, -1, -1, ny - 1, -1, -1, 0, nz, 1},
        {0, nx, 1, 0, ny, 1, nz - 1, -1, -1},
        {nx - 1, -1, -1, 0, ny, 1, nz - 1, -1, -1},
        {0, nx, 1, ny - 1, -1, -1, nz - 1, -1, -1},
        {nx - 1, -1, -1, ny - 1, -1, -1, nz - 1, -1, -1},
    };

    for (int sp = 0; sp < n_sweeps; ++sp) {
        for (int sw = 0; sw < 8; ++sw) {
            int i0 = dirs[sw][0], i1 = dirs[sw][1], si = dirs[sw][2];
            int j0 = dirs[sw][3], j1 = dirs[sw][4], sj = dirs[sw][5];
            int k0 = dirs[sw][6], k1 = dirs[sw][7], sk = dirs[sw][8];
            for (int i = i0; i != i1; i += si) {
                for (int j = j0; j != j1; j += sj) {
                    size_t base = size_t(i) * stride_x + size_t(j) * stride_y;
                    for (int k = k0; k != k1; k += sk) {
                        size_t idx = base + size_t(k);
                        if (fixed_v[idx]) continue;
                        float ax = INF, ay = INF, az = INF;
                        if (i > 0) ax = std::min(ax, dist[idx - stride_x]);
                        if (i + 1 < nx) ax = std::min(ax, dist[idx + stride_x]);
                        if (j > 0) ay = std::min(ay, dist[idx - stride_y]);
                        if (j + 1 < ny) ay = std::min(ay, dist[idx + stride_y]);
                        if (k > 0) az = std::min(az, dist[idx - 1]);
                        if (k + 1 < nz) az = std::min(az, dist[idx + 1]);
                        if (ax < INF * 0.5f || ay < INF * 0.5f || az < INF * 0.5f) {
                            float dn = eikonal_update_1(ax, ay, az, step_m);
                            if (dn < dist[idx]) dist[idx] = dn;
                        }
                    }
                }
            }
        }
    }

    parallel_for(nx, [&](int i0, int i1, int) {
        for (int i = i0; i < i1; ++i) {
            size_t base_i = size_t(i) * stride_x;
            for (size_t m = 0; m < stride_x; ++m) {
                phi_out[base_i + m] = float(sgn[base_i + m]) * dist[base_i + m];
            }
        }
    });
}

// Exact register-resident 3x3 symmetric Jacobi eigensolver (`A = V diag(d) V^T`, zero allocations!).
inline void symeig_3x3_jacobi(const double A_in[3][3], double evals[3], double V[3][3]) {
    double A[3][3] = {
        {A_in[0][0], A_in[0][1], A_in[0][2]},
        {A_in[1][0], A_in[1][1], A_in[1][2]},
        {A_in[2][0], A_in[2][1], A_in[2][2]},
    };
    V[0][0] = 1.0; V[0][1] = 0.0; V[0][2] = 0.0;
    V[1][0] = 0.0; V[1][1] = 1.0; V[1][2] = 0.0;
    V[2][0] = 0.0; V[2][1] = 0.0; V[2][2] = 1.0;

    for (int sweep = 0; sweep < 6; ++sweep) {
        const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        double off = std::abs(A[0][1]) + std::abs(A[0][2]) + std::abs(A[1][2]);
        if (off < 1e-15) break;
        for (int p_i = 0; p_i < 3; ++p_i) {
            int p = pairs[p_i][0], q = pairs[p_i][1];
            double apq = A[p][q];
            if (std::abs(apq) < 1e-15) continue;
            double diff = A[q][q] - A[p][p];
            double t;
            if (std::abs(apq) < 1e-18 * std::abs(diff)) {
                t = apq / diff;
            } else {
                double phi = 0.5 * diff / apq;
                t = 1.0 / (std::abs(phi) + std::sqrt(1.0 + phi * phi));
                if (phi < 0.0) t = -t;
            }
            double c = 1.0 / std::sqrt(1.0 + t * t);
            double s = t * c;
            double tau = s / (1.0 + c);
            A[p][p] -= t * apq;
            A[q][q] += t * apq;
            A[p][q] = 0.0;
            A[q][p] = 0.0;
            int r = 3 - p - q;
            double apr = A[p][r], aqr = A[q][r];
            A[p][r] = A[r][p] = apr - s * (aqr + tau * apr);
            A[q][r] = A[r][q] = aqr + s * (apr - tau * aqr);
            for (int k = 0; k < 3; ++k) {
                double vkp = V[k][p], vkq = V[k][q];
                V[k][p] = vkp - s * (vkq + tau * vkp);
                V[k][q] = vkq + s * (vkp - tau * vkq);
            }
        }
    }
    evals[0] = A[0][0];
    evals[1] = A[1][1];
    evals[2] = A[2][2];
}

inline void sample_grad_norm_3d(
    const float* phi,
    int nx, int ny, int nz,
    size_t sx, size_t sy,
    double fx, double fy, double fz,
    double& out_gx, double& out_gy, double& out_gz
) {
    int ix = clampi(int(std::floor(fx)), 1, std::max(1, nx - 3));
    int iy = clampi(int(std::floor(fy)), 1, std::max(1, ny - 3));
    int iz = clampi(int(std::floor(fz)), 1, std::max(1, nz - 3));
    double tx = clampd(fx - double(ix), 0.0, 1.0);
    double ty = clampd(fy - double(iy), 0.0, 1.0);
    double tz = clampd(fz - double(iz), 0.0, 1.0);

    double gx = 0.0, gy = 0.0, gz = 0.0;
    for (int dx = 0; dx <= 1; ++dx) {
        double wx = dx ? tx : (1.0 - tx);
        int ii = ix + dx;
        for (int dy = 0; dy <= 1; ++dy) {
            double wy = dy ? ty : (1.0 - ty);
            int jj = iy + dy;
            for (int dz = 0; dz <= 1; ++dz) {
                double wz = dz ? tz : (1.0 - tz);
                int kk = iz + dz;
                double w = wx * wy * wz;
                size_t idx = size_t(ii) * sx + size_t(jj) * sy + size_t(kk);
                gx += w * 0.5 * (double(phi[idx + sx]) - double(phi[idx - sx]));
                gy += w * 0.5 * (double(phi[idx + sy]) - double(phi[idx - sy]));
                gz += w * 0.5 * (double(phi[idx + 1]) - double(phi[idx - 1]));
            }
        }
    }
    double nm = std::sqrt(gx * gx + gy * gy + gz * gz);
    if (nm < 1e-9) {
        out_gx = 0.0; out_gy = 0.0; out_gz = 1.0;
    } else {
        double inv = 1.0 / nm;
        out_gx = gx * inv; out_gy = gy * inv; out_gz = gz * inv;
    }
}

inline void solve_qef_cell_3d(
    const double pts[12][3],
    const double nrms[12][3],
    int n_e,
    double i0, double j0, double k0,
    double svd_trunc,
    double& out_vx, double& out_vy, double& out_vz
) {
    double mx = 0.0, my = 0.0, mz = 0.0;
    for (int e = 0; e < n_e; ++e) {
        mx += pts[e][0]; my += pts[e][1]; mz += pts[e][2];
    }
    double inv_n = 1.0 / double(n_e);
    mx *= inv_n; my *= inv_n; mz *= inv_n;

    double ATA[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    double ATb[3] = {0, 0, 0};
    for (int e = 0; e < n_e; ++e) {
        double nx_e = nrms[e][0], ny_e = nrms[e][1], nz_e = nrms[e][2];
        double rhs = nx_e * (pts[e][0] - mx) + ny_e * (pts[e][1] - my) + nz_e * (pts[e][2] - mz);
        ATA[0][0] += nx_e * nx_e; ATA[0][1] += nx_e * ny_e; ATA[0][2] += nx_e * nz_e;
        ATA[1][0] += ny_e * nx_e; ATA[1][1] += ny_e * ny_e; ATA[1][2] += ny_e * nz_e;
        ATA[2][0] += nz_e * nx_e; ATA[2][1] += nz_e * ny_e; ATA[2][2] += nz_e * nz_e;
        ATb[0] += nx_e * rhs; ATb[1] += ny_e * rhs; ATb[2] += nz_e * rhs;
    }

    double evals[3], V[3][3];
    symeig_3x3_jacobi(ATA, evals, V);
    double lam_max = std::max({evals[0], evals[1], evals[2], 1e-12});
    double thresh = (svd_trunc * svd_trunc) * lam_max;

    double dx = 0.0, dy = 0.0, dz = 0.0;
    for (int q = 0; q < 3; ++q) {
        if (evals[q] > thresh) {
            double dot = V[0][q] * ATb[0] + V[1][q] * ATb[1] + V[2][q] * ATb[2];
            double c = dot / evals[q];
            dx += c * V[0][q];
            dy += c * V[1][q];
            dz += c * V[2][q];
        }
    }
    out_vx = clampd(mx + dx, i0, i0 + 1.0);
    out_vy = clampd(my + dy, j0, j0 + 1.0);
    out_vz = clampd(mz + dz, k0, k0 + 1.0);
}

struct DualContourMesh {
    std::vector<float> verts;    // 3 * n_verts (world space)
    std::vector<int32_t> faces;  // 3 * n_faces
};

inline DualContourMesh extract_dual_contour_cpp(
    const float* phi_raw,
    int nx, int ny, int nz,
    double ox_m, double oy_m, double oz_m,
    double step_m,
    float iso,
    double svd_trunc,
    bool do_redistance
) {
    DualContourMesh mesh;
    if (nx < 3 || ny < 3 || nz < 3) return mesh;

    std::vector<float> red_buf;
    const float* phi = phi_raw;
    if (do_redistance) {
        red_buf.resize(size_t(nx) * size_t(ny) * size_t(nz));
        redistance_sdf_3d_cpp(phi_raw, red_buf.data(), nx, ny, nz, float(step_m), 2);
        phi = red_buf.data();
    }

    const int cx = nx - 1, cy = ny - 1, cz = nz - 1;
    const size_t sx = size_t(ny) * size_t(nz);
    const size_t sy = size_t(nz);
    const size_t c_sx = size_t(cy) * size_t(cz);
    const size_t c_sy = size_t(cz);

    const size_t ucx = static_cast<size_t>(cx);
    std::vector<int32_t> cell_vid(ucx * c_sx, -1);
    std::vector<std::vector<float>> slice_verts(ucx);
    std::vector<std::vector<size_t>> slice_cidx(ucx);

    static const int edge_v0[12][3] = {
        {0, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 1, 1},
        {0, 0, 0}, {1, 0, 0}, {0, 0, 1}, {1, 0, 1},
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
    };
    static const int edge_v1[12][3] = {
        {1, 0, 0}, {1, 1, 0}, {1, 0, 1}, {1, 1, 1},
        {0, 1, 0}, {1, 1, 0}, {0, 1, 1}, {1, 1, 1},
        {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1},
    };

    // Pass 1: Parallel active-cell Hermite QEF vertex solve per X-slice
    parallel_for(cx, [&](int i0, int i1, int) {
        double pts[12][3];
        double nrms[12][3];
        for (int i = i0; i < i1; ++i) {
            auto& sv = slice_verts[size_t(i)];
            auto& sc = slice_cidx[size_t(i)];
            for (int j = 0; j < cy; ++j) {
                for (int k = 0; k < cz; ++k) {
                    size_t p000 = size_t(i) * sx + size_t(j) * sy + size_t(k);
                    bool s0 = (phi[p000] >= iso);
                    bool same = (
                        ((phi[p000 + 1] >= iso) == s0) &&
                        ((phi[p000 + sy] >= iso) == s0) &&
                        ((phi[p000 + sy + 1] >= iso) == s0) &&
                        ((phi[p000 + sx] >= iso) == s0) &&
                        ((phi[p000 + sx + 1] >= iso) == s0) &&
                        ((phi[p000 + sx + sy] >= iso) == s0) &&
                        ((phi[p000 + sx + sy + 1] >= iso) == s0)
                    );
                    if (same) continue;

                    int n_e = 0;
                    for (int e = 0; e < 12; ++e) {
                        int a0 = i + edge_v0[e][0], a1 = j + edge_v0[e][1], a2 = k + edge_v0[e][2];
                        int b0 = i + edge_v1[e][0], b1 = j + edge_v1[e][1], b2 = k + edge_v1[e][2];
                        double va = double(phi[size_t(a0) * sx + size_t(a1) * sy + size_t(a2)]) - double(iso);
                        double vb = double(phi[size_t(b0) * sx + size_t(b1) * sy + size_t(b2)]) - double(iso);
                        if ((va >= 0.0) != (vb >= 0.0)) {
                            double denom = va - vb;
                            double t = (std::abs(denom) > 1e-12) ? (va / denom) : 0.5;
                            double px = double(a0) + t * double(b0 - a0);
                            double py = double(a1) + t * double(b1 - a1);
                            double pz = double(a2) + t * double(b2 - a2);
                            double gnx, gny, gnz;
                            sample_grad_norm_3d(phi, nx, ny, nz, sx, sy, px, py, pz, gnx, gny, gnz);
                            pts[n_e][0] = px; pts[n_e][1] = py; pts[n_e][2] = pz;
                            nrms[n_e][0] = gnx; nrms[n_e][1] = gny; nrms[n_e][2] = gnz;
                            ++n_e;
                        }
                    }
                    if (n_e > 0) {
                        double vx, vy, vz;
                        solve_qef_cell_3d(pts, nrms, n_e, double(i), double(j), double(k), svd_trunc, vx, vy, vz);
                        sv.push_back(float(vx * step_m + ox_m));
                        sv.push_back(float(vy * step_m + oy_m));
                        sv.push_back(float(vz * step_m + oz_m));
                        sc.push_back(size_t(i) * c_sx + size_t(j) * c_sy + size_t(k));
                    }
                }
            }
        }
    });

    // Prefix-sum vertex IDs deterministically
    std::vector<int32_t> slice_vbase(size_t(cx + 1), 0);
    for (int i = 0; i < cx; ++i) {
        slice_vbase[size_t(i + 1)] = slice_vbase[size_t(i)] + int32_t(slice_cidx[size_t(i)].size());
    }
    int32_t total_verts = slice_vbase[size_t(cx)];
    mesh.verts.resize(size_t(total_verts) * 3u);

    parallel_for(cx, [&](int i0, int i1, int) {
        for (int i = i0; i < i1; ++i) {
            int32_t vbase = slice_vbase[size_t(i)];
            const auto& sv = slice_verts[size_t(i)];
            const auto& sc = slice_cidx[size_t(i)];
            if (!sv.empty()) {
                std::memcpy(mesh.verts.data() + size_t(vbase) * 3u, sv.data(), sv.size() * sizeof(float));
                for (size_t m = 0; m < sc.size(); ++m) {
                    cell_vid[sc[m]] = vbase + int32_t(m);
                }
            }
        }
    });

    // Pass 2: Parallel quad/triangle emission per X-slice
    std::vector<std::vector<int32_t>> slice_faces(ucx);
    parallel_for(cx, [&](int i0, int i1, int) {
        for (int i = i0; i < i1; ++i) {
            auto& sf = slice_faces[size_t(i)];
            // X-edges starting at i
            for (int j = 1; j < cy; ++j) {
                for (int k = 1; k < cz; ++k) {
                    float va = phi[size_t(i) * sx + size_t(j) * sy + size_t(k)] - iso;
                    float vb = phi[size_t(i + 1) * sx + size_t(j) * sy + size_t(k)] - iso;
                    if ((va >= 0.0f) == (vb >= 0.0f)) continue;
                    int32_t v00 = cell_vid[size_t(i) * c_sx + size_t(j - 1) * c_sy + size_t(k - 1)];
                    int32_t v10 = cell_vid[size_t(i) * c_sx + size_t(j) * c_sy + size_t(k - 1)];
                    int32_t v11 = cell_vid[size_t(i) * c_sx + size_t(j) * c_sy + size_t(k)];
                    int32_t v01 = cell_vid[size_t(i) * c_sx + size_t(j - 1) * c_sy + size_t(k)];
                    if (v00 < 0 || v10 < 0 || v11 < 0 || v01 < 0) continue;
                    if (va < 0.0f) {
                        sf.insert(sf.end(), {v00, v10, v11, v00, v11, v01});
                    } else {
                        sf.insert(sf.end(), {v00, v11, v10, v00, v01, v11});
                    }
                }
            }
            if (i >= 1) {
                // Y-edges at i
                for (int j = 0; j < cy; ++j) {
                    for (int k = 1; k < cz; ++k) {
                        float va = phi[size_t(i) * sx + size_t(j) * sy + size_t(k)] - iso;
                        float vb = phi[size_t(i) * sx + size_t(j + 1) * sy + size_t(k)] - iso;
                        if ((va >= 0.0f) == (vb >= 0.0f)) continue;
                        int32_t v00 = cell_vid[size_t(i - 1) * c_sx + size_t(j) * c_sy + size_t(k - 1)];
                        int32_t v01 = cell_vid[size_t(i - 1) * c_sx + size_t(j) * c_sy + size_t(k)];
                        int32_t v11 = cell_vid[size_t(i) * c_sx + size_t(j) * c_sy + size_t(k)];
                        int32_t v10 = cell_vid[size_t(i) * c_sx + size_t(j) * c_sy + size_t(k - 1)];
                        if (v00 < 0 || v10 < 0 || v11 < 0 || v01 < 0) continue;
                        if (va < 0.0f) {
                            sf.insert(sf.end(), {v00, v01, v11, v00, v11, v10});
                        } else {
                            sf.insert(sf.end(), {v00, v11, v01, v00, v10, v11});
                        }
                    }
                }
                // Z-edges at i
                for (int j = 1; j < cy; ++j) {
                    for (int k = 0; k < cz; ++k) {
                        float va = phi[size_t(i) * sx + size_t(j) * sy + size_t(k)] - iso;
                        float vb = phi[size_t(i) * sx + size_t(j) * sy + size_t(k + 1)] - iso;
                        if ((va >= 0.0f) == (vb >= 0.0f)) continue;
                        int32_t v00 = cell_vid[size_t(i - 1) * c_sx + size_t(j - 1) * c_sy + size_t(k)];
                        int32_t v10 = cell_vid[size_t(i) * c_sx + size_t(j - 1) * c_sy + size_t(k)];
                        int32_t v11 = cell_vid[size_t(i) * c_sx + size_t(j) * c_sy + size_t(k)];
                        int32_t v01 = cell_vid[size_t(i - 1) * c_sx + size_t(j) * c_sy + size_t(k)];
                        if (v00 < 0 || v10 < 0 || v11 < 0 || v01 < 0) continue;
                        if (va < 0.0f) {
                            sf.insert(sf.end(), {v00, v10, v11, v00, v11, v01});
                        } else {
                            sf.insert(sf.end(), {v00, v11, v10, v00, v01, v11});
                        }
                    }
                }
            }
        }
    });

    size_t total_f_ints = 0;
    for (int i = 0; i < cx; ++i) total_f_ints += slice_faces[size_t(i)].size();
    mesh.faces.resize(total_f_ints);
    size_t off = 0;
    for (int i = 0; i < cx; ++i) {
        const auto& sf = slice_faces[size_t(i)];
        if (!sf.empty()) {
            std::memcpy(mesh.faces.data() + off, sf.data(), sf.size() * sizeof(int32_t));
            off += sf.size();
        }
    }
    return mesh;
}

}  // namespace yomi::rt
