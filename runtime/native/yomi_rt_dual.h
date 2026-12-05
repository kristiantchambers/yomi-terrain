#pragma once
// Multithreaded C++17 Manifold Dual Contouring (`yomi::dual` from Pilgrim) + 3D Fast-Sweeping Eikonal Redistance.
// Replaces the legacy 1-vertex-per-cell `yomi_rt_dual_contour.h` ("one path per job") so standalone `yomi-terrain`,
// Blender proofs, and engine plugins run the exact same Nielson-saddle + manifold-guarded `yomi::dual` kernel as Pilgrim.

#include "yomi_rt_common.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#endif
#include "yomi_dual_block.h"
#include "yomi_dual_refine.h"
#include "yomi_dual_crossing_cache.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include <unordered_map>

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

// Continuous trilinear SDF oracle over `phi - iso` for `yomi::dual`'s Adaptive crease/corner refinement:
// Planar cells skip this completely (0 calls); creased/corner cells evaluate exact local voxel trilinear
// density + gradient so 90-degree joint dihedrals, bedding ledges, and thin ribs never blur across medial axes.
struct TrilinearPhiField {
    const float* phi = nullptr;
    int nx = 0, ny = 0, nz = 0;
    size_t sy_sz = 0, sz_s = 0;
    double inv_step = 1.0;
    double iso = 0.0;

    struct Sample {
        double density = 0.0;
        yomi::hermite::Vec normal{0.0, 1.0, 0.0};
        bool normal_valid = true;
        uint64_t owner = 0, boundary = 0;
        int material = -1;
    };

    inline double at_clamped(int i, int j, int k) const {
        i = std::clamp(i, 0, nx - 1);
        j = std::clamp(j, 0, ny - 1);
        k = std::clamp(k, 0, nz - 1);
        return double(phi[size_t(i) * sy_sz + size_t(j) * sz_s + size_t(k)]) - iso;
    }

    inline double density(const yomi::hermite::Vec& p) const {
        const double u = std::clamp(p[0] * inv_step, 0.0, double(nx - 1));
        const double v = std::clamp(p[1] * inv_step, 0.0, double(ny - 1));
        const double w = std::clamp(p[2] * inv_step, 0.0, double(nz - 1));
        const int i = std::clamp(int(std::floor(u)), 0, nx - 2);
        const int j = std::clamp(int(std::floor(v)), 0, ny - 2);
        const int k = std::clamp(int(std::floor(w)), 0, nz - 2);
        const double fx = u - double(i), fy = v - double(j), fz = w - double(k);

        const double c000 = at_clamped(i, j, k);
        const double c100 = at_clamped(i + 1, j, k);
        const double c010 = at_clamped(i, j + 1, k);
        const double c110 = at_clamped(i + 1, j + 1, k);
        const double c001 = at_clamped(i, j, k + 1);
        const double c101 = at_clamped(i + 1, j, k + 1);
        const double c011 = at_clamped(i, j + 1, k + 1);
        const double c111 = at_clamped(i + 1, j + 1, k + 1);

        const double c00 = c000 * (1.0 - fx) + c100 * fx;
        const double c10 = c010 * (1.0 - fx) + c110 * fx;
        const double c01 = c001 * (1.0 - fx) + c101 * fx;
        const double c11 = c011 * (1.0 - fx) + c111 * fx;
        const double c0 = c00 * (1.0 - fy) + c10 * fy;
        const double c1 = c01 * (1.0 - fy) + c11 * fy;
        return c0 * (1.0 - fz) + c1 * fz;
    }

    inline Sample operator()(const yomi::hermite::Vec& p) const {
        const double u = std::clamp(p[0] * inv_step, 0.0, double(nx - 1));
        const double v = std::clamp(p[1] * inv_step, 0.0, double(ny - 1));
        const double w = std::clamp(p[2] * inv_step, 0.0, double(nz - 1));
        const int i = std::clamp(int(std::floor(u)), 0, nx - 2);
        const int j = std::clamp(int(std::floor(v)), 0, ny - 2);
        const int k = std::clamp(int(std::floor(w)), 0, nz - 2);
        const double fx = u - double(i), fy = v - double(j), fz = w - double(k);

        const double c000 = at_clamped(i, j, k);
        const double c100 = at_clamped(i + 1, j, k);
        const double c010 = at_clamped(i, j + 1, k);
        const double c110 = at_clamped(i + 1, j + 1, k);
        const double c001 = at_clamped(i, j, k + 1);
        const double c101 = at_clamped(i + 1, j, k + 1);
        const double c011 = at_clamped(i, j + 1, k + 1);
        const double c111 = at_clamped(i + 1, j + 1, k + 1);

        const double c00 = c000 * (1.0 - fx) + c100 * fx;
        const double c10 = c010 * (1.0 - fx) + c110 * fx;
        const double c01 = c001 * (1.0 - fx) + c101 * fx;
        const double c11 = c011 * (1.0 - fx) + c111 * fx;
        const double c0 = c00 * (1.0 - fy) + c10 * fy;
        const double c1 = c01 * (1.0 - fy) + c11 * fy;

        const double dfx = ((c100 - c000) * (1.0 - fy) + (c110 - c010) * fy) * (1.0 - fz)
                         + ((c101 - c001) * (1.0 - fy) + (c111 - c011) * fy) * fz;
        const double dfy = (c10 - c00) * (1.0 - fz) + (c11 - c01) * fz;
        const double dfz = c1 - c0;

        Sample s;
        s.density = c0 * (1.0 - fz) + c1 * fz;
        const double gl = std::hypot(dfx, std::hypot(dfy, dfz));
        if (gl > 1e-12 && std::isfinite(gl)) {
            s.normal = {dfx / gl, dfy / gl, dfz / gl};
            s.normal_valid = true;
        } else {
            s.normal_valid = false;
        }
        return s;
    }
};

struct GlobalDualVertexKey {
    int64_t cx;
    int64_t cy;
    int64_t cz;
    uint32_t comp;
    bool operator==(const GlobalDualVertexKey& o) const noexcept {
        return cx == o.cx && cy == o.cy && cz == o.cz && comp == o.comp;
    }
};

struct GlobalDualVertexKeyHash {
    size_t operator()(const GlobalDualVertexKey& k) const noexcept {
        uint64_t h = uint64_t(k.cx) * 0x9E3779B97F4A7C15ULL;
        h ^= uint64_t(k.cy) * 0xBF58476D1CE4E5B9ULL + (h << 6) + (h >> 2);
        h ^= uint64_t(k.cz) * 0x94D049BB133111EBULL + (h << 6) + (h >> 2);
        h ^= uint64_t(k.comp) * 0x2545F4914F6CDD1DULL + (h << 6) + (h >> 2);
        return size_t(h);
    }
};

inline std::vector<std::pair<int, int>> build_block_spans(int total_cells, int tile = 32) {
    std::vector<std::pair<int, int>> spans;
    if (total_cells <= 48) {
        spans.push_back({0, total_cells});
        return spans;
    }
    int pos = 0;
    while (pos < total_cells) {
        int rem = total_cells - pos;
        int len = (rem <= tile + 12) ? rem : tile;
        spans.push_back({pos, len});
        pos += len;
    }
    return spans;
}

inline void extract_dual_contour_cpp(
    const float* phi_raw,
    int nx, int ny, int nz,
    double ox_m, double oy_m, double oz_m,
    double step_m,
    float iso,
    double svd_trunc,
    bool do_redistance,
    std::vector<float>& verts_out,
    std::vector<int32_t>& faces_out
) {
    verts_out.clear();
    faces_out.clear();
    if (nx < 3 || ny < 3 || nz < 3 || !(step_m > 0.0)) return;

    const size_t N = size_t(nx) * size_t(ny) * size_t(nz);
    std::vector<float> phi_redist;
    const float* phi = phi_raw;
    float eff_iso = iso;
    if (do_redistance) {
        std::vector<float> shifted;
        const float* src = phi_raw;
        if (iso != 0.0f) {
            shifted.resize(N);
            for (size_t i = 0; i < N; ++i) shifted[i] = phi_raw[i] - iso;
            src = shifted.data();
        }
        phi_redist.resize(N);
        redistance_sdf_3d_cpp(src, phi_redist.data(), nx, ny, nz, float(step_m), 2);
        phi = phi_redist.data();
        eff_iso = 0.0f;
    }

    const auto x_spans = build_block_spans(nx - 1, 32);
    const auto y_spans = build_block_spans(ny - 1, 32);
    const auto z_spans = build_block_spans(nz - 1, 32);

    struct BlockJob {
        int bx0, cx;
        int by0, cy;
        int bz0, cz;
    };
    std::vector<BlockJob> jobs;
    jobs.reserve(x_spans.size() * y_spans.size() * z_spans.size());
    for (const auto& xs : x_spans) {
        for (const auto& ys : y_spans) {
            for (const auto& zs : z_spans) {
                jobs.push_back({xs.first, xs.second, ys.first, ys.second, zs.first, zs.second});
            }
        }
    }

    const size_t stride_x = size_t(ny) * size_t(nz);
    const size_t stride_y = size_t(nz);

    TrilinearPhiField field;
    field.phi = phi;
    field.nx = nx;
    field.ny = ny;
    field.nz = nz;
    field.sy_sz = stride_x;
    field.sz_s = stride_y;
    field.inv_step = 1.0 / step_m;
    field.iso = double(eff_iso);

    // Map caller's svd_trunc cleanly: small svd_trunc preserves razor-sharp corners/creases.
    const double qef_trunc = std::clamp(svd_trunc, 1e-10, 0.25);

    const int n_jobs = int(jobs.size());
    const size_t u_jobs = static_cast<size_t>(n_jobs);
    std::vector<yomi::dual::Mesh> block_meshes(u_jobs);

    parallel_for(n_jobs, [&](int j_begin, int j_end, int) {
        thread_local std::vector<float> pad_buf;
        for (int jb = j_begin; jb < j_end; ++jb) {
            const BlockJob& job = jobs[size_t(jb)];

            // Fast sign check over [bx0..bx0+cx] x [by0..by0+cy] x [bz0..bz0+cz]: skip pure solid or pure air blocks!
            bool has_neg = false, has_pos = false;
            for (int ix = job.bx0; ix <= job.bx0 + job.cx && !(has_neg && has_pos); ++ix) {
                const size_t bx = size_t(ix) * stride_x;
                for (int iy = job.by0; iy <= job.by0 + job.cy && !(has_neg && has_pos); ++iy) {
                    const float* row = phi + bx + size_t(iy) * stride_y + size_t(job.bz0);
                    for (int iz = 0; iz <= job.cz; ++iz) {
                        if (row[iz] < eff_iso) has_neg = true;
                        else has_pos = true;
                    }
                }
            }
            if (!(has_neg && has_pos)) continue;

            constexpr int apron_lo = 2;
            constexpr int apron_hi = 1;
            const int dx = job.cx + apron_lo + apron_hi + 1;
            const int dy = job.cy + apron_lo + apron_hi + 1;
            const int dz = job.cz + apron_lo + apron_hi + 1;

            yomi::dual::Settings settings;
            settings.cells = {job.cx, job.cy, job.cz};
            settings.apron_low = apron_lo;
            settings.apron_high = apron_hi;
            settings.spacing = step_m;
            settings.origin_cell = {int64_t(job.bx0), int64_t(job.by0), int64_t(job.bz0)};
            settings.source = yomi::dual::HermiteSource::Adaptive;
            settings.adaptive_flatness = 0.03;
            settings.adaptive_verify = false;
            settings.qef_truncation = qef_trunc;
            settings.smooth_cone = 0.88;
            settings.corner_cone = 0.70;
            settings.smooth_bias = 0.02;
            settings.manifold_guard = true;
            settings.eikonal_normalize = true;
            settings.lattice_shading_normals = true;
            settings.fingerprint = false;

            const bool interior_zero_iso = (
                eff_iso == 0.0f &&
                job.bx0 >= apron_lo && (job.bx0 + job.cx + apron_hi) < nx &&
                job.by0 >= apron_lo && (job.by0 + job.cy + apron_hi) < ny &&
                job.bz0 >= apron_lo && (job.bz0 + job.cz + apron_hi) < nz
            );

            yomi::dual::Lattice<float> lat;
            lat.dims = {dx, dy, dz};
            if (interior_zero_iso) {
                lat.data = phi
                         + size_t(job.bx0 - apron_lo) * stride_x
                         + size_t(job.by0 - apron_lo) * stride_y
                         + size_t(job.bz0 - apron_lo);
                lat.stride = {std::ptrdiff_t(stride_x), std::ptrdiff_t(stride_y), std::ptrdiff_t(1)};
            } else {
                pad_buf.resize(size_t(dx) * size_t(dy) * size_t(dz));
                const size_t p_sx = size_t(dy) * size_t(dz);
                const size_t p_sy = size_t(dz);
                for (int lx = 0; lx < dx; ++lx) {
                    const int gx = std::clamp(job.bx0 - apron_lo + lx, 0, nx - 1);
                    const size_t src_x = size_t(gx) * stride_x;
                    const size_t dst_x = size_t(lx) * p_sx;
                    for (int ly = 0; ly < dy; ++ly) {
                        const int gy = std::clamp(job.by0 - apron_lo + ly, 0, ny - 1);
                        const float* src_row = phi + src_x + size_t(gy) * stride_y;
                        float* dst_row = pad_buf.data() + dst_x + size_t(ly) * p_sy;
                        for (int lz = 0; lz < dz; ++lz) {
                            const int gz = std::clamp(job.bz0 - apron_lo + lz, 0, nz - 1);
                            dst_row[lz] = src_row[gz] - eff_iso;
                        }
                    }
                }
                lat.data = pad_buf.data();
                lat.stride = {std::ptrdiff_t(p_sx), std::ptrdiff_t(p_sy), std::ptrdiff_t(1)};
            }

            yomi::dual::build_into(settings, lat, field, block_meshes[size_t(jb)]);
        }
    });

    // Weld shared block-boundary vertices using exact integer (cell_x, cell_y, cell_z, component) provenance!
    size_t est_verts = 0, est_tris = 0;
    for (const auto& bm : block_meshes) {
        if (!bm.ok) continue;
        est_verts += bm.vertices.size();
        est_tris += bm.triangles.size();
    }
    if (est_tris == 0) return;

    verts_out.reserve(est_verts * 3);
    faces_out.reserve(est_tris * 3);

    const bool multi_block = (n_jobs > 1);
    std::unordered_map<GlobalDualVertexKey, int32_t, GlobalDualVertexKeyHash> seam_map;
    if (multi_block) seam_map.reserve(est_verts / 4 + 64);

    std::vector<int32_t> local_to_global;
    for (int jb = 0; jb < n_jobs; ++jb) {
        const auto& bm = block_meshes[size_t(jb)];
        if (!bm.ok || bm.triangles.empty()) continue;
        const BlockJob& job = jobs[size_t(jb)];

        const size_t nv = bm.vertices.size();
        local_to_global.resize(nv);
        for (size_t vi = 0; vi < nv; ++vi) {
            const auto& v = bm.vertices[vi];
            if (!multi_block) {
                int32_t gid = int32_t(verts_out.size() / 3);
                verts_out.push_back(float(ox_m + v[0]));
                verts_out.push_back(float(oy_m + v[1]));
                verts_out.push_back(float(oz_m + v[2]));
                local_to_global[vi] = gid;
                continue;
            }
            const auto& info = bm.provenance[vi];
            const int64_t lx = info.cell[0] - int64_t(job.bx0);
            const int64_t ly = info.cell[1] - int64_t(job.by0);
            const int64_t lz = info.cell[2] - int64_t(job.bz0);
            const bool on_seam = (
                (job.bx0 > 0 && lx <= 0) || (job.bx0 + job.cx < nx - 1 && lx >= int64_t(job.cx) - 1) ||
                (job.by0 > 0 && ly <= 0) || (job.by0 + job.cy < ny - 1 && ly >= int64_t(job.cy) - 1) ||
                (job.bz0 > 0 && lz <= 0) || (job.bz0 + job.cz < nz - 1 && lz >= int64_t(job.cz) - 1)
            );
            if (!on_seam) {
                int32_t gid = int32_t(verts_out.size() / 3);
                verts_out.push_back(float(ox_m + v[0]));
                verts_out.push_back(float(oy_m + v[1]));
                verts_out.push_back(float(oz_m + v[2]));
                local_to_global[vi] = gid;
            } else {
                GlobalDualVertexKey key{info.cell[0], info.cell[1], info.cell[2], info.component};
                auto it = seam_map.find(key);
                if (it != seam_map.end()) {
                    local_to_global[vi] = it->second;
                } else {
                    int32_t gid = int32_t(verts_out.size() / 3);
                    verts_out.push_back(float(ox_m + v[0]));
                    verts_out.push_back(float(oy_m + v[1]));
                    verts_out.push_back(float(oz_m + v[2]));
                    seam_map.emplace(key, gid);
                    local_to_global[vi] = gid;
                }
            }
        }

        for (const auto& tri : bm.triangles) {
            const int32_t i0 = local_to_global[tri.vertices[0]];
            const int32_t i1 = local_to_global[tri.vertices[1]];
            const int32_t i2 = local_to_global[tri.vertices[2]];
            if (i0 == i1 || i1 == i2 || i2 == i0) continue;
            faces_out.push_back(i0);
            faces_out.push_back(i1);
            faces_out.push_back(i2);
        }
    }
}

}  // namespace yomi::rt
