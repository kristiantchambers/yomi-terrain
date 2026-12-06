#pragma once
// Single-Header Zero-Link C++17 Plug-and-Play SDK for Yomi-Terrain (`include/yomi_terrain_sdk.h`).
//
// Drop this single header into Pilgrim, Godot GDExtension, Unreal Engine 5, Unity Native Plugin, or any C++17 host:
//   - Zero build-system link dependency required (`dlopen` on macOS/Linux, `LoadLibraryA` on Windows).
//   - Forward-compatible ABI negotiation (`abi >= 1` never breaks on minor/major SDK upgrades!).
//   - Built-in thread-safe 512 m LRU `TileFeatureCache` + one-call halo-aware 3D chunk carver (`carve_chunk_3d`).
//   - Direct access to Manifold Dual Contouring (`yomi::dual`), coupled v2 hydrology, and 5-channel surface materials.

#include "yomi_runtime.h"

#ifdef __cplusplus
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace yomi {
namespace sdk {

enum RockStyle : int32_t {
    STYLE_SEDIMENTARY         = 0,
    STYLE_COASTAL_NOTCH       = 1,
    STYLE_KARST_TOWER         = 2,
    STYLE_COLUMNAR_BASALT     = 3,
    STYLE_GRANITE_EXFOLIATION = 4,
    STYLE_AEOLIAN_SANDSTONE   = 5,
};

enum HydroFeatureType : int32_t {
    HYDRO_SLOT_CANYON      = 0,
    HYDRO_WATERFALL_GROTTO = 1,
    HYDRO_RIVER_BRIDGE     = 2,
};

struct Runtime {
    bool loaded = false;
    int32_t abi = 0;
    std::string version_str;
    std::string loaded_path;
    void* handle = nullptr;

    // ABI v1 core symbols
    decltype(&::yomi_rt_version) version = nullptr;
    decltype(&::yomi_rt_abi_version) abi_version = nullptr;
    decltype(&::yomi_rt_mesh_num_verts) mesh_num_verts = nullptr;
    decltype(&::yomi_rt_mesh_num_faces) mesh_num_faces = nullptr;
    decltype(&::yomi_rt_mesh_has_colors) mesh_has_colors = nullptr;
    decltype(&::yomi_rt_mesh_copy) mesh_copy = nullptr;
    decltype(&::yomi_rt_mesh_free) mesh_free = nullptr;
    decltype(&::yomi_rt_dual_contour) dual_contour = nullptr;
    decltype(&::yomi_rt_eval_alcoves_3d) eval_alcoves_3d = nullptr;
    decltype(&::yomi_rt_eval_arches_3d) eval_arches_3d = nullptr;
    decltype(&::yomi_rt_add_overhang_recess_3d) add_overhang_recess_3d = nullptr;
    decltype(&::yomi_rt_solve_hydrology) solve_hydrology = nullptr;
    decltype(&::yomi_rt_biome_run) biome_run = nullptr;

    // ABI v2 extended symbols (populated automatically when `abi >= 2`)
    decltype(&::yomi_rt_max_overhang_reach_m) max_overhang_reach_m = nullptr;
    decltype(&::yomi_rt_plan_tile_features) plan_tile_features = nullptr;
    decltype(&::yomi_rt_carve_chunk_3d) carve_chunk_3d = nullptr;
    decltype(&::yomi_rt_solve_hydrology_v2) solve_hydrology_v2 = nullptr;
    decltype(&::yomi_rt_surface_materials) surface_materials = nullptr;
    decltype(&::yomi_rt_biome_extras_run) biome_extras_run = nullptr;

    // ABI v3 extended symbols (populated automatically when `abi >= 3`)
    decltype(&::yomi_rt_eval_hydro_undercuts_3d) eval_hydro_undercuts_3d = nullptr;
    decltype(&::yomi_rt_plan_hydro_features) plan_hydro_features = nullptr;
    decltype(&::yomi_rt_carve_chunk_3d_v3) carve_chunk_3d_v3 = nullptr;
    decltype(&::yomi_rt_biome_v3_run) biome_v3_run = nullptr;

    static const Runtime& get(const char* explicit_sdk_or_lib_path = nullptr) {
        static Runtime instance = load_from_candidates(explicit_sdk_or_lib_path);
        return instance;
    }

    static Runtime load_from_candidates(const char* explicit_path = nullptr) {
        Runtime r;
        const char* ext =
#if defined(_WIN32)
            ".dll";
        const char* prefix = "";
#elif defined(__APPLE__)
            ".dylib";
        const char* prefix = "lib";
#else
            ".so";
        const char* prefix = "lib";
#endif
        const std::string lib_file = std::string(prefix) + "yomi_runtime" + ext;
        std::vector<std::string> cands;
        auto add_root_or_file = [&](const std::string& p) {
            if (p.empty()) return;
            cands.push_back(p);
            cands.push_back(p + "/lib/" + lib_file);
            cands.push_back(p + "/" + lib_file);
        };

        if (explicit_path && *explicit_path) add_root_or_file(explicit_path);
        for (const char* env_k : {"YOMI_TERRAIN_RUNTIME", "YOMI_TERRAIN_SDK", "YOMI_V010_RUNTIME"}) {
            if (const char* v = std::getenv(env_k); v && *v) add_root_or_file(v);
        }
        if (const char* td = std::getenv("YOMI_TERRAIN_DIFFUSION_RUNTIME"); td && *td) {
            std::string s(td);
            size_t sl = s.find_last_of("/\\");
            std::string dir = (sl != std::string::npos) ? s.substr(0, sl) : ".";
            add_root_or_file(dir);
        }
        // Standard Pilgrim & engine plugin relative search locations:
        cands.push_back("build/tdrt/bin/lib/" + lib_file);
        cands.push_back("../build/tdrt/bin/lib/" + lib_file);
        cands.push_back("lib/" + lib_file);
        cands.push_back(lib_file);

        for (const std::string& path : cands) {
            void* h = open_lib(path.c_str());
            if (!h) continue;
            auto ver_fn = sym<decltype(&::yomi_rt_version)>(h, "yomi_rt_version");
            auto abi_fn = sym<decltype(&::yomi_rt_abi_version)>(h, "yomi_rt_abi_version");
            if (!ver_fn || !abi_fn || abi_fn() < 1) {
                close_lib(h);
                continue;
            }
            r.handle = h;
            r.version = ver_fn;
            r.abi_version = abi_fn;
            r.abi = abi_fn();
            r.version_str = ver_fn() ? ver_fn() : "";
            r.loaded_path = path;

            r.mesh_num_verts = sym<decltype(&::yomi_rt_mesh_num_verts)>(h, "yomi_rt_mesh_num_verts");
            r.mesh_num_faces = sym<decltype(&::yomi_rt_mesh_num_faces)>(h, "yomi_rt_mesh_num_faces");
            r.mesh_has_colors = sym<decltype(&::yomi_rt_mesh_has_colors)>(h, "yomi_rt_mesh_has_colors");
            r.mesh_copy = sym<decltype(&::yomi_rt_mesh_copy)>(h, "yomi_rt_mesh_copy");
            r.mesh_free = sym<decltype(&::yomi_rt_mesh_free)>(h, "yomi_rt_mesh_free");
            r.dual_contour = sym<decltype(&::yomi_rt_dual_contour)>(h, "yomi_rt_dual_contour");
            r.eval_alcoves_3d = sym<decltype(&::yomi_rt_eval_alcoves_3d)>(h, "yomi_rt_eval_alcoves_3d");
            r.eval_arches_3d = sym<decltype(&::yomi_rt_eval_arches_3d)>(h, "yomi_rt_eval_arches_3d");
            r.add_overhang_recess_3d = sym<decltype(&::yomi_rt_add_overhang_recess_3d)>(h, "yomi_rt_add_overhang_recess_3d");
            r.solve_hydrology = sym<decltype(&::yomi_rt_solve_hydrology)>(h, "yomi_rt_solve_hydrology");
            r.biome_run = sym<decltype(&::yomi_rt_biome_run)>(h, "yomi_rt_biome_run");

            if (r.abi >= 2) {
                r.max_overhang_reach_m = sym<decltype(&::yomi_rt_max_overhang_reach_m)>(h, "yomi_rt_max_overhang_reach_m");
                r.plan_tile_features = sym<decltype(&::yomi_rt_plan_tile_features)>(h, "yomi_rt_plan_tile_features");
                r.carve_chunk_3d = sym<decltype(&::yomi_rt_carve_chunk_3d)>(h, "yomi_rt_carve_chunk_3d");
                r.solve_hydrology_v2 = sym<decltype(&::yomi_rt_solve_hydrology_v2)>(h, "yomi_rt_solve_hydrology_v2");
                r.surface_materials = sym<decltype(&::yomi_rt_surface_materials)>(h, "yomi_rt_surface_materials");
                r.biome_extras_run = sym<decltype(&::yomi_rt_biome_extras_run)>(h, "yomi_rt_biome_extras_run");
            }
            if (r.abi >= 3) {
                r.eval_hydro_undercuts_3d = sym<decltype(&::yomi_rt_eval_hydro_undercuts_3d)>(h, "yomi_rt_eval_hydro_undercuts_3d");
                r.plan_hydro_features = sym<decltype(&::yomi_rt_plan_hydro_features)>(h, "yomi_rt_plan_hydro_features");
                r.carve_chunk_3d_v3 = sym<decltype(&::yomi_rt_carve_chunk_3d_v3)>(h, "yomi_rt_carve_chunk_3d_v3");
                r.biome_v3_run = sym<decltype(&::yomi_rt_biome_v3_run)>(h, "yomi_rt_biome_v3_run");
            }

            if (r.eval_alcoves_3d && r.eval_arches_3d && r.add_overhang_recess_3d) {
                r.loaded = true;
                break;
            }
            close_lib(h);
            r = Runtime{};
        }
        return r;
    }

    double certified_overhang_reach_m(int32_t style_id) const {
        if (loaded && max_overhang_reach_m) return max_overhang_reach_m(style_id);
        return 11.0;
    }

private:
    static void* open_lib(const char* p) {
#if defined(_WIN32)
        return reinterpret_cast<void*>(::LoadLibraryA(p));
#else
        return ::dlopen(p, RTLD_NOW | RTLD_LOCAL);
#endif
    }
    static void close_lib(void* h) {
        if (!h) return;
#if defined(_WIN32)
        ::FreeLibrary(reinterpret_cast<HMODULE>(h));
#else
        ::dlclose(h);
#endif
    }
    template <typename Fn>
    static Fn sym(void* h, const char* name) {
#if defined(_WIN32)
        return reinterpret_cast<Fn>(::GetProcAddress(reinterpret_cast<HMODULE>(h), name));
#else
        return reinterpret_cast<Fn>(::dlsym(h, name));
#endif
    }
};

// Thread-safe 512 m LRU cache wrapping `yomi_rt_plan_tile_features` so host engines need ZERO manual tile-scanner glue!
class TileFeatureCache {
public:
    struct TileFeatures {
        std::vector<double> alcoves_11;
        std::vector<double> arches_10;
        std::vector<double> hydro_12;
    };

    static TileFeatureCache& shared() {
        static TileFeatureCache inst;
        return inst;
    }

    template <typename HeightFn, typename RockFn, typename OceanFn>
    void query_chunk_features(
        const Runtime& rt,
        double x0, double y0, double z0,
        double x1, double y1, double z1,
        double sea_level, int64_t world_seed,
        HeightFn&& height_fn,
        RockFn&& rock_fn,
        OceanFn&& ocean_fn,
        std::vector<double>& out_alcoves_11,
        std::vector<double>& out_arches_10
    ) {
        out_alcoves_11.clear();
        out_arches_10.clear();
        if (!rt.loaded || !rt.plan_tile_features) return;

        constexpr double kTileM = 512.0;
        constexpr double kPadM = 76.0;
        const int64_t tx0 = int64_t(std::floor((x0 - kPadM) / kTileM));
        const int64_t tx1 = int64_t(std::floor((x1 + kPadM) / kTileM));
        const int64_t tz0 = int64_t(std::floor((z0 - kPadM) / kTileM));
        const int64_t tz1 = int64_t(std::floor((z1 + kPadM) / kTileM));

        for (int64_t tz = tz0; tz <= tz1; ++tz) {
            for (int64_t tx = tx0; tx <= tx1; ++tx) {
                TileFeatures tf = get_or_plan(rt, tx, tz, sea_level, world_seed, height_fn, rock_fn, ocean_fn);
                for (size_t i = 0; i + 11 <= tf.alcoves_11.size(); i += 11) {
                    const double* a = &tf.alcoves_11[i];
                    const double pad = std::max(0.5 * a[6], a[5] * 1.8) + 16.0;
                    if (x1 < a[0] - pad || x0 > a[0] + pad ||
                        z1 < a[2] - pad || z0 > a[2] + pad ||
                        y1 < a[1] - 18.0 || y0 > a[1] + a[7] * 1.5 + 18.0) continue;
                    out_alcoves_11.insert(out_alcoves_11.end(), a, a + 11);
                }
                for (size_t i = 0; i + 10 <= tf.arches_10.size(); i += 10) {
                    const double* a = &tf.arches_10[i];
                    const double pad = std::max(0.5 * a[5] * 1.8, 0.5 * a[7]) + 18.0;
                    if (x1 < a[0] - pad || x0 > a[0] + pad ||
                        z1 < a[2] - pad || z0 > a[2] + pad ||
                        y1 < a[1] - 14.0 || y0 > a[1] + a[6] * 1.5 + 18.0) continue;
                    out_arches_10.insert(out_arches_10.end(), a, a + 10);
                }
            }
        }
    }

    template <typename HeightFn, typename RockFn, typename OceanFn>
    void query_chunk_features_v3(
        const Runtime& rt,
        double x0, double y0, double z0,
        double x1, double y1, double z1,
        double sea_level, int64_t world_seed,
        HeightFn&& height_fn,
        RockFn&& rock_fn,
        OceanFn&& ocean_fn,
        std::vector<double>& out_alcoves_11,
        std::vector<double>& out_arches_10,
        std::vector<double>& out_hydro_12
    ) {
        out_alcoves_11.clear();
        out_arches_10.clear();
        out_hydro_12.clear();
        if (!rt.loaded || !rt.plan_tile_features) return;

        constexpr double kTileM = 512.0;
        constexpr double kPadM = 84.0;
        const int64_t tx0 = int64_t(std::floor((x0 - kPadM) / kTileM));
        const int64_t tx1 = int64_t(std::floor((x1 + kPadM) / kTileM));
        const int64_t tz0 = int64_t(std::floor((z0 - kPadM) / kTileM));
        const int64_t tz1 = int64_t(std::floor((z1 + kPadM) / kTileM));

        for (int64_t tz = tz0; tz <= tz1; ++tz) {
            for (int64_t tx = tx0; tx <= tx1; ++tx) {
                TileFeatures tf = get_or_plan(rt, tx, tz, sea_level, world_seed, height_fn, rock_fn, ocean_fn);
                for (size_t i = 0; i + 11 <= tf.alcoves_11.size(); i += 11) {
                    const double* a = &tf.alcoves_11[i];
                    const double pad = std::max(0.5 * a[6], a[5] * 1.8) + 16.0;
                    if (x1 < a[0] - pad || x0 > a[0] + pad ||
                        z1 < a[2] - pad || z0 > a[2] + pad ||
                        y1 < a[1] - 18.0 || y0 > a[1] + a[7] * 1.5 + 18.0) continue;
                    out_alcoves_11.insert(out_alcoves_11.end(), a, a + 11);
                }
                for (size_t i = 0; i + 10 <= tf.arches_10.size(); i += 10) {
                    const double* a = &tf.arches_10[i];
                    const double pad = std::max(0.5 * a[5] * 1.8, 0.5 * a[7]) + 18.0;
                    if (x1 < a[0] - pad || x0 > a[0] + pad ||
                        z1 < a[2] - pad || z0 > a[2] + pad ||
                        y1 < a[1] - 14.0 || y0 > a[1] + a[6] * 1.5 + 18.0) continue;
                    out_arches_10.insert(out_arches_10.end(), a, a + 10);
                }
                for (size_t i = 0; i + 12 <= tf.hydro_12.size(); i += 12) {
                    const double* f = &tf.hydro_12[i];
                    const double pad = std::max(0.5 * f[6], 0.5 * f[7] + f[9] * 2.2) + 20.0;
                    if (x1 < f[1] - pad || x0 > f[1] + pad ||
                        z1 < f[3] - pad || z0 > f[3] + pad ||
                        y1 < f[2] - 12.0 || y0 > f[2] + f[8] * 1.6 + 22.0) continue;
                    out_hydro_12.insert(out_hydro_12.end(), f, f + 12);
                }
            }
        }
    }

private:
    struct PairHash {
        size_t operator()(const std::pair<int64_t, int64_t>& p) const noexcept {
            uint64_t h1 = uint64_t(p.first) * 0x9E3779B97F4A7C15ULL;
            uint64_t h2 = uint64_t(p.second) * 0xBF58476D1CE4E5B9ULL;
            return size_t(h1 ^ (h2 >> 17) ^ (h2 << 13));
        }
    };

    std::mutex mu_;
    std::unordered_map<std::pair<int64_t, int64_t>, std::pair<TileFeatures, std::list<std::pair<int64_t, int64_t>>::iterator>, PairHash> cache_;
    std::list<std::pair<int64_t, int64_t>> lru_;
    static constexpr size_t kMaxEntries = 256;

    template <typename HeightFn, typename RockFn, typename OceanFn>
    TileFeatures get_or_plan(
        const Runtime& rt, int64_t tx, int64_t tz, double sea_level, int64_t world_seed,
        HeightFn&& height_fn, RockFn&& rock_fn, OceanFn&& ocean_fn
    ) {
        const std::pair<int64_t, int64_t> key{tx, tz};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = cache_.find(key);
            if (it != cache_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second.second);
                return it->second.first;
            }
        }

        TileFeatures tf;
        constexpr double kTileM = 512.0;
        constexpr double kDx = 16.0;
        constexpr int kMargin = 6;
        constexpr int kN = 32 + 2 * kMargin;
        const double tx0 = double(tx) * kTileM;
        const double tz0 = double(tz) * kTileM;
        const double cx = tx0 + 0.5 * kTileM;
        const double cz = tz0 + 0.5 * kTileM;

        int rock = rock_fn(cx, cz);
        if (rock == 0 || rock == 1 || rock == 3 || rock == 5) {
            const double gx0 = tx0 - double(kMargin) * kDx;
            const double gz0 = tz0 - double(kMargin) * kDx;
            std::vector<double> h_grid(size_t(kN) * kN, 0.0);
            bool finite_ok = true;
            for (int r = 0; r < kN && finite_ok; ++r) {
                double z = gz0 + (double(r) + 0.5) * kDx;
                for (int c = 0; c < kN; ++c) {
                    double h = height_fn(gx0 + (double(c) + 0.5) * kDx, z);
                    if (!std::isfinite(h)) { finite_ok = false; break; }
                    h_grid[size_t(r) * kN + size_t(c)] = h;
                }
            }
            if (finite_ok) {
                double alc_buf[3 * 11] = {};
                double arc_buf[2 * 10] = {};
                int32_t na = 0, nr = 0;
                int64_t t_seed = world_seed ^ (tx * 73856093LL) ^ (tz * 19349663LL);
                rt.plan_tile_features(
                    h_grid.data(), kN, kN, kDx, gx0, gz0, tx0, tz0, tx0 + kTileM, tz0 + kTileM,
                    rock, ocean_fn(cx, cz) ? 1 : 0, sea_level, t_seed,
                    alc_buf, 3, &na, arc_buf, 1, &nr
                );
                if (na > 0) tf.alcoves_11.assign(alc_buf, alc_buf + na * 11);
                if (nr > 0) tf.arches_10.assign(arc_buf, arc_buf + nr * 10);
                if (rt.plan_hydro_features && !ocean_fn(cx, cz)) {
                    double hyd_buf[3 * 12] = {};
                    int32_t nh = 0;
                    rt.plan_hydro_features(
                        h_grid.data(), nullptr, kN, kN, kDx, gx0, gz0, tx0, tz0, tx0 + kTileM, tz0 + kTileM,
                        sea_level, t_seed + 17, hyd_buf, 3, &nh
                    );
                    if (nh > 0) tf.hydro_12.assign(hyd_buf, hyd_buf + nh * 12);
                }
            }
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (cache_.find(key) == cache_.end()) {
                lru_.push_front(key);
                cache_.emplace(key, std::make_pair(tf, lru_.begin()));
                while (cache_.size() > kMaxEntries) {
                    cache_.erase(lru_.back());
                    lru_.pop_back();
                }
            }
        }
        return tf;
    }
};

}  // namespace sdk
}  // namespace yomi
#endif  // __cplusplus
