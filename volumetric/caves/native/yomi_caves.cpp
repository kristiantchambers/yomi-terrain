// The caves in the voxel field: yomi_caves.h says what and how. The carve and the caves' generation are
// runtime/tdrt/tools/caves/cavegen_native.cpp (carve_native.cpp and the generation's sources with it), compiled here as
// it is (one source for the offline pictures and the game), without fused multiply-adds as native_libs.build compiles
// it, so the two agree to the bit; yomi_cave_grower.h runs its stages for a tile.
#pragma STDC FP_CONTRACT OFF
#include "cavegen_native.cpp"

#include "yomi_caves.h"
#include "yomi_cave_halls.h"
#include "yomi_cave_grower.h"
#include "yomi_cave_kinds.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <string>
#include <utility>

namespace yomi { namespace caves {

// A grown tile: carve_block's arrays, its place in the world, and its plan index.
struct Site : grower::Site {
    double east = 0, north = 0;
    // the plan index: cells of `cell` metres over the site, each the segments whose reach overlaps it
    double cell = 32.0, ix0 = 0, iy0 = 0;
    int cnx = 0, cny = 0;
    std::vector<std::vector<int32_t>> cells;
    std::vector<double> box;      // per segment: x0, y0, z0, x1, y1, z1 (site frame, its reach included)
    std::vector<double> gbox;     // per grid and giant: the same
    double zmin = 1e18, zmax = -1e18;
};

namespace {

// A tile: 256 cells of the generator's 7.5 m a side (1.92 km: about the 2 km region the grower's budget, under a
// second, was set on), grown with half a tile of margin round it, whose streams give it its catchments and joints.
constexpr double DX = 7.5;
constexpr int TILE_N = 256, MARGIN_N = 128;
constexpr double TILE_M = TILE_N * DX;
// Tiles kept: by the bytes their sites take (measured, regrow_harness prints them), against a 64th of the machine's
// memory (2 GB of 128): the caves' sites are a small part of what the field and the editor hold, and that share keeps
// every tile within the farthest ask many times over, so a tile is grown again only on a far smaller machine. The least
// recently used go first, and never one asked in the last ROUND_S: a block regenerated after a ground change asks
// again within seconds.
constexpr double MEMORY_SHARE = 1.0 / 64.0;
constexpr double ROUND_S = 30.0;
constexpr double RETRY_S = 5.0;   // a tile whose ground or rock was not ready is grown again after this
constexpr int ROCK_SAMPLES = 5;   // the tile's rock read on 5 x 5 points (the rock map's cells are 7.68 km)
using grower::ROCK_LIMESTONE;
using grower::tile_rock;
using grower::shore_rock;
constexpr int SHORE_SAMPLES = 17;   // the ground read on 17 x 17 points first: whether the tile reaches the sea

void index(Site* S) {
    const size_t n = S->W.size();
    // each segment's reach (carve.py's: 0.6 of its larger size + 2 m + 1.5 x its width up to 40 m)
    S->box.resize(6 * n);
    double sx0 = 1e18, sy0 = 1e18, sx1 = -1e18, sy1 = -1e18;
    for (size_t i = 0; i < n; ++i) {
        double w = std::max(S->W[i], S->W1[i]), hh = std::max(S->H[i], S->H1[i]);
        double r = 0.6 * std::max(w, hh) + 2.0 + std::min(std::max(1.5 * w, 0.0), 40.0);
        for (int k = 0; k < 3; ++k) {
            S->box[6 * i + k] = std::min(S->A[3 * i + k], S->B[3 * i + k]) - r;
            S->box[6 * i + 3 + k] = std::max(S->A[3 * i + k], S->B[3 * i + k]) + r;
        }
        sx0 = std::min(sx0, S->box[6 * i]); sy0 = std::min(sy0, S->box[6 * i + 1]);
        sx1 = std::max(sx1, S->box[6 * i + 3]); sy1 = std::max(sy1, S->box[6 * i + 4]);
        S->zmin = std::min(S->zmin, S->box[6 * i + 2]); S->zmax = std::max(S->zmax, S->box[6 * i + 5]);
    }
    for (size_t g = 0; g * GRID_ROW < S->gmeta.size(); ++g) {   // a grown hall's grid: its origin, voxel and size
        const double* M = &S->gmeta[GRID_ROW * g];
        double b[6] = {M[0], M[1], M[2], M[0] + (M[4] - 1) * M[3], M[1] + (M[5] - 1) * M[3], M[2] + (M[6] - 1) * M[3]};
        S->gbox.insert(S->gbox.end(), b, b + 6);
    }
    for (size_t g = 0; g * 20 < S->giants.size(); ++g) {   // a drawn hall: its plan radius, every height
        const double* R = &S->giants[20 * g];
        double rr = std::max(R[3], R[4]) + 60.0;
        double b[6] = {R[0] - rr, R[1] - rr, -1e9, R[0] + rr, R[1] + rr, 1e9};
        S->gbox.insert(S->gbox.end(), b, b + 6);
    }
    for (size_t g = 0; g < S->gbox.size(); g += 6) {
        sx0 = std::min(sx0, S->gbox[g]); sy0 = std::min(sy0, S->gbox[g + 1]);
        sx1 = std::max(sx1, S->gbox[g + 3]); sy1 = std::max(sy1, S->gbox[g + 4]);
        S->zmin = std::min(S->zmin, S->gbox[g + 2]); S->zmax = std::max(S->zmax, S->gbox[g + 5]);
    }
    if (sx1 < sx0) return;   // (nothing to carve)
    S->ix0 = sx0; S->iy0 = sy0;
    S->cnx = int(std::ceil((sx1 - sx0) / S->cell)) + 1; S->cny = int(std::ceil((sy1 - sy0) / S->cell)) + 1;
    S->cells.assign(size_t(S->cnx) * S->cny, {});
    for (size_t i = 0; i < n; ++i) {
        int a0 = int((S->box[6 * i] - S->ix0) / S->cell), a1 = int((S->box[6 * i + 3] - S->ix0) / S->cell);
        int b0 = int((S->box[6 * i + 1] - S->iy0) / S->cell), b1 = int((S->box[6 * i + 4] - S->iy0) / S->cell);
        for (int b = b0; b <= b1; ++b) for (int a = a0; a <= a1; ++a) S->cells[size_t(b) * S->cnx + a].push_back(int32_t(i));
    }
}

std::unique_ptr<Site> grow_tile(const double* H, int n, int margin, double dx, double x0, double z0, int64_t tx,
                                int64_t ty, int rock, bool keep_hall_inputs = false, int coast_rock = -1,
                                double sea = std::nan("")) {
    grower::Input in;
    in.rock_id = rock;
    in.shore_rock = coast_rock;
    in.sea = sea;
    in.keep_hall_inputs = keep_hall_inputs;
    in.H = H; in.nyw = in.nxw = n + 2 * margin; in.margin = margin; in.n = n; in.dx = dx; in.tx = tx; in.ty = ty;
    auto S = std::make_unique<Site>();
    static_cast<grower::Site&>(*S) = grower::grow(in);
    S->east = x0; S->north = z0;
    index(S.get());
    return S;
}

// The world box in the site's frame (x from the tile's corner, y the world's z, z the world's y).
void to_site(const Site* L, double x0, double y0, double z0, double x1, double y1, double z1, double s[6]) {
    s[0] = x0 - L->east; s[3] = x1 - L->east;
    s[1] = z0 - L->north; s[4] = z1 - L->north;
    s[2] = y0; s[5] = y1;
}

bool overlap(const double* a, const double* b) {
    return !(a[3] < b[0] || b[3] < a[0] || a[4] < b[1] || b[4] < a[1] || a[5] < b[2] || b[5] < a[2]);
}

// The segments reaching the site box, sorted by passage then index (carve_block takes them by passage).
void candidates(const Site* L, const double s[6], std::vector<int32_t>& out) {
    out.clear();
    if (L->cells.empty()) return;
    int a0 = std::max(0, int((s[0] - L->ix0) / L->cell)), a1 = std::min(L->cnx - 1, int((s[3] - L->ix0) / L->cell));
    int b0 = std::max(0, int((s[1] - L->iy0) / L->cell)), b1 = std::min(L->cny - 1, int((s[4] - L->iy0) / L->cell));
    for (int b = b0; b <= b1; ++b) for (int a = a0; a <= a1; ++a)
        for (int32_t i : L->cells[size_t(b) * L->cnx + a]) if (overlap(&L->box[6 * size_t(i)], s)) out.push_back(i);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    std::stable_sort(out.begin(), out.end(), [L](int32_t a, int32_t b) { return L->BR[a] < L->BR[b]; });
}

bool site_touches(const Site* L, double x0, double y0, double z0, double x1, double y1, double z1) {
    double s[6]; to_site(L, x0, y0, z0, x1, y1, z1, s);
    if (s[5] < L->zmin || s[2] > L->zmax) return false;
    for (size_t g = 0; g < L->gbox.size(); g += 6) if (overlap(&L->gbox[g], s)) return true;
    std::vector<int32_t> c; candidates(L, s, c);
    return !c.empty();
}

// The site's void on the block, folded into out by a minimum (a union of air).
void site_void(const Site* L, double x0, double y0, double z0, int sx, int sy, int sz, double step,
               std::vector<double>& out) {
    double s[6]; to_site(L, x0, y0, z0, x0 + (sx - 1) * step, y0 + (sy - 1) * step, z0 + (sz - 1) * step, s);
    std::vector<int32_t> c; candidates(L, s, c);
    bool grid = false;
    for (size_t g = 0; g < L->gbox.size(); g += 6) grid |= overlap(&L->gbox[g], s);
    if (c.empty() && !grid) return;
    // the site's block: x as the world's x; y from the world's z; z up from the world's y
    std::vector<double> site(out.size());
    carve_block(s[0], s[1], s[2], sx, sz, sy, step, L->A.data(), L->B.data(), L->W.data(), L->H.data(), L->W1.data(),
                L->H1.data(), L->FL.data(), L->TB.data(), L->KD.data(), L->BR.data(), L->G.data(), L->ACT.data(),
                L->OPN.data(), int(c.size()), c.data(), &L->rp, int(L->part.size()), L->part.data(), L->rates.data(),
                L->hard.data(), int(L->hz.size()), L->hz.data(), int(L->giants.size() / 20), L->giants.data(), 0,
                L->ground.data(), L->gny, L->gnx, L->gdx, L->ts.data(), L->roof.data(), int(L->gmeta.size() / GRID_ROW),
                L->gmeta.data(), L->gdata.empty() ? nullptr : L->gdata.data(), 2, site.data());
    for (int x = 0; x < sx; ++x) for (int y = 0; y < sy; ++y) for (int z = 0; z < sz; ++z) {
        double& o = out[(size_t(x) * sy + y) * sz + z];
        o = std::min(o, site[(size_t(x) * sz + z) * sy + y]);
    }
}

// A column's void sampled every `step` from `half` steps under y to `half` over it: whether y is in a cave, and the
// zero crossings under and over it.
bool scan(const std::vector<double>& v, int half, double y, double step, double& floor, double& roof) {
    floor = roof = y;
    if (!(v[size_t(half)] < 0)) return false;
    floor = -1e9; roof = 1e9;
    for (int i = half; i > 0; --i)
        if (v[size_t(i - 1)] >= 0) { floor = y + (i - half) * step - step * v[size_t(i)] / (v[size_t(i)] - v[size_t(i - 1)]); break; }
    for (int i = half; i + 1 < int(v.size()); ++i)
        if (v[size_t(i + 1)] >= 0) { roof = y + (i - half) * step + step * v[size_t(i)] / (v[size_t(i)] - v[size_t(i + 1)]); break; }
    return true;
}
constexpr double COLUMN_STEP = 0.5;   // (the carve's walls are smooth at half a metre)
// A column's void sampled every `step` up from `bottom`, its top sample at the ground: the first hollow met going
// down, its floor and the roof over that floor (1e9 where the hollow is open at the top sample); false (both -1e9) where
// none is met, or where it runs past the bottom (its floor deeper than the search).
bool scan_below(const std::vector<double>& v, double bottom, double step, double& floor, double& roof) {
    floor = roof = -1e9;
    const int n = int(v.size());
    for (int k = n - 1; k >= 0; --k) {
        if (!(v[size_t(k)] < 0)) continue;
        int j = k;
        while (j > 0 && v[size_t(j - 1)] < 0) --j;
        if (j == 0) return false;
        floor = bottom + j * step - step * v[size_t(j)] / (v[size_t(j)] - v[size_t(j - 1)]);
        roof = k + 1 < n ? bottom + k * step + step * v[size_t(k)] / (v[size_t(k)] - v[size_t(k + 1)]) : 1e9;
        return true;
    }
    return false;
}

// The bytes a site holds (its arrays' capacities, the plan index's cells).
size_t site_bytes(const Site& S) {
    size_t b = sizeof(Site);
    for (const auto* v : {&S.A, &S.B, &S.W, &S.H, &S.W1, &S.H1, &S.FL, &S.TB, &S.G, &S.ACT, &S.OPN, &S.part, &S.rates,
                          &S.hz, &S.giants, &S.ground, &S.ts, &S.roof, &S.gmeta, &S.openings, &S.box, &S.gbox})
        b += v->capacity() * sizeof(double);
    b += (S.KD.capacity() + S.BR.capacity()) * 4 + S.hard.capacity() + S.gdata.capacity() * sizeof(float);
    b += S.grown_halls.capacity() * sizeof(S.grown_halls[0]) + S.cells.capacity() * sizeof(S.cells[0]);
    for (const auto& c : S.cells) b += c.capacity() * 4;
    return b;
}

// The site's carve arrays' digest (FNV-1a over every array the carve reads): the same ground, rock and sea give the
// same caves, to the bit.
uint64_t site_digest(const Site& S) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](const void* p, size_t bytes) {
        const auto* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < bytes; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    };
    for (const auto* v : {&S.A, &S.B, &S.W, &S.H, &S.W1, &S.H1, &S.FL, &S.TB, &S.G, &S.ACT, &S.OPN, &S.part,
                          &S.giants, &S.ground, &S.gmeta})
        mix(v->data(), v->size() * sizeof(double));
    mix(S.KD.data(), S.KD.size() * 4); mix(S.BR.data(), S.BR.size() * 4);
    mix(S.gdata.data(), S.gdata.size() * sizeof(float));
    return h;
}

size_t memory_budget() {
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    const double machine = pages > 0 && page > 0 ? double(pages) * double(page) : 16e9;   // (unknown: a 16 GB machine)
    return size_t(MEMORY_SHARE * machine);
}

}  // namespace

// The grown tiles about the eye. A tile is grown on the caves' own thread, never on the generator's: a block that
// reaches a tile not grown yet asks for it and is generated without its caves; when the tile is grown the generator is
// told its box (`grown`) and generates the blocks there again. A growth tells the generator only what is new to the
// world as it stands: a tile's first growth with caves, a growth whose caves differ from those told (another ground,
// rock or sea), or a growth after a block or an answer was handed the tile's absence; a tile grown again for the eye's
// prefetch alone tells nothing (the grower is deterministic: the same site).
#define YOMI_CAVES_KEEP_BY_BYTES 1
struct Layer {
    Ground ground;
    RockAt rock;
    Grown grown;
    SeaAt sea;
    struct Tile {
        std::shared_ptr<const Site> site;   // null: not grown yet (or its ground was not ready)
        bool queued = false;
        double tried = -1e18;
        uint64_t used = 0;
        double asked_s = -1e18;   // when last asked (not evicted within round_s of it)
        size_t bytes = 0;         // its site's (site_bytes)
        bool missed = false;      // a block or an answer went without it since it was last grown
    };
    // Every tile grown in this world, kept past its site's eviction (a few dozen bytes a tile): its growths and the
    // caves last told for it.
    struct Told { uint64_t digest = 0; bool told = false; int growths = 0; };
    enum class Ask { need, prefetch, grown_only };
    mutable std::mutex lock;
    mutable std::condition_variable wake;
    mutable std::map<std::pair<int64_t, int64_t>, Tile> tiles;
    mutable std::deque<std::pair<int64_t, int64_t>> queue;
    std::map<std::pair<int64_t, int64_t>, Told> told;
    mutable uint64_t clock = 0;
    size_t kept = 0;                  // the kept sites' bytes
    size_t budget = memory_budget();
    double round_s = ROUND_S;
    bool stop = false;
    std::thread worker;

    Layer(Ground g, RockAt r, Grown d, SeaAt s)
        : ground(std::move(g)), rock(std::move(r)), grown(std::move(d)), sea(std::move(s)) {
        worker = std::thread([this] { run(); });
    }
    ~Layer() {
        { std::lock_guard<std::mutex> g(lock); stop = true; }
        wake.notify_all();
        worker.join();
    }

    static double now_s() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // The tile's site if grown; else it is queued (at most once in RETRY_S; never for `grown_only`, which asks for
    // nothing) and null is returned at once. A `need` handed null marks the tile missed: its growth tells its box.
    std::shared_ptr<const Site> at(int64_t tx, int64_t ty, Ask ask = Ask::need) const {
        std::lock_guard<std::mutex> g(lock);
        const double now = now_s();
        if (ask == Ask::grown_only) {
            auto it = tiles.find({tx, ty});
            if (it == tiles.end()) return nullptr;
            it->second.used = ++clock; it->second.asked_s = now;
            return it->second.site;
        }
        Tile& t = tiles[{tx, ty}];
        t.used = ++clock; t.asked_s = now;
        if (t.site) return t.site;
        if (ask == Ask::need) t.missed = true;
        if (t.queued || now - t.tried < RETRY_S) return nullptr;
        t.tried = now; t.queued = true;
        queue.push_back({tx, ty});
        wake.notify_one();
        return nullptr;
    }

    void run() {
        for (;;) {
            std::pair<int64_t, int64_t> k;
            {
                std::unique_lock<std::mutex> g(lock);
                wake.wait(g, [this] { return stop || !queue.empty(); });
                if (stop) return;
                // the most recently asked first (the eye's newest blocks)
                auto best = queue.begin();
                for (auto it = queue.begin(); it != queue.end(); ++it)
                    if (tiles[*it].used > tiles[*best].used) best = it;
                k = *best;
                queue.erase(best);
            }
            std::shared_ptr<const Site> S = make(k.first, k.second);
            bool tell = false;
            {
                std::lock_guard<std::mutex> g(lock);
                Tile& t = tiles[k];
                t.queued = false;
                t.site = S;
                if (!S) continue;   // (its ground or rock not ready: asked again after RETRY_S; nothing told)
                t.bytes = site_bytes(*S);
                kept += t.bytes;
                Told& r = told[k];
                const bool caves = !S->W.empty();
                const uint64_t d = caves ? site_digest(*S) : 0;
                tell = r.told ? d != r.digest || (caves && t.missed) : caves;
                if (caves)
                    std::fprintf(stderr, "[yomi caves] tile %lld,%lld %s in %.2f s: %.1f km of passages, %d halls, %d "
                                 "sinks, %d springs, %d lava tubes, %d sea caves (%d arches)\n", (long long)k.first,
                                 (long long)k.second, !r.growths ? "grown" : tell ? "grown again (told)"
                                 : "grown again (the same caves, not told)", S->seconds, S->passages_km, S->halls,
                                 S->sinks, S->springs, S->tubes, S->sea_caves, S->arches);
                ++r.growths;
                r.digest = d;
                r.told = r.told || tell;
                t.missed = false;
                trim(k);
            }
            if (tell && grown) {   // (the carve's reach past the tile's edge: a passage's 60 m at most)
                const double x0 = double(k.first) * TILE_M, z0 = double(k.second) * TILE_M;
                grown(x0 - 64.0, z0 - 64.0, x0 + TILE_M + 64.0, z0 + TILE_M + 64.0);
            }
        }
    }

    // Over the budget: the least recently used grown tiles go, never `keep` nor one asked in the last round_s (a block
    // holding a site keeps it). Called under the lock.
    void trim(std::pair<int64_t, int64_t> keep) {
        const double now = now_s();
        while (kept > budget) {
            auto old = tiles.end();
            for (auto it = tiles.begin(); it != tiles.end(); ++it)
                if (it->second.site && !it->second.queued && it->first != keep && now - it->second.asked_s >= round_s &&
                    (old == tiles.end() || it->second.used < old->second.used))
                    old = it;
            if (old == tiles.end()) return;   // (every kept tile in use: over the budget until the round passes)
            kept -= old->second.bytes;
            tiles.erase(old);
        }
    }

    // One tile: its rock first, and whether it reaches the sea (neither a cave rock nor a shore: an empty site, nothing
    // grown), then its ground and the grower.
    std::shared_ptr<const Site> make(int64_t tx, int64_t ty) const {
        const double x0 = double(tx) * TILE_M, z0 = double(ty) * TILE_M;
        std::vector<int> rocks;
        for (int j = 0; j < ROCK_SAMPLES; ++j)
            for (int i = 0; i < ROCK_SAMPLES; ++i) {
                int r = -1;
                if (!rock || !rock(x0 + (i + 0.5) * TILE_M / ROCK_SAMPLES, z0 + (j + 0.5) * TILE_M / ROCK_SAMPLES, r))
                    return nullptr;   // (the rock is not known yet: tried again later)
                rocks.push_back(r);
            }
        const int kind = tile_rock(rocks.data(), int(rocks.size())), coast = shore_rock(rocks.data(), int(rocks.size()));
        double level = std::nan("");
        if (sea && coast != grower::ROCK_SAND && sea(x0 + 0.5 * TILE_M, z0 + 0.5 * TILE_M, level) && std::isfinite(level)) {
            bool wet = false, cliff = false;   // (the tile and its margin: a coast there gives the tile its sea caves)
            for (int j = 0; j < SHORE_SAMPLES; ++j)
                for (int i = 0; i < SHORE_SAMPLES; ++i) {
                    double y = 0;
                    const double f = 1.0 / (SHORE_SAMPLES - 1), span = TILE_M + 2 * MARGIN_N * DX;
                    if (!ground(x0 - MARGIN_N * DX + i * f * span, z0 - MARGIN_N * DX + j * f * span, y)) return nullptr;
                    wet = wet || y <= level + 1.5; cliff = cliff || y >= level + grower::SEA_CLIFF;
                }
            if (!(wet && cliff)) level = std::nan("");
        } else level = std::nan("");
        if (kind < 0 && std::isnan(level)) {
            auto S = std::make_shared<Site>();
            S->east = x0; S->north = z0;
            return S;
        }
        const int nw = TILE_N + 2 * MARGIN_N;
        std::vector<double> H(size_t(nw) * nw);
        for (int r = 0; r < nw; ++r)
            for (int c = 0; c < nw; ++c)   // (cell centres, as the generator's grids are read)
                if (!ground(x0 + (c - MARGIN_N + 0.5) * DX, z0 + (r - MARGIN_N + 0.5) * DX, H[size_t(r) * nw + c]))
                    return nullptr;
        return grow_tile(H.data(), TILE_N, MARGIN_N, DX, x0, z0, tx, ty, kind, false, coast, level);
    }

    template <class F> void each(double x0, double z0, double x1, double z1, F&& f, Ask ask = Ask::need) const {
        for (int64_t ty = int64_t(std::floor(z0 / TILE_M)); ty <= int64_t(std::floor(z1 / TILE_M)); ++ty)
            for (int64_t tx = int64_t(std::floor(x0 / TILE_M)); tx <= int64_t(std::floor(x1 / TILE_M)); ++tx)
                if (auto s = at(tx, ty, ask)) f(s.get());
    }
};

namespace {
std::mutex g_set;
std::shared_ptr<const Layer> g_layer;
}

void set_ground(Ground ground, RockAt rock, Grown grown, SeaAt sea) {
    std::shared_ptr<const Layer> prev;
    {
        std::lock_guard<std::mutex> g(g_set);
        prev = std::move(g_layer);
        if (ground && rock)
            g_layer = std::make_shared<Layer>(std::move(ground), std::move(rock), std::move(grown), std::move(sea));
    }
}

std::shared_ptr<const Layer> layer() {
    std::lock_guard<std::mutex> g(g_set);
    return g_layer;
}

void prefetch(const Layer* L, double x, double z) {
    if (!L) return;   // (the 3 x 3 tiles about the eye asked for before its blocks reach them)
    L->each(x - TILE_M, z - TILE_M, x + TILE_M, z + TILE_M, [](const Site*) {}, Layer::Ask::prefetch);
}

double max_step() {
    static const double s = [] { const char* v = std::getenv("YOMI_CAVES_MAX_STEP"); return v && *v ? std::atof(v) : 8.0; }();
    return s;
}

bool touches(const Layer* L, double x0, double y0, double z0, double x1, double y1, double z1) {
    if (!L) return false;
    bool hit = false;
    L->each(x0, z0, x1, z1, [&](const Site* s) { hit = hit || site_touches(s, x0, y0, z0, x1, y1, z1); });
    return hit;
}

bool touches_grown(const Layer* L, double x0, double y0, double z0, double x1, double y1, double z1) {
    if (!L) return false;
    bool hit = false;
    L->each(x0, z0, x1, z1, [&](const Site* s) { hit = hit || site_touches(s, x0, y0, z0, x1, y1, z1); },
            Layer::Ask::grown_only);
    return hit;
}

void void_field(const Layer* L, double x0, double y0, double z0, int sx, int sy, int sz, double step,
                std::vector<double>& out) {
    out.assign(size_t(sx) * sy * sz, 1e9);
    if (!L) return;
    L->each(x0, z0, x0 + (sx - 1) * step, z0 + (sz - 1) * step,
            [&](const Site* s) { site_void(s, x0, y0, z0, sx, sy, sz, step, out); });
}

bool column(const Layer* L, double x, double y, double z, double reach, double& floor, double& roof) {
    floor = roof = y;
    if (!L) return false;
    const int half = int(reach / COLUMN_STEP);
    std::vector<double> v;
    void_field(L, x, y - half * COLUMN_STEP, z, 1, 2 * half + 1, 1, COLUMN_STEP, v);
    return scan(v, half, y, COLUMN_STEP, floor, roof);
}

bool below(const Layer* L, double x, double z, double top, double depth, double& floor, double& roof) {
    floor = roof = -1e9;
    if (!L || !(depth > 0)) return false;
    const int n = int(depth / COLUMN_STEP) + 1;
    const double bottom = top - (n - 1) * COLUMN_STEP;
    std::vector<double> v;
    void_field(L, x, bottom, z, 1, n, 1, COLUMN_STEP, v);
    return scan_below(v, bottom, COLUMN_STEP, floor, roof);
}

void openings(const Layer* L, double x0, double z0, double x1, double z1, std::vector<double>& out) {
    out.clear();
    if (!L) return;
    L->each(x0, z0, x1, z1, [&](const Site* s) {
        for (size_t k = 0; k + 4 <= s->openings.size(); k += 4) {
            const double* q = &s->openings[k];
            const double gx = s->east + q[0], gz = s->north + q[1];
            if (gx < x0 || gx > x1 || gz < z0 || gz > z1) continue;
            // (the recess a mouth is carved as: cavegen::segments', 0.8 of its width and 4 m at the least)
            out.insert(out.end(), {gx, q[2], gz, 0.8 * std::max(q[3], 4.0)});
        }
    });
}

}}  // namespace yomi::caves

extern "C" {
void* yomi_caves_grow_tile_at(const double* H, int n, int margin, double dx, double x0, double z0, int64_t tx,
                              int64_t ty, int rock, int coast_rock, double sea, double* stats) {
    auto S = yomi::caves::grow_tile(H, n, margin, dx, x0, z0, tx, ty, rock, stats[15] != 0, coast_rock, sea);   // (stats[15]:
                                                                                               // keep the halls' inputs)
    double void_m3 = 0, tallest = 0;
    for (const auto& h : S->grown_halls) { void_m3 += h.void_m3; tallest = std::max(tallest, h.tallest_m); }
    const double v[16] = {S->passages_km, S->connected_share, double(S->segments), double(S->halls), double(S->sinks),
                          double(S->springs), double(S->routed_sinks), double(S->mouths), double(S->stages), S->seconds,
                          void_m3, tallest, double(S->gdata.size()), double(S->giants.size() / 20),
                          double(S->tubes), double(S->sea_caves) + 1000.0 * double(S->arches)};
    std::copy(v, v + 16, stats);
    return S.release();
}
void* yomi_caves_grow_tile(const double* H, int n, int margin, double dx, double x0, double z0, int64_t tx, int64_t ty,
                           int rock, double* stats) {
    return yomi_caves_grow_tile_at(H, n, margin, dx, x0, z0, tx, ty, rock, -1, std::nan(""), stats);
}
// The check's view of a grown site (check.py 2 grows its halls again in chambers.py): one of its arrays by name, copied
// into out up to cap bytes; returns its size in bytes (-1: no such array).
int64_t yomi_caves_site_array(const void* site, const char* name, void* out, int64_t cap) {
    const auto* S = static_cast<const yomi::caves::Site*>(site);
    const auto& I = S->hall_inputs;
    const double scal[5] = {I.top, I.base, I.joints_deg[0], I.joints_deg[1], double(S->grown_halls.size())};
    const void* src = nullptr;
    int64_t bytes = -1;
    auto pick = [&](const void* d, size_t b) { src = d; bytes = int64_t(b); };
    const std::string k(name);
    if (k == "p") pick(I.p.data(), I.p.size() * 8);
    else if (k == "W") pick(I.W.data(), I.W.size() * 8);
    else if (k == "H") pick(I.H.data(), I.H.size() * 8);
    else if (k == "floor") pick(I.floor.data(), I.floor.size() * 8);
    else if (k == "tube") pick(I.tube.data(), I.tube.size() * 8);
    else if (k == "ground") pick(I.ground.data(), I.ground.size() * 8);
    else if (k == "G") pick(I.G.data(), I.G.size() * 8);
    else if (k == "horizons") pick(I.horizons.data(), I.horizons.size() * 8);
    else if (k == "kind") pick(I.kind.data(), I.kind.size() * 4);
    else if (k == "branch") pick(I.branch.data(), I.branch.size() * 4);
    else if (k == "active") pick(I.active.data(), I.active.size());
    else if (k == "seed") pick(&I.seed, 8);
    else if (k == "scalars") pick(scal, sizeof(scal));
    else if (k == "gmeta") pick(S->gmeta.data(), S->gmeta.size() * 8);
    else if (k == "gdata") pick(S->gdata.data(), S->gdata.size() * 4);
    if (src && bytes > 0) std::memcpy(out, src, size_t(std::min(bytes, cap)));
    return bytes;
}
void yomi_caves_site_free(void* site) { delete static_cast<yomi::caves::Site*>(site); }
int yomi_caves_site_touches(const void* site, double x0, double y0, double z0, double x1, double y1, double z1) {
    return yomi::caves::site_touches(static_cast<const yomi::caves::Site*>(site), x0, y0, z0, x1, y1, z1) ? 1 : 0;
}
void yomi_caves_site_void_field(const void* site, double x0, double y0, double z0, int sx, int sy, int sz, double step,
                                double* out) {
    std::vector<double> v(size_t(sx) * sy * sz, 1e9);
    yomi::caves::site_void(static_cast<const yomi::caves::Site*>(site), x0, y0, z0, sx, sy, sz, step, v);
    std::copy(v.begin(), v.end(), out);
}
int yomi_caves_site_column(const void* site, double x, double y, double z, double reach, double* floor_roof) {
    const int half = int(reach / yomi::caves::COLUMN_STEP);
    std::vector<double> v(size_t(2 * half + 1), 1e9);
    yomi::caves::site_void(static_cast<const yomi::caves::Site*>(site), x, y - half * yomi::caves::COLUMN_STEP, z, 1,
                           2 * half + 1, 1, yomi::caves::COLUMN_STEP, v);
    return yomi::caves::scan(v, half, y, yomi::caves::COLUMN_STEP, floor_roof[0], floor_roof[1]) ? 1 : 0;
}
int yomi_caves_site_below(const void* site, double x, double z, double top, double depth, double* floor_roof) {
    floor_roof[0] = floor_roof[1] = -1e9;
    if (!(depth > 0)) return 0;
    const int n = int(depth / yomi::caves::COLUMN_STEP) + 1;
    const double bottom = top - (n - 1) * yomi::caves::COLUMN_STEP;
    std::vector<double> v(size_t(n), 1e9);
    yomi::caves::site_void(static_cast<const yomi::caves::Site*>(site), x, bottom, z, 1, n, 1, yomi::caves::COLUMN_STEP, v);
    return yomi::caves::scan_below(v, bottom, yomi::caves::COLUMN_STEP, floor_roof[0], floor_roof[1]) ? 1 : 0;
}
int yomi_caves_site_openings(const void* site, double* out, int cap) {
    const auto* S = static_cast<const yomi::caves::Site*>(site);
    const int n = int(S->openings.size() / 4);
    for (int k = 0; k < n && k < cap; ++k)
        for (int j = 0; j < 4; ++j) out[4 * k + j] = S->openings[size_t(4 * k + j)];
    return n;
}
double yomi_caves_layer_probe(const double* H, int nw, double x0, double z0, int rock, double* out) {
    // The layer as the generator drives it, on a ground grid (nw x nw cells at 7.5 m from (x0, z0), rows along +z) and
    // one rock: out[0] the first touches() call's milliseconds (it must not wait for the growth), out[1] whether it
    // found caves, out[2] the seconds until the tile is told grown (-1: not told in 20 s), out[3] whether touches()
    // then finds caves, out[4] the ground samples' seconds of it (the ground read alone, the same calls).
    using namespace yomi::caves;
    std::mutex m; std::condition_variable cv; bool told = false;
    auto ground = [=](double x, double z, double& y) {
        const int c = std::clamp(int((x - x0) / DX), 0, nw - 1), r = std::clamp(int((z - z0) / DX), 0, nw - 1);
        y = H[size_t(r) * nw + c];
        return true;
    };
    {
        const auto t = std::chrono::steady_clock::now();
        const int n = TILE_N + 2 * MARGIN_N;
        double y = 0, sum = 0;
        for (int r = 0; r < n; ++r) for (int c = 0; c < n; ++c) { ground(x0 + (c + 0.5) * DX, z0 + (r + 0.5) * DX, y); sum += y; }
        out[4] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        out[5] = sum;   // (kept, so the loop is not optimised away)
    }
    set_ground(ground, [=](double, double, int& r) { r = rock; return true; },
               [&](double, double, double, double) { std::lock_guard<std::mutex> g(m); told = true; cv.notify_all(); });
    // the tile whose corner is the grid's less its margin (the caller puts it on the tiles' lattice)
    const double tx0 = x0 + MARGIN_N * DX, tz0 = z0 + MARGIN_N * DX;
    const auto t0 = std::chrono::steady_clock::now();
    const bool first = touches(layer().get(), tx0, -1e5, tz0, tx0 + TILE_M - 1, 1e5, tz0 + TILE_M - 1);
    out[0] = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out[1] = first ? 1 : 0;
    {
        std::unique_lock<std::mutex> g(m);
        out[2] = cv.wait_for(g, std::chrono::seconds(20), [&] { return told; })
                     ? std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() : -1.0;
    }
    if (out[2] < 0) std::this_thread::sleep_for(std::chrono::milliseconds(200));   // (an empty tile is not told)
    out[3] = touches(layer().get(), tx0, -1e5, tz0, tx0 + TILE_M - 1, 1e5, tz0 + TILE_M - 1) ? 1 : 0;
    set_ground({}, {});
    return out[2];
}
uint64_t yomi_caves_site_digest(const void* site) {
    return yomi::caves::site_digest(*static_cast<const yomi::caves::Site*>(site));
}
int yomi_caves_site_halls(const void* site, double* out, int cap) {
    const auto* S = static_cast<const yomi::caves::Site*>(site);
    const int n = int(S->grown_halls.size());
    if (out != nullptr && cap > 0) {
        for (int k = 0; k < n && k < cap; ++k) {
            const auto& h = S->grown_halls[size_t(k)];
            double* row = out + size_t(13) * k;
            row[0] = h.origin[0];
            row[1] = h.origin[1];
            row[2] = h.origin[2];
            row[3] = h.origin[0] + std::max(h.sx - 1, 0) * h.h;
            row[4] = h.origin[1] + std::max(h.sy - 1, 0) * h.h;
            row[5] = h.origin[2] + std::max(h.sz - 1, 0) * h.h;
            row[6] = h.void_m3;
            row[7] = h.tallest_m;
            row[8] = h.plan_m[0];
            row[9] = h.plan_m[1];
            const size_t ndol = h.doline.size() / 3;
            if (ndol > 0) {
                double sx = 0.0, sy = 0.0, sz = 0.0;
                for (size_t i = 0; i < ndol; ++i) {
                    sx += h.doline[3 * i + 0];
                    sy += h.doline[3 * i + 1];
                    sz += h.doline[3 * i + 2];
                }
                row[10] = sx / double(ndol);
                row[11] = sy / double(ndol);
                row[12] = sz / double(ndol);
            } else {
                row[10] = row[11] = row[12] = std::nan("");
            }
        }
    }
    return n;
}
int yomi_caves_site_segments(const void* site, double* out, int cap) {
    const auto* S = static_cast<const yomi::caves::Site*>(site);
    const int n = int(S->W.size());
    if (out != nullptr && cap > 0) {
        for (int k = 0; k < n && k < cap; ++k) {
            double* row = out + size_t(14) * k;
            row[0] = S->A[3 * size_t(k) + 0];
            row[1] = S->A[3 * size_t(k) + 1];
            row[2] = S->A[3 * size_t(k) + 2];
            row[3] = S->B[3 * size_t(k) + 0];
            row[4] = S->B[3 * size_t(k) + 1];
            row[5] = S->B[3 * size_t(k) + 2];
            row[6] = S->W[size_t(k)];
            row[7] = S->H[size_t(k)];
            row[8] = S->W1[size_t(k)];
            row[9] = S->H1[size_t(k)];
            row[10] = S->ACT[size_t(k)];
            row[11] = S->OPN[size_t(k)];
            row[12] = double(S->KD[size_t(k)]);
            row[13] = double(S->BR[size_t(k)]);
        }
    }
    return n;
}
int yomi_caves_site_rock_info(const void* site, double* part_out, double* rates_out, uint8_t* hard_out, int cap_part,
                              double* joints_az_out, double* joint_spacing_out, int* n_joints_out) {
    const auto* S = static_cast<const yomi::caves::Site*>(site);
    const int nb = int(S->part.size());
    if (cap_part >= nb && nb > 0) {
        if (part_out != nullptr) std::copy(S->part.begin(), S->part.end(), part_out);
        if (rates_out != nullptr && int(S->rates.size()) >= nb + 1) std::copy(S->rates.begin(), S->rates.begin() + nb + 1, rates_out);
        if (hard_out != nullptr && int(S->hard.size()) >= nb + 1) std::copy(S->hard.begin(), S->hard.begin() + nb + 1, hard_out);
    }
    const int nj = std::clamp(S->rp.n_joints, 0, 2);
    if (n_joints_out != nullptr) *n_joints_out = nj;
    if (joint_spacing_out != nullptr) *joint_spacing_out = S->rp.joint_spacing;
    if (joints_az_out != nullptr) {
        constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
        for (int k = 0; k < nj; ++k) {
            joints_az_out[k] = std::atan2(-S->rp.jn[2 * k + 1], S->rp.jn[2 * k]) * kRadToDeg;
        }
    }
    return nb;
}
void yomi_caves_site_rock_fields(const void* site, double ox, double oy, int nx, int ny, double h_und, double* und_out,
                                 int k_joint, int64_t i0, int64_t i1, double* pos_out, double* ap_out) {
    const auto* S = static_cast<const yomi::caves::Site*>(site);
    if (und_out != nullptr && nx > 0 && ny > 0) {
        carve_undulation(ox, oy, nx, ny, h_und, &S->rp, und_out);
    }
    if (pos_out != nullptr && ap_out != nullptr && k_joint >= 0 && k_joint < S->rp.n_joints && i1 >= i0) {
        carve_joint_planes(&S->rp, k_joint, i0, i1, pos_out, ap_out);
    }
}
int yomi_caves_site_water_table(const void* site, double* out, int cap) {
    const auto* S = static_cast<const yomi::caves::Site*>(site);
    const int n = int(S->water_table.size());
    if (out != nullptr && cap >= n && n > 0) {
        std::copy(S->water_table.begin(), S->water_table.end(), out);
    }
    return n;
}
int yomi_caves_site_seated_delta(const void* site, double* out, int cap) {
    const auto* S = static_cast<const yomi::caves::Site*>(site);
    const int n = int(std::min(S->ground.size(), S->ground_orig.size()));
    if (out != nullptr && cap >= n && n > 0) {
        for (int k = 0; k < n; ++k) {
            out[k] = S->ground[size_t(k)] - S->ground_orig[size_t(k)];
        }
    }
    return n;
}
int yomi_caves_site_sinks(const void* site, double* out, int cap) {
    const auto* S = static_cast<const yomi::caves::Site*>(site);
    const int n = int(S->sinks_out.size() / 5);
    if (out != nullptr && cap > 0 && n > 0) {
        const int m = std::min(n, cap);
        std::copy(S->sinks_out.begin(), S->sinks_out.begin() + size_t(m) * 5, out);
    }
    return n;
}
int yomi_caves_site_springs(const void* site, double* out, int cap) {
    const auto* S = static_cast<const yomi::caves::Site*>(site);
    const int n = int(S->springs_out.size() / 5);
    if (out != nullptr && cap > 0 && n > 0) {
        const int m = std::min(n, cap);
        std::copy(S->springs_out.begin(), S->springs_out.begin() + size_t(m) * 5, out);
    }
    return n;
}
void yomi_caves_site_outcrop_field(const void* site, double x0, double y0, double z0, int sx, int sy, int sz,
                                   double step, double outcrop_m, double* out) {
    const auto* S = static_cast<const yomi::caves::Site*>(site);
    const size_t total = size_t(sx) * size_t(sy) * size_t(sz);
    std::fill(out, out + total, 0.0);
    if (!S || S->part.empty() || !(outcrop_m > 0.0)) return;

    const CarveRock& P = S->rp;
    const int np = int(S->part.size());
    const double* part = S->part.data();
    const uint8_t* hard = S->hard.data();
    auto smooth01 = [](double t) { return t * t * (3.0 - 2.0 * t); };
    auto clamp01 = [](double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); };

    // Smooth undulating sedimentary strata & organic primary joint fractures (zero +-45 deg diamond grid or pinhole discontinuities!)
    for (int ix = 0; ix < sx; ++ix) {
        const double qx = (x0 - S->east) + ix * step;
        for (int iz = 0; iz < sz; ++iz) {
            const double qy = (z0 - S->north) + iz * step;
            double und = P.und_amp * caves::fbm2s(qx, qy, P.und_wl, P.seed + 101, step)
                       + 0.14 * caves::fbm2s(qx, qy, 12.0, P.seed + 202, step, 2);
            // Smooth single-family tectonic fracture chimney modulation (organic warped spacing, NO criss-cross waffle grid
            // and NO zero-width discontinuous block step throws that punch 1-voxel pinholes!)
            double j_flute = 0.0;
            if (P.n_joints >= 1 && P.joint_spacing > 2.0) {
                const double jw_x = qx + 3.8 * caves::fbm2(qx, qy, 38.0, P.seed + 419);
                const double jw_y = qy + 3.8 * caves::fbm2(qx + 71.3, qy - 43.7, 38.0, P.seed + 523);
                const double t = jw_x * P.jn[0] + jw_y * P.jn[1];
                const double sp = std::max(P.joint_spacing * 1.45, 9.0);
                const int64_t i0 = int64_t(std::floor(t / sp));
                double dj_min = 1e9;
                for (int64_t i = i0 - 1; i <= i0 + 1; ++i) {
                    const double off = (caves::hash3(i, 0, 71, P.seed) * 0.5 + 0.5) * 0.65 * sp;
                    const double pos = i * sp + off;
                    const double d = std::fabs(t - pos);
                    if (d < dj_min) dj_min = d;
                }
                const double j_w = std::max(0.95, 1.8 * step);
                const double j_mask = smooth01(clamp01((caves::fbm2(qx, qy, 44.0, P.seed + 613) + 0.10) / 0.45));
                j_flute = 0.16 * j_mask * std::exp(-(dj_min / j_w) * (dj_min / j_w));
            }
            const double gully = smooth01(clamp01((caves::fbm2(qx, qy, 70.0, P.seed + 77) + 0.15) / 0.50));
            for (int iy = 0; iy < sy; ++iy) {
                const double qz = y0 + iy * step;
                const double ze = qz + und;
                // Sparse, laterally pinching formation contacts (only ~20% of thick beds express a recess, and each
                // pinches out laterally via per-bed 2D FBM so ZERO uniform horizontal rings wrap around mountains!)
                double band_sum = 0.0;
                const double offs[5] = {-1.4 * step, -0.7 * step, 0.0, 0.7 * step, 1.4 * step};
                const double wts[5] = {0.10, 0.22, 0.36, 0.22, 0.10};
                for (int s = 0; s < 5; ++s) {
                    const double zs = ze + offs[s];
                    const int b = int(std::upper_bound(part, part + np, zs) - part);
                    const double thick = (b > 0 && b < np) ? (part[b] - part[b - 1]) : 0.0;
                    double bd = 0.0;
                    if (!hard[std::min(b, np)] && thick > 4.2 && caves::hash3(b, 17, 53, P.seed) > 0.52) {
                        const double lens_b = smooth01(clamp01((caves::fbm2(qx + 41.0 * b, qy - 29.0 * b, 72.0, P.seed + uint64_t(b) * 13) - 0.12) / 0.45));
                        bd = 0.34 * lens_b;
                    }
                    band_sum += wts[s] * bd;
                }
                const double crag3 = 0.28 * caves::fbm3s(qx, qy, qz, 14.5, P.seed + 64, step)
                                   + 0.15 * caves::fbm3s(qx, qy, qz, 6.2, P.seed + 88, step);
                out[(size_t(ix) * size_t(sy) + size_t(iy)) * size_t(sz) + size_t(iz)] =
                    outcrop_m * (band_sum * gully + j_flute + crag3);
            }
        }
    }
}
}
