#pragma once
// The caves in the voxel field (docs/systems/caves.md): each tile of the world's plan grown, as the eye's blocks first
// reach it, by the caves' grower (yomi_cave_grower.h: the network, passages and halls from the ground, its drainage and
// its rock; no bake), and carved into the natural field by carve_native.cpp's carve_block, the offline pictures' carve.
//
// The ground and the rock come from the generator: set_ground() names the natural surface's height and the world's rock
// at a world (x, z); until both are set there are no caves (layer() is null). A tile grows the caves of its rock
// (yomi_cave_kinds.h's tile_rock: karst in limestone, lava tubes in volcanic rock) and, where the sea's level is named
// and the tile reaches it under a cliff, sea caves and arches in any rock but sand; elsewhere it holds nothing. A tile is grown once, on the caves'
// own thread, when a block first reaches it or prefetch() asks for it (a few tenths of a second for a 2 km tile): a
// block generated before is without its caves, and `grown` tells the generator the box to generate again, once: a tile
// grown again tells it only when its caves differ or a block went without them. Tiles are kept while a 64th of the
// machine's memory allows (the least recently used go, never one asked in the last half minute).
// YOMI_CAVES_MAX_STEP (metres, default 8): blocks coarser than this are not carved (a far LOD draws no cave).
//
// Frame: the generator's world (x east, y up, z its own way north or south); a site's x is the world's x and its y
// the world's z, from the tile's corner. The carve is a union of air: sdf = max(natural, -void / voxel size).
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace yomi { namespace caves {

struct Layer;
struct Site;

// The natural ground's height at a world (x, z); false when that ground is not ready (the tile is tried again later).
using Ground = std::function<bool(double x, double z, double& y)>;
// The world's rock at a world (x, z): its id in npr_profile.json's rock_strata.rocks order (0 limestone ... 6 sand),
// -1 none; false while it is not known (the tile is tried again later).
using RockAt = std::function<bool(double x, double z, int& rock)>;
// Called from the caves' thread when a tile has grown caves: the world plan box (x0, z0, x1, z1) whose blocks the
// generator generates again.
using Grown = std::function<void(double x0, double z0, double x1, double z1)>;
// The sea's level at a world (x, z) (metres, the generator's y); false or not given: no sea caves.
using SeaAt = std::function<bool(double x, double z, double& level)>;

// The generator's ground and rock, set once before blocks are generated (an empty ground or rock turns the caves off),
// and the sea's level for the shore's caves.
void set_ground(Ground ground, RockAt rock, Grown grown = {}, SeaAt sea = {});

// Asks for the 3 x 3 tiles about a world (x, z) (the eye), so they are grown before its blocks reach them.
void prefetch(const Layer* layer, double x, double z);

// The grown caves, or null while no ground is set (held by value so concurrent reset never invalidates an active caller).
std::shared_ptr<const Layer> layer();

// Whether any passage or hall can reach the world box (metres); grows the tiles under it that are not grown yet.
bool touches(const Layer* layer, double x0, double y0, double z0, double x1, double y1, double z1);

// The same over the tiles already grown, asking for none: for an answer anywhere in the world (the ground's heights
// out to its far edge), where a tile that no carved block reaches must not be grown for it.
bool touches_grown(const Layer* layer, double x0, double y0, double z0, double x1, double y1, double z1);

// The coarsest voxel the layer carves (YOMI_CAVES_MAX_STEP).
double max_step();

// The void's signed distance (metres, negative inside a cave) on a block of sx x sy x sz samples from (x0, y0, z0)
// at `step`, in out[(x * sy + y) * sz + z]. Points no cave can reach get +1e9.
void void_field(const Layer* layer, double x0, double y0, double z0, int sx, int sy, int sz, double step,
                std::vector<double>& out);

// HOLLOW GROUND (caves.md step 4): at a world point, whether it is inside a grown cave, and if so the first floor under
// it and the first roof over it (the void's zero crossings within `reach` metres; -1e9 or 1e9 where none is found: a
// shaft open to the sky has no roof).
bool column(const Layer* layer, double x, double y, double z, double reach, double& floor, double& roof);

// HOLLOW BELOW (water.md step 10): the first hollow under `top` (the ground) at a world (x, z), searched `depth` metres
// down: its floor and the roof over that floor (1e9 where it is open to the sky at `top`); false, both -1e9, where none
// is found (a tile not grown yet holds none).
bool below(const Layer* layer, double x, double z, double top, double depth, double& floor, double& roof);

// The grown caves' openings to the surface whose centres lie in the world plan box: x, y, z and radius each.
void openings(const Layer* layer, double x0, double z0, double x1, double z1, std::vector<double>& out);

}}  // namespace yomi::caves

// For offline checks (runtime/probe/checks/caves/check.py): one tile grown from a ground grid, and the same calls on it.
extern "C" {
// H: (n + 2 margin)^2 heights at dx, rows along +z, its corner at the tile's corner less the margin; the tile's corner
// at world (x0, z0); stats (16 doubles): passages km, connected share, segments, halls, sinks, springs, routed sinks,
// mouths, stages, seconds.
// rock: the tile's cave rock (yomi_cave_kinds.h's tile_rock: limestone, volcanic, or -1); stats[10..15]: the halls'
// void m3, the tallest hall, the halls' packed floats, the drawn halls, lava tubes, sea caves + 1000 x arches (stats[15]
// in: keep the halls' inputs).
void* yomi_caves_grow_tile(const double* H, int n, int margin, double dx, double x0, double z0, int64_t tx, int64_t ty,
                           int rock, double* stats);
// The same with the shore: the coast's rock (shore_rock) and the sea's level (NaN: none).
void* yomi_caves_grow_tile_at(const double* H, int n, int margin, double dx, double x0, double z0, int64_t tx,
                              int64_t ty, int rock, int coast_rock, double sea, double* stats);
// The layer driven as the generator drives it, on a ground grid and one rock (yomi_caves.cpp says what `out`, 6
// doubles, holds).
double yomi_caves_layer_probe(const double* H, int nw, double x0, double z0, int rock, double* out);
void yomi_caves_site_free(void* site);
int yomi_caves_site_touches(const void* site, double x0, double y0, double z0, double x1, double y1, double z1);
void yomi_caves_site_void_field(const void* site, double x0, double y0, double z0, int sx, int sy, int sz, double step,
                                double* out);
// column() on one site (floor_roof: 2 doubles); the site's openings (x, y, z, width, site frame), their count.
int yomi_caves_site_column(const void* site, double x, double y, double z, double reach, double* floor_roof);
int yomi_caves_site_openings(const void* site, double* out, int cap);
// below() on one site (floor_roof: 2 doubles, site frame), 1 where a hollow is found.
int yomi_caves_site_below(const void* site, double x, double z, double top, double depth, double* floor_roof);
// The site's carve arrays' digest (FNV-1a over every array): the same ground and tile give the same caves.
uint64_t yomi_caves_site_digest(const void* site);
// Grown halls: up to `cap` rows of 13 doubles [ox, oy, oz, x1, y1, z1, void_m3, tallest_m, plan0, plan1, dol_x, dol_y, dol_z].
int yomi_caves_site_halls(const void* site, double* out, int cap);
// Passage segments: up to `cap` rows of 14 doubles [ax, ay, az, bx, by, bz, w0, h0, w1, h1, active, open, kind, branch].
int yomi_caves_site_segments(const void* site, double* out, int cap);
// Rock bedding + joint metadata for cycles rock displacement; returns len(part).
int yomi_caves_site_rock_info(const void* site, double* part_out, double* rates_out, uint8_t* hard_out, int cap_part,
                              double* joints_az_out, double* joint_spacing_out, int* n_joints_out);
// Evaluates bed undulation (nx*ny) and joint plane offsets/apertures (i1 - i0 + 1) using exact C++ CarveRock parameters.
void yomi_caves_site_rock_fields(const void* site, double ox, double oy, int nx, int ny, double h_und, double* und_out,
                                 int k_joint, int64_t i0, int64_t i1, double* pos_out, double* ap_out);
// Active aquifer hydraulic head / water-table grid (gny * gnx doubles, site frame); returns cell count.
int yomi_caves_site_water_table(const void* site, double* out, int cap);
// Karst surface seating delta (S->ground[k] - S->ground_orig[k]: dolines, blind valleys, spring pocket valleys, collapse skylights).
int yomi_caves_site_seated_delta(const void* site, double* out, int cap);
// Active karst sinks / swallets / dolines: rows of 5 doubles [x, y, z, km2, kind] (site frame); returns sink count.
int yomi_caves_site_sinks(const void* site, double* out, int cap);
// Surface resurgence springs & paleo spring mouths: rows of 5 doubles [x, y, z, active_today, discharge_m3s] (site frame).
int yomi_caves_site_springs(const void* site, double* out, int cap);
// Evaluate carve_native's authentic CarveRock undulating joint-thrown cliff-band outcrop field on an (sx, sy, sz) grid.
void yomi_caves_site_outcrop_field(const void* site, double x0, double y0, double z0, int sx, int sy, int sz,
                                   double step, double outcrop_m, double* out);
}
