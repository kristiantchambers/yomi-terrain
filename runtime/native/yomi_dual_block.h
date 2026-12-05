#pragma once
#include "yomi_construction_contour.h"
#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

// A whole-block dual extractor that never refuses a block for its topology.
//
// This is a SECOND extractor beside `yomi::contour`, not a replacement for it.
// The contour kernel exists to refuse: it is the path a host uses when a patch
// must be provably clean or not published at all, and every one of its typed
// refusals is a property some caller depends on. This one exists to EMIT: a
// streaming terrain block has to produce geometry for whatever the field turns
// out to be, and a refusal there is a hole in the world, not a diagnosis.
//
// The three differences that follow from that are the whole design:
//
//  1. Ambiguity is resolved, not refused. A lattice face with four sign changes
//     is decided by the bilinear saddle value of its four SHARED corner values,
//     so the two cells across it -- and the two BLOCKS across it -- reach the
//     same answer without talking to each other. Where that decision would
//     collapse a tunnel into a doubled dual edge (Nielson's C16/C19 pair, the
//     case Wenger's manifold handling exists for) a guard flips the face to the
//     separating pairing, again from data both sides hold.
//
//  2. The lattice is the caller's. A streaming host already holds a padded
//     density buffer; re-sampling it is where the measured cost of the existing
//     kernel goes (99.4 % of its field evaluations never touch the surface).
//     Here the signs come from that buffer and the field is asked exactly one
//     full Hermite sample per CROSSING edge, plus the bisection's density
//     probes. `HermiteSource::LatticeGradient` asks it nothing at all.
//
//  3. Coordinates are global integers. `Settings::origin_cell` is the world
//     lattice address of local cell (0,0,0); every position is
//     `(origin_cell + p) * spacing` in double and every QEF is solved relative
//     to its own cell corner. Two blocks that both compute a given global cell
//     therefore produce bit-identical vertices, whatever their own origins are,
//     without a shared traversal order or a neighbour lookup.
//
//     The scope of that claim is one compilation. Like the contour kernel it
//     shares a solver with, this code is sensitive to floating-point
//     contraction: building the same source with and without FMA fusion moves
//     the last bits of a terrain block's vertices. Within one binary the result
//     is identical across threads, runs and block origins, which is what a seam
//     diff needs; across binaries compiled differently it is not, and a host
//     that intends to compare meshes produced by two different builds has to
//     pin `-ffp-contract` itself.
//
// Ownership is half-open: the block emits the polygon dual to every crossing
// lattice edge whose MINIMUM corner lies in [0, cells)^3. Those polygons need
// the vertices of cells -1 .. cells-1 on the perpendicular axes, which is what
// the apron is for.
namespace yomi::dual {
using hermite::Point;
using hermite::Vec;
using IVec = std::array<int,3>;
using LVec = std::array<int64_t,3>;

// The caller's density lattice, addressed in BLOCK-LOCAL lattice coordinates.
// Sample p (each component in [-apron_low, cells+apron_high]) lives at
// `data[(p[0]+apron_low)*stride[0] + ...]`. Strides are in elements, so a
// padded sub-window of a bigger buffer needs no copy.
template<class T> struct Lattice {
 const T* data=nullptr;
 std::array<std::ptrdiff_t,3> stride{1,0,0};
 IVec dims{0,0,0};
};
template<class T> inline Lattice<T> dense_lattice(const T* data,int dx,int dy,int dz){
 Lattice<T> out;out.data=data;out.dims={dx,dy,dz};
 out.stride={std::ptrdiff_t(1),std::ptrdiff_t(dx),std::ptrdiff_t(dx)*std::ptrdiff_t(dy)};
 return out;
}

// Where a crossing's position and normal come from.
//   Field           bisect the caller's field to `intersection_error`, then one
//                   full sample for the normal and the owner/boundary/material.
//   LatticeGradient linear interpolation of the two lattice values, normal from
//                   the lattice central-difference gradient. Zero field calls,
//                   no identity (owner 0, boundary 0, material -1). Central
//                   differences need one sample beyond each crossing endpoint;
//                   where the apron does not reach, the difference is one-sided.
//   Adaptive        decided per CELL from that cell's own eight corner values:
//                   - corners affine to within `adaptive_flatness` of a cell: the
//                     surface inside is a plane. Linear crossings and the cell's
//                     own affine gradient are then exact, and the field is not
//                     asked at all.
//                   - otherwise (a crease or real curvature inside the cell): the
//                     cell's crossings are refined against the field, each edge
//                     once. Without a field they keep linear positions and take
//                     the cell's trilinear gradient as their normal.
//                   Nothing reads a sample outside the cell, so two blocks that
//                   both compute a cell agree bit for bit with an apron of one,
//                   which the central differences of LatticeGradient do not. The
//                   flatness bound is a geometric error bound in cells, so this
//                   is refinement driven by error rather than by a block flag.
//                   Measured reason: the composed world field costs ~20 us per
//                   evaluation; refining every crossing of an edited block made
//                   a 5 m excavation publish in 876 ms against Transvoxel's 77.
enum class HermiteSource : uint8_t { Field=0, LatticeGradient=1, Adaptive=2 };

// Kobbelt's normal-cone classification of one dual vertex, not a singular-value
// rank: the sample count per cell changes with LOD and the rank changes with it.
enum class Feature : uint8_t { Smooth=0, Edge=1, Corner=2 };

// Field-refined crossings a caller keeps BETWEEN builds.
//
// A block refines the crossings of its APRON as well as of its own cells, so two
// neighbours refine, against the same field, every edge of the cell layer they
// share; and a block remeshed because a neighbour changed LOD refines all of its
// own again. The crossing on a lattice edge is a pure function of the field, the
// edge's two GLOBAL endpoints and the search settings, so a second block can be
// handed the first one's answer instead of paying ~20 us an evaluation for it
// again (#131).
//
// The key here is the global lattice edge and NOTHING else: the caller's store
// is responsible for scoping itself to one field revision, one spacing and one
// set of search settings (`intersection_error`, `lattice_scale`,
// `field_normals_optional`). `yomi_dual_crossing_cache.h` is such a store, and
// states how it does it; a caller whose field moves differently writes its own.
//
// `state` is what the search found: 1 a crossing carrying the field's own
// normal, 3 one whose normal the field declined to give (the caller substitutes
// its lattice's). `build` never offers 2 -- a refusal -- to `store`, because a
// refusal is also what a CANCELLED evaluation looks like, and a cancellation
// cached is a wrong mesh in every block that reads it afterwards.
struct CrossingCache {
 void* context=nullptr;
 bool (*lookup)(void* context,const LVec& minimum,int axis,Point& point,uint8_t& state)=nullptr;
 void (*store)(void* context,const LVec& minimum,int axis,const Point& point,uint8_t state)=nullptr;
};

struct Settings {
 // Per-axis cell counts. Any value in [2,64]; they need not agree and need not
 // be powers of two.
 IVec cells{32,32,32};
 // Lattice coverage, in cells, below and above the owned range. `apron_low` of
 // 1 is the minimum the ownership rule can work with. The manifold guard peeks
 // one cell past every cell it may change, so a block that wants its guard
 // decisions to agree with its neighbours' needs 2 low and 1 high; with less,
 // the faces it cannot see are left alone and counted.
 int apron_low=2,apron_high=1;
 double spacing=1.;
 // Global integer lattice address of local cell (0,0,0).
 LVec origin_cell{0,0,0};
 // Bisection stop, in metres of bracket width (see hermite::intersection_probed).
 double intersection_error=5e-5;
 HermiteSource source=HermiteSource::Field;
 // Adaptive only: the largest deviation of a cell's corner values from their own
 // affine fit, as a fraction of a cell of distance, that still counts as planar.
 double adaptive_flatness=.02;
 // Adaptive with a field: confirm each planar cell with two density probes.
 bool adaptive_verify=true;
 // Adaptive with a field and a known `lattice_scale`: how close to a UNIT
 // gradient a planar cell's own affine fit must be for its verification probe
 // to be skipped. 0, the default, never skips and is exactly today's behaviour.
 //
 // What the probe exists to catch is a fold: a corner of the cell lies past the
 // feature's medial axis, so the eight values are perfectly affine and the
 // linear crossing is up to half a cell wrong (a slab about one cell thick).
 // Sampling across a fold is sampling the MINIMUM of two branches, and the
 // affine fit through corners that straddle the ridge is strictly FLATTER than
 // either branch. A CSG world composes a near-distance field, whose branches
 // have |grad f| = 1 and which is 1-Lipschitz besides, so a cell whose fit falls
 // at one metre per metre is neither straddling a ridge nor holding anything
 // the lattice is misreporting -- and needs no probe.
 //
 // The test is therefore two-sided on `fall = steepness * lattice_scale`, the
 // fit's fall per cell in field units: `fall / spacing` must lie in
 // [f, 2-f] for the fraction f set here. Below the band is a fold. ABOVE it the
 // field is not a distance function there at all -- a heightfield's gradient is
 // sqrt(1+h_x^2+h_z^2) > 1 on every slope -- and the argument does not apply, so
 // those cells keep their probe. Setting f >= 1 empties the band and skips
 // nothing.
 //
 // MEASURED, and why it is gated on the host's CSG mask rather than on the band
 // alone. On a box -- an exact distance field, which is what a construction
 // solid or an edit brush is, and the only place a streaming host hands the
 // field over at all -- every planar cell is skipped, the search is 8 % cheaper
 // and the mesh is bit-identical. On a one-cell slab the folded cells keep their
 // probe, every failure is still a failure and the mesh is bit-identical. On a
 // HEIGHTFIELD it was NOT free: only the flattest cells entered the band, and
 // among those the probe was still catching curvature that the affine test
 // passes -- which is not a fold, and is not covered by the argument above.
 // 19 % cheaper, 13 % more vertical error, mesh changed.
 //
 // The argument only ever applied to a near-distance field, so the skip is now
 // taken only in cells the HOST has marked as CSG (`field_cells` value 2). A
 // heightfield cell is never marked, so the measured regression cannot occur;
 // `dual_adaptive_probe` runs both rows and the heightfield one is now
 // bit-identical with the skip on. With no mask at all nothing is marked and
 // nothing is skipped, which is exactly the behaviour every existing caller had.
 double adaptive_unit_gradient=0;
 // Adaptive with a field: which cells may ask it at all, and which of those the
 // host knows to be CSG. One byte per cell of the lattice's cell grid (dims-1
 // per axis, x fastest, cell -apron_low first); null means every cell may ask
 // and none is known to be CSG.
 //   0  may not ask: behaves exactly as it does with no field -- planar
 //      unverified, otherwise its own trilinear gradient.
 //   1  may ask.
 //   2  may ask, AND the host's construction/edit index says an authored solid
 //      or a brush occupies this cell itself, not merely its neighbourhood. The
 //      composed field there is a near-distance field, which is the assumption
 //      `adaptive_unit_gradient` rests on.
 // A host that knows WHERE its authored creases are sets the bytes from globally
 // aligned boxes, so two blocks still agree on a shared cell. Measured reason
 // for the mask existing at all: a formation flags whole blocks as construction,
 // and the field was 19 s of worker time against Transvoxel's 0.18.
 const uint8_t* field_cells=nullptr;
 // Accept a field sample that carries no normal (normal_valid false): keep the
 // field's crossing position and identity and take the normal from the cell's own
 // trilinear gradient, exactly as a cell with no field does. For a host whose
 // normals are finite differences this is one evaluation per crossing instead of
 // seven, and in a column-cached terrain four fewer columns.
 bool field_normals_optional=false;
 // Field units per lattice unit, when the lattice IS the field sampled and scaled
 // by a constant (a streaming host's SDF buffer: density / voxel size). 0 means
 // unknown. With it the endpoints of every crossing edge are known field values,
 // so refinement is a bracketed secant from them (hermite::intersection_scaled,
 // about one probe where the field is near linear instead of ~7), and a planar
 // cell is confirmed by ONE probe at the predicted surface, its distance judged
 // against the gradient the lattice already gives, instead of two bracketing it.
 double lattice_scale=0;
 // Cells whose geometry a FINER extraction produces instead of this block's own
 // dual vertex. One byte per cell, indexed exactly as `field_cells`; null means
 // none, which is the default and leaves every count and fingerprint in this
 // file unchanged.
 //
 // A marked cell contributes no dual vertex, and any lattice edge with a marked
 // cell among its four is not dual to a polygon here: in octree terms that edge
 // is no longer MINIMAL, so the polygon belongs to the finer level (Ju,
 // Losasso, Schaefer & Warren 2002). Neither omission can leave a hole, because
 // an edge with a marked cell among its four is exactly an edge whose polygon
 // the finer level emits, and a marked cell's own vertex is only ever asked for
 // by such an edge.
 //
 // `yomi_dual_refine.h` owns the marking rule and the finer extraction; this
 // pointer is the whole of the interface, so a caller that does not use that
 // header pays nothing and gets what it always got.
 const uint8_t* refined_cells=nullptr;
 // Singular-value floor for the QEF (see hermite::solve). The architectural
 // default keeps every constrained direction; the smooth regulariser below is
 // the knob for natural rock, not this one.
 double qef_truncation=1e-10;
 // theta = min pairwise dot of a component's Hermite normals. At or above
 // `smooth_cone` the vertex is smooth and takes the mass-point bias; below it
 // the vertex is a feature and takes the unbiased bounded solve.
 double smooth_cone=.9;
 // phi = max |n . unit(n_i x n_j)| over the cone-defining pair. Above this a
 // feature is a corner rather than an edge.
 double corner_cone=.7;
 // Tikhonov weight toward the mass point for smooth vertices only. 0 disables.
 double smooth_bias=.2;
 // Shading normals of vertices meshed WITHOUT the field (a cell that may not ask
 // it: every natural block in a streaming host). Off, the default, keeps the
 // per-cell normals every existing caller and fingerprint has. On, such a vertex
 // shades from the lattice's central-difference gradient -- the SDF gradient
 // Transvoxel shades with -- instead of from its own cell's eight corners: the
 // normalised sum of its component's crossing normals, each the central
 // gradients at its edge's two endpoints interpolated to the crossing. Those are
 // the Hermite normals `interpolate` already computes for every crossing and the
 // per-cell normals then replace, so this costs no lattice read. The vertex is
 // marked `VertexInfo::lattice_shading`, and a host does not split it at a
 // "crease": lattice data cannot tell a crease from a step a few cells wide.
 //
 // WHY (terrain surface lane, 23 September 2026). A cell's own trilinear or
 // affine gradient is a one-cell stencil. Wherever the ground carries a step or
 // lip a few cells wide running diagonal to the lattice -- every strata riser --
 // that normal flips cell by cell along the lip, and the two-value light and the
 // slope-thresholded pigment turn the flip into a row of cell-sized teeth: the
 // "chamfered sawtooth" of the 23 September report (8 m teeth on 8 m cells in the
 // critic's eastern frames), and speckle on the treads at LOD 0-2. With this on
 // the teeth are gone and the geometry is bit-identical
 // (Docs/VisualReview/20260923-dual-sawtooth/, tools/preview/mesh_look.cpp). The
 // central gradients' trilinear interpolation AT THE VERTEX was also tried; it
 // reads 48 samples a vertex and kept a faint serration along the risers.
 //
 // Seams: the central difference at a lattice point whose index is `cells-1`
 // (mod `cells`, i.e. one point inside a block face of the tiling) is taken
 // forward and at `1` backward, so a block and its neighbour, whose aprons end
 // one point either side of the layer they share, compute a shared cell's
 // normals -- and a shared crossing's edge normal -- from the same samples, bit
 // for bit, with the engine's apron of one (`dual_adaptive_probe`).
 bool lattice_shading_normals=false;
 // Where a field-refined crossing may be taken from, and left for, another
 // build. Null is no cache, which is what every existing caller gets.
 const CrossingCache* crossing_cache=nullptr;
 bool manifold_guard=true;
 // Overlapping ownership, for LOD faces. Half-open ownership gives a block the
 // polygons crossing its three MINUS faces and none crossing its plus faces, so
 // beside a FINER neighbour a coarse block stops up to one of its own cells
 // short of its plus face: a lateral gap no vertical skirt covers, and the
 // cross-LOD band that would close it exactly does not reach zero open edges
 // (dual_seam_probe). With this set the block also emits the polygons crossing
 // its three plus faces, from cells `cells` that an `apron_high` of one already
 // covers. Against a same-LOD neighbour they are bit-identical duplicates of
 // polygons that neighbour owns (same vertices, same split: invisible); against
 // another LOD they are overlap from both sides. They come last and are counted
 // in `Counters::overlap_triangles`, so a host can keep them out of collision.
 // With `export_cell_slots` the extra cell layer is part of the exported grid;
 // its extent is `Mesh::cell_slot_dims` and the `Mesh` overload of
 // `cell_slot_index` addresses it. (Until #133 this combination was ignored,
 // which made `build_refined` refuse overlapping ownership outright, and the
 // engine runs with overlap on -- so refinement could never be enabled there.)
 bool overlap_plus_faces=false;
 // How far beyond a face plane, in cells, the vertices of the cell layers OUTSIDE
 // the block (-1 below, `cells` above) may stay. 0 leaves them where they are.
 // A polygon crossing a face joins an outside vertex to its inside partner across
 // that face; with a reach r the outside vertex is slid ALONG that segment until
 // it sits r cells past the plane, so it stays on the surface the two of them
 // span. Why: a coarse block's face-crossing polygons otherwise lie a whole
 // coarse cell deep in a finer neighbour's territory, on a surface that lacks the
 // neighbour's detail and can stand above it. (An earlier note here cited a creek
 // that vanished from a capture; that was water streaming timing -- Transvoxel
 // shows the same creek at 0 and at 1,269 pixels in two identical runs -- and is
 // withdrawn. The geometric argument stands on its own.) The gap those polygons exist
 // to close lies BEFORE the face, so a quarter cell past it is enough. Against a
 // same-LOD neighbour both blocks slide along the SAME segment, so their pieces
 // stay collinear and overlap by 2r. A host that uses this must take collision
 // from the overlap polygons too: the owned ones no longer span the whole strip.
 // Cells outside in more than one axis (block edges and corners) are left alone.
 double apron_reach=0;
 // Keep every vertex the block solved, not only the ones its own polygons
 // index. A block that owns no polygon in a cell still SOLVES that cell (the
 // apron ring at index -1, and every cell whose quads fall outside the owned
 // range), and a cross-LOD band needs those vertices by name. Off, the mesh is
 // compacted exactly as before; on, indices are the uncompacted ones.
 bool export_all_vertices=false;
 // Export `Mesh::cell_slots`: which vertex each of a cell's twelve edge slots
 // resolved to. This is the cell's component structure in the only form a
 // caller outside the extractor can use -- "the vertex of cell c that owns the
 // crossing on lattice edge e" -- which is exactly the question the minimal-edge
 // rule asks at a seam.
 bool export_cell_slots=false;
 // Export `Mesh::crossings` and `Mesh::crossing_of_edge`: the Hermite point on
 // every crossing lattice edge, and the lattice-edge index into it. A cross-LOD
 // band builds polygons the block itself does not own, and it must place and
 // identify them from the SAME Hermite data rather than re-deriving it.
 bool export_crossings=false;
 // Polled every `cancel_interval` steps of every pass.
 const std::atomic<bool>* cancel=nullptr;
 size_t cancel_interval=4096;
 // Mesh::fingerprint, a byte-serial FNV-1a over every vertex and triangle: the
 // probes' identity check. A host that never reads it (VoxelMesherYomi) turns
 // it off; at ~3,000 triangles a block it was a sixth of the extractor's time.
 bool fingerprint=true;
 // Normalize endpoint gradients to unit vectors before blending along lattice
 // crossing edges so steep cliffs (|grad f| = 2..6) do not overpower flatter faces.
 bool eikonal_normalize=false;
 // Optional per-cell steep bare-rock mask (indexed like `field_cells`, pure function
 // of global coordinates) using `rock_smooth_cone` / `rock_smooth_bias` on rock cells.
 const uint8_t* rock_cells=nullptr;
 double rock_smooth_cone=.85;
 double rock_smooth_bias=.02;
 // Internal options used by `build_refined` sub-blocks: skip polygon emission
 // and skip negative-apron vertex solves when only [0, cells)^3 slots are read.
 bool vertices_only=false;
 bool skip_negative_apron_vertices=false;
};

struct Triangle {
 std::array<uint32_t,3> vertices{};
 uint64_t owner=0,boundary=0;
 int material=-1;
 // The Hermite normal of the crossing edge this triangle's polygon is dual to.
 //
// Shading contract for P1: a renderer uses `Mesh::normals[v]` at a vertex whose
 // feature class is Smooth, and this per-triangle-corner normal at a vertex
 // whose class is Edge or Corner. That is the cheap half of split normals --
 // creases stay crisp without duplicating vertices -- and it costs no field
 // resampling. Splitting vertices per smoothing group is deferred.
 Vec edge_normal{};
 // Provenance of the POLYGON this triangle belongs to: the block-local minimum
 // corner of the lattice edge the polygon is dual to, and that edge's axis.
 // With `Settings::origin_cell` this names the edge in global lattice
 // coordinates, which is how a seam test welds two blocks' polygon sets and
 // catches a polygon emitted twice -- by identity, never by position. Local
 // coordinates stay inside [-1, cells] on every axis, so int16 is exact.
 std::array<int16_t,3> edge_minimum{};
 uint8_t edge_axis=0;
 // Which lattice `edge_minimum` addresses: 0 is the block's own, d > 0 is the
 // sub-lattice at `spacing / 2^d` of `yomi_dual_refine.h`, whose integer
 // coordinates are the block-local ones multiplied by 2^d. A seam weld and a
 // duplicate-polygon check compare (level, minimum, axis), so a coarse edge and
 // a fine edge lying inside it are never confused. Nothing in `build` writes
 // anything but 0, and the fingerprint does not read this field.
 uint8_t edge_level=0;
};

// (cell, component) -> vertex id, exported rather than compacted away: the
// refinement and seam work downstream needs to name a vertex by the global cell
// that owns it, not by an index that renumbers whenever topology changes.
struct VertexInfo {
 LVec cell{};
 uint32_t component=0;
 Feature feature=Feature::Smooth;
 // Which member of the field family, and therefore which lattice, `cell` is an
 // address in. 0 is the block's own spacing. A cross-LOD transition band adds
 // vertices reconstructed on the neighbour's COARSER lattice (level 1, spacing
 // 2 * `Settings::spacing`, cell coordinates in that lattice's units), and a
 // seam weld has to tell the two address spaces apart.
 uint8_t lattice_level=0;
 // The opposite direction: 0 is this block's lattice, d > 0 means `cell` is an
 // address in the sub-lattice at `spacing / 2^d` that `yomi_dual_refine.h`
 // extracted inside one coarse cell. `cell` is then the global FINE cell, i.e.
 // the coarse cell times 2^d plus the sub-cell. Together with `component` it
 // still names the vertex uniquely across blocks, which is what a seam weld
 // needs. `build` never writes anything but 0.
 uint8_t refine_depth=0;
 // The shading normal came from the lattice's SDF gradient
 // (`Settings::lattice_shading_normals`), not from Hermite data: a host shades
 // it smooth and never splits it at a crease, whatever `feature` says about the
 // vertex's placement.
 bool lattice_shading=false;
};

struct Counters {
 size_t lattice_points=0,crossing_edges=0;
 // Full field samples (normal + identity) and density-only evaluations. Both
 // are zero in LatticeGradient mode.
 size_t hermite_samples=0,density_evaluations=0;
 // Crossing edges whose bisection did not converge and fell back to linear
 // interpolation of the lattice values. Always emitted, never fatal.
 size_t hermite_fallbacks=0;
 // Triangles emitted only because of `overlap_plus_faces`; they are the LAST
 // `overlap_triangles` entries of `Mesh::triangles`.
 size_t overlap_triangles=0;
 // Outside-layer vertices moved by `apron_reach`.
 size_t apron_vertices_slid=0;
 // Adaptive: cells taken as planar (no field), cells that were not, and the
 // crossings the latter paid to refine.
 size_t adaptive_planar_cells=0,adaptive_cells=0,adaptive_edges=0;
 size_t adaptive_verified=0,adaptive_verify_failed=0;
 // Planar cells `adaptive_unit_gradient` excused from their verification probe.
 size_t adaptive_verify_skipped=0;
 // `Settings::crossing_cache`: crossings another build had already refined, and
 // crossings this one refined itself. A miss is one refinement paid for, so the
 // two together are what the search would have cost with no cache at all.
 size_t crossing_cache_hits=0,crossing_cache_misses=0;
 // `Settings::refined_cells`: cells whose vertex this block did not solve, and
 // lattice edges it left to the finer level because one of their four cells was
 // marked. Both stay zero when the pointer is null.
 size_t refined_cells=0,refined_polygons_deferred=0;
 size_t ambiguous_faces=0;
 size_t manifold_guard_activations=0,manifold_guard_unresolved=0,manifold_guard_unavailable=0;
 size_t quads=0,triangles=0;
 size_t degenerate_triangles_dropped=0,degenerate_polygons_dropped=0;
 // Emitted triangles whose area is below the contour kernel's own degeneracy
 // floor (1e-12 m^2). They are KEPT: dropping one leaves a hole, and a hole is
 // worse than a sliver. Counted so a host can see them.
 size_t sliver_triangles=0;
 size_t qef_fallbacks=0;
 size_t smooth_vertices=0,edge_vertices=0,corner_vertices=0;
};

struct Mesh {
 bool ok=false;
 // "" when ok and non-empty; otherwise one of "empty_surface" (ok),
 // "invalid_settings", "invalid_field", "cancelled".
 std::string reason;
 std::vector<Vec> vertices,normals;
 std::vector<VertexInfo> provenance; // parallel to `vertices`
 std::vector<Triangle> triangles;
 // Present when `Settings::export_cell_slots` is set. Twelve entries per cell
 // of the solved range, addressed by `cell_slot_index` below; -1 where the slot
 // carries no crossing or its vertex was compacted away.
 std::vector<int32_t> cell_slots;
 // The per-axis extent of that cell grid, whose first cell is -1. Normally
 // `cells + 1`; with `Settings::overlap_plus_faces` the block also solves the
 // layer at index `cells`, so it is `cells + 2`. Always filled in, so a caller
 // addresses the slots from the mesh rather than from its own idea of the
 // range.
 IVec cell_slot_dims{0,0,0};
 // Present when `Settings::export_crossings` is set. `crossing_of_edge` is
 // indexed by `edge_index_of` below and holds -1 where the edge does not cross;
 // otherwise it indexes `crossings`.
 std::vector<Point> crossings;
 std::vector<int32_t> crossing_of_edge;
 // The lattice extent `crossing_of_edge` is addressed over, i.e. the caller's
 // `Lattice::dims`, and the lowest lattice coordinate (-apron_low).
 IVec lattice_dims{0,0,0};
 int lattice_low=0;
 Counters counters;
 uint64_t fingerprint=1469598103934665603ull;
};

// Address of one lattice edge inside `Mesh::crossing_of_edge`. `p` is the
// edge's minimum corner in block-local lattice coordinates.
inline size_t edge_index_of(const Mesh& mesh,const IVec& p,int axis){
 const size_t point=size_t((p[2]-mesh.lattice_low)*mesh.lattice_dims[1]+(p[1]-mesh.lattice_low))*
                    size_t(mesh.lattice_dims[0])+size_t(p[0]-mesh.lattice_low);
 return point*3+size_t(axis);
}

// Address of one cell's twelve slots inside `Mesh::cell_slots`. `cell` is
// block-local and must lie in [-1, cells)^3; the slot is the contour kernel's
// own edge numbering (`contour::detail::edge_index`). This overload assumes the
// ordinary solved range, which is what a block without `overlap_plus_faces`
// has; the one below reads the extent the mesh itself reports and is correct
// for either.
// `dims` is the grid's own per-axis extent (`Mesh::cell_slot_dims`), whose
// first cell is -1.
inline size_t cell_slot_index_of(const IVec& dims,const IVec& cell){
 return (size_t((cell[2]+1)*dims[1]+(cell[1]+1))*size_t(dims[0])+size_t(cell[0]+1))*12;
}
inline size_t cell_slot_index(const IVec& cells,const IVec& cell){
 return cell_slot_index_of(IVec{cells[0]+1,cells[1]+1,cells[2]+1},cell);
}
inline size_t cell_slot_index(const Mesh& mesh,const IVec& cell){
 return cell_slot_index_of(mesh.cell_slot_dims,cell);
}

namespace detail {
using contour::detail::edge_axis;
using contour::detail::edge_corner;
using contour::detail::edge_index;

// Nielson's asymptotic decider over one lattice face, from the four corner
// values alone. Returns the pairing of the face's four crossing edges:
//   0 -> {eu0,ev0} and {eu1,ev1}   (the c00/c11 corners are isolated)
//   1 -> {eu0,ev1} and {eu1,ev0}   (the c10/c01 corners are isolated)
// A function of the face, so both cells and both blocks decide identically.
inline int saddle_pairing(double a,double b,double c,double d){
 const double denominator=a+c-b-d;
 const double saddle=denominator!=0?(a*c-b*d)/denominator:0.;
 return ((saddle<0)==(a<0))?1:0;
}

// The four crossing edges of cell face (axis,side), as cell edge slots.
// Order is eu0, eu1, ev0, ev1 -- the same physical edges whichever of the two
// cells sharing the face asks, so the pairing above transfers unchanged.
inline void face_slots(int axis,int side,int out[4]){
 const int u=(axis+1)%3,v=(axis+2)%3;
 out[0]=u*4+0+2*side;
 out[1]=u*4+1+2*side;
 out[2]=v*4+side+0;
 out[3]=v*4+side+2;
}

struct Topology {
 int parent[12];
 bool crossing[12];
};
inline int root12(int* parent,int i){while(parent[i]!=i){parent[i]=parent[parent[i]];i=parent[i];}return i;}
inline void join12(int* parent,int a,int b){const int ra=root12(parent,a),rb=root12(parent,b);if(ra!=rb)parent[ra]=rb;}

// Ju & Udeshi's cheap half, factored out of the polygon pass so that a
// cross-LOD band splits a mixed-size quad by exactly the same rule as the block
// interior: pick the diagonal whose two triangles agree best with the
// crossing's own Hermite normal, which is also the test that rejects a folded
// split. Newell's normal fixes the sign, so the choice does not depend on which
// way the quad happens to be wound. `repeat_a`/`repeat_b` mark a diagonal whose
// two endpoints are the same vertex; with both marked there is no quad left.
// Returns the triangle count and writes corner indices into `out`.
inline int split_quad(const Vec* quad,const Vec& crossing_normal,bool repeat_a,bool repeat_b,
                      int out[2][3]){
 Vec newell{};
 for(int i=0;i<4;i++){
  const Vec& c=quad[i];const Vec& d=quad[(i+1)%4];
  newell[0]+=(c[1]-d[1])*(c[2]+d[2]);
  newell[1]+=(c[2]-d[2])*(c[0]+d[0]);
  newell[2]+=(c[0]-d[0])*(c[1]+d[1]);
 }
 Vec reference=crossing_normal;
 if(hermite::dot(newell,reference)<0)reference=hermite::scale(reference,-1);
 auto score=[&](const Vec& qa,const Vec& qb,const Vec& qc){
  const Vec normal=contour::detail::cross(hermite::minus(qb,qa),hermite::minus(qc,qa));
  const double length=std::hypot(normal[0],normal[1],normal[2]);
  if(!(length>0))return 0.;
  return hermite::dot(normal,reference)/length;
 };
 double first_score=std::min(score(quad[0],quad[1],quad[2]),score(quad[0],quad[2],quad[3]));
 double second_score=std::min(score(quad[1],quad[2],quad[3]),score(quad[1],quad[3],quad[0]));
 if(repeat_a)first_score=-2;
 if(repeat_b)second_score=-2;
 if(repeat_a&&repeat_b)return 0;
 if(second_score>first_score){
  out[0][0]=1;out[0][1]=2;out[0][2]=3;
  out[1][0]=1;out[1][1]=3;out[1][2]=0;
 }else{
  out[0][0]=0;out[0][1]=1;out[0][2]=2;
  out[1][0]=0;out[1][1]=2;out[1][2]=3;
 }
 return 2;
}

inline bool finite_settings(const Settings& settings){
 return std::isfinite(settings.spacing)&&settings.spacing>0&&
        std::isfinite(settings.intersection_error)&&settings.intersection_error>0&&
        std::isfinite(settings.qef_truncation)&&settings.qef_truncation>=0&&
        std::isfinite(settings.smooth_cone)&&std::isfinite(settings.corner_cone)&&
        std::isfinite(settings.smooth_bias)&&settings.smooth_bias>=0&&
        std::isfinite(settings.adaptive_unit_gradient)&&settings.adaptive_unit_gradient>=0;
}
inline bool valid(const Settings& settings,const IVec& dims){
 if(!finite_settings(settings))return false;
 if(settings.apron_low<1||settings.apron_high<0||settings.apron_low>8||settings.apron_high>8)return false;
 if(settings.cancel_interval<1)return false;
 for(int i=0;i<3;i++){
  if(settings.cells[size_t(i)]<2||settings.cells[size_t(i)]>64)return false;
  if(dims[size_t(i)]!=settings.cells[size_t(i)]+settings.apron_low+settings.apron_high+1)return false;
  // (origin_cell + lattice extent) * spacing must stay a finite double.
  const int64_t extent=int64_t(dims[size_t(i)]);
  if(settings.origin_cell[size_t(i)]>(int64_t(1)<<48)-extent||
     settings.origin_cell[size_t(i)]<-((int64_t(1)<<48)-extent))return false;
 }
 return true;
}
} // namespace detail

// A field that is never called. `LatticeGradient` needs no field at all, but
// the extractor is one template, so this is what the two-argument overload
// hands it.
struct NoField {
 struct Sample {
  double density=0;
  Vec normal{0,1,0};
  bool normal_valid=true;
  uint64_t owner=0,boundary=0;
  int material=-1;
 };
 Sample operator()(const Vec&) const {return Sample{};}
 double density(const Vec&) const {return 0;}
};

// Extract one block. Never refuses for topology: `ok` is false only for invalid
// settings, a non-finite lattice value, or cancellation.
template<class T,class Field>
void build_into(const Settings& settings,const Lattice<T>& lattice,Field&& field,Mesh& out){
 out.ok=false;out.reason.clear();
 out.vertices.clear();out.normals.clear();out.provenance.clear();out.triangles.clear();
 out.cell_slots.clear();out.crossings.clear();out.crossing_of_edge.clear();
 out.counters=Counters{};out.fingerprint=1469598103934665603ull;
 const IVec cell_counts=settings.cells;
 if(lattice.data==nullptr||!detail::valid(settings,lattice.dims)){out.reason="invalid_settings";return;}
 const int low=-settings.apron_low;
 const IVec dims=lattice.dims;
 const size_t lattice_size=size_t(dims[0])*size_t(dims[1])*size_t(dims[2]);
 out.lattice_dims=dims;out.lattice_low=low;

 size_t tick=0;bool cancelled=false;
 auto abandoned=[&]()->bool{
  if(cancelled)return true;
  if(!settings.cancel)return false;
  if(++tick<settings.cancel_interval)return false;
  tick=0;
  if(settings.cancel->load(std::memory_order_relaxed))cancelled=true;
  return cancelled;
 };

 // ---- the caller's lattice, copied flat once and checked for finiteness -----
 struct BuildWorkspace {
  std::vector<double> value;
  std::vector<int32_t> crossing_slot;
  std::vector<uint8_t> below;
  std::vector<uint8_t> face_flip;
  std::vector<int32_t> slot_vertex;
  std::vector<uint8_t> cell_crosses;
  std::vector<Point> crossing, refined;
  std::vector<uint8_t> refined_state;
  std::vector<std::pair<IVec,int>> crossing_edges_buf;
 };
 static thread_local BuildWorkspace scratch;
 auto& value=scratch.value;value.resize(lattice_size);
 {
  size_t written=0;
  for(int z=0;z<dims[2];z++)for(int y=0;y<dims[1];y++){
   const std::ptrdiff_t row=std::ptrdiff_t(y)*lattice.stride[1]+std::ptrdiff_t(z)*lattice.stride[2];
   for(int x=0;x<dims[0];x++){
    const double density=double(lattice.data[row+std::ptrdiff_t(x)*lattice.stride[0]]);
    if(!std::isfinite(density)){out.reason="invalid_field";out.counters.lattice_points=written;return;}
    value[written++]=density;
   }
   if(abandoned()){out.reason="cancelled";return;}
  }
  out.counters.lattice_points=written;
 }
 auto point_index=[&](const IVec& p){
  return size_t((p[2]-low)*dims[1]+(p[1]-low))*size_t(dims[0])+size_t(p[0]-low);
 };
 auto at=[&](const IVec& p){return value[point_index(p)];};
 auto negative=[&](const IVec& p){return at(p)<0;};
 auto edge_key=[&](const IVec& p,int axis){return point_index(p)*3+size_t(axis);};
 auto lattice_position=[&](const IVec& p){
  Vec q;
  for(int i=0;i<3;i++)q[size_t(i)]=double(settings.origin_cell[size_t(i)]+int64_t(p[size_t(i)]))*settings.spacing;
  return q;
 };
 auto inside_lattice=[&](const IVec& p){
  for(int i=0;i<3;i++)if(p[size_t(i)]<low||p[size_t(i)]>low+dims[size_t(i)]-1)return false;
  return true;
 };

 // ---- crossing edges ------------------------------------------------------
 auto& crossing_slot=scratch.crossing_slot;
 crossing_slot.assign(lattice_size*3,-1);
 struct CrossingEdge { IVec origin; int axis; };
 std::vector<CrossingEdge> crossing_edges;
 {
  int32_t next=0;
  // One sign byte per sample, then flat indices: `value` is stored z, y, x
  // exactly as point_index addresses it, so sample (x,y,z)'s neighbour along
  // `axis` is `stride[axis]` further on. Same edges, same axis/z/y/x order.
  auto& below=scratch.below;below.resize(lattice_size);
  for(size_t i=0;i<lattice_size;i++)below[i]=value[i]<0;
  const size_t strides[3]={1,size_t(dims[0]),size_t(dims[0])*size_t(dims[1])};
  for(int axis=0;axis<3;axis++){
   const size_t stride=strides[axis];
   size_t i=0;
   for(int z=0;z<dims[2];z++)for(int y=0;y<dims[1];y++)for(int x=0;x<dims[0];x++,i++){
    const int along=axis==0?x:(axis==1?y:z);
    if(along>=dims[size_t(axis)]-1)continue;
    if(below[i]==below[i+stride])continue;
    crossing_slot[i*3+size_t(axis)]=next++;
    crossing_edges.push_back(CrossingEdge{IVec{x+low,y+low,z+low},axis});
   }
   if(abandoned()){out.reason="cancelled";return;}
  }
  out.counters.crossing_edges=size_t(next);
 }

 // ---- Hermite data, one entry per crossing edge ---------------------------
 auto& crossing=scratch.crossing;crossing.resize(out.counters.crossing_edges);
 // Adaptive: field-refined crossings, filled on demand by the vertex pass.
 auto& refined=scratch.refined;auto& refined_state=scratch.refined_state;
 const bool adaptive=settings.source==HermiteSource::Adaptive;
 constexpr bool has_field=!std::is_same_v<std::decay_t<Field>,NoField>;
 if(adaptive){refined.resize(crossing.size());refined_state.assign(crossing.size(),0);}
  // Settings::lattice_shading_normals: the stencil at a lattice point is chosen by
  // its place in the block tiling, never by where this block's apron happens to
  // end, so the two blocks computing a shared cell agree (see the setting).
  const bool consistent_stencil=settings.lattice_shading_normals;
  auto gradient=[&](const IVec& p){
   Vec g{};
   for(int i=0;i<3;i++){
    IVec lower=p,upper=p;--lower[size_t(i)];++upper[size_t(i)];
    bool has_low=inside_lattice(lower),has_high=inside_lattice(upper);
    if(consistent_stencil&&cell_counts[size_t(i)]>=4){
     // Position in the block TILING (blocks of `cells` abutting face to face),
     // which the block's local index gives whatever its origin: local -1 and
     // cells-1 are the same plane seen from the two blocks sharing it.
     const int n=cell_counts[size_t(i)],r=((p[size_t(i)]%n)+n)%n;
     if(r==n-1&&has_high)has_low=false;
     else if(r==1&&has_low)has_high=false;
    }
    if(has_low&&has_high)g[size_t(i)]=(at(upper)-at(lower))/(2*settings.spacing);
    else if(has_high)g[size_t(i)]=(at(upper)-at(p))/settings.spacing;
    else if(has_low)g[size_t(i)]=(at(p)-at(lower))/settings.spacing;
   }
   return g;
  };
  auto interpolate=[&](const IVec& a,const IVec& b){
   Point result;
   const double da=at(a),db=at(b);
   const double denominator=da-db;
   double t=denominator!=0?da/denominator:.5;
   t=t<0?0:(t>1?1:t);
   const Vec pa=lattice_position(a),pb=lattice_position(b);
   result.position=hermite::plus(pa,hermite::scale(hermite::minus(pb,pa),t));
   Vec ga=gradient(a),gb=gradient(b);
   if(settings.eikonal_normalize){
    const double la=std::hypot(ga[0],ga[1],ga[2]),lb=std::hypot(gb[0],gb[1],gb[2]);
    if(la>1e-12&&std::isfinite(la))ga=hermite::scale(ga,1/la);
    if(lb>1e-12&&std::isfinite(lb))gb=hermite::scale(gb,1/lb);
   }
   Vec g=hermite::plus(hermite::scale(ga,1-t),hermite::scale(gb,t));
   const double length=std::hypot(g[0],g[1],g[2]);
   Vec axis_fallback=hermite::minus(pb,pa);
   const double axis_length=std::hypot(axis_fallback[0],axis_fallback[1],axis_fallback[2]);
   if(length>1e-300&&std::isfinite(length))result.normal=hermite::scale(g,1/length);
   else if(axis_length>0)result.normal=hermite::scale(axis_fallback,(da<0?1.:-1.)/axis_length);
   else result.normal={0,1,0};
   result.owner=0;result.boundary=0;result.material=-1;
   return result;
  };
  auto full_sample=[&](const Vec& p){
   ++out.counters.hermite_samples;
   return field(p);
  };
  auto density_sample=[&](const Vec& p)->double{
   ++out.counters.density_evaluations;
   return contour::detail::probe_density(field,p);
  };
  // Field refinement of one crossing edge, seeded by the lattice's own straight-
  // line estimate (see hermite::intersection_seeded): two density probes where
  // the field is near linear along the edge, instead of a blind bisection.
  auto seeded=[&](const IVec& a,const IVec& b){
   const double da=at(a),db=at(b),denominator=da-db;
   const double seed=denominator!=0?std::clamp(da/denominator,0.,1.):.5;
   // A lattice value of exactly zero puts the crossing ON a lattice point; the
   // blind form pins it there exactly, a seeded bracket would sit half an error off.
   if(da==0||db==0)return hermite::intersection_probed(lattice_position(a),lattice_position(b),
                                                       full_sample,density_sample,settings.intersection_error);
   if(settings.lattice_scale>0)return hermite::intersection_scaled(lattice_position(a),lattice_position(b),
                                       da*settings.lattice_scale,db*settings.lattice_scale,
                                       full_sample,density_sample,settings.intersection_error,
                                       settings.field_normals_optional);
   return hermite::intersection_seeded(lattice_position(a),lattice_position(b),da<0,seed,
                                       full_sample,density_sample,settings.intersection_error,
                                       settings.field_normals_optional);
  };
  // The same refinement, through `Settings::crossing_cache`. `state` is 1 (the
  // field's own normal), 3 (position and identity only) or 2 (refused; the
  // caller falls back to its lattice). Only 1 and 3 are stored: a refusal is
  // indistinguishable from a cancelled evaluation, and caching one would answer
  // a later block with a hole.
  struct Refined{Point point;uint8_t state=2;};
  auto refine_edge=[&](const IVec& a,const IVec& b,int axis)->Refined{
   LVec key;
   for(int i=0;i<3;i++)key[size_t(i)]=settings.origin_cell[size_t(i)]+int64_t(a[size_t(i)]);
   Refined result;
   const CrossingCache* cache=settings.crossing_cache;
   if(cache&&cache->lookup&&cache->lookup(cache->context,key,axis,result.point,result.state)){
    ++out.counters.crossing_cache_hits;return result;}
   ++out.counters.crossing_cache_misses;
   const auto probed=seeded(a,b);
   if(!probed.ok)return result;
   result.point=probed.point;result.state=probed.normal_missing?uint8_t(3):uint8_t(1);
   if(cache&&cache->store)cache->store(cache->context,key,axis,result.point,result.state);
   return result;
  };
  // The first pass already found these sparse edges in axis/Z/Y/X order.
  // Retain that exact order instead of rescanning all three dense lattices.
  for(size_t slot=0;slot<crossing_edges.size();++slot){
    const IVec a=crossing_edges[slot].origin;
    const int axis=crossing_edges[slot].axis;
    if(abandoned()){out.reason="cancelled";return;}
    IVec b=a;++b[size_t(axis)];
    if(settings.source!=HermiteSource::Field){crossing[size_t(slot)]=interpolate(a,b);continue;}
    const auto probed=refine_edge(a,b,axis);
    if(probed.state!=2){const Vec lattice_normal=probed.state==3?interpolate(a,b).normal:probed.point.normal;
     crossing[size_t(slot)]=probed.point;crossing[size_t(slot)].normal=lattice_normal;}
    else{crossing[size_t(slot)]=interpolate(a,b);++out.counters.hermite_fallbacks;}
  }
  if(cancelled){out.reason="cancelled";return;}

 // ---- cell topology -------------------------------------------------------
 // Cells the lattice covers at all, and the subset that gets vertices.
 const int cell_low=low,cell_high[3]={cell_counts[0]+settings.apron_high,
                                      cell_counts[1]+settings.apron_high,
                                      cell_counts[2]+settings.apron_high};
 auto covered_cell=[&](const IVec& c){
  for(int i=0;i<3;i++)if(c[size_t(i)]<cell_low||c[size_t(i)]>=cell_high[i])return false;
  return true;
 };
 // `Settings::refined_cells`, read through the same indexing as `field_cells`.
 // A cell the lattice does not cover is never marked, so a caller need not pad
 // its mask beyond the cell grid.
 auto marked_cell=[&](const IVec& c){
  if(!settings.refined_cells||!covered_cell(c))return false;
  return settings.refined_cells[
   (size_t(c[2]+settings.apron_low)*size_t(dims[1]-1)+size_t(c[1]+settings.apron_low))*
   size_t(dims[0]-1)+size_t(c[0]+settings.apron_low)]!=0;
 };
 auto& face_flip=scratch.face_flip;face_flip.assign(lattice_size*3,0);

 // Build one cell's 12-slot union-find. `skip_axis`/`skip_side` leave one face
 // unpaired, which is what the manifold guard needs to ask whether a cell joins
 // the two halves of a face by any route OTHER than that face.
 auto topology=[&](const IVec& cell,int skip_axis,int skip_side,bool use_flip,detail::Topology& result){
  for(int e=0;e<12;e++){
   result.parent[e]=e;
   const IVec p=contour::detail::add(cell,detail::edge_corner(e));
   result.crossing[e]=crossing_slot[edge_key(p,detail::edge_axis(e))]>=0;
  }
  int ambiguous=0;
  for(int axis=0;axis<3;axis++)for(int side=0;side<2;side++){
   int slots[4];detail::face_slots(axis,side,slots);
   int present[4];int count=0;
   for(int i=0;i<4;i++)if(result.crossing[slots[i]])present[count++]=i;
   if(count==0)continue;
   if(count==4)++ambiguous;
   if(axis==skip_axis&&side==skip_side)continue;
   if(count==2){detail::join12(result.parent,slots[present[0]],slots[present[1]]);continue;}
   if(count!=4)continue; // parity makes 1 and 3 impossible; never guess.
   const int u=(axis+1)%3,v=(axis+2)%3;
   IVec c00=cell;c00[size_t(axis)]+=side;
   IVec c10=c00;++c10[size_t(u)];
   IVec c11=c10;++c11[size_t(v)];
   IVec c01=c00;++c01[size_t(v)];
   int pairing=detail::saddle_pairing(at(c00),at(c10),at(c11),at(c01));
   if(use_flip&&face_flip[edge_key(c00,axis)])pairing^=1;
   if(pairing==0){
    detail::join12(result.parent,slots[0],slots[2]);
    detail::join12(result.parent,slots[1],slots[3]);
   }else{
    detail::join12(result.parent,slots[0],slots[3]);
    detail::join12(result.parent,slots[1],slots[2]);
   }
  }
  return ambiguous;
 };

 // ---- manifold guard ------------------------------------------------------
 // Two cells sharing an ambiguous face collapse a tunnel when BOTH of them join
 // the face's two dual segments by some other route: all four of the face's
 // crossing edges then map to one vertex on each side, and the four polygons
 // around them all carry the same dual edge. Flipping the face to the other
 // pairing separates the cells if the other pairing is the one their own
 // interiors already follow -- which is the case that actually occurs. Both
 // sides evaluate this from the twelve lattice values of the two cells, so they
 // reach the same answer independently.
 //
 // A face can only have four crossings if the edge from its corner along `u`
 // crosses, so the faces are enumerated from the sparse crossing edges (each
 // edge along u names exactly one face, the one normal to (u+2)%3 at its
 // origin) instead of scanning every lattice point three times: a surface block
 // has ~1,600 crossing edges against ~130,000 dense face corners, and the scan
 // was a fifth of the extractor's time (perf-G, 22 Sep 2026). Each face's test
 // reads only the unflipped pairings of its two cells, so the order in which
 // faces are visited cannot change a flip, a counter or the mesh.
 if(settings.manifold_guard){
  detail::Topology first{},second{};
  for(const auto& face_edge:crossing_edges){
   const int axis=(face_edge.axis+2)%3;
   const int u=(axis+1)%3,v=(axis+2)%3;
   {
    const IVec face_corner=face_edge.origin;
    IVec upper=face_corner;             // the cell whose LOW face this is
    IVec lower=face_corner;--lower[size_t(axis)];
    // The face must have four crossing edges to be ambiguous at all.
    IVec along_v=face_corner;++along_v[size_t(v)];
    IVec along_u=face_corner;++along_u[size_t(u)];
    if(!inside_lattice(along_u)||!inside_lattice(along_v))continue;
    IVec far_u=along_v;++far_u[size_t(u)];
    if(!inside_lattice(far_u))continue;
    const int crossings=int(crossing_slot[edge_key(face_corner,u)]>=0)+
                        int(crossing_slot[edge_key(along_v,u)]>=0)+
                        int(crossing_slot[edge_key(face_corner,v)]>=0)+
                        int(crossing_slot[edge_key(along_u,v)]>=0);
    if(crossings!=4)continue;
    ++out.counters.ambiguous_faces;
    if(!covered_cell(upper)||!covered_cell(lower)){++out.counters.manifold_guard_unavailable;continue;}
    if(abandoned()){out.reason="cancelled";return;}
    // Connectivity of each cell WITHOUT this face, over the base pairings.
    (void)topology(lower,axis,1,false,first);
    (void)topology(upper,axis,0,false,second);
    int low_slots[4],high_slots[4];
    detail::face_slots(axis,1,low_slots);   // the lower cell sees it as side 1
    detail::face_slots(axis,0,high_slots);  // the upper cell sees it as side 0
    auto joined=[&](detail::Topology& topo,const int* slots,int first_a,int first_b,int second_a,int second_b){
     const int ra=detail::root12(topo.parent,slots[first_a]),rb=detail::root12(topo.parent,slots[first_b]);
     const int rc=detail::root12(topo.parent,slots[second_a]),rd=detail::root12(topo.parent,slots[second_b]);
     return ra==rc||ra==rd||rb==rc||rb==rd;
    };
    // pairing 0 pairs (0,2) and (1,3); pairing 1 pairs (0,3) and (1,2).
    auto collapses=[&](int pairing){
     const int a0=0,a1=pairing==0?2:3,b0=1,b1=pairing==0?3:2;
     return joined(first,low_slots,a0,a1,b0,b1)&&joined(second,high_slots,a0,a1,b0,b1);
    };
    IVec c00=face_corner;
    IVec c10=c00;++c10[size_t(u)];
    IVec c11=c10;++c11[size_t(v)];
    IVec c01=c00;++c01[size_t(v)];
    const int chosen=detail::saddle_pairing(at(c00),at(c10),at(c11),at(c01));
    if(!collapses(chosen))continue;
    if(collapses(chosen^1)){++out.counters.manifold_guard_unresolved;continue;}
    face_flip[edge_key(face_corner,axis)]=1;
    ++out.counters.manifold_guard_activations;
   }
  }
 }else{
  for(const auto& face_edge:crossing_edges){
   const int axis=(face_edge.axis+2)%3;
   const int u=(axis+1)%3,v=(axis+2)%3;
   {
    const IVec face_corner=face_edge.origin;
    IVec along_v=face_corner;++along_v[size_t(v)];
    IVec along_u=face_corner;++along_u[size_t(u)];
    if(!inside_lattice(along_u)||!inside_lattice(along_v))continue;
    IVec far_u=along_v;++far_u[size_t(u)];
    if(!inside_lattice(far_u))continue;
    const int crossings=int(crossing_slot[edge_key(face_corner,u)]>=0)+
                        int(crossing_slot[edge_key(along_v,u)]>=0)+
                        int(crossing_slot[edge_key(face_corner,v)]>=0)+
                        int(crossing_slot[edge_key(along_u,v)]>=0);
    if(crossings==4)++out.counters.ambiguous_faces;
   }
  }
 }

 // ---- one vertex per connected edge component of every cell in [-1,cells) --
 const int overlap=(settings.overlap_plus_faces&&settings.apron_high>=1)?1:0;
 const IVec vertex_dims={cell_counts[0]+1+overlap,cell_counts[1]+1+overlap,cell_counts[2]+1+overlap};
 out.cell_slot_dims=vertex_dims;
 const size_t vertex_cells=size_t(vertex_dims[0])*size_t(vertex_dims[1])*size_t(vertex_dims[2]);
 auto& slot_vertex=scratch.slot_vertex;slot_vertex.assign(vertex_cells*12,-1);
 std::vector<int32_t> slide_partner;std::vector<uint8_t> slide_axis,slide_high;
 auto vertex_cell_index=[&](const IVec& c){
  return size_t((c[2]+1)*vertex_dims[1]+(c[1]+1))*size_t(vertex_dims[0])+size_t(c[0]+1);
 };
 {
  const size_t reserve_guess=out.counters.crossing_edges?out.counters.crossing_edges:size_t(16);
  out.vertices.reserve(reserve_guess);out.normals.reserve(reserve_guess);
  out.provenance.reserve(reserve_guess);
  detail::Topology topo{};
  std::vector<Point> component;component.reserve(12);
  // Which cells hold a crossing edge at all, marked from the sparse edges: an
  // edge along `a` belongs to the four cells offset by 0 or -1 along the other
  // two axes. The same cells in the same order as testing each cell's twelve
  // edges, without twelve lookups for each of the ~36,000 empty ones.
  auto& cell_crosses=scratch.cell_crosses;cell_crosses.assign(vertex_cells,0);
  for(const auto& edge:crossing_edges){
   const int u=(edge.axis+1)%3,v=(edge.axis+2)%3;
   for(int du=0;du<2;du++)for(int dv=0;dv<2;dv++){
    IVec c=edge.origin;c[size_t(u)]-=du;c[size_t(v)]-=dv;
    bool in=true;
    for(int i=0;i<3;i++)if(c[size_t(i)]<-1||c[size_t(i)]>=cell_counts[size_t(i)]+overlap){in=false;break;}
    if(in)cell_crosses[vertex_cell_index(c)]=1;
   }
  }
  const int v_lo=settings.skip_negative_apron_vertices?0:-1;
  for(int z=v_lo;z<cell_counts[2]+overlap;z++)for(int y=v_lo;y<cell_counts[1]+overlap;y++)for(int x=v_lo;x<cell_counts[0]+overlap;x++){
   const IVec cell={x,y,z};
   if(!cell_crosses[vertex_cell_index(cell)])continue;
   // A marked cell's vertex belongs to the finer level. Nothing here asks for
   // it: every lattice edge that has this cell among its four is skipped below
   // for the same reason.
   if(settings.refined_cells&&marked_cell(cell)){++out.counters.refined_cells;continue;}
   if(abandoned()){out.reason="cancelled";return;}
   (void)topology(cell,-1,-1,true,topo);
   const Vec minimum=lattice_position(cell);
   const Vec maximum=lattice_position(contour::detail::add(cell,{1,1,1}));
   uint32_t component_index=0;
   int32_t* slots=&slot_vertex[vertex_cell_index(cell)*12];
   for(int seed=0;seed<12;seed++){
    if(!topo.crossing[seed]||detail::root12(topo.parent,seed)!=seed)continue;
    component.clear();
    for(int e=0;e<12;e++)if(topo.crossing[e]&&detail::root12(topo.parent,e)==seed)
     component.push_back(crossing[size_t(crossing_slot[edge_key(contour::detail::add(cell,detail::edge_corner(e)),detail::edge_axis(e))])]);
    if(component.empty())continue;
    bool planar_cell=false;
    const uint8_t cell_mark=settings.field_cells?settings.field_cells[
     (size_t(cell[2]+settings.apron_low)*size_t(lattice.dims[1]-1)+size_t(cell[1]+settings.apron_low))*size_t(lattice.dims[0]-1)+size_t(cell[0]+settings.apron_low)]:uint8_t(1);
    const bool may_ask=has_field&&(!settings.field_cells||cell_mark!=0);
    // Only the host can say a cell holds CSG; see Settings::adaptive_unit_gradient.
    const bool csg_cell=settings.field_cells&&cell_mark>=2;
    if(adaptive){
     // Affine fit of the cell's own corners: mean value, and per axis the mean of
     // the four edge differences. Exact for a plane, and it reads nothing else.
     double corner[8];double mean=0;
     for(int k=0;k<8;k++){corner[k]=at(contour::detail::add(cell,{k&1,(k>>1)&1,(k>>2)&1}));mean+=corner[k];}
     mean/=8;
     Vec slope{};
     for(int k=0;k<8;k++)for(int i=0;i<3;i++)slope[size_t(i)]+=((k>>i)&1)?corner[k]:-corner[k];
     for(int i=0;i<3;i++)slope[size_t(i)]/=4;                  // per cell
     double deviation=0;
     for(int k=0;k<8;k++){
      double fit=mean;for(int i=0;i<3;i++)fit+=slope[size_t(i)]*((((k>>i)&1)?.5:-.5));
      deviation=std::max(deviation,std::abs(corner[k]-fit));
     }
     const double steepness=std::hypot(slope[0],slope[1],slope[2]);  // density per cell
     bool planar=steepness>1e-300&&std::isfinite(steepness)&&deviation<=settings.adaptive_flatness*steepness;
     // A fit falling at one metre per metre is neither straddling a medial axis
     // (which flattens it) nor on a field that is not a distance function here
     // (which steepens it), so the probe below would confirm what it already
     // shows. See Settings::adaptive_unit_gradient for the argument and its
     // assumption.
     const double affine_fall=steepness*settings.lattice_scale;
     const bool unit_gradient=settings.adaptive_unit_gradient>0&&settings.lattice_scale>0&&csg_cell&&
                              affine_fall>=settings.adaptive_unit_gradient*settings.spacing&&
                              affine_fall<=(2-settings.adaptive_unit_gradient)*settings.spacing;
     if(planar&&may_ask&&unit_gradient)++out.counters.adaptive_verify_skipped;
     if(planar&&may_ask&&settings.adaptive_verify&&!unit_gradient){
      // Affine corners are necessary, not sufficient: a slab about one cell thick
      // puts a corner past its own medial axis, the eight values stay perfectly
      // affine, and the linear crossing is wrong by up to half a cell (measured:
      // 0.39 m on a 1 m shelf at 1 m). The lattice cannot see that; the field
      // can, for two density probes that bracket the predicted surface by the
      // same bound the flatness test uses. No sign change between them means the
      // surface is not where the plane says, and the cell is refined instead.
      Vec centre{};
      for(const auto& item:component)centre=hermite::plus(centre,item.position);
      centre=hermite::scale(centre,1/double(component.size()));
      ++out.counters.adaptive_verified;
      if(settings.lattice_scale>0){
       // The lattice predicts zero here and a gradient of `steepness` lattice
       // units per cell; in field units that is a distance, so one value decides.
       const double predicted_zero=density_sample(centre);
       if(cancelled){out.reason="cancelled";return;}
       const double field_slope=steepness*settings.lattice_scale/settings.spacing;
       if(!(std::abs(predicted_zero)<=settings.adaptive_flatness*settings.spacing*field_slope)){planar=false;++out.counters.adaptive_verify_failed;}
      }else{
       const Vec offset=hermite::scale(slope,settings.adaptive_flatness*settings.spacing/steepness);
       const double above=density_sample(hermite::plus(centre,offset));
       const double below=density_sample(hermite::minus(centre,offset));
       if(cancelled){out.reason="cancelled";return;}
       if(!((above<0)!=(below<0))){planar=false;++out.counters.adaptive_verify_failed;}
      }
     }
     if(planar){
      ++out.counters.adaptive_planar_cells;planar_cell=true;
      const Vec normal=hermite::scale(slope,1/steepness);
      for(auto& item:component)item.normal=normal;
     }else{
      ++out.counters.adaptive_cells;
      size_t index=0;
      for(int e=0;e<12;e++)if(topo.crossing[e]&&detail::root12(topo.parent,e)==seed){
       const IVec a=contour::detail::add(cell,detail::edge_corner(e));
       const size_t slot=size_t(crossing_slot[edge_key(a,detail::edge_axis(e))]);
       if(may_ask){
        if(!refined_state[slot]){
         IVec b=a;++b[size_t(detail::edge_axis(e))];
         const auto better=refine_edge(a,b,detail::edge_axis(e));
         if(better.state!=2){refined[slot]=better.point;refined_state[slot]=better.state;}
         else{refined[slot]=crossing[slot];refined_state[slot]=2;++out.counters.hermite_fallbacks;}
         ++out.counters.adaptive_edges;
        }
        if(refined_state[slot]==1){component[index++]=refined[slot];continue;}
        // Position and identity from the field, normal from this cell's lattice below.
        if(refined_state[slot]==3){const Vec keep=component[index].normal;component[index]=refined[slot];component[index].normal=keep;}
       }
       // No field, or the bisection failed: the cell's own trilinear gradient at
       // the crossing. Along the edge that is the edge difference itself.
       const Vec local=hermite::scale(hermite::minus(component[index].position,lattice_position(cell)),1/settings.spacing);
       Vec g{};
       for(int i=0;i<3;i++){
        const int u=(i+1)%3,v=(i+2)%3;
        const double tu=std::clamp(local[size_t(u)],0.,1.),tv=std::clamp(local[size_t(v)],0.,1.);
        double sum=0;
        for(int bu=0;bu<2;bu++)for(int bv=0;bv<2;bv++){
         const int low_corner=(bu<<u)|(bv<<v),high_corner=low_corner|(1<<i);
         sum+=(bu?tu:1-tu)*(bv?tv:1-tv)*(corner[high_corner]-corner[low_corner]);
        }
        g[size_t(i)]=sum;
       }
       const double length=std::hypot(g[0],g[1],g[2]);
       if(length>1e-300&&std::isfinite(length))component[index].normal=hermite::scale(g,1/length);
       ++index;
      }
      if(cancelled){out.reason="cancelled";return;}
     }
    }
    // Kobbelt's normal cone plus a domain test: a component whose crossings
    // disagree about owner, boundary or material is a feature whatever its
    // normals say, because the two sides are different surfaces.
    double theta=1;int cone_a=0,cone_b=0;
    bool domain_split=false;
    for(size_t i=0;i<component.size();i++){
     if(component[i].owner!=component[0].owner||component[i].boundary!=component[0].boundary||
        component[i].material!=component[0].material)domain_split=true;
     for(size_t j=i+1;j<component.size();j++){
      const double d=hermite::dot(component[i].normal,component[j].normal);
      if(d<theta){theta=d;cone_a=int(i);cone_b=int(j);}
     }
    }
    const bool rock_cell=settings.rock_cells&&settings.rock_cells[
     (size_t(cell[2]+settings.apron_low)*size_t(lattice.dims[1]-1)+size_t(cell[1]+settings.apron_low))*size_t(lattice.dims[0]-1)+size_t(cell[0]+settings.apron_low)]!=0;
    const double cell_smooth_cone=rock_cell?settings.rock_smooth_cone:settings.smooth_cone;
    const double cell_smooth_bias=rock_cell?settings.rock_smooth_bias:settings.smooth_bias;
    const bool sharp=domain_split||theta<cell_smooth_cone;
    Feature feature=Feature::Smooth;
    if(sharp){
     feature=Feature::Edge;
     const Vec axis_normal=contour::detail::cross(component[size_t(cone_a)].normal,component[size_t(cone_b)].normal);
     const double length=std::hypot(axis_normal[0],axis_normal[1],axis_normal[2]);
     if(length>1e-12){
      const Vec unit=hermite::scale(axis_normal,1/length);
      double phi=0;
      for(const auto& item:component)phi=std::max(phi,std::abs(hermite::dot(item.normal,unit)));
      if(phi>settings.corner_cone)feature=Feature::Corner;
     }
    }
    const double bias=sharp?0.:cell_smooth_bias;
    Vec position;
    hermite::Vertex solved;
    if(planar_cell){
     // Every crossing of a planar cell lies on one plane with one normal, so the
     // QEF is rank one and its minimiser nearest the mass point IS the mass point,
     // a convex combination of points on the cell's edges and therefore inside
     // it. Twenty-seven constrained eigen-solves would return the same vertex.
     Vec mass{};
     for(const auto& item:component)mass=hermite::plus(mass,item.position);
     position=hermite::scale(mass,1/double(component.size()));
     solved.ok=true;
    }else solved=hermite::vertex_biased(component,minimum,maximum,settings.qef_truncation,bias);
    if(planar_cell){}
    else if(solved.ok)position=solved.position;
    else{
     // Always emit: the mass point of the component's crossings, clamped into
     // the cell, is a worse vertex than a QEF solution and an infinitely better
     // one than a hole.
     Vec mass{};
     for(const auto& item:component)mass=hermite::plus(mass,item.position);
     mass=hermite::scale(mass,1/double(component.size()));
     for(int i=0;i<3;i++)mass[size_t(i)]=std::clamp(mass[size_t(i)],minimum[size_t(i)],maximum[size_t(i)]);
     position=mass;++out.counters.qef_fallbacks;
    }
    Vec shading{};
    for(const auto& item:component)shading=hermite::plus(shading,item.normal);
    const double shading_length=std::hypot(shading[0],shading[1],shading[2]);
    if(shading_length>1e-12)shading=hermite::scale(shading,1/shading_length);
    else shading=component[0].normal;
    // Settings::lattice_shading_normals: a vertex meshed without the field shades
    // from the lattice's SDF gradient, not from its own cell's corners.
    bool lattice_shading=false;
    const bool vertex_used_field=(settings.source==HermiteSource::Field)||
     (adaptive&&!planar_cell&&may_ask);
    if(settings.lattice_shading_normals&&!vertex_used_field){
     // The crossings' own lattice normals (`interpolate` above), which the
     // per-cell normals replaced in `component`: no new lattice reads.
     Vec sum{};
     for(int e=0;e<12;e++)if(topo.crossing[e]&&detail::root12(topo.parent,e)==seed)
      sum=hermite::plus(sum,crossing[size_t(crossing_slot[edge_key(contour::detail::add(cell,detail::edge_corner(e)),detail::edge_axis(e))])].normal);
     const double length=std::hypot(sum[0],sum[1],sum[2]);
     if(length>1e-300&&std::isfinite(length)){shading=hermite::scale(sum,1/length);lattice_shading=true;}
    }
    const int32_t id=int32_t(out.vertices.size());
    out.vertices.push_back(position);
    out.normals.push_back(shading);
    VertexInfo info;
    info.lattice_shading=lattice_shading;
    for(int i=0;i<3;i++)info.cell[size_t(i)]=settings.origin_cell[size_t(i)]+int64_t(cell[size_t(i)]);
    info.component=component_index++;info.feature=feature;
    out.provenance.push_back(info);
    if(feature==Feature::Smooth)++out.counters.smooth_vertices;
    else if(feature==Feature::Edge)++out.counters.edge_vertices;
    else ++out.counters.corner_vertices;
    for(int e=0;e<12;e++)if(topo.crossing[e]&&detail::root12(topo.parent,e)==seed)slots[e]=id;
   }
  }
 }

 // ---- coincident vertices are NOT welded ---------------------------------
 // Two dual vertices can land on bit-identical positions: a surface lying on a
 // lattice corner, a cut that clips one, a saddle whose two sheets touch along
 // a line. Merging them is the obvious move and it is wrong, measurably, in two
 // different ways, both found on real fixtures here:
 //
 //   * two components of ONE cell coincide on the saddle fixture's centre line.
 //     They are two sheets that touch, and merging them publishes the same dual
 //     edge four times -- sixteen non-manifold edges on a 16-cell block.
 //   * two DIAGONAL cells coincide on 4 m terrain at a clipped corner. Merging
 //     them folds one quad onto itself and doubles two more edges.
 //
 // A tolerance weld would be worse again: it MOVES a vertex, and a moved vertex
 // is one a neighbouring block computing the same global cell would not agree
 // with, so it costs the cross-block determinism this extractor exists for.
 //
 // The price of not welding is a zero-area triangle wherever a pair coincides.
 // It is counted (`sliver_triangles`), it is manifold, and it is cheaper than
 // the alternative: dropping it would leave a hole, and a hole is the one thing
 // an always-emitting extractor must not produce.

 // ---- polygons ------------------------------------------------------------
 // Half-open ownership: every crossing lattice edge whose minimum corner is in
 // [0,cells)^3, and no other.
 if(!settings.vertices_only){
  out.triangles.reserve(out.counters.crossing_edges*2);
  const bool sliding=settings.apron_reach>0;
  if(sliding){slide_partner.assign(out.vertices.size(),-1);slide_axis.assign(out.vertices.size(),0);slide_high.assign(out.vertices.size(),0);}
  const int offsets[4][2]={{-1,-1},{0,-1},{0,0},{-1,0}};
  // Every polygon is dual to a crossing edge, so each round walks the sparse
  // crossing edges rather than every edge of the owned range: the edges were
  // recorded in axis, z, y, x order, which is exactly the order the owned-range
  // scan visited them in, so the triangles come out in the same order.
  for(int round=0;round<=overlap;round++)for(const auto& owned_edge:crossing_edges){
   const int axis=owned_edge.axis;
   const int u=(axis+1)%3,v=(axis+2)%3;
   IVec limit=cell_counts;
   if(round){++limit[size_t(u)];++limit[size_t(v)];}
   {
    const IVec a=owned_edge.origin;
    if(a[0]<0||a[1]<0||a[2]<0||a[0]>=limit[0]||a[1]>=limit[1]||a[2]>=limit[2])continue;
    // Round 1 is ONLY the edges lying in a plus face plane; round 0 emitted the rest.
    if(round&&a[size_t(u)]!=cell_counts[size_t(u)]&&a[size_t(v)]!=cell_counts[size_t(v)])continue;
    const int32_t slot=crossing_slot[edge_key(a,axis)];
    if(slot<0)continue;
    // Not a MINIMAL edge: one of the four cells is refined, so the finer level
    // holds sub-edges of this one and owns the polygons dual to them.
    if(settings.refined_cells){
     bool finer=false;
     for(const auto& offset:offsets){
      IVec cell=a;cell[size_t(u)]+=offset[0];cell[size_t(v)]+=offset[1];
      if(marked_cell(cell)){finer=true;break;}
     }
     if(finer){++out.counters.refined_polygons_deferred;continue;}
    }
    if(abandoned()){out.reason="cancelled";return;}
    // A crossing some creased cell already paid to refine carries the true face
    // normal and the field's identity; use it for winding reference and shading.
    const Point& hermite_point=(adaptive&&refined_state[size_t(slot)]==1)?refined[size_t(slot)]:crossing[size_t(slot)];
    uint32_t corners[4];int count=0;bool complete=true;
    int32_t raw_vertex[4]={-1,-1,-1,-1};IVec raw_cell[4];int raw=0;
    for(const auto& offset:offsets){
     IVec cell=a;cell[size_t(u)]+=offset[0];cell[size_t(v)]+=offset[1];
     raw_cell[raw]=cell;
     IVec local{};local[size_t(u)]=-offset[0];local[size_t(v)]=-offset[1];
     const int32_t id=slot_vertex[vertex_cell_index(cell)*12+size_t(detail::edge_index(axis,local))];
     if(id<0){complete=false;break;}
     raw_vertex[raw++]=id;
     const uint32_t mapped=uint32_t(id);
     if(count==0||corners[count-1]!=mapped)corners[count++]=mapped;
    }
    // Every one of the four cells is inside the vertex range by construction,
    // and every one of them has this edge crossing, so a missing vertex would
    // be a broken invariant rather than a boundary. Emit nothing and count it.
    if(!complete){++out.counters.degenerate_polygons_dropped;continue;}
    if(sliding&&raw==4)for(int i=0;i<4;i++){
     // Outside the block in exactly one axis?
     int outside_axes=0,w=-1;bool high=false;
     for(int k=0;k<3;k++){
      if(raw_cell[i][size_t(k)]<0){++outside_axes;w=k;high=false;}
      else if(raw_cell[i][size_t(k)]>=cell_counts[size_t(k)]){++outside_axes;w=k;high=true;}
     }
     if(outside_axes!=1||(w!=u&&w!=v))continue;
     for(int j=0;j<4;j++){
      if(j==i)continue;
      IVec expected=raw_cell[i];expected[size_t(w)]+=high?-1:1;
      if(raw_cell[j]!=expected||raw_vertex[j]==raw_vertex[i])continue;
      if(slide_partner[size_t(raw_vertex[i])]<0){
       slide_partner[size_t(raw_vertex[i])]=raw_vertex[j];slide_axis[size_t(raw_vertex[i])]=uint8_t(w);slide_high[size_t(raw_vertex[i])]=high?1:0;}
     }
    }
    if(count>1&&corners[0]==corners[count-1])--count;
    if(count<3){++out.counters.degenerate_polygons_dropped;continue;}
    ++out.counters.quads;
    if(!negative(a)){for(int i=0;i<count/2;i++)std::swap(corners[i],corners[count-1-i]);}
    int triangle_indices[2][3];int triangle_count=0;
    if(count==3){
     triangle_indices[0][0]=0;triangle_indices[0][1]=1;triangle_indices[0][2]=2;triangle_count=1;
    }else{
     const Vec quad[4]={out.vertices[corners[0]],out.vertices[corners[1]],
                        out.vertices[corners[2]],out.vertices[corners[3]]};
     triangle_count=detail::split_quad(quad,hermite_point.normal,corners[0]==corners[2],
                                       corners[1]==corners[3],triangle_indices);
     if(triangle_count==0){++out.counters.degenerate_polygons_dropped;continue;}
    }
    for(int t=0;t<triangle_count;t++){
     Triangle triangle;
     for(int i=0;i<3;i++)triangle.vertices[size_t(i)]=corners[triangle_indices[t][i]];
     if(triangle.vertices[0]==triangle.vertices[1]||triangle.vertices[1]==triangle.vertices[2]||
        triangle.vertices[2]==triangle.vertices[0]){++out.counters.degenerate_triangles_dropped;continue;}
     const Vec& qa=out.vertices[triangle.vertices[0]];
     const Vec& qb=out.vertices[triangle.vertices[1]];
     const Vec& qc=out.vertices[triangle.vertices[2]];
     const Vec area=contour::detail::cross(hermite::minus(qb,qa),hermite::minus(qc,qa));
     if(hermite::dot(area,area)<1e-24)++out.counters.sliver_triangles;
     triangle.owner=hermite_point.owner;triangle.boundary=hermite_point.boundary;
     triangle.material=hermite_point.material;triangle.edge_normal=hermite_point.normal;
     for(int i=0;i<3;i++)triangle.edge_minimum[size_t(i)]=int16_t(a[size_t(i)]);
     triangle.edge_axis=uint8_t(axis);
     out.triangles.push_back(triangle);
     if(round)++out.counters.overlap_triangles;
    }
   }
  }
  out.counters.triangles=out.triangles.size();
 }

 // ---- slide the outside cell layers toward their faces (Settings::apron_reach)
 if(!settings.vertices_only&&settings.apron_reach>0&&!slide_partner.empty()){
  std::vector<Vec> moved=out.vertices;
  std::vector<Vec> moved_normals=out.normals;
  for(size_t i=0;i<slide_partner.size();i++){
   const int32_t partner=slide_partner[i];if(partner<0)continue;
   const size_t w=slide_axis[i];const bool high=slide_high[i]!=0;
   IVec face{0,0,0};face[w]=high?cell_counts[w]:0;
   const double plane=lattice_position(face)[w];
   const double limit=plane+(high?1.:-1.)*settings.apron_reach*settings.spacing;
   const Vec& outer=out.vertices[i];const Vec& inner=out.vertices[size_t(partner)];
   const bool beyond=high?outer[w]>limit:outer[w]<limit;
   const bool inner_ok=high?inner[w]<limit:inner[w]>limit;
   if(!beyond||!inner_ok)continue;
   const double t=(limit-inner[w])/(outer[w]-inner[w]);
   if(!(t>0&&t<1))continue;
   moved[i]=hermite::plus(inner,hermite::scale(hermite::minus(outer,inner),t));
   // Interpolate smooth/continuous rim normals to match the slid position on the
   // face overlap strip without smearing across sharp creases (dot <= 0.2).
   const Vec& outer_n=out.normals[i];const Vec& inner_n=out.normals[size_t(partner)];
   if(hermite::dot(outer_n,inner_n)>0.2){
    const Vec blended=hermite::plus(hermite::scale(inner_n,1.-t),hermite::scale(outer_n,t));
    const double len=std::hypot(blended[0],blended[1],blended[2]);
    if(len>1e-12&&std::isfinite(len))moved_normals[i]=hermite::scale(blended,1./len);
   }
   ++out.counters.apron_vertices_slid;
  }
  out.vertices.swap(moved);
  out.normals.swap(moved_normals);
 }
 // ---- compact to the vertices the polygons actually use -------------------
 if(settings.export_all_vertices||settings.vertices_only){
  // Nothing to compact: the caller asked for every solved cell's vertex, and
  // the triangle indices already name the uncompacted array.
  if(settings.export_cell_slots)out.cell_slots=slot_vertex;
 }else{
  std::vector<int32_t> remap(out.vertices.size(),-1);
  std::vector<Vec> vertices,normals;
  std::vector<VertexInfo> provenance;
  vertices.reserve(out.vertices.size());normals.reserve(out.vertices.size());
  provenance.reserve(out.vertices.size());
  for(auto& triangle:out.triangles)for(auto& index:triangle.vertices){
   if(remap[index]<0){
    remap[index]=int32_t(vertices.size());
    vertices.push_back(out.vertices[index]);
    normals.push_back(out.normals[index]);
    provenance.push_back(out.provenance[index]);
   }
   index=uint32_t(remap[index]);
  }
  out.counters.smooth_vertices=0;out.counters.edge_vertices=0;out.counters.corner_vertices=0;
  for(const auto& info:provenance){
   if(info.feature==Feature::Smooth)++out.counters.smooth_vertices;
   else if(info.feature==Feature::Edge)++out.counters.edge_vertices;
   else ++out.counters.corner_vertices;
  }
  out.vertices=std::move(vertices);out.normals=std::move(normals);out.provenance=std::move(provenance);
  if(settings.export_cell_slots){
   out.cell_slots=slot_vertex;
   for(auto& slot:out.cell_slots)if(slot>=0)slot=remap[size_t(slot)];
  }
 }

 if(settings.export_crossings){
  out.crossings=crossing;
  // Adaptive refines a crossing lazily, from the vertex pass of whichever cell
  // first needed it. Export the point the POLYGON pass would use, so that a
  // caller building further polygons on these edges -- a cross-LOD band -- gets
  // the same Hermite data the block's own polygons carry.
  if(adaptive)
   for(size_t i=0;i<out.crossings.size();i++)if(refined_state[i]==1)out.crossings[i]=refined[i];
  out.crossing_of_edge=crossing_slot;
 }

 auto hash=[&](uint64_t item){
  for(int byte=0;byte<8;byte++){out.fingerprint^=uint8_t(item>>(byte*8));out.fingerprint*=1099511628211ull;}
 };
 if(settings.fingerprint){
 for(const auto& vertex:out.vertices)for(double component:vertex){
  uint64_t bits;std::memcpy(&bits,&component,sizeof(bits));hash(bits);
 }
 for(const auto& triangle:out.triangles){
  for(auto index:triangle.vertices)hash(index);
  hash(triangle.owner);hash(triangle.boundary);hash(uint64_t(triangle.material));
 }
 }
 out.ok=true;
 if(!settings.vertices_only&&out.triangles.empty())out.reason="empty_surface";
}

template<class T,class Field>
Mesh build(const Settings& settings,const Lattice<T>& lattice,Field&& field){
 Mesh out;
 build_into(settings,lattice,std::forward<Field>(field),out);
 return out;
}

// LatticeGradient needs no field; this is the overload that says so.
template<class T>
Mesh build(const Settings& settings,const Lattice<T>& lattice){
 // Adaptive keeps its per-cell rule and simply never refines; anything else is
 // LatticeGradient, the only other source that needs no field.
 Settings local=settings;if(local.source!=HermiteSource::Adaptive)local.source=HermiteSource::LatticeGradient;
 return build(local,lattice,NoField{});
}

// Convert a vertex's global provenance cell (coarse or depth-d refined) into
// block-local COARSE cell coordinates relative to `origin_cell`.
inline LVec coarse_local_cell(const VertexInfo& info,const LVec& origin_cell){
 const int64_t scale=int64_t(1)<<int(info.refine_depth);
 LVec local{};
 for(int i=0;i<3;++i){
  const int64_t c=info.cell[size_t(i)];
  const int64_t coarse=(scale>1)?(c>=0?c/scale:-((-c+scale-1)/scale)):c;
  local[size_t(i)]=coarse-origin_cell[size_t(i)];
 }
 return local;
}

// True when an open edge lies solely on a vertical Y-stack face (between two
// vertically stacked blocks) and NOT on an X/Z cross-LOD face apron. Correctly
// accounts for `refine_depth > 0` fine cell coordinates so elevated refined
// cliff blocks never drop their X/Z cross-LOD rim skirts.
inline bool is_y_stack_open_edge(const VertexInfo& a,const VertexInfo& b,
                                 const LVec& origin_cell,const IVec& cells){
 const LVec ca=coarse_local_cell(a,origin_cell);
 const LVec cb=coarse_local_cell(b,origin_cell);
 const bool on_xz_apron=
  (ca[0]<0&&cb[0]<0)||(ca[0]>=int64_t(cells[0])&&cb[0]>=int64_t(cells[0]))||
  (ca[2]<0&&cb[2]<0)||(ca[2]>=int64_t(cells[2])&&cb[2]>=int64_t(cells[2]));
 if(on_xz_apron)return false;
 return (ca[1]<=0&&cb[1]<=0)||(ca[1]>=int64_t(cells[1])-1&&cb[1]>=int64_t(cells[1])-1);
}

// Compute the rim skirt offset vector `offset` (bottom vertex = pos - offset)
// in LOD-0 voxel units for an open boundary vertex with outward normal `normal`:
//  - Flat/gentle terrain (ny ~ 1): pure downward -Y drop (`drop_voxels`).
//  - Steep/vertical cliffs (|ny| small): combines downward drop with a bounded
//    inward horizontal retreat along -n_xz (`min(12, 2*step)`) so vertical cliff
//    rim edges never degenerate into zero-area sky cracks and never spear 48 m
//    through narrow ridges.
//  - Downward-facing overhang ceilings (ny < -0.15): retreats UP/inward into
//    solid rock along -n instead of hanging a curtain into air under the alcove.
inline Vec compute_rim_offset(const Vec& normal,double drop_voxels,double step_voxels){
 const double len=std::hypot(normal[0],normal[1],normal[2]);
 if(!(len>1e-6)||!std::isfinite(len))return {0.0,drop_voxels,0.0};
 const double nx=normal[0]/len,ny=normal[1]/len,nz=normal[2]/len;
 const double h_len=std::hypot(nx,nz);
 const double steep=std::clamp((h_len-0.30)/0.45,0.0,1.0);
 const double inward_cap=std::min(12.0,2.0*std::max(1.0,step_voxels));
 // Always retreat gently inward even on horizontal ledge lips so rim skirts never hang out in midair, capped at 12 voxels.
 const double inward=std::min(12.0,std::max(0.45*std::max(1.0,step_voxels),inward_cap*steep));
 const double vert_drop=drop_voxels*(1.0-0.5*steep);
 Vec out{0.0,vert_drop,0.0};
 if(h_len>1e-4&&inward>0.0){
  out[0]+=(nx/h_len)*inward;
  out[2]+=(nz/h_len)*inward;
 }
 if(ny<-0.15){
  const double oh=std::clamp((-ny-0.15)/0.35,0.0,1.0);
  const double roof_inward=std::min(8.0,2.0*std::max(1.0,step_voxels));
  const Vec roof_off{nx*roof_inward,ny*roof_inward,nz*roof_inward};
  for(int i=0;i<3;++i)out[size_t(i)]=out[size_t(i)]*(1.0-oh)+roof_off[size_t(i)]*oh;
 }
 return out;
}

// The existing kernel's qualification, reused as an oracle. `contour::Patch`
// carries no normals and no provenance, so this is a view for testing and for
// hosts that already speak Patch -- not the product.
inline contour::Patch to_contour_patch(const Mesh& mesh){
 contour::Patch patch;
 patch.vertices=mesh.vertices;
 patch.triangles.reserve(mesh.triangles.size());
 for(const auto& triangle:mesh.triangles)
  patch.triangles.push_back({triangle.vertices,triangle.owner,triangle.boundary,triangle.material});
 patch.ok=mesh.ok;patch.reason=mesh.reason;patch.fingerprint=mesh.fingerprint;
 return patch;
}
} // namespace yomi::dual
