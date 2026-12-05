#pragma once
#include "yomi_dual_block.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

// Sub-cell structure, found and meshed, inside the whole-block dual extractor.
//
// The bench states the problem in one row: a 0.22 m wall at 1 m spacing yields
// ZERO triangles from marching cubes, from the old patch kernel and from the
// dual extractor alike, and a 0.5-cell shelf is 3.36 m of Hausdorff distance
// because the shelf is simply gone. No extractor can reconstruct geometry the
// samples never reveal, so the remedy has to ADD samples, and add them where
// the evidence says something is hidden rather than where the camera is.
//
// ---------------------------------------------------------------------------
// DETECT
//
// A lattice edge hides a thin feature when the field crosses zero twice between
// two same-signed endpoints. Probing every edge to find out is what the contour
// kernel's quarter-edge tap pass does, and it costs three evaluations on every
// edge of the block whether or not anything is there. Two things narrow it:
//
//   * `Settings::field_cells` -- the host says where the field may be asked at
//     all, which in a streaming world is the neighbourhood of construction and
//     edits, not the terrain at large.
//   * a Lipschitz bound. If the field changes by at most `lipschitz` per metre
//     along the edge then, from the endpoints alone, it can only reach the
//     opposite sign somewhere inside when
//
//         |f(a)| + |f(b)| < lipschitz * spacing.
//
//     (The two Lipschitz cones rising from the endpoints meet at the value
//     (f(a)+f(b)-L*h)/2, which is negative exactly under that condition.) For a
//     near-distance field, which is what a CSG world composes, the constant is
//     1. The test is CONSERVATIVE under that assumption -- it can only reject
//     edges no feature could hide in -- and its false-negative risk is exactly
//     the assumption: a field steeper than `lipschitz` along an edge can hide a
//     feature the bound rejects. `dual_refine_probe` measures the false
//     negatives against a brute-force probe of every edge rather than asserting
//     there are none.
//
// What is then probed is not three taps but the 2^d - 1 interior points of the
// sub-lattice the refinement would use. That makes the test EXACT with respect
// to the refinement: an edge is "unsafe" precisely when the sub-lattice sees
// more than one crossing on it, which is precisely when the coarse cell's
// twelve slots cannot describe what is there.
//
// The second detector is the one the extractor already pays for: a cell whose
// affine corner values are contradicted by two bracketing density probes
// (`Counters::adaptive_verify_failed`) has been told by the field that its
// lattice is lying about what is inside it. That catches the folded-distance
// case -- a slab about one cell thick, whose eight corner values are perfectly
// affine and whose linear crossing is half a cell wrong -- which no edge sign
// pattern reveals.
//
// ---------------------------------------------------------------------------
// REFINE
//
// A marked coarse cell is replaced by a uniform 2^d x 2^d x 2^d sub-lattice and
// extracted by `yomi::dual::build` itself -- same QEF, same normal-cone feature
// classification, same asymptotic decider, same manifold guard, same seeded
// crossing search -- at `spacing / 2^d` and at global fine cell coordinates
// `(origin_cell + cell) * 2^d`. Nothing is duplicated, and nothing new can
// disagree with the coarse path about how a vertex is placed.
//
// The tree is therefore exactly two levels deep: every leaf is either a whole
// coarse cell or a depth-d sub-cell, never anything between. That is not a
// simplification for its own sake; it is what makes the boundary argument below
// a two-case proof instead of an octree traversal.
//
// The two levels are joined by dual contouring's own rule, with no transition
// table: "for each minimal edge that exhibits a sign change, generate a polygon
// connecting the minimizing vertices of the cubes that contain the edge" (Ju,
// Losasso, Schaefer & Warren 2002). In a two-level tree, "minimal" is decidable
// by looking at four cells:
//
//   * a COARSE edge is minimal when none of its four cells is refined. Those are
//     exactly the polygons `build` still emits; `Settings::refined_cells` makes
//     it skip the rest.
//   * a FINE edge is an edge of the tree when at least one of its four depth-d
//     cells lies in a refined coarse cell, and being finest it is then minimal.
//     Its polygon takes, from each of the four, the vertex of the LEAF that
//     contains it: a sub-cell vertex where that side is refined, the coarse
//     cell's own vertex where it is not. Two corners resolving to the same
//     vertex collapse the quad to a triangle, which `detail::split_quad`
//     already handles.
//
// A refined cell's own coarse vertex is never wanted -- every edge touching it
// is non-minimal -- and is not solved, so nothing is computed twice.
//
// ---------------------------------------------------------------------------
// WHY THE INTERFACE CLOSES
//
// The hard part of mixed-size dual contouring is the coarse side. A fine edge
// lying in the interior of a coarse FACE is not part of any coarse edge, so
// "the coarse cell's vertex for this edge" is not defined by the slot
// machinery; and with one vertex per COMPONENT rather than one per cell, a
// multi-sheet coarse cell offers several, and the wrong choice tears the
// surface.
//
// This header removes the question instead of answering it. The sub-lattice of
// a refined cell does not take the field everywhere: a sub-lattice point takes
// the field only if EVERY coarse cell whose closure contains it is refined, and
// otherwise takes the trilinear interpolant of its coarse cell's eight corner
// values. The interpolant is the same function whichever of the sharing cells
// evaluates it (on a shared face it depends only on the four shared corners, on
// a shared edge only on the two), so the two sides of every coarse face agree
// bit for bit without consulting each other. The consequences are the whole
// argument:
//
//   * On a face between a refined and an UNREFINED cell the sub-lattice values
//     are bilinear. A bilinear function whose four corners share a sign has no
//     zero contour inside the square -- it is linear along every axis-parallel
//     line -- and otherwise its contour is one arc per pair of edge crossings,
//     paired exactly as `detail::saddle_pairing` pairs them for the coarse
//     cell, because that decider IS the bilinear one. So every fine crossing on
//     that face lies on an arc whose two ends are coarse-edge crossings of the
//     face, and those are joined in the coarse cell's own union-find. The
//     coarse vertex is therefore well defined and unique, and the fine chain
//     closes onto it as a fan.
//   * Along a coarse EDGE with an unrefined cell among its four the values are
//     linear, so it carries exactly the one crossing its endpoints' signs
//     imply, matching the coarse slot.
//   * Between two REFINED cells the field is used on the shared face, so a thin
//     sheet crosses from one refined cell into the next without pinching. That
//     is why the rule is conditional: applying the interpolant on every
//     boundary would cap the shelf at every cell face.
//
// The price is that a thin feature is resolved only inside the refined region
// and fades to the coarse view within half a cell of its border. Since the
// marking rule marks all four cells of every unsafe edge, the border falls
// where the feature ends.
//
// ---------------------------------------------------------------------------
// BLOCK BOUNDARIES
//
// Blocks are meshed independently and must produce bit-identical vertices and
// the same polygons in the cells they share. With half-open ownership two
// neighbouring blocks share exactly one cell layer: index `cells-1` of the
// lower block is index -1 of the upper. The refinable window is therefore
// `[0, cells-2]` per axis -- one layer excluded at each end -- so NO cell is
// ever refined by two blocks, and the shared layer is solved by `build`
// unchanged on both sides, exactly as it is today.
//
// Everything else is already a pure function of global data: the detection test
// reads an edge's two coarse lattice values and the field at global fine
// positions; the marking rule reads only the twelve edges of the cell it marks;
// the sub-lattice reads the field and coarse corner values at global positions;
// the sub-block is solved in its own global fine cell coordinates with the same
// cell-relative arithmetic. Nothing consults a neighbour and nothing depends on
// the block's own origin.
//
// What the exclusion costs is stated and measured rather than argued: a thin
// feature crossing a block face is not resolved in a ONE-cell band, the plane
// of cells at index `cells-1`, which is about 9 % of the cells of a 32-cell
// block. `dual_refine_probe` asserts the two-block result -- bit-identical
// shared vertices, no polygon emitted twice, a closed union -- rather than
// asserting the argument.
namespace yomi::dual {

// Off by default in every field. `build_refined` with `enabled == false` calls
// `build` with the caller's settings untouched, so every existing row and every
// fingerprint is what it was.
// Where a block's DETECTION result may be taken from, and left for, another
// build of the same block (#133).
//
// WHAT IS WORTH CACHING HERE, and why it is the marks and not the mesh. The
// expensive half of `build_refined` is detection: every permitted lattice edge
// of the window is walked at the sub-lattice's own spacing, which is
// `probe_evaluations` composed-field densities and is charged whether or not a
// single cell ends up marked. The refinement itself is charged only for the
// cells that were. A block is rebuilt for reasons that do not move the field --
// a neighbour changed LOD, the collision surface is wanted as well as the
// render surface -- and on every one of those the detection produces the same
// answer from the same lattice. The marked set is one byte per cell, so it is
// storable; a refined mesh is megabytes, and caching it would trade the problem
// this issue exists to solve for a bigger one.
//
// The key is the CALLER's: a scope naming the block and the revisions the field
// is at. `count` is the cell grid's size and is checked by the store, so a
// caller that changes its block size cannot be served an old mask.
struct MarkCache {
 void* context=nullptr;
 bool (*lookup)(void* context,uint8_t* marks,size_t count)=nullptr;
 void (*store)(void* context,const uint8_t* marks,size_t count)=nullptr;
};

// Reusable open-addressed cache of unique from-field sub-lattice point densities.
struct FinePointCache {
 struct Slot { std::array<int32_t,3> key{}; double val=0.0; uint8_t used=0; };
 std::vector<Slot> table;
 size_t mask=0;
 static uint64_t hash_key(int32_t x,int32_t y,int32_t z){
  uint64_t h=uint64_t(uint32_t(x))*0x9E3779B97F4A7C15ull^uint64_t(uint32_t(y))*0xBF58476D1CE4E5B9ull^uint64_t(uint32_t(z))*0x94D049BB133111EBull;
  h^=h>>30;h*=0xBF58476D1CE4E5B9ull;h^=h>>27;return h;
 }
 void init(size_t count){
  size_t cap=64;while(cap<count*2)cap<<=1;
  table.assign(cap,Slot{});mask=cap-1;
 }
 void insert(int32_t x,int32_t y,int32_t z,double v){
  size_t idx=size_t(hash_key(x,y,z))&mask;
  while(table[idx].used){
   if(table[idx].key[0]==x&&table[idx].key[1]==y&&table[idx].key[2]==z){table[idx].val=v;return;}
   idx=(idx+1)&mask;
  }
  table[idx].key={x,y,z};table[idx].val=v;table[idx].used=1;
 }
 bool find(int32_t x,int32_t y,int32_t z,double& out_v)const{
  if(table.empty())return false;
  size_t idx=size_t(hash_key(x,y,z))&mask;
  while(table[idx].used){
   if(table[idx].key[0]==x&&table[idx].key[1]==y&&table[idx].key[2]==z){out_v=table[idx].val;return true;}
   idx=(idx+1)&mask;
  }
  return false;
 }
};

// Reusable open-addressed cache of fine crossing edge Hermite points, keyed by
// global fine minimum corner + axis. Compatible with yomi::dual::CrossingCache.
// state: 0 = empty, 1 = valid Hermite (pos + normal), 2 = failed (lattice fallback), 3 = pos only.
struct FineEdgeCache {
 struct Entry { LVec key{}; int axis=0; Point point{}; uint8_t state=0; };
 std::vector<Entry> table;
 size_t mask=0;
 size_t count=0;
 static uint64_t hash_edge(const LVec& k,int axis){
  uint64_t h=uint64_t(k[0])*0x9E3779B97F4A7C15ull^uint64_t(k[1])*0xBF58476D1CE4E5B9ull^uint64_t(k[2])*0x94D049BB133111EBull^uint64_t(axis+1)*0xD6E8FEB86659FD93ull;
  h^=h>>30;h*=0xBF58476D1CE4E5B9ull;h^=h>>27;return h;
 }
 void init(size_t est){
  size_t cap=256;while(cap<est*2+16)cap<<=1;
  table.assign(cap,Entry{});mask=cap-1;count=0;
 }
 void grow(){
  const size_t new_cap=table.empty()?256:table.size()*2;
  std::vector<Entry> old=std::move(table);
  table.assign(new_cap,Entry{});mask=new_cap-1;count=0;
  for(const auto& e:old){
   if(!e.state)continue;
   size_t idx=size_t(hash_edge(e.key,e.axis))&mask;
   while(table[idx].state)idx=(idx+1)&mask;
   table[idx]=e;++count;
  }
 }
 static bool lookup(void* ctx,const LVec& k,int axis,Point& pt,uint8_t& st){
  const auto* self=static_cast<const FineEdgeCache*>(ctx);
  if(self->table.empty())return false;
  size_t idx=size_t(hash_edge(k,axis))&self->mask;
  while(self->table[idx].state){
   const auto& e=self->table[idx];
   if(e.axis==axis&&e.key==k){pt=e.point;st=e.state;return true;}
   idx=(idx+1)&self->mask;
  }
  return false;
 }
 static void store(void* ctx,const LVec& k,int axis,const Point& pt,uint8_t st){
  auto* self=static_cast<FineEdgeCache*>(ctx);
  if(self->table.empty()||self->count*2+2>=self->table.size())self->grow();
  size_t idx=size_t(hash_edge(k,axis))&self->mask;
  while(self->table[idx].state){
   auto& e=self->table[idx];
   if(e.axis==axis&&e.key==k){e.point=pt;e.state=st;return;}
   idx=(idx+1)&self->mask;
  }
  self->table[idx]={k,axis,pt,st};++self->count;
 }
};

// One unique fine crossing edge gathered in Phase 1 for batched Hermite evaluation (e.g. GPU oracle).
struct FineCrossingEdge {
 LVec key{};          // global fine minimum corner: origin_cell * size + f
 int axis=0;          // 0=X, 1=Y, 2=Z
 Vec p0{},p1{};       // world-space endpoints in metres
 double d0=0.,d1=0.;  // blended sub-lattice densities at p0 and p1 (field units)
};

// One unique candidate fine edge gathered for two-stage GPU sub-corner + Hermite evaluation.
// idx0/idx1 >= 0 index Pass 1 sub-corner SDF outputs; < 0 uses precomputed d0/d1 (trilinear or CPU void).
struct PrecomputedCandidateEdge {
 LVec key{};
 int axis=0;
 Vec p0{},p1{};
 double d0=0.,d1=0.;
 int32_t idx0=-1,idx1=-1;
 uint32_t flags=0;
};

// Two-phase refinement handoff: Phase 1 (`gather_refined_fine_edges`) fills `marks`,
// `fine_point_cache`, and the deduplicated crossing edge batch; an external oracle
// (GPU compute shader or offline evaluator) fills `edge_cache`; Phase 2 (`build_refined`)
// consumes both with zero redundant sub-lattice probes and zero CPU Hermite probes.
struct PrecomputedFineBatch {
 std::vector<uint8_t> marks;
 size_t cells_marked=0;
 FinePointCache fine_point_cache;
 FineEdgeCache edge_cache;
 bool has_marks=false;
 bool has_point_cache=false;
 bool has_edge_cache=false;
};

struct RefineSettings {
 bool enabled=false;
 // A pure predicate over GLOBAL coarse-cell coordinates. The caller supplies
 // one immutable process description, shared by every neighboring block.
 void* global_context=nullptr;
 bool (*global_mark)(void*,const std::array<int64_t,3>&)=nullptr;
 // Sub-lattice depth: a refined cell becomes 2^depth cells per axis. 1..4.
 // 3 (an eighth of a cell) is what a 0.22 m wall at 1 m needs; 2 resolves a
 // half-cell shelf. Cost is about (2^depth + 2)^3 density evaluations per
 // refined cell, so this is the knob that decides whether refinement fits a
 // budget at all.
 int depth=3;
 // The field's Lipschitz constant along a lattice edge, in density per metre.
 // 1 is right for a near-distance field. Raising it widens the detector (more
 // edges probed, fewer false negatives); lowering it is not safe.
 double lipschitz=1.;
 // Also probe edges that already carry a sign change, looking for a third
 // crossing. Off, a slab that clips the visible surface is missed; on, every
 // crossing edge in the permitted region is probed, which is the bulk of the
 // detection cost when the whole block is permitted.
 bool probe_crossing_edges=true;
 // The second detector: mark a cell whose affine corner values are contradicted
 // by two bracketing density probes -- the folded-distance case, a slab about
 // one cell thick whose eight corner values are perfectly affine and whose
 // linear crossing is half a cell wrong. No edge sign pattern reveals it.
 //
 // Off by default, and the reason is not cost. `build`'s own `adaptive_verify`
 // already runs this test per component and, when it fails, refines that cell's
 // crossings against the field instead of trusting the plane -- which fixes the
 // POSITION, which is what the folded distance gets wrong. A sub-lattice buys
 // sub-cell topology, and a one-cell slab has none to find. Measured on the
 // bench: marking these cells changes no Hausdorff row and adds refined cells.
 // It is here for a caller that wants the sub-cell geometry as well.
 bool mark_verify_failures=false;
 // Rounds of 26-neighbour dilation of the marked set, inside the window.
 //
 // This is an accuracy setting, not a correctness one: the interface closes at
 // any border (see WHY THE INTERFACE CLOSES). What it buys is WHERE the border
 // falls. On a border face the sub-lattice takes the multilinear interpolant of
 // the coarse corner values, and a multilinear interpolant is only as good a
 // description of the surface as the coarse lattice is. Put the border on a
 // face the coarse lattice describes badly -- a CSG junction, where a union's
 // two branches meet and the value along a coarse edge is nothing like linear
 // -- and the fine mesh inherits the coarse lattice's error there rather than
 // the coarse mesh's, which refines its crossings against the field.
 //
 // Measured: `thin_shelf_t0.75` at 1 m, where the shelf meets the cliff, the
 // border face at y = 0.73 put the cliff plane 0.70 m from where it is and cost
 // 0.41 m of Hausdorff distance. One round of dilation moves the border a cell
 // clear of the detected feature, onto faces where the surface is what the
 // coarse lattice already resolves, and the error falls to the sub-lattice's
 // own. The price is the refined cell count, which is what the bench reports.
 //
 // 0 is the cheapest and least accurate; 1 is the default; more is available
 // and has not been shown to buy anything.
 int dilate=1;
 // Cell layers at each end of each axis that are never refined.
 //
 // 1, the default, is the block-boundary decision: with half-open ownership two
 // neighbouring blocks both compute exactly one cell layer -- index `cells-1`
 // of the lower is index -1 of the upper -- so excluding index -1 and index
 // `cells-1` means NO cell is ever refined by two blocks, and the shared layer
 // is solved by `build` bit-identically on both sides exactly as it is today.
 // That is the whole of the cross-block argument, and `dual_refine_probe`
 // asserts its consequence instead of restating it.
 //
 // 0 refines every cell that has a vertex, which is correct ONLY for a caller
 // that meshes a region with no independently-meshed neighbour -- an offline
 // tool, a single-block bake, a bench domain. Two adjacent blocks at 0 will
 // disagree on the shared layer, and `dual_refine_probe` records that they do
 // rather than leaving it to be discovered.
 //
 // The cost of 1 is one cell layer per block face: about 9 % of the cells of a
 // 32-cell block, and a thin feature crossing a block face is not resolved
 // there. The bench measures it directly by running both.
 int boundary_layers=1;
 // Upper bound on refined cells. Exceeded, the block refines NOTHING and says
 // so: a partial refinement chosen by scan order would be an arbitrary picture,
 // and a bound should be a budget rather than a truncation.
 size_t max_cells=4096;
 // PER-BLOCK CEILINGS (#133). 0 is no ceiling, which is what every existing
 // caller gets. `max_cells` bounds the refined SET; these two bound what that
 // set costs, which is the number a streaming host can actually budget:
 //   * `max_bytes` is checked against the sub-lattices' own working set BEFORE
 //     the first one is allocated, from the marked count and the exact size of
 //     one sub-block, so a block over budget never allocates and never has to
 //     be unwound;
 //   * `max_microseconds` bounds the whole call, detection included, and is
 //     polled at the same places `cancel` is. Detection alone can exceed it on
 //     a block whose window is entirely permitted.
 // Either ceiling refuses the whole block and falls back to a plain `build`,
 // for the same reason `max_cells` does: a refinement truncated by scan order
 // is an arbitrary picture of the world, and an arrival that shows half a wall
 // in fine detail is worse than one that shows all of it coarsely.
 size_t max_bytes=0;
 // Diagnostic A/B only: 12 reproduces the previous conservative estimate.
 // Values below the proven component bound are never accepted.
 unsigned allocation_vertex_bound=4;
 uint64_t max_microseconds=0;
 // How the sub-blocks get their Hermite data. Adaptive is the measured choice:
 // a fine cell inside a flat wall is planar and asks the field nothing.
 HermiteSource source=HermiteSource::Adaptive;
 // Where this block's detection result may be taken from. Null is no cache,
 // which is what every existing caller gets.
 const MarkCache* mark_cache=nullptr;
 // Optional two-phase precomputed marks, fine point cache, and fine crossing
 // Hermite cache (populated by `gather_refined_fine_edges` + GPU/external oracle).
 // Null leaves every existing single-phase path bit-identical.
 const PrecomputedFineBatch* precomputed_batch=nullptr;
};

struct RefineCounters {
 // Why refinement did not run at all; "" when it did (or was not asked for).
 const char* refused="";
 size_t incomplete_polygons=0; // missing vertex slots, distinct from legal collapse
 // Detection, edge test.
 size_t edges_considered=0;   // in the window and permitted
 size_t edges_pre_passed=0;   // survived the Lipschitz bound
 size_t edges_probed=0;
 size_t probe_evaluations=0;  // density evaluations spent on detection
 size_t edges_unsafe=0;       // more than one crossing on the sub-lattice
 size_t edges_hidden_pair=0;  // of those, with no coarse sign change at all
 // Detection, planar verification.
 size_t cells_verified=0,cells_verify_failed=0;
 size_t verify_evaluations=0;
 // Marking.
 size_t cells_detected=0,cells_dilated=0,cells_marked=0,cells_over_budget=0;
 // Refinement.
 size_t sub_blocks=0,sub_blocks_failed=0;
 size_t sub_lattice_points=0,sub_field_points=0,sub_interpolated_points=0;
 size_t fine_vertices=0,fine_triangles=0;
 size_t interface_triangles=0;    // of those, with a coarse vertex among the corners
 size_t interface_saddle_faces=0; // resolved by the bilinear branch test
 size_t interface_unresolved=0;   // a coarse leaf offered no slot
 size_t fine_polygons_dropped=0;
 size_t peak_bytes=0;
 // Budget and cache (#133).
 size_t estimated_bytes=0;    // the sub-lattices' working set, before allocating any
 uint64_t microseconds=0;     // the whole call
 bool marks_from_cache=false; // detection was served by RefineSettings::mark_cache
};

struct RefinedMesh {
 Mesh mesh;
 RefineCounters counters;
};

namespace detail {

// Floor division and the matching non-negative remainder, for mapping a fine
// lattice coordinate to its coarse cell. `size` is a power of two, but the
// shift form would need the coordinate to be non-negative and it is not.
inline int floor_div(int value,int size){
 const int quotient=value/size;
 return (value%size!=0&&(value<0))?quotient-1:quotient;
}

// Drop the vertices no triangle indexes, renumber, recount the feature classes
// and re-hash. `build` does this at its own end; a mesh that has had a finer
// level appended to it has to have it done again, by the same rule and the same
// FNV-1a over the same fields, so a refined fingerprint is comparable with an
// unrefined one.
inline void compact_refined(Mesh& mesh, bool compute_fingerprint=true){
 std::vector<int32_t> remap(mesh.vertices.size(),-1);
 std::vector<Vec> vertices,normals;
 std::vector<VertexInfo> provenance;
 vertices.reserve(mesh.vertices.size());normals.reserve(mesh.vertices.size());
 provenance.reserve(mesh.vertices.size());
 for(auto& triangle:mesh.triangles)for(auto& index:triangle.vertices){
  if(remap[index]<0){
   remap[index]=int32_t(vertices.size());
   vertices.push_back(mesh.vertices[index]);
   normals.push_back(mesh.normals[index]);
   provenance.push_back(mesh.provenance[index]);
  }
  index=uint32_t(remap[index]);
 }
 mesh.counters.smooth_vertices=0;mesh.counters.edge_vertices=0;mesh.counters.corner_vertices=0;
 for(const auto& info:provenance){
  if(info.feature==Feature::Smooth)++mesh.counters.smooth_vertices;
  else if(info.feature==Feature::Edge)++mesh.counters.edge_vertices;
  else ++mesh.counters.corner_vertices;
 }
 mesh.vertices=std::move(vertices);mesh.normals=std::move(normals);
 mesh.provenance=std::move(provenance);
 mesh.cell_slots.clear();mesh.crossings.clear();mesh.crossing_of_edge.clear();
 mesh.cell_slots.shrink_to_fit();mesh.crossings.shrink_to_fit();
 mesh.crossing_of_edge.shrink_to_fit();
 mesh.counters.triangles=mesh.triangles.size();
 if(compute_fingerprint){
  mesh.fingerprint=1469598103934665603ull;
  auto hash=[&](uint64_t item){
   for(int byte=0;byte<8;byte++){
    mesh.fingerprint^=uint8_t(item>>(byte*8));mesh.fingerprint*=1099511628211ull;
   }
  };
  for(const auto& vertex:mesh.vertices)for(double component:vertex){
   uint64_t bits;std::memcpy(&bits,&component,sizeof(bits));hash(bits);
  }
  for(const auto& triangle:mesh.triangles){
   for(auto index:triangle.vertices)hash(index);
   hash(triangle.owner);hash(triangle.boundary);hash(uint64_t(triangle.material));
  }
 }
}

} // namespace detail

// Extract one block, refining where the lattice hides something.
//
// `settings` is the coarse block exactly as `build` takes it, except that the
// export flags are reserved, because this function needs them for itself. The
// apron must be at least one low and one high. Every refusal is a counter and a
// plain `build`, never an error.
//
// `overlap_plus_faces` IS allowed (#133). It adds the cell layer at index
// `cells` to the coarse block's solved range and emits the polygons crossing
// the plus faces; the refinable window stops at `cells - 1 - boundary_layers`,
// so no marked cell is ever among the four of one of those polygons and none of
// them changes. The two used to be mutually exclusive only because the exported
// cell-slot grid was addressed as `cells + 1` per axis; it is addressed from
// `Mesh::cell_slot_dims` now. This matters because the engine runs with overlap
// ON by default, so without it refinement could not be enabled there at all.
template<class T,class Field>
RefinedMesh build_refined(const Settings& settings,const RefineSettings& refine,
                          const Lattice<T>& lattice,Field&& field){
 RefinedMesh out;
 const IVec cell_counts=settings.cells;
 const auto started=std::chrono::steady_clock::now();
 auto global_at=[&](const IVec& p)->double{const Vec point={double(settings.origin_cell[0]+p[0])*settings.spacing,double(settings.origin_cell[1]+p[1])*settings.spacing,double(settings.origin_cell[2]+p[2])*settings.spacing};const double d=contour::detail::probe_density(field,point);return double(T(d/(settings.lattice_scale>0?settings.lattice_scale:1.)))*(settings.lattice_scale>0?settings.lattice_scale:1.);};
 auto elapsed_us=[&started]{
  return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
   std::chrono::steady_clock::now()-started).count());
 };
 auto over_time=[&]{return refine.max_microseconds&&elapsed_us()>refine.max_microseconds;};

 auto plain=[&](const char* why)->RefinedMesh&{
  out.counters.refused=why;
  if(refine.enabled&&refine.global_mark&&why[0]){
   out.mesh=Mesh{};out.mesh.ok=false;out.mesh.reason=why;
  }else out.mesh=build(settings,lattice,field);
  out.counters.microseconds=elapsed_us();
  return out;
 };
 if(!refine.enabled)return plain("");
 if(lattice.data==nullptr||!detail::valid(settings,lattice.dims))return plain("invalid_settings");
 if(refine.global_mark&&settings.crossing_cache)return plain("global_crossing_cache_forbidden");
 if(refine.global_mark&&refine.mark_cache)return plain("global_mask_cache_forbidden");
 if(refine.depth<1||refine.depth>4)return plain("invalid_depth");
 if(settings.apron_low<1||settings.apron_high<1)return plain("apron_too_small");
 if(settings.export_cell_slots||settings.export_all_vertices||settings.export_crossings)
  return plain("exports_reserved");
 if(settings.refined_cells)return plain("refined_cells_already_set");
 for(int i=0;i<3;i++)if(cell_counts[size_t(i)]<3)return plain("block_too_small");

 const int size=1<<refine.depth;                      // sub-cells per axis
 const double fine_spacing=settings.spacing/double(size);
 if(!(fine_spacing>0)||!std::isfinite(fine_spacing))return plain("invalid_spacing");
 // `(origin_cell + cell) * size` has to stay exact in a double and inside the
 // bound `detail::valid` puts on a sub-block's own origin.
 for(int i=0;i<3;i++){
  const int64_t extreme=(settings.origin_cell[size_t(i)]<0?-settings.origin_cell[size_t(i)]
                                                          :settings.origin_cell[size_t(i)])
                        +int64_t(cell_counts[size_t(i)])+2;
  if(extreme>(int64_t(1)<<44)/int64_t(size))return plain("origin_out_of_range");
 }

 // ---- the caller's lattice, read the way `build` reads it ------------------
 const int low=-settings.apron_low;
 const IVec dims=lattice.dims;
 const IVec cell_dims={dims[0]-1,dims[1]-1,dims[2]-1};
 const size_t cell_grid=size_t(cell_dims[0])*size_t(cell_dims[1])*size_t(cell_dims[2]);
 auto at=[&](const IVec& p)->double{
  const std::ptrdiff_t offset=std::ptrdiff_t(p[0]-low)*lattice.stride[0]
                             +std::ptrdiff_t(p[1]-low)*lattice.stride[1]
                             +std::ptrdiff_t(p[2]-low)*lattice.stride[2];
  if(refine.global_mark)for(int i=0;i<3;++i)if(p[size_t(i)]<low||p[size_t(i)]>=low+dims[size_t(i)])return global_at(p);
  return double(lattice.data[offset])*(refine.global_mark&&settings.lattice_scale>0?settings.lattice_scale:1.);
 };
 auto cell_in_range=[&](const IVec& c){
  for(int i=0;i<3;i++)if(c[size_t(i)]<low||c[size_t(i)]>=low+cell_dims[size_t(i)])return false;
  return true;
 };
 auto cell_index=[&](const IVec& c){
  return (size_t(c[2]-low)*size_t(cell_dims[1])+size_t(c[1]-low))*size_t(cell_dims[0])
        +size_t(c[0]-low);
 };
 auto permitted=[&](const IVec& c){
  if(!cell_in_range(c))return false;
  return !settings.field_cells||settings.field_cells[cell_index(c)]!=0;
 };
 // The refinable window. At the default one boundary layer it is [0, cells-2]:
 // no cell of it is computed by more than one block.
 const int window_low=refine.global_mark?-1:(refine.boundary_layers>0?refine.boundary_layers-1:-1);
 IVec window_high{};
 for(int i=0;i<3;i++)
  window_high[size_t(i)]=refine.global_mark?cell_counts[size_t(i)]-1+(settings.overlap_plus_faces?1:0):cell_counts[size_t(i)]-1-refine.boundary_layers;
 auto in_window=[&](const IVec& c){
  for(int i=0;i<3;i++)
   if(c[size_t(i)]<window_low||c[size_t(i)]>window_high[size_t(i)])return false;
  return true;
 };
 {
  bool empty=refine.boundary_layers<0;
  for(int i=0;i<3;i++)if(window_high[size_t(i)]<window_low)empty=true;
  if(empty)return plain("window_empty");
 }

 size_t tick=0;bool cancelled=false;
 auto abandoned=[&]()->bool{
  if(cancelled)return true;
  if(!settings.cancel)return false;
  if(++tick<settings.cancel_interval)return false;
  tick=0;
  if(settings.cancel->load(std::memory_order_relaxed))cancelled=true;
  return cancelled;
 };

 auto fine_global=[&](const IVec& f){
  std::array<int64_t,3> g{};
  for(int i=0;i<3;i++)
   g[size_t(i)]=settings.origin_cell[size_t(i)]*int64_t(size)+int64_t(f[size_t(i)]);
  return g;
 };
 auto fine_position=[&](const std::array<int64_t,3>& g){
  Vec p;
  for(int i=0;i<3;i++)p[size_t(i)]=double(g[size_t(i)])*fine_spacing;
  return p;
 };
 auto lattice_position=[&](const IVec& p){
  Vec q;
  for(int i=0;i<3;i++)
   q[size_t(i)]=double(settings.origin_cell[size_t(i)]+int64_t(p[size_t(i)]))*settings.spacing;
  return q;
 };
 auto density=[&](const Vec& p)->double{return contour::detail::probe_density(field,p);};

 // ---- DETECT: lattice edges the field crosses more than once ---------------
 std::vector<uint8_t> marks(cell_grid,0);

 // A previous build of THIS block at THIS revision already walked these edges
 // and got this answer; see MarkCache. A hit skips detection and dilation
 // whole, which is where `probe_evaluations` is spent.
 const bool cached_marks=refine.mark_cache&&refine.mark_cache->lookup&&
                         refine.mark_cache->lookup(refine.mark_cache->context,marks.data(),marks.size());
 out.counters.marks_from_cache=cached_marks;
 const bool precomputed_marks=refine.precomputed_batch&&refine.precomputed_batch->has_marks&&
                              refine.precomputed_batch->marks.size()==cell_grid;
 if(precomputed_marks){
  marks=refine.precomputed_batch->marks;
 }else if(refine.global_mark){
  for(int z=window_low;z<=window_high[2];++z)for(int y=window_low;y<=window_high[1];++y)
  for(int x=window_low;x<=window_high[0];++x){
   if(abandoned())return plain("cancelled");
   if(over_time())return plain("over_time_budget");
   const IVec c={x,y,z};
   const std::array<int64_t,3> g={settings.origin_cell[0]+x,settings.origin_cell[1]+y,settings.origin_cell[2]+z};
   if(refine.global_mark(refine.global_context,g))marks[cell_index(c)]=1;
  }
 }
 if(!cached_marks&&!precomputed_marks&&!refine.global_mark){
  const double bound=refine.lipschitz*settings.spacing;
  for(int axis=0;axis<3&&!cancelled;axis++){
   const int u=(axis+1)%3,v=(axis+2)%3;
   // Every lattice edge that is an edge of a window cell: along `axis` the
   // minimum corner spans the window, across it one more.
   IVec last{};
   last[size_t(axis)]=window_high[size_t(axis)];
   last[size_t(u)]=window_high[size_t(u)]+1;
   last[size_t(v)]=window_high[size_t(v)]+1;
   for(int z=window_low;z<=last[2];z++)for(int y=window_low;y<=last[1];y++)
   for(int x=window_low;x<=last[0];x++){
    const IVec p={x,y,z};
    IVec q=p;++q[size_t(axis)];
    IVec around[4];int found=0;bool any_window=false,all_permitted=true;
    for(int du=0;du<2;du++)for(int dv=0;dv<2;dv++){
     IVec c=p;c[size_t(u)]-=du;c[size_t(v)]-=dv;
     around[found++]=c;
     if(in_window(c))any_window=true;
     if(!permitted(c))all_permitted=false;
    }
    if(!any_window||!all_permitted)continue;
    ++out.counters.edges_considered;
    const double va=at(p),vb=at(q);
    const bool crossing=(va<0)!=(vb<0);
    if(crossing&&!refine.probe_crossing_edges)continue;
    // The Lipschitz bound. A crossing edge always passes it -- |va|+|vb| is
    // then |va-vb|, which the bound already covers -- which is right: a third
    // crossing needs no more room than the first.
    const double va_size=va<0?-va:va,vb_size=vb<0?-vb:vb;
    if(!(va_size+vb_size<bound))continue;
    ++out.counters.edges_pre_passed;
    if(abandoned())break;
    ++out.counters.edges_probed;
    // The sub-lattice's own interior points along this edge. Exactly the
    // samples the refinement would use, so this is not an estimate of what
    // refinement would find: it is what refinement will find.
    const std::array<int64_t,3> base=fine_global({p[0]*size,p[1]*size,p[2]*size});
    int changes=0;bool previous=va<0,broken=false;
    for(int step=1;step<size;step++){
     std::array<int64_t,3> g=base;g[size_t(axis)]+=step;
     const double value=density(fine_position(g));
     ++out.counters.probe_evaluations;
     if(!std::isfinite(value)){broken=true;break;}
     const bool negative=value<0;
     if(negative!=previous)++changes;
     previous=negative;
    }
    if(broken)continue;
    if((vb<0)!=previous)++changes;
    if(changes<=1)continue;
    ++out.counters.edges_unsafe;
    if(!crossing)++out.counters.edges_hidden_pair;
    for(int i=0;i<4;i++)if(in_window(around[i]))marks[cell_index(around[i])]=1;
   }
  }
 }

 // ---- DETECT: cells whose affine corner values the field contradicts -------
 // The same test `build` runs when `adaptive_verify` is on, asked here of the
 // whole window rather than of one component: fit the eight corners affinely,
 // and if they are planar to within `adaptive_flatness`, probe the field a
 // flatness-width either side of the plane the fit predicts. No sign change
 // between the two means the surface is not where the lattice says, which is
 // the folded-distance case a one-cell slab produces.
 if(!cached_marks&&!refine.global_mark&&refine.mark_verify_failures&&!cancelled){
  for(int cz=window_low;cz<=window_high[2]&&!cancelled;cz++)
  for(int cy=window_low;cy<=window_high[1];cy++)
  for(int cx=window_low;cx<=window_high[0];cx++){
   const IVec cell={cx,cy,cz};
   if(marks[cell_index(cell)])continue;
   if(!permitted(cell))continue;
   double corner[8];double mean=0;bool positive=false,negative=false;
   for(int k=0;k<8;k++){
    corner[k]=at({cell[0]+(k&1),cell[1]+((k>>1)&1),cell[2]+((k>>2)&1)});
    mean+=corner[k];
    if(corner[k]<0)negative=true;else positive=true;
   }
   if(!(positive&&negative))continue;          // no surface the fit could describe
   mean/=8;
   Vec slope{};
   for(int k=0;k<8;k++)for(int i=0;i<3;i++)slope[size_t(i)]+=((k>>i)&1)?corner[k]:-corner[k];
   for(int i=0;i<3;i++)slope[size_t(i)]/=4;
   double deviation=0;
   for(int k=0;k<8;k++){
    double fit=mean;
    for(int i=0;i<3;i++)fit+=slope[size_t(i)]*((((k>>i)&1)?.5:-.5));
    const double error=corner[k]-fit;
    deviation=std::max(deviation,error<0?-error:error);
   }
   const double steepness=std::hypot(slope[0],slope[1],slope[2]);
   if(!(steepness>1e-300)||!std::isfinite(steepness))continue;
   if(!(deviation<=settings.adaptive_flatness*steepness))continue;   // not planar: build refines it anyway
   if(abandoned())break;
   // Bracket the CROSSING CENTROID, not the plane's nearest point to the cell
   // centre. `build` brackets its component's own Hermite points, and the
   // difference is not cosmetic: the plane is only good to `adaptive_flatness`
   // of a cell, so two probes that far either side of a point half a cell from
   // the surface land on the same side of it for an ordinary curved cell, and
   // the test reports a failure that is its own. Measured on smooth terrain at
   // 1 m: 54 cells of a 16-cell block flagged from the cell centre, 0 from the
   // crossing centroid.
   const Vec minimum=lattice_position(cell);
   Vec centroid{};int crossings=0;
   for(int e=0;e<12;e++){
    const int edge_axis=contour::detail::edge_axis(e);
    const IVec edge_low=contour::detail::edge_corner(e);
    int first=0;for(int i=0;i<3;i++)first|=edge_low[size_t(i)]<<i;
    const int second=first|(1<<edge_axis);
    const double a=corner[first],b=corner[second];
    if((a<0)==(b<0))continue;
    const double t=a/(a-b);
    for(int i=0;i<3;i++)
     centroid[size_t(i)]+=minimum[size_t(i)]
       +(double((first>>i)&1)+(i==edge_axis?t:0.))*settings.spacing;
    ++crossings;
   }
   if(crossings==0)continue;
   const Vec point=hermite::scale(centroid,1/double(crossings));
   const Vec unit=hermite::scale(slope,1/steepness);
   const Vec offset=hermite::scale(unit,settings.adaptive_flatness*settings.spacing);
   const double above=density(hermite::plus(point,offset));
   const double below=density(hermite::minus(point,offset));
   out.counters.verify_evaluations+=2;
   ++out.counters.cells_verified;
   if((above<0)!=(below<0))continue;
   ++out.counters.cells_verify_failed;
   if(in_window(cell))marks[cell_index(cell)]=1;
  }
 }
 if(cancelled){if(refine.global_mark)return plain("cancelled");out.counters.refused="cancelled";out.mesh.reason="cancelled";return out;}
 if(over_time())return plain("over_time_budget");

 for(size_t i=0;i<marks.size();i++)if(marks[i])++out.counters.cells_detected;
 // The safety band. A cell is added when a neighbour is marked, provided it is
 // in the window and may ask the field; a cell that may not stays a coarse leaf
 // and the border falls there instead, which is correct and merely less
 // accurate. Rounds never look outside the window, so the result stays a pure
 // function of the cells this block alone decides.
 for(int round=0;round<refine.dilate&&!cancelled&&!cached_marks&&!refine.global_mark;round++){
  std::vector<uint8_t> grown=marks;
  for(int cz=window_low;cz<=window_high[2];cz++)for(int cy=window_low;cy<=window_high[1];cy++)
  for(int cx=window_low;cx<=window_high[0];cx++){
   const IVec cell={cx,cy,cz};
   if(marks[cell_index(cell)]||!permitted(cell))continue;
   bool touches=false;
   for(int dz=-1;dz<=1&&!touches;dz++)for(int dy=-1;dy<=1&&!touches;dy++)
   for(int dx=-1;dx<=1&&!touches;dx++){
    const IVec n={cx+dx,cy+dy,cz+dz};
    if(cell_in_range(n)&&marks[cell_index(n)])touches=true;
   }
   if(touches)grown[cell_index(cell)]=1;
  }
  marks.swap(grown);
 }
 // The mask the cache stores is the FINAL one, dilation included: it is what a
 // rebuild of this block at this revision would recompute, not an intermediate.
 if(!cached_marks&&refine.mark_cache&&refine.mark_cache->store)
  refine.mark_cache->store(refine.mark_cache->context,marks.data(),marks.size());
 for(size_t i=0;i<marks.size();i++)if(marks[i])++out.counters.cells_marked;
 out.counters.cells_dilated=out.counters.cells_marked-out.counters.cells_detected;
 if(out.counters.cells_marked>refine.max_cells){
  out.counters.cells_over_budget=out.counters.cells_marked;
  if(refine.global_mark)return plain("over_cell_budget");
  out.counters.cells_marked=0;
  std::fill(marks.begin(),marks.end(),uint8_t(0));
 }
 // The working set the sub-lattices are about to take, computed from the exact
 // size of one sub-block rather than measured after the fact, so a block over
 // budget never allocates. See RefineSettings::max_bytes.
 {const size_t sub_dim_bytes=size_t(size+2)*size_t(size+2)*size_t(size+2)*sizeof(double)
                            +size_t(size+1)*size_t(size+1)*size_t(size+1)*12*sizeof(int32_t);
  out.counters.estimated_bytes=out.counters.cells_marked*sub_dim_bytes;
  if(refine.global_mark){
   // Conservative bounds, including crossing exports and assembly geometry.
   const size_t n=size_t(size+2),c=size_t(size+1),q=size_t(size);
   // Face parity joins crossing edges into closed cycles. Each component
   // contains at least three of the cube's twelve edges, so a cell emits at
   // most four vertices. The lookup still allocates all twelve edge slots.
   // Twofold vector growth also covers build's crossing-count reserve guess
   // (3*(q+2)^3 <= 2*4*(q+1)^3 for every supported q >= 2).
   const size_t edge_slots=3*n*n*n,lookup_slots=12*c*c*c,vertex_slots=size_t(std::max(4u,refine.allocation_vertex_bound))*c*c*c;
   const size_t per_cell=n*n*n*sizeof(double)+lookup_slots*sizeof(int32_t)
       +edge_slots*(sizeof(int32_t)+sizeof(Point))
       +2*vertex_slots*(2*sizeof(Vec)+sizeof(VertexInfo)+sizeof(int32_t)+2)
       +2*6*(q+1)*(q+1)*(q+1)*sizeof(Triangle);
   out.counters.estimated_bytes=cell_grid*(2+13*sizeof(int32_t))
       +2*out.counters.cells_marked*per_cell;
  }
  if(refine.max_bytes&&out.counters.estimated_bytes>refine.max_bytes)return plain("over_byte_budget");}
 auto marked=[&](const IVec& c){
  if(cell_in_range(c))return marks[cell_index(c)]!=0;
  if(refine.global_mark)return refine.global_mark(refine.global_context,{settings.origin_cell[0]+c[0],settings.origin_cell[1]+c[1],settings.origin_cell[2]+c[2]});
  return false;
 };

 // ---- the coarse mesh, minus what the finer level owns ---------------------
 Settings coarse=settings;
 coarse.refined_cells=out.counters.cells_marked?marks.data():nullptr;
 coarse.export_all_vertices=true;
 coarse.export_cell_slots=true;
 out.mesh=build(coarse,lattice,field);
 if(!out.mesh.ok){if(refine.global_mark)return plain("coarse_block_failed");return out;}
 const size_t coarse_overlap=out.mesh.counters.overlap_triangles;
 std::vector<Triangle> overlap_triangles;
 if(coarse_overlap){overlap_triangles.assign(out.mesh.triangles.end()-std::ptrdiff_t(coarse_overlap),out.mesh.triangles.end());out.mesh.triangles.resize(out.mesh.triangles.size()-coarse_overlap);}
 const uint32_t coarse_vertices=uint32_t(out.mesh.vertices.size());
 const std::vector<int32_t> coarse_slots=out.mesh.cell_slots;
 // The coarse slot grid's own extent, which overlapping ownership widens by a
 // cell layer. Held separately because `compact_refined` clears the slots later.
 const IVec coarse_slot_dims=out.mesh.cell_slot_dims;
 if(out.counters.cells_marked==0){
  out.mesh.triangles.insert(out.mesh.triangles.end(),overlap_triangles.begin(),overlap_triangles.end());
  detail::compact_refined(out.mesh, settings.fingerprint);
  out.mesh.reason=out.mesh.triangles.empty()?"empty_surface":"";
  out.counters.microseconds=elapsed_us();
  return out;
 }

 // ---- pre-evaluate unique from-field sub-lattice points in (x, z, y) column order ----
 FinePointCache local_point_cache;
 const bool use_precomputed_points=refine.precomputed_batch&&refine.precomputed_batch->has_point_cache;
 const FinePointCache& fine_point_cache=use_precomputed_points?refine.precomputed_batch->fine_point_cache:local_point_cache;
 auto is_all_refined=[&](const IVec& f)->bool{
  IVec base{},residual{};
  for(int i=0;i<3;i++){
   base[size_t(i)]=detail::floor_div(f[size_t(i)],size);
   residual[size_t(i)]=f[size_t(i)]-base[size_t(i)]*size;
  }
  for(int corner=0;corner<8;corner++){
   IVec c=base;bool shares=true;
   for(int i=0;i<3;i++){
    if(!(corner&(1<<i)))continue;
    if(residual[size_t(i)]!=0){shares=false;break;}
    --c[size_t(i)];
   }
   if(!shares)continue;
   if(!marked(c))return false;
  }
  return true;
 };
 if(!use_precomputed_points){
  const int f_lo[3]={window_low*size-1,window_low*size-1,window_low*size-1};
  const int f_hi[3]={(window_high[0]+1)*size,(window_high[1]+1)*size,(window_high[2]+1)*size};
  const int f_ext[3]={f_hi[0]-f_lo[0]+1,f_hi[1]-f_lo[1]+1,f_hi[2]-f_lo[2]+1};
  const size_t f_vol=size_t(f_ext[0])*size_t(f_ext[1])*size_t(f_ext[2]);
  const bool use_flat_dedup=(size==2&&f_vol<=1048576);
  std::vector<uint8_t> seen_pt;
  if(use_flat_dedup)seen_pt.assign(f_vol,0);
  std::vector<IVec> field_pts;
  field_pts.reserve(use_flat_dedup?out.counters.cells_marked*8:out.counters.cells_marked*64);
  for(int cz=window_low;cz<=window_high[2];cz++)
  for(int cy=window_low;cy<=window_high[1];cy++)
  for(int cx=window_low;cx<=window_high[0];cx++){
   if(!marks[cell_index({cx,cy,cz})])continue;
   for(int z=-1;z<=size;z++)for(int y=-1;y<=size;y++)for(int x=-1;x<=size;x++){
    const IVec f={cx*size+x,cy*size+y,cz*size+z};
    if(use_flat_dedup){
     const size_t fi=(size_t(f[2]-f_lo[2])*size_t(f_ext[1])+size_t(f[1]-f_lo[1]))*size_t(f_ext[0])+size_t(f[0]-f_lo[0]);
     if(seen_pt[fi])continue;
     seen_pt[fi]=1;
    }
    if(is_all_refined(f))field_pts.push_back(f);
   }
  }
  if(!field_pts.empty()){
   std::sort(field_pts.begin(),field_pts.end(),[](const IVec& a,const IVec& b){
    if(a[0]!=b[0])return a[0]<b[0];
    if(a[2]!=b[2])return a[2]<b[2];
    return a[1]<b[1];
   });
   if(!use_flat_dedup)field_pts.erase(std::unique(field_pts.begin(),field_pts.end()),field_pts.end());
   local_point_cache.init(field_pts.size());
   for(const IVec& f:field_pts){
    if(abandoned())return plain("cancelled");
    if(over_time())return plain("over_time_budget");
    const double v=density(fine_position(fine_global(f)));
    local_point_cache.insert(f[0],f[1],f[2],v);
   }
  }
 }

 // ---- the blended sub-lattice value ----------------------------------------
 auto trilinear=[&](const IVec& base,const Vec& t)->double{
  double result=0;
  for(int corner=0;corner<8;corner++){
   const double weight=((corner&1)?t[0]:1-t[0])*((corner&2)?t[1]:1-t[1])
                      *((corner&4)?t[2]:1-t[2]);
   if(weight==0)continue;
   result+=weight*at({base[0]+(corner&1),base[1]+((corner>>1)&1),base[2]+((corner>>2)&1)});
  }
  return result;
 };
 // `f` is a BLOCK-LOCAL sub-lattice coordinate: coarse cell c spans
 // [c*size, (c+1)*size]. The field only where every coarse cell containing the
 // point is refined; the interpolant otherwise. See WHY THE INTERFACE CLOSES.
 auto blended=[&](const IVec& f,bool& from_field)->double{
  double cached_val=0.0;
  if(fine_point_cache.find(f[0],f[1],f[2],cached_val)){from_field=true;return cached_val;}
  IVec base{},residual{};
  for(int i=0;i<3;i++){
   base[size_t(i)]=detail::floor_div(f[size_t(i)],size);
   residual[size_t(i)]=f[size_t(i)]-base[size_t(i)]*size;
  }
  const bool all_refined=is_all_refined(f);
  from_field=all_refined;
  if(all_refined)return density(fine_position(fine_global(f)));
  Vec t{};
  for(int i=0;i<3;i++)t[size_t(i)]=double(residual[size_t(i)])/double(size);
  return trilinear(base,t);
 };

 // Local crossing cache across sub-blocks of this single build_refined call,
 // optionally layered behind a precomputed batch cache (e.g. GPU Hermite Oracle).
 struct LayeredFineEdgeCache {
  const FineEdgeCache* precomputed=nullptr;
  FineEdgeCache* local=nullptr;
  static bool lookup(void* ctx,const LVec& k,int axis,Point& pt,uint8_t& st){
   const auto* self=static_cast<const LayeredFineEdgeCache*>(ctx);
   if(self->precomputed&&FineEdgeCache::lookup(const_cast<FineEdgeCache*>(self->precomputed),k,axis,pt,st))
    return true;
   return self->local&&FineEdgeCache::lookup(self->local,k,axis,pt,st);
  }
  static void store(void* ctx,const LVec& k,int axis,const Point& pt,uint8_t st){
   auto* self=static_cast<LayeredFineEdgeCache*>(ctx);
   if(self->local)FineEdgeCache::store(self->local,k,axis,pt,st);
  }
 };
 FineEdgeCache fine_edge_cache;
 LayeredFineEdgeCache layered_edge_cache;
 CrossingCache fine_crossing_cache{};
 const bool use_precomputed_edges=refine.precomputed_batch&&refine.precomputed_batch->has_edge_cache;
 if(refine.source!=HermiteSource::LatticeGradient){
  if(use_precomputed_edges){
   fine_edge_cache.init(64);
   layered_edge_cache={&refine.precomputed_batch->edge_cache,&fine_edge_cache};
   fine_crossing_cache={&layered_edge_cache,LayeredFineEdgeCache::lookup,LayeredFineEdgeCache::store};
  }else{
   fine_edge_cache.init(out.counters.cells_marked*6+64);
   fine_crossing_cache={&fine_edge_cache,FineEdgeCache::lookup,FineEdgeCache::store};
  }
 }

 // ---- REFINE ---------------------------------------------------------------
 struct SubBlock {
  size_t value_offset=0;
  size_t slot_offset=0;
  size_t edge_offset=0;
  size_t crossing_offset=0;
  size_t crossing_count=0;
  IVec slot_dims{0,0,0};                // the sub-block's own cell-slot extent
  uint32_t vertex_base=0;
 };
 bool out_of_time=false;
 std::vector<int32_t> sub_of_cell(cell_grid,-1);
 std::vector<SubBlock> sub;
 sub.reserve(out.counters.cells_marked);
 const int sub_dim=size+2;
 const size_t sub_points=size_t(sub_dim)*size_t(sub_dim)*size_t(sub_dim);
 const size_t sub_slot_stride=size_t(size+1)*size_t(size+1)*size_t(size+1)*12;
 const size_t sub_edge_stride=sub_points*3;
 std::vector<double> all_sub_values(out.counters.cells_marked*sub_points);
 std::vector<int32_t> all_sub_slots(out.counters.cells_marked*sub_slot_stride);
 std::vector<int32_t> all_sub_edge_map(out.counters.cells_marked*sub_edge_stride);
 std::vector<Point> all_sub_crossings;
 all_sub_crossings.reserve(out.counters.cells_marked*24);
 auto sub_point_index=[&](const IVec& q){          // q in [-1, size]
  return (size_t(q[2]+1)*size_t(sub_dim)+size_t(q[1]+1))*size_t(sub_dim)+size_t(q[0]+1);
 };
 {
  const size_t sub_cell_grid=size_t(sub_dim-1)*size_t(sub_dim-1)*size_t(sub_dim-1);
  std::vector<uint8_t> sub_field_cells(sub_cell_grid,0);
  Mesh fine_mesh;
  for(int cz=window_low;cz<=window_high[2]&&!cancelled&&!out_of_time;cz++)
  for(int cy=window_low;cy<=window_high[1]&&!out_of_time;cy++)
  for(int cx=window_low;cx<=window_high[0]&&!out_of_time;cx++){
   const IVec cell={cx,cy,cz};
   if(!marks[cell_index(cell)])continue;
   if(abandoned())break;
   // The wall-time ceiling. Exceeding it abandons the sub-blocks built so far
   // and refuses the whole block, which is the point: a block that shows half
   // its detail fine and half coarse is a picture chosen by scan order.
   if(over_time()){out_of_time=true;break;}
   const size_t s_idx=sub.size();
   SubBlock block;
   block.value_offset=s_idx*sub_points;
   block.slot_offset=s_idx*sub_slot_stride;
   block.edge_offset=s_idx*sub_edge_stride;
   double* val_ptr=&all_sub_values[block.value_offset];
   for(int z=-1;z<=size;z++)for(int y=-1;y<=size;y++)for(int x=-1;x<=size;x++){
    if(abandoned())return plain("cancelled");
    if(over_time())return plain("over_time_budget");
    const IVec f={cell[0]*size+x,cell[1]*size+y,cell[2]*size+z};
    bool from_field=false;
    val_ptr[sub_point_index({x,y,z})]=blended(f,from_field);
    ++out.counters.sub_lattice_points;
    if(from_field)++out.counters.sub_field_points;
    else ++out.counters.sub_interpolated_points;
   }
   // A sub-cell touching a face whose values are the interpolant must not ask
   // the field: the lattice it reads there is not the field, and a bisection
   // against the field would answer about a surface its own lattice does not
   // have. Those cells take linear crossings and their own trilinear gradient,
   // which is exactly `Adaptive` with no field.
   std::fill(sub_field_cells.begin(),sub_field_cells.end(),uint8_t(0));
   for(int z=0;z<size;z++)for(int y=0;y<size;y++)for(int x=0;x<size;x++){
    const IVec f={x,y,z};
    bool interior=true;
    for(int i=0;i<3&&interior;i++){
     if(f[size_t(i)]==0){IVec n=cell;--n[size_t(i)];if(!marked(n))interior=false;}
     if(f[size_t(i)]==size-1){IVec n=cell;++n[size_t(i)];if(!marked(n))interior=false;}
    }
    if(interior)
     sub_field_cells[(size_t(z+1)*size_t(sub_dim-1)+size_t(y+1))*size_t(sub_dim-1)
                     +size_t(x+1)]=1;
   }
   Settings fine;
   fine.cells={size,size,size};
   fine.apron_low=1;fine.apron_high=0;
   fine.spacing=fine_spacing;
   for(int i=0;i<3;i++)
    fine.origin_cell[size_t(i)]=(settings.origin_cell[size_t(i)]
                                 +int64_t(cell[size_t(i)]))*int64_t(size);
   fine.intersection_error=settings.intersection_error;
   fine.source=refine.source;
   fine.adaptive_flatness=settings.adaptive_flatness;
   fine.adaptive_verify=settings.adaptive_verify;
   fine.field_cells=sub_field_cells.data();
   fine.lattice_scale=(settings.lattice_scale>0||refine.global_mark)?1.0:0.0;
   fine.field_normals_optional=settings.field_normals_optional;
   fine.eikonal_normalize=settings.eikonal_normalize;
   fine.qef_truncation=settings.qef_truncation;
   const bool rock_cell=settings.rock_cells&&cell_in_range(cell)&&settings.rock_cells[cell_index(cell)]!=0;
   fine.smooth_cone=rock_cell?settings.rock_smooth_cone:settings.smooth_cone;
   fine.corner_cone=settings.corner_cone;
   fine.smooth_bias=rock_cell?settings.rock_smooth_bias:settings.smooth_bias;
   fine.lattice_shading_normals=settings.lattice_shading_normals;
   fine.manifold_guard=settings.manifold_guard;
   fine.export_all_vertices=true;
   fine.export_cell_slots=true;
   fine.export_crossings=true;
   fine.vertices_only=true;
   fine.skip_negative_apron_vertices=true;
   fine.fingerprint=false;
   if(refine.source!=HermiteSource::LatticeGradient)fine.crossing_cache=&fine_crossing_cache;
   fine.cancel=settings.cancel;fine.cancel_interval=settings.cancel_interval;
   const auto view=dense_lattice(val_ptr,sub_dim,sub_dim,sub_dim);
   build_into(fine,view,field,fine_mesh);
   ++out.counters.sub_blocks;
   if(!fine_mesh.ok){++out.counters.sub_blocks_failed;if(refine.global_mark)return plain("sub_block_failed");continue;}
   block.vertex_base=uint32_t(out.mesh.vertices.size());
   for(size_t i=0;i<fine_mesh.vertices.size();i++){
    out.mesh.vertices.push_back(fine_mesh.vertices[i]);
    out.mesh.normals.push_back(fine_mesh.normals[i]);
    VertexInfo info=fine_mesh.provenance[i];
    info.refine_depth=uint8_t(refine.depth);
    out.mesh.provenance.push_back(info);
   }
   out.counters.fine_vertices+=fine_mesh.vertices.size();
   block.slot_dims=fine_mesh.cell_slot_dims;
   std::memcpy(&all_sub_slots[block.slot_offset],fine_mesh.cell_slots.data(),
               std::min(sub_slot_stride,fine_mesh.cell_slots.size())*sizeof(int32_t));
   std::memcpy(&all_sub_edge_map[block.edge_offset],fine_mesh.crossing_of_edge.data(),
               std::min(sub_edge_stride,fine_mesh.crossing_of_edge.size())*sizeof(int32_t));
   block.crossing_offset=all_sub_crossings.size();
   block.crossing_count=fine_mesh.crossings.size();
   all_sub_crossings.insert(all_sub_crossings.end(),fine_mesh.crossings.begin(),fine_mesh.crossings.end());
   sub_of_cell[cell_index(cell)]=int32_t(sub.size());
   sub.push_back(block);
  }
  out.counters.peak_bytes=all_sub_values.capacity()*sizeof(double)
                         +all_sub_slots.capacity()*sizeof(int32_t)
                         +all_sub_edge_map.capacity()*sizeof(int32_t)
                         +all_sub_crossings.capacity()*sizeof(Point);
 }
 if(cancelled){
  if(refine.global_mark)return plain("cancelled");
  out.counters.refused="cancelled";out.mesh.ok=false;out.mesh.reason="cancelled";return out;
 }
 if(out_of_time)return plain("over_time_budget");

 std::vector<int32_t> slide_partner(out.mesh.vertices.size(),-1);
 std::vector<uint8_t> slide_axis(out.mesh.vertices.size(),0),slide_high(out.mesh.vertices.size(),0);
 // ---- polygons on the minimal FINE edges -----------------------------------
 {
  // A sub-lattice value anywhere: a refined cell's own block holds exactly the
  // blended values, so reading it and recomputing agree by construction.
  auto fine_value=[&](const IVec& f)->double{
   IVec base{},residual{};
   for(int i=0;i<3;i++){
    base[size_t(i)]=detail::floor_div(f[size_t(i)],size);
    residual[size_t(i)]=f[size_t(i)]-base[size_t(i)]*size;
   }
   if(cell_in_range(base)&&marked(base)){
    const int32_t which=sub_of_cell[cell_index(base)];
    if(which>=0)return all_sub_values[sub[size_t(which)].value_offset+sub_point_index(residual)];
   }
   if(refine.global_mark){bool from_field=false;return blended(f,from_field);}
   Vec t{};
   for(int i=0;i<3;i++)t[size_t(i)]=double(residual[size_t(i)])/double(size);
   return trilinear(base,t);
  };
  // The vertex an UNREFINED coarse leaf contributes to a fine edge.
  //
  //   * the fine edge lies on a coarse edge: that edge's slot, directly.
  //   * the fine edge lies in the interior of a coarse face: the face's values
  //     are bilinear, so the fine crossing is on one arc of the bilinear
  //     contour and the arc's ends are coarse-edge crossings of the face. When
  //     the face's crossings all lead to one vertex there is nothing to decide;
  //     when the face is the four-crossing (saddle) case there are two arcs,
  //     and the branch of the hyperbola -- the sign of (s - s*) about the
  //     saddle point -- says which one this crossing is on.
  auto coarse_leaf_vertex=[&](const IVec& leaf,const IVec& f,int axis,int u,int v)->int32_t{
   for(int i=0;i<3;i++)
    if(leaf[size_t(i)]<-1||leaf[size_t(i)]>=cell_counts[size_t(i)]+(settings.overlap_plus_faces?1:0))return -1;
   const size_t slot_base=cell_slot_index_of(coarse_slot_dims,leaf);
   const bool on_u=(f[size_t(u)]%size)==0,on_v=(f[size_t(v)]%size)==0;
   if(on_u&&on_v){
    IVec local{};
    local[size_t(u)]=f[size_t(u)]/size-leaf[size_t(u)];
    local[size_t(v)]=f[size_t(v)]/size-leaf[size_t(v)];
    if(local[size_t(u)]<0||local[size_t(u)]>1||local[size_t(v)]<0||local[size_t(v)]>1)return -1;
    return coarse_slots[slot_base+size_t(detail::edge_index(axis,local))];
   }
   if(!on_u&&!on_v)return -1;                    // interior to one coarse cell
   const int w=on_u?u:v,other=on_u?v:u;
   const int side=f[size_t(w)]/size-leaf[size_t(w)];
   if(side<0||side>1)return -1;
   // The face of `leaf` perpendicular to w, parametrised by s along `axis` and
   // t along `other`.
   auto face_corner=[&](int along_axis,int along_other){
    IVec p=leaf;
    p[size_t(w)]+=side;p[size_t(axis)]+=along_axis;p[size_t(other)]+=along_other;
    return at(p);
   };
   const double f00=face_corner(0,0),f10=face_corner(1,0);
   const double f01=face_corner(0,1),f11=face_corner(1,1);
   int32_t candidate[4];double candidate_s[4];int candidates=0;
   auto consider=[&](double a,double b,int edge_axis,const IVec& local,double s){
    if((a<0)==(b<0))return;
    const int32_t id=coarse_slots[slot_base+size_t(detail::edge_index(edge_axis,local))];
    if(id<0)return;
    candidate[candidates]=id;candidate_s[candidates]=s;++candidates;
   };
   {
    IVec local{};local[size_t(w)]=side;local[size_t(other)]=0;
    consider(f00,f10,axis,local,f00/(f00-f10));
    local[size_t(other)]=1;
    consider(f01,f11,axis,local,f01/(f01-f11));
   }
   {
    IVec local{};local[size_t(w)]=side;local[size_t(axis)]=0;
    consider(f00,f01,other,local,0.);
    local[size_t(axis)]=1;
    consider(f10,f11,other,local,1.);
   }
   if(candidates==0){++out.counters.interface_unresolved;return -1;}
   bool one=true;
   for(int i=1;i<candidates;i++)if(candidate[i]!=candidate[0])one=false;
   if(one)return candidate[0];
   ++out.counters.interface_saddle_faces;
   const double determinant=f00-f10-f01+f11;
   if(determinant==0||!std::isfinite(determinant))return candidate[0];
   const double saddle_s=(f00-f01)/determinant;
   const double edge_s=(double(f[size_t(axis)]-leaf[size_t(axis)]*size)+.5)/double(size);
   for(int i=0;i<candidates;i++)
    if((candidate_s[i]>saddle_s)==(edge_s>saddle_s))return candidate[i];
   ++out.counters.interface_unresolved;
   return candidate[0];
  };

  // Which coarse cells are worth walking at sub-lattice resolution: those with a
  // refined cell among their twenty-six neighbours, and themselves.
  const int extra=settings.overlap_plus_faces?1:0;
  std::vector<uint8_t> near(cell_grid,0);
  for(int cz=window_low;cz<=window_high[2];cz++)for(int cy=window_low;cy<=window_high[1];cy++)
  for(int cx=window_low;cx<=window_high[0];cx++){
   if(!marks[cell_index({cx,cy,cz})])continue;
   for(int dz=-1;dz<=1;dz++)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
    const IVec n={cx+dx,cy+dy,cz+dz};
    if(cell_in_range(n))near[cell_index(n)]=1;
   }
  }
  if(refine.global_mark){
   // Check only the outer 1-cell halo outside [window_low, window_high] that can touch [0, cell_counts + extra).
   for(int cz=0;cz<cell_counts[2]+extra;cz++)for(int cy=0;cy<cell_counts[1]+extra;cy++)
   for(int cx=0;cx<cell_counts[0]+extra;cx++){
    const bool edge_halo=(cx==0||cx==cell_counts[0]+extra-1||cy==0||cy==cell_counts[1]+extra-1||cz==0||cz==cell_counts[2]+extra-1);
    if(!edge_halo)continue;
    const IVec c={cx,cy,cz};
    if(near[cell_index(c)])continue;
    for(int dz=-1;dz<=1&&!near[cell_index(c)];dz++)for(int dy=-1;dy<=1&&!near[cell_index(c)];dy++)
    for(int dx=-1;dx<=1&&!near[cell_index(c)];dx++){
     const IVec n={cx+dx,cy+dy,cz+dz};
     if(!cell_in_range(n)&&marked(n))near[cell_index(c)]=1;
    }
   }
  }

  const int offsets[4][2]={{-1,-1},{0,-1},{0,0},{-1,0}};
  for(int cz=0;cz<cell_counts[2]+extra&&!cancelled;cz++)for(int cy=0;cy<cell_counts[1]+extra;cy++)
  for(int cx=0;cx<cell_counts[0]+extra;cx++){
   const IVec owner={cx,cy,cz};
   if(!near[cell_index(owner)])continue;
   if(!marks[cell_index(owner)]){
    // Unmarked coarse cell: fine edges inside it are trilinear interpolants unless
    // a neighbor across the low face (tx==0 / ty==0 / tz==0) is marked. If all 8
    // corners share sign and no low-face neighbor is marked, no edge can cross.
    bool same_sign=true;
    const bool s0=at(owner)<0;
    for(int k=1;k<8&&same_sign;++k){
     if((at({cx+(k&1),cy+((k>>1)&1),cz+((k>>2)&1)})<0)!=s0)same_sign=false;
    }
    if(same_sign){
     bool low_marked=false;
     for(int a=0;a<3&&!low_marked;++a){
      IVec nb=owner;--nb[size_t(a)];
      if(marked(nb))low_marked=true;
     }
     if(!low_marked)continue;
    }
   }
   if(abandoned())break;
   if(over_time())return plain("over_time_budget");
   for(int axis=0;axis<3;axis++){
    const int u=(axis+1)%3,v=(axis+2)%3;
    for(int tz=0;tz<size;tz++)for(int ty=0;ty<size;ty++)for(int tx=0;tx<size;tx++){
     if(abandoned())return plain("cancelled");
     if(over_time())return plain("over_time_budget");
     const IVec f={owner[0]*size+tx,owner[1]*size+ty,owner[2]*size+tz};
     if(f[size_t(axis)]>=cell_counts[size_t(axis)]*size||f[size_t(u)]>cell_counts[size_t(u)]*size||f[size_t(v)]>cell_counts[size_t(v)]*size)continue;
     const bool overlap=f[size_t(u)]==cell_counts[size_t(u)]*size||f[size_t(v)]==cell_counts[size_t(v)]*size;
     if(overlap&&!settings.overlap_plus_faces)continue;
     IVec g=f;++g[size_t(axis)];
     const double va=fine_value(f),vb=fine_value(g);
     if(!std::isfinite(va)||!std::isfinite(vb))return plain("nonfinite_fine_edge");
     if((va<0)==(vb<0))continue;
     uint32_t corners[4];int count=0;bool complete=true;int host=-1;
     int32_t raw_vertex[4]={-1,-1,-1,-1};IVec raw_cell[4];
     for(int i=0;i<4;i++){
      IVec sub_cell=f;
      sub_cell[size_t(u)]+=offsets[i][0];
      sub_cell[size_t(v)]+=offsets[i][1];
      IVec base{},residual{};
      for(int k=0;k<3;k++){
       base[size_t(k)]=detail::floor_div(sub_cell[size_t(k)],size);
       residual[size_t(k)]=sub_cell[size_t(k)]-base[size_t(k)]*size;
      }
      raw_cell[i]=sub_cell;
      IVec local{};local[size_t(u)]=-offsets[i][0];local[size_t(v)]=-offsets[i][1];
      int32_t id=-1;
      const int32_t which=cell_in_range(base)&&marked(base)?sub_of_cell[cell_index(base)]:-1;
      if(which>=0){
       if(host<0)host=i;
       const int32_t fine_id=all_sub_slots[sub[size_t(which)].slot_offset+
        cell_slot_index_of(sub[size_t(which)].slot_dims,residual)+size_t(detail::edge_index(axis,local))];
       if(fine_id>=0)id=int32_t(sub[size_t(which)].vertex_base)+fine_id;
      }else id=coarse_leaf_vertex(base,f,axis,u,v);
      if(id<0){complete=false;break;}
      raw_vertex[i]=id;
      const uint32_t mapped=uint32_t(id);
      if(count==0||corners[count-1]!=mapped)corners[count++]=mapped;
     }
     if(host<0)continue;                           // wholly inside coarse leaves
     if(!complete){++out.counters.fine_polygons_dropped;++out.counters.incomplete_polygons;continue;}
     if(settings.apron_reach>0)for(int i=0;i<4;++i){
      if(uint32_t(raw_vertex[i])<coarse_vertices)continue; // coarse apron already slid
      int outside_axes=0,w=-1;bool high=false;
      for(int k=0;k<3;++k){
       if(raw_cell[i][size_t(k)]<0){++outside_axes;w=k;high=false;}
       else if(raw_cell[i][size_t(k)]>=cell_counts[size_t(k)]*size){++outside_axes;w=k;high=true;}
      }
      if(outside_axes!=1||(w!=u&&w!=v))continue;
      for(int j=0;j<4;++j){
       IVec expected=raw_cell[i];expected[size_t(w)]+=high?-1:1;
       if(i==j||raw_cell[j]!=expected||raw_vertex[j]==raw_vertex[i])continue;
       if(slide_partner[size_t(raw_vertex[i])]<0){
        slide_partner[size_t(raw_vertex[i])]=raw_vertex[j];
        slide_axis[size_t(raw_vertex[i])]=uint8_t(w);slide_high[size_t(raw_vertex[i])]=high?1:0;
       }
      }
     }
     if(count>1&&corners[0]==corners[count-1])--count;
     if(count<3){++out.counters.fine_polygons_dropped;continue;}
     // The Hermite point of this fine edge, from a sub-block beside it: the
     // same data that block's own polygons would carry.
     Point hermite_point;
     {
      IVec sub_cell=f;
      sub_cell[size_t(u)]+=offsets[host][0];
      sub_cell[size_t(v)]+=offsets[host][1];
      IVec base{};
      for(int k=0;k<3;k++)base[size_t(k)]=detail::floor_div(sub_cell[size_t(k)],size);
      const SubBlock& block=sub[size_t(sub_of_cell[cell_index(base)])];
      Mesh shape;shape.lattice_dims={sub_dim,sub_dim,sub_dim};shape.lattice_low=-1;
      const IVec in_block={f[0]-base[0]*size,f[1]-base[1]*size,f[2]-base[2]*size};
      const size_t key=edge_index_of(shape,in_block,axis);
      const int32_t crossing=key<sub_edge_stride
                             ?all_sub_edge_map[block.edge_offset+key]:int32_t(-1);
      if(crossing>=0&&size_t(crossing)<block.crossing_count)
       hermite_point=all_sub_crossings[block.crossing_offset+size_t(crossing)];
      else{
       Vec direction{};direction[size_t(axis)]=va<0?1.:-1.;
       hermite_point.normal=direction;
      }
     }
     if(!(va<0))
      for(int i=0;i<count/2;i++)std::swap(corners[size_t(i)],corners[size_t(count-1-i)]);
     int triangle_indices[2][3];int triangle_count=0;
     if(count==3){
      triangle_indices[0][0]=0;triangle_indices[0][1]=1;triangle_indices[0][2]=2;
      triangle_count=1;
     }else{
      const Vec quad[4]={out.mesh.vertices[corners[0]],out.mesh.vertices[corners[1]],
                         out.mesh.vertices[corners[2]],out.mesh.vertices[corners[3]]};
      triangle_count=detail::split_quad(quad,hermite_point.normal,corners[0]==corners[2],
                                        corners[1]==corners[3],triangle_indices);
      if(triangle_count==0){++out.counters.fine_polygons_dropped;continue;}
     }
     bool has_coarse=false;
     for(int i=0;i<count;i++)if(corners[size_t(i)]<coarse_vertices)has_coarse=true;
     for(int t=0;t<triangle_count;t++){
      Triangle triangle;
      for(int i=0;i<3;i++)triangle.vertices[size_t(i)]=corners[triangle_indices[t][i]];
      if(triangle.vertices[0]==triangle.vertices[1]||
         triangle.vertices[1]==triangle.vertices[2]||
         triangle.vertices[2]==triangle.vertices[0]){
       ++out.counters.fine_polygons_dropped;continue;
      }
      triangle.owner=hermite_point.owner;triangle.boundary=hermite_point.boundary;
      triangle.material=hermite_point.material;triangle.edge_normal=hermite_point.normal;
      for(int i=0;i<3;i++)triangle.edge_minimum[size_t(i)]=int16_t(f[size_t(i)]);
      triangle.edge_axis=uint8_t(axis);
      triangle.edge_level=uint8_t(refine.depth);
      if(overlap)overlap_triangles.push_back(triangle);else out.mesh.triangles.push_back(triangle);
      ++out.counters.fine_triangles;
      if(has_coarse)++out.counters.interface_triangles;
     }
    }
   }
  }
 }
 if(cancelled){
  if(refine.global_mark)return plain("cancelled");
  out.counters.refused="cancelled";out.mesh.ok=false;out.mesh.reason="cancelled";return out;
 }

 if(refine.global_mark&&(out.counters.incomplete_polygons||out.counters.interface_unresolved))
  return plain("incomplete_fine_interface");
 if(settings.apron_reach>0){
  std::vector<Vec> moved=out.mesh.vertices;
  for(size_t i=coarse_vertices;i<slide_partner.size();++i){
   const int32_t partner=slide_partner[i];if(partner<0)continue;
   const size_t w=slide_axis[i];const bool high=slide_high[i]!=0;
   IVec face{0,0,0};face[w]=high?cell_counts[w]:0;
   const double limit=lattice_position(face)[w]+(high?1.:-1.)*settings.apron_reach*settings.spacing;
   const Vec& outer=out.mesh.vertices[i];const Vec& inner=out.mesh.vertices[size_t(partner)];
   if(!(high?outer[w]>limit:outer[w]<limit)||!(high?inner[w]<limit:inner[w]>limit))continue;
   const double t=(limit-inner[w])/(outer[w]-inner[w]);
   if(!(t>0&&t<1))continue;
   moved[i]=hermite::plus(inner,hermite::scale(hermite::minus(outer,inner),t));
   ++out.mesh.counters.apron_vertices_slid;
  }
  out.mesh.vertices.swap(moved);
 }
 out.mesh.counters.overlap_triangles=overlap_triangles.size();
 out.mesh.triangles.insert(out.mesh.triangles.end(),overlap_triangles.begin(),overlap_triangles.end());
 detail::compact_refined(out.mesh, settings.fingerprint);
 out.mesh.reason=out.mesh.triangles.empty()?"empty_surface":"";
 out.counters.microseconds=elapsed_us();
 return out;
}

// Phase 1 of two-phase refinement (e.g. batched GPU Hermite Oracle):
// Computes `out_batch.marks`, pre-evaluates unique from-field sub-lattice points in
// (x, z, y) column order into `out_batch.fine_point_cache`, and gathers every unique
// fine crossing edge across all marked sub-blocks into `out_edges` (deduplicated by
// global fine edge key + axis). Returns false if settings are invalid, over budget,
// non-finite, or cancelled.
template<class T,class Field>
bool gather_refined_fine_edges(const Settings& settings,const RefineSettings& refine,
                               const Lattice<T>& lattice,Field&& field,
                               PrecomputedFineBatch& out_batch,
                               std::vector<FineCrossingEdge>& out_edges){
 out_edges.clear();
 out_batch=PrecomputedFineBatch{};
 if(!refine.enabled||!refine.global_mark)return false;
 if(lattice.data==nullptr||!detail::valid(settings,lattice.dims))return false;
 if(refine.depth<1||refine.depth>4)return false;
 if(settings.apron_low<1||settings.apron_high<1)return false;
 const IVec cell_counts=settings.cells;
 for(int i=0;i<3;i++)if(cell_counts[size_t(i)]<3)return false;
 const int size=1<<refine.depth;
 const double fine_spacing=settings.spacing/double(size);
 if(!(fine_spacing>0)||!std::isfinite(fine_spacing))return false;
 for(int i=0;i<3;i++){
  const int64_t extreme=(settings.origin_cell[size_t(i)]<0?-settings.origin_cell[size_t(i)]
                                                          :settings.origin_cell[size_t(i)])
                        +int64_t(cell_counts[size_t(i)])+2;
  if(extreme>(int64_t(1)<<44)/int64_t(size))return false;
 }

 const int low=-settings.apron_low;
 const IVec dims=lattice.dims;
 const IVec cell_dims={dims[0]-1,dims[1]-1,dims[2]-1};
 const size_t cell_grid=size_t(cell_dims[0])*size_t(cell_dims[1])*size_t(cell_dims[2]);
 auto global_at=[&](const IVec& p)->double{
  const Vec point={double(settings.origin_cell[0]+p[0])*settings.spacing,
                   double(settings.origin_cell[1]+p[1])*settings.spacing,
                   double(settings.origin_cell[2]+p[2])*settings.spacing};
  const double d=contour::detail::probe_density(field,point);
  const double sc=settings.lattice_scale>0?settings.lattice_scale:1.;
  return double(T(d/sc))*sc;
 };
 auto at=[&](const IVec& p)->double{
  for(int i=0;i<3;++i)if(p[size_t(i)]<low||p[size_t(i)]>=low+dims[size_t(i)])return global_at(p);
  const std::ptrdiff_t offset=std::ptrdiff_t(p[0]-low)*lattice.stride[0]
                             +std::ptrdiff_t(p[1]-low)*lattice.stride[1]
                             +std::ptrdiff_t(p[2]-low)*lattice.stride[2];
  return double(lattice.data[offset])*(settings.lattice_scale>0?settings.lattice_scale:1.);
 };
 auto cell_in_range=[&](const IVec& c){
  for(int i=0;i<3;i++)if(c[size_t(i)]<low||c[size_t(i)]>=low+cell_dims[size_t(i)])return false;
  return true;
 };
 auto cell_index=[&](const IVec& c){
  return (size_t(c[2]-low)*size_t(cell_dims[1])+size_t(c[1]-low))*size_t(cell_dims[0])
        +size_t(c[0]-low);
 };
 const int window_low=-1;
 IVec window_high{};
 for(int i=0;i<3;i++)window_high[size_t(i)]=cell_counts[size_t(i)]-1+(settings.overlap_plus_faces?1:0);

 size_t tick=0;bool cancelled=false;
 auto abandoned=[&]()->bool{
  if(cancelled)return true;
  if(!settings.cancel)return false;
  if(++tick<settings.cancel_interval)return false;
  tick=0;
  if(settings.cancel->load(std::memory_order_relaxed))cancelled=true;
  return cancelled;
 };
 auto fine_global=[&](const IVec& f){
  LVec g{};
  for(int i=0;i<3;i++)g[size_t(i)]=settings.origin_cell[size_t(i)]*int64_t(size)+int64_t(f[size_t(i)]);
  return g;
 };
 auto fine_position=[&](const LVec& g){
  Vec p;
  for(int i=0;i<3;i++)p[size_t(i)]=double(g[size_t(i)])*fine_spacing;
  return p;
 };
 auto density=[&](const Vec& p)->double{return contour::detail::probe_density(field,p);};

 std::vector<uint8_t> marks(cell_grid,0);
 size_t cells_marked=0;
 for(int z=window_low;z<=window_high[2];++z)for(int y=window_low;y<=window_high[1];++y)
 for(int x=window_low;x<=window_high[0];++x){
  if(abandoned())return false;
  const IVec c={x,y,z};
  const std::array<int64_t,3> g={settings.origin_cell[0]+x,settings.origin_cell[1]+y,settings.origin_cell[2]+z};
  if(refine.global_mark(refine.global_context,g)){marks[cell_index(c)]=1;++cells_marked;}
 }
 if(cells_marked>refine.max_cells)return false;
 {
  const size_t n=size_t(size+2),c=size_t(size+1),q=size_t(size);
  const size_t edge_slots=3*n*n*n,lookup_slots=12*c*c*c,vertex_slots=size_t(std::max(4u,refine.allocation_vertex_bound))*c*c*c;
  const size_t per_cell=n*n*n*sizeof(double)+lookup_slots*sizeof(int32_t)
      +edge_slots*(sizeof(int32_t)+sizeof(Point))
      +2*vertex_slots*(2*sizeof(Vec)+sizeof(VertexInfo)+sizeof(int32_t)+2)
      +2*6*(q+1)*(q+1)*(q+1)*sizeof(Triangle);
  const size_t estimated_bytes=cell_grid*(2+13*sizeof(int32_t))+2*cells_marked*per_cell;
  if(refine.max_bytes&&estimated_bytes>refine.max_bytes)return false;
 }
 out_batch.marks=std::move(marks);
 out_batch.cells_marked=cells_marked;
 out_batch.has_marks=true;
 if(cells_marked==0)return true;

 auto marked=[&](const IVec& c){
  if(cell_in_range(c))return out_batch.marks[cell_index(c)]!=0;
  return refine.global_mark(refine.global_context,{settings.origin_cell[0]+c[0],settings.origin_cell[1]+c[1],settings.origin_cell[2]+c[2]});
 };
 auto is_all_refined=[&](const IVec& f)->bool{
  IVec base{},residual{};
  for(int i=0;i<3;i++){
   base[size_t(i)]=detail::floor_div(f[size_t(i)],size);
   residual[size_t(i)]=f[size_t(i)]-base[size_t(i)]*size;
  }
  for(int corner=0;corner<8;corner++){
   IVec c=base;bool shares=true;
   for(int i=0;i<3;i++){
    if(!(corner&(1<<i)))continue;
    if(residual[size_t(i)]!=0){shares=false;break;}
    --c[size_t(i)];
   }
   if(!shares)continue;
   if(!marked(c))return false;
  }
  return true;
 };

 // Pre-evaluate unique from-field sub-lattice points in (x, z, y) column order.
 {
  const int f_lo[3]={window_low*size-1,window_low*size-1,window_low*size-1};
  const int f_hi[3]={(window_high[0]+1)*size,(window_high[1]+1)*size,(window_high[2]+1)*size};
  const int f_ext[3]={f_hi[0]-f_lo[0]+1,f_hi[1]-f_lo[1]+1,f_hi[2]-f_lo[2]+1};
  const size_t f_vol=size_t(f_ext[0])*size_t(f_ext[1])*size_t(f_ext[2]);
  const bool use_flat_dedup=(size==2&&f_vol<=1048576);
  std::vector<uint8_t> seen_pt;
  if(use_flat_dedup)seen_pt.assign(f_vol,0);
  std::vector<IVec> field_pts;
  field_pts.reserve(use_flat_dedup?cells_marked*8:cells_marked*64);
  for(int cz=window_low;cz<=window_high[2];cz++)
  for(int cy=window_low;cy<=window_high[1];cy++)
  for(int cx=window_low;cx<=window_high[0];cx++){
   if(!out_batch.marks[cell_index({cx,cy,cz})])continue;
   for(int z=-1;z<=size;z++)for(int y=-1;y<=size;y++)for(int x=-1;x<=size;x++){
    const IVec f={cx*size+x,cy*size+y,cz*size+z};
    if(use_flat_dedup){
     const size_t fi=(size_t(f[2]-f_lo[2])*size_t(f_ext[1])+size_t(f[1]-f_lo[1]))*size_t(f_ext[0])+size_t(f[0]-f_lo[0]);
     if(seen_pt[fi])continue;
     seen_pt[fi]=1;
    }
    if(is_all_refined(f))field_pts.push_back(f);
   }
  }
  if(!field_pts.empty()){
   std::sort(field_pts.begin(),field_pts.end(),[](const IVec& a,const IVec& b){
    if(a[0]!=b[0])return a[0]<b[0];
    if(a[2]!=b[2])return a[2]<b[2];
    return a[1]<b[1];
   });
   if(!use_flat_dedup)field_pts.erase(std::unique(field_pts.begin(),field_pts.end()),field_pts.end());
   out_batch.fine_point_cache.init(field_pts.size());
   for(const IVec& f:field_pts){
    if(abandoned())return false;
    const double v=density(fine_position(fine_global(f)));
    if(!std::isfinite(v))return false;
    out_batch.fine_point_cache.insert(f[0],f[1],f[2],v);
   }
  }
  out_batch.has_point_cache=true;
 }

 auto trilinear=[&](const IVec& base,const Vec& t)->double{
  double result=0;
  for(int corner=0;corner<8;corner++){
   const double weight=((corner&1)?t[0]:1-t[0])*((corner&2)?t[1]:1-t[1])
                      *((corner&4)?t[2]:1-t[2]);
   if(weight==0)continue;
   result+=weight*at({base[0]+(corner&1),base[1]+((corner>>1)&1),base[2]+((corner>>2)&1)});
  }
  return result;
 };
 auto blended=[&](const IVec& f)->double{
  double cached_val=0.0;
  if(out_batch.fine_point_cache.find(f[0],f[1],f[2],cached_val))return cached_val;
  IVec base{},residual{};
  for(int i=0;i<3;i++){
   base[size_t(i)]=detail::floor_div(f[size_t(i)],size);
   residual[size_t(i)]=f[size_t(i)]-base[size_t(i)]*size;
  }
  if(is_all_refined(f))return density(fine_position(fine_global(f)));
  Vec t{};
  for(int i=0;i<3;i++)t[size_t(i)]=double(residual[size_t(i)])/double(size);
  return trilinear(base,t);
 };

 // Deduplicate fine crossing edges by global (LVec, axis) key across overlapping sub-blocks.
 struct SeenEdgeSet {
  struct Slot { LVec key{}; int axis=0; uint8_t used=0; };
  std::vector<Slot> table;
  size_t mask=0,count=0;
  void init(size_t est){
   size_t cap=256;while(cap<est*2+16)cap<<=1;
   table.assign(cap,Slot{});mask=cap-1;count=0;
  }
  void grow(){
   const size_t new_cap=table.empty()?256:table.size()*2;
   std::vector<Slot> old=std::move(table);
   table.assign(new_cap,Slot{});mask=new_cap-1;count=0;
   for(const auto& s:old){
    if(!s.used)continue;
    size_t idx=size_t(FineEdgeCache::hash_edge(s.key,s.axis))&mask;
    while(table[idx].used)idx=(idx+1)&mask;
    table[idx]=s;++count;
   }
  }
  bool insert(const LVec& k,int axis){
   if(table.empty()||count*2+2>=table.size())grow();
   size_t idx=size_t(FineEdgeCache::hash_edge(k,axis))&mask;
   while(table[idx].used){
    if(table[idx].axis==axis&&table[idx].key==k)return false;
    idx=(idx+1)&mask;
   }
   table[idx]={k,axis,1};++count;return true;
  }
 };
 SeenEdgeSet seen_edges;
 seen_edges.init(cells_marked*12+64);
 out_edges.reserve(cells_marked*12);

 const int sub_dim=size+2;
 const size_t sub_points=size_t(sub_dim)*size_t(sub_dim)*size_t(sub_dim);
 const size_t strides[3]={1,size_t(sub_dim),size_t(sub_dim)*size_t(sub_dim)};
 std::vector<double> vals(sub_points);
 std::vector<uint8_t> neg(sub_points);

 for(int cz=window_low;cz<=window_high[2];++cz)
 for(int cy=window_low;cy<=window_high[1];++cy)
 for(int cx=window_low;cx<=window_high[0];++cx){
  if(!out_batch.marks[cell_index({cx,cy,cz})])continue;
  if(abandoned())return false;
  size_t idx=0;
  for(int z=-1;z<=size;++z)for(int y=-1;y<=size;++y)for(int x=-1;x<=size;++x,++idx){
   const double v=blended({cx*size+x,cy*size+y,cz*size+z});
   if(!std::isfinite(v))return false;
   vals[idx]=v;
   neg[idx]=v<0.?1:0;
  }
  for(int axis=0;axis<3;++axis){
   const size_t stride=strides[axis];
   size_t i=0;
   for(int z=0;z<sub_dim;++z)for(int y=0;y<sub_dim;++y)for(int x=0;x<sub_dim;++x,++i){
    const int along=axis==0?x:(axis==1?y:z);
    if(along>=sub_dim-1)continue;
    if(neg[i]==neg[i+stride])continue;
    const IVec f={cx*size+(x-1),cy*size+(y-1),cz*size+(z-1)};
    const LVec key=fine_global(f);
    if(!seen_edges.insert(key,axis))continue;
    LVec key1=key;++key1[size_t(axis)];
    out_edges.push_back(FineCrossingEdge{key,axis,fine_position(key),fine_position(key1),vals[i],vals[i+stride]});
   }
  }
 }
 return true;
}

// Phase 1 of two-stage GPU refinement: computes `out_batch.marks`, collects unique
// `is_all_refined` sub-corner coordinates `out_gpu_points` (with ZERO CPU `field.density()`
// calls outside optional `point_in_void` regions), and gathers unique candidate fine edges
// into `out_candidate_edges` referencing Pass 1 point indices or coarse trilinear SDFs.
template<class T,class Field>
bool gather_refined_fine_inputs(const Settings& settings,const RefineSettings& refine,
                                const Lattice<T>& lattice,Field&& field,
                                PrecomputedFineBatch& out_batch,
                                std::vector<IVec>& out_gpu_points,
                                std::vector<std::pair<IVec,double>>& out_cpu_void_points,
                                std::vector<PrecomputedCandidateEdge>& out_candidate_edges,
                                void* void_ctx=nullptr,
                                int (*point_void_mode)(void*,double,double,double)=nullptr){
 out_gpu_points.clear();
 out_cpu_void_points.clear();
 out_candidate_edges.clear();
 out_batch=PrecomputedFineBatch{};
 if(!refine.enabled||!refine.global_mark)return false;
 if(lattice.data==nullptr||!detail::valid(settings,lattice.dims))return false;
 if(refine.depth<1||refine.depth>4)return false;
 if(settings.apron_low<1||settings.apron_high<1)return false;
 const IVec cell_counts=settings.cells;
 for(int i=0;i<3;i++)if(cell_counts[size_t(i)]<3)return false;
 const int size=1<<refine.depth;
 const double fine_spacing=settings.spacing/double(size);
 if(!(fine_spacing>0)||!std::isfinite(fine_spacing))return false;
 for(int i=0;i<3;i++){
  const int64_t extreme=(settings.origin_cell[size_t(i)]<0?-settings.origin_cell[size_t(i)]
                                                          :settings.origin_cell[size_t(i)])
                        +int64_t(cell_counts[size_t(i)])+2;
  if(extreme>(int64_t(1)<<44)/int64_t(size))return false;
 }

 const int low=-settings.apron_low;
 const IVec dims=lattice.dims;
 const IVec cell_dims={dims[0]-1,dims[1]-1,dims[2]-1};
 const size_t cell_grid=size_t(cell_dims[0])*size_t(cell_dims[1])*size_t(cell_dims[2]);
 auto global_at=[&](const IVec& p)->double{
  const Vec point={double(settings.origin_cell[0]+p[0])*settings.spacing,
                   double(settings.origin_cell[1]+p[1])*settings.spacing,
                   double(settings.origin_cell[2]+p[2])*settings.spacing};
  const double d=contour::detail::probe_density(field,point);
  const double sc=settings.lattice_scale>0?settings.lattice_scale:1.;
  return double(T(d/sc))*sc;
 };
 auto at=[&](const IVec& p)->double{
  for(int i=0;i<3;++i)if(p[size_t(i)]<low||p[size_t(i)]>=low+dims[size_t(i)])return global_at(p);
  const std::ptrdiff_t offset=std::ptrdiff_t(p[0]-low)*lattice.stride[0]
                             +std::ptrdiff_t(p[1]-low)*lattice.stride[1]
                             +std::ptrdiff_t(p[2]-low)*lattice.stride[2];
  return double(lattice.data[offset])*(settings.lattice_scale>0?settings.lattice_scale:1.);
 };
 auto cell_in_range=[&](const IVec& c){
  for(int i=0;i<3;i++)if(c[size_t(i)]<low||c[size_t(i)]>=low+cell_dims[size_t(i)])return false;
  return true;
 };
 auto cell_index=[&](const IVec& c){
  return (size_t(c[2]-low)*size_t(cell_dims[1])+size_t(c[1]-low))*size_t(cell_dims[0])
        +size_t(c[0]-low);
 };
 const int window_low=-1;
 IVec window_high{};
 for(int i=0;i<3;i++)window_high[size_t(i)]=cell_counts[size_t(i)]-1+(settings.overlap_plus_faces?1:0);

 size_t tick=0;bool cancelled=false;
 auto abandoned=[&]()->bool{
  if(cancelled)return true;
  if(!settings.cancel)return false;
  if(++tick<settings.cancel_interval)return false;
  tick=0;
  if(settings.cancel->load(std::memory_order_relaxed))cancelled=true;
  return cancelled;
 };
 auto fine_global=[&](const IVec& f){
  LVec g{};
  for(int i=0;i<3;i++)g[size_t(i)]=settings.origin_cell[size_t(i)]*int64_t(size)+int64_t(f[size_t(i)]);
  return g;
 };
 auto fine_position=[&](const LVec& g){
  Vec p;
  for(int i=0;i<3;i++)p[size_t(i)]=double(g[size_t(i)])*fine_spacing;
  return p;
 };
 auto density=[&](const Vec& p)->double{return contour::detail::probe_density(field,p);};

 std::vector<uint8_t> marks(cell_grid,0);
 size_t cells_marked=0;
 for(int z=window_low;z<=window_high[2];++z)for(int y=window_low;y<=window_high[1];++y)
 for(int x=window_low;x<=window_high[0];++x){
  if(abandoned())return false;
  const IVec c={x,y,z};
  const std::array<int64_t,3> g={settings.origin_cell[0]+x,settings.origin_cell[1]+y,settings.origin_cell[2]+z};
  if(refine.global_mark(refine.global_context,g)){marks[cell_index(c)]=1;++cells_marked;}
 }
 if(cells_marked>refine.max_cells)return false;
 {
  const size_t n=size_t(size+2),c=size_t(size+1),q=size_t(size);
  const size_t edge_slots=3*n*n*n,lookup_slots=12*c*c*c,vertex_slots=size_t(std::max(4u,refine.allocation_vertex_bound))*c*c*c;
  const size_t per_cell=n*n*n*sizeof(double)+lookup_slots*sizeof(int32_t)
      +edge_slots*(sizeof(int32_t)+sizeof(Point))
      +2*vertex_slots*(2*sizeof(Vec)+sizeof(VertexInfo)+sizeof(int32_t)+2)
      +2*6*(q+1)*(q+1)*(q+1)*sizeof(Triangle);
  const size_t estimated_bytes=cell_grid*(2+13*sizeof(int32_t))+2*cells_marked*per_cell;
  if(refine.max_bytes&&estimated_bytes>refine.max_bytes)return false;
 }
 out_batch.marks=std::move(marks);
 out_batch.cells_marked=cells_marked;
 out_batch.has_marks=true;
 if(cells_marked==0){
  out_batch.has_point_cache=true;
  out_batch.has_edge_cache=true;
  return true;
 }

 auto marked=[&](const IVec& c){
  if(cell_in_range(c))return out_batch.marks[cell_index(c)]!=0;
  return refine.global_mark(refine.global_context,{settings.origin_cell[0]+c[0],settings.origin_cell[1]+c[1],settings.origin_cell[2]+c[2]});
 };
 auto is_all_refined=[&](const IVec& f)->bool{
  IVec base{},residual{};
  for(int i=0;i<3;i++){
   base[size_t(i)]=detail::floor_div(f[size_t(i)],size);
   residual[size_t(i)]=f[size_t(i)]-base[size_t(i)]*size;
  }
  for(int corner=0;corner<8;corner++){
   IVec c=base;bool shares=true;
   for(int i=0;i<3;i++){
    if(!(corner&(1<<i)))continue;
    if(residual[size_t(i)]!=0){shares=false;break;}
    --c[size_t(i)];
   }
   if(!shares)continue;
   if(!marked(c))return false;
  }
  return true;
 };

 const int f_lo[3]={window_low*size-1,window_low*size-1,window_low*size-1};
 const int f_hi[3]={(window_high[0]+1)*size,(window_high[1]+1)*size,(window_high[2]+1)*size};
 const int f_ext[3]={f_hi[0]-f_lo[0]+1,f_hi[1]-f_lo[1]+1,f_hi[2]-f_lo[2]+1};
 const size_t f_vol=size_t(f_ext[0])*size_t(f_ext[1])*size_t(f_ext[2]);
 const bool use_flat_dedup=(size==2&&f_vol<=1048576);
 std::vector<uint8_t> seen_pt;
 std::vector<int32_t> flat_gpu_idx;
 if(use_flat_dedup){
  seen_pt.assign(f_vol,0);
  flat_gpu_idx.assign(f_vol,-1);
 }
 auto flat_index=[&](const IVec& f)->size_t{
  return (size_t(f[2]-f_lo[2])*size_t(f_ext[1])+size_t(f[1]-f_lo[1]))*size_t(f_ext[0])+size_t(f[0]-f_lo[0]);
 };

 auto trilinear_in_lattice=[&](const IVec& f)->bool{
  for(int i=0;i<3;i++){
   const int b=detail::floor_div(f[size_t(i)],size);
   const int r=f[size_t(i)]-b*size;
   if(b<low||(r==0?b>=low+dims[size_t(i)]:b+1>=low+dims[size_t(i)]))return false;
  }
  return true;
 };

 std::vector<IVec> field_pts;
 field_pts.reserve(use_flat_dedup?cells_marked*8:cells_marked*64);
 for(int cz=window_low;cz<=window_high[2];cz++)
 for(int cy=window_low;cy<=window_high[1];cy++)
 for(int cx=window_low;cx<=window_high[0];cx++){
  if(!out_batch.marks[cell_index({cx,cy,cz})])continue;
  for(int z=-1;z<=size;z++)for(int y=-1;y<=size;y++)for(int x=-1;x<=size;x++){
   const IVec f={cx*size+x,cy*size+y,cz*size+z};
   if(use_flat_dedup){
    const size_t fi=flat_index(f);
    if(seen_pt[fi])continue;
    seen_pt[fi]=1;
   }
   if(is_all_refined(f)||!trilinear_in_lattice(f))field_pts.push_back(f);
  }
 }

 // Fallback map when flat dedup isn't used (e.g., depth != 1).
 struct PtIdxCache {
  struct Slot { std::array<int32_t,3> key{}; int32_t gpu_idx=-1; double fixed_val=0.0; uint8_t used=0; };
  std::vector<Slot> table;
  size_t mask=0;
  void init(size_t count){size_t cap=64;while(cap<count*2)cap<<=1;table.assign(cap,Slot{});mask=cap-1;}
  void insert(int32_t x,int32_t y,int32_t z,int32_t gpu_idx,double fixed_val){
   size_t idx=size_t(FinePointCache::hash_key(x,y,z))&mask;
   while(table[idx].used){
    if(table[idx].key[0]==x&&table[idx].key[1]==y&&table[idx].key[2]==z){table[idx].gpu_idx=gpu_idx;table[idx].fixed_val=fixed_val;return;}
    idx=(idx+1)&mask;
   }
   table[idx]={{x,y,z},gpu_idx,fixed_val,1};
  }
  bool find(int32_t x,int32_t y,int32_t z,int32_t& out_idx,double& out_val)const{
   if(table.empty())return false;
   size_t idx=size_t(FinePointCache::hash_key(x,y,z))&mask;
   while(table[idx].used){
    if(table[idx].key[0]==x&&table[idx].key[1]==y&&table[idx].key[2]==z){out_idx=table[idx].gpu_idx;out_val=table[idx].fixed_val;return true;}
    idx=(idx+1)&mask;
   }
   return false;
  }
 };
 PtIdxCache pt_idx_cache;
 FinePointCache cpu_void_cache;
 if(!field_pts.empty()){
  std::sort(field_pts.begin(),field_pts.end(),[](const IVec& a,const IVec& b){
   if(a[0]!=b[0])return a[0]<b[0];
   if(a[2]!=b[2])return a[2]<b[2];
   return a[1]<b[1];
  });
  if(!use_flat_dedup){
   field_pts.erase(std::unique(field_pts.begin(),field_pts.end()),field_pts.end());
   pt_idx_cache.init(field_pts.size());
  }
  out_gpu_points.reserve(field_pts.size());
  if(point_void_mode)cpu_void_cache.init(256);
  for(const IVec& f:field_pts){
   if(abandoned())return false;
   if(point_void_mode){
    const Vec pos=fine_position(fine_global(f));
    const int vmode=point_void_mode(void_ctx,pos[0],pos[1],pos[2]);
    if(vmode==1){
     const double v=density(pos);
     if(!std::isfinite(v))return false;
     out_cpu_void_points.emplace_back(f,v);
     if(use_flat_dedup)cpu_void_cache.insert(f[0],f[1],f[2],v);
     else pt_idx_cache.insert(f[0],f[1],f[2],-1,v);
     continue;
    }else if(vmode==2){
     // Cave void carved in coarse lattice (not in CPU HybridCapture): fall back locally to trilinear.
     continue;
    }
   }
   const int32_t gpu_i=int32_t(out_gpu_points.size());
   out_gpu_points.push_back(f);
   if(use_flat_dedup)flat_gpu_idx[flat_index(f)]=gpu_i;
   else pt_idx_cache.insert(f[0],f[1],f[2],gpu_i,0.0);
  }
 }

 auto trilinear=[&](const IVec& base,const Vec& t)->double{
  double result=0;
  for(int corner=0;corner<8;corner++){
   const double weight=((corner&1)?t[0]:1-t[0])*((corner&2)?t[1]:1-t[1])
                      *((corner&4)?t[2]:1-t[2]);
   if(weight==0)continue;
   result+=weight*at({base[0]+(corner&1),base[1]+((corner>>1)&1),base[2]+((corner>>2)&1)});
  }
  return result;
 };
 auto resolve_endpoint=[&](const IVec& f,int32_t& out_gpu_idx,double& out_fixed_val,bool& out_is_void)->bool{
  if(use_flat_dedup){
   const size_t fi=flat_index(f);
   const int32_t gi=flat_gpu_idx[fi];
   if(gi>=0){out_gpu_idx=gi;out_fixed_val=0.0;out_is_void=false;return true;}
   if(point_void_mode&&cpu_void_cache.find(f[0],f[1],f[2],out_fixed_val)){
    out_gpu_idx=-1;out_is_void=true;return true;
   }
  }else{
   if(pt_idx_cache.find(f[0],f[1],f[2],out_gpu_idx,out_fixed_val)){
    out_is_void=(out_gpu_idx<0);return true;
   }
  }
  out_gpu_idx=-1;
  out_is_void=false;
  if(point_void_mode){
   const Vec pos=fine_position(fine_global(f));
   if(point_void_mode(void_ctx,pos[0],pos[1],pos[2])!=0){
    out_is_void=true;
   }
  }
  IVec base{},residual{};
  for(int i=0;i<3;i++){
   base[size_t(i)]=detail::floor_div(f[size_t(i)],size);
   residual[size_t(i)]=f[size_t(i)]-base[size_t(i)]*size;
  }
  Vec t{};
  for(int i=0;i<3;i++)t[size_t(i)]=double(residual[size_t(i)])/double(size);
  out_fixed_val=trilinear(base,t);
  return std::isfinite(out_fixed_val);
 };

 struct SeenEdgeSet {
  struct Slot { LVec key{}; int axis=0; uint8_t used=0; };
  std::vector<Slot> table;
  size_t mask=0,count=0;
  void init(size_t est){
   size_t cap=256;while(cap<est*2+16)cap<<=1;
   table.assign(cap,Slot{});mask=cap-1;count=0;
  }
  void grow(){
   const size_t new_cap=table.empty()?256:table.size()*2;
   std::vector<Slot> old=std::move(table);
   table.assign(new_cap,Slot{});mask=new_cap-1;count=0;
   for(const auto& s:old){
    if(!s.used)continue;
    size_t idx=size_t(FineEdgeCache::hash_edge(s.key,s.axis))&mask;
    while(table[idx].used)idx=(idx+1)&mask;
    table[idx]=s;++count;
   }
  }
  bool insert(const LVec& k,int axis){
   if(table.empty()||count*2+2>=table.size())grow();
   size_t idx=size_t(FineEdgeCache::hash_edge(k,axis))&mask;
   while(table[idx].used){
    if(table[idx].axis==axis&&table[idx].key==k)return false;
    idx=(idx+1)&mask;
   }
   table[idx]={k,axis,1};++count;return true;
  }
 };
 SeenEdgeSet seen_edges;
 seen_edges.init(cells_marked*18+64);
 out_candidate_edges.reserve(cells_marked*18);

 const int sub_dim=size+2;
 const size_t sub_points=size_t(sub_dim)*size_t(sub_dim)*size_t(sub_dim);
 const size_t strides[3]={1,size_t(sub_dim),size_t(sub_dim)*size_t(sub_dim)};
 std::vector<int32_t> sub_idx(sub_points);
 std::vector<double> sub_fixed(sub_points);
 std::vector<uint8_t> sub_void(sub_points);

 for(int cz=window_low;cz<=window_high[2];++cz)
 for(int cy=window_low;cy<=window_high[1];++cy)
 for(int cx=window_low;cx<=window_high[0];++cx){
  if(!out_batch.marks[cell_index({cx,cy,cz})])continue;
  if(abandoned())return false;
  size_t idx=0;
  for(int z=-1;z<=size;++z)for(int y=-1;y<=size;++y)for(int x=-1;x<=size;++x,++idx){
   bool is_v=false;
   if(!resolve_endpoint({cx*size+x,cy*size+y,cz*size+z},sub_idx[idx],sub_fixed[idx],is_v))return false;
   sub_void[idx]=is_v?1:0;
  }
  for(int axis=0;axis<3;++axis){
   const size_t stride=strides[axis];
   size_t i=0;
   for(int z=0;z<sub_dim;++z)for(int y=0;y<sub_dim;++y)for(int x=0;x<sub_dim;++x,++i){
    const int along=axis==0?x:(axis==1?y:z);
    if(along>=sub_dim-1)continue;
    const int32_t idx0=sub_idx[i],idx1=sub_idx[i+stride];
    const double d0=sub_fixed[i],d1=sub_fixed[i+stride];
    if(idx0<0&&idx1<0&&(d0<0.)==(d1<0.))continue;
    const IVec f={cx*size+(x-1),cy*size+(y-1),cz*size+(z-1)};
    const LVec key=fine_global(f);
    if(!seen_edges.insert(key,axis))continue;
    LVec key1=key;++key1[size_t(axis)];
    uint32_t flags=0;
    if(sub_void[i])flags|=1u;
    if(sub_void[i+stride])flags|=2u;
    out_candidate_edges.push_back(PrecomputedCandidateEdge{key,axis,fine_position(key),fine_position(key1),d0,d1,idx0,idx1,flags});
   }
  }
 }
 return true;
}

} // namespace yomi::dual
