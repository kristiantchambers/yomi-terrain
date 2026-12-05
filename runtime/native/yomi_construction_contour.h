#pragma once
#include "yomi_hermite.h"
#include <atomic>
#include <map>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <cstring>

namespace yomi::contour {
using hermite::Vec;
using IVec=std::array<int,3>;

// A boundary the caller has already meshed with another algorithm and will not
// let this kernel move.
//
// Dual contouring places its vertex INSIDE a cell; a marching-cubes-family
// mesher (Transvoxel, in the Yomi runtime) places its vertex ON a lattice edge.
// The two boundaries are duals of each other, so they interleave: they are
// never the same points, and a host that matches them by proximity is choosing
// a pairing, not proving a seam. That is why a patch whose correspondence was
// exact by construction still measured 0.768 m of separation at one-metre
// voxels, and why every real seam was refused.
//
// With `faces` set, the patch's open boundary on those faces is emitted ON the
// frozen interface instead: one vertex per crossing lattice edge of the face,
// at the position the host supplies through `vertex`, bit-exact. The boundary
// ring is then the host's own primal polyline, segment for segment, so the
// composed mesh is watertight by construction rather than by tolerance. The
// dual layer inside is completed to that ring with a band of triangles; nothing
// the kernel decides about the interior is given up.
//
// `vertex` is a plain function pointer plus a context so this header keeps its
// no-allocation, no-exceptions, no-RTTI contract and stays usable from a host
// that compiles it inside another engine's translation unit.
struct Frozen {
 // Which of the six patch faces carry a prescribed boundary, bit `axis*2+side`
 // (side 0 = the minimum plane, 1 = the maximum). Zero keeps the historical
 // dual boundary on every face.
 uint8_t faces=0;
 // Resolve the boundary vertex on the lattice edge running from `origin` along
 // `axis`. `origin` lies on a frozen face plane and the edge is known to cross.
 // Returning false refuses the patch (`missing_frozen_vertex`) rather than
 // letting the kernel invent a position the host's mesh does not have.
 bool (*vertex)(void* context,const IVec& origin,int axis,Vec& position)=nullptr;
 void* context=nullptr;
 // Refuse unless EVERY open-boundary vertex is one of the prescribed ones.
 // Only meaningful with all six faces frozen; it is the property a host needs
 // to publish a patch without re-checking the seam itself.
 bool require_complete=false;
 // How far a prescribed vertex may sit off the lattice edge it is declared to
 // lie on, as a fraction of the spacing. Host shell positions come through a
 // float buffer, so this is a conversion bound, not a licence to move a vertex.
 double tolerance=1e-3;
};

struct Settings {
 Vec minimum{};
 int cells=16;
 double spacing=.0625,intersection_error=.00005,plane_error=.0001;
 size_t max_samples=2000000;
 bool adaptive=false;
 // Bounded and cancellable. A host meshing one block of a live world must be
 // able to abandon a patch whose revision was superseded without waiting for
 // the sample budget to drain; the flag is polled every `cancel_interval`
 // field evaluations and once per finest cell, and the refusal is `cancelled`.
 const std::atomic<bool>* cancel=nullptr;
 size_t cancel_interval=4096;
 // Refuse from the grid signs alone when the budget provably cannot cover the
 // Hermite pass. See `detail::scan`: the quarter-edge taps cost three
 // evaluations for EVERY lattice edge, crossing or not, so a patch that will
 // exhaust `max_samples` is far cheaper to refuse before that pass than during
 // it. Clear it only to reproduce the old drain-the-budget behaviour.
 bool project_budget=true;
 // QEF singular-value floor (see hermite::solve). 1e-10 is the architectural
 // behaviour this kernel has always had; about 0.1 is for natural rock.
 double qef_truncation=1e-10;
 // A boundary the caller owns. See `Frozen`.
 Frozen frozen;
};
struct Triangle { std::array<uint32_t,3> vertices{};uint64_t owner=0,boundary=0;int material=-1; };

enum class Failure : uint8_t {
 None=0, InvalidSettings, SampleBudget, InvalidField, UnresolvedEdgeCrossings,
 InvalidIntersection, AmbiguousFinestFace, InvalidFaceCrossings, InvalidQef,
 MissingIncidentContour, PinchedAdaptiveFace, InvalidTriangleIndex,
 DegenerateTriangle, NonmanifoldTopology, Other,
 // Appended after `Other` on purpose: hosts bucket the typed failure by its
 // numeric value, so the existing values must not move underneath them. The
 // frozen-boundary failures are appended after `Cancelled` for the same reason.
 Cancelled, MissingFrozenVertex, InvalidFrozenVertex, UnorientableFrozenFace,
 UnfrozenShellVertex
};
inline Failure failure_from_reason(const std::string& reason){
 if(reason.empty()||reason=="empty_surface"||reason=="open_boundary_requires_shell"||reason=="qualified_closed_topology")return Failure::None;
 if(reason=="cancelled")return Failure::Cancelled;
 if(reason=="missing_frozen_vertex")return Failure::MissingFrozenVertex;
 if(reason=="invalid_frozen_vertex")return Failure::InvalidFrozenVertex;
 if(reason=="unorientable_frozen_face")return Failure::UnorientableFrozenFace;
 if(reason=="unfrozen_shell_vertex")return Failure::UnfrozenShellVertex;
 if(reason=="invalid_settings")return Failure::InvalidSettings;
 if(reason=="sample_budget")return Failure::SampleBudget;
 if(reason=="invalid_field")return Failure::InvalidField;
 if(reason=="unresolved_edge_crossings")return Failure::UnresolvedEdgeCrossings;
 if(reason=="invalid_intersection")return Failure::InvalidIntersection;
 if(reason=="ambiguous_finest_face")return Failure::AmbiguousFinestFace;
 if(reason=="invalid_face_crossings")return Failure::InvalidFaceCrossings;
 if(reason=="invalid_qef")return Failure::InvalidQef;
 if(reason=="missing_incident_contour")return Failure::MissingIncidentContour;
 if(reason=="pinched_adaptive_face")return Failure::PinchedAdaptiveFace;
 if(reason=="invalid_triangle_index")return Failure::InvalidTriangleIndex;
 if(reason=="degenerate_triangle")return Failure::DegenerateTriangle;
 if(reason=="nonmanifold_topology")return Failure::NonmanifoldTopology;
 return Failure::Other;
}

struct BoundaryEdge {
 uint32_t a=0,b=0;
 uint64_t owner=0,boundary=0;
 int material=-1;
 // Which of the six patch faces this open edge lies on, as bit `axis*2+side`.
 // An edge running along a patch edge or corner belongs to two or three faces;
 // an edge the ring cannot place cleanly belongs to none. A host matching a
 // patch to a frozen shell matches face by face, so this saves it re-deriving
 // the ring from coordinates it would have to trust anyway.
 uint8_t faces=0;
};
inline bool on_face(const BoundaryEdge& edge,int axis,int side){return ((edge.faces>>(axis*2+side))&1u)!=0;}

struct Patch {
 bool ok=false;
 std::string reason;
 std::vector<Vec> vertices;
 std::vector<Triangle> triangles;
 // Deterministic open shell in ascending undirected edge order. A production
 // host matches these exact contour vertices/segments against its frozen shell
 // before publishing an open patch.
 std::vector<BoundaryEdge> shell;
 // Closed boundary loops as vertex ids, without repeating the first vertex at
 // the end. Loops and their starting/orientation choices are deterministic:
 // smallest unused vertex first, then smallest available neighbour.
 std::vector<std::vector<uint32_t>> shell_loops;
 size_t samples=0,hermite_edges=0,qef_vertices=0,adaptive_attempts=0,collapsed_cells=0;
 // The subset of `samples` that asked the field for a full Hermite sample
 // (normal, owner, boundary, material) rather than a density sign. A host whose
 // full sample costs several field evaluations reads the ratio directly.
 size_t hermite_samples=0;
 size_t boundary_edges=0,nonmanifold_edges=0,nonmanifold_vertices=0;
 // Prescribed boundary, when `Settings::frozen` is in use: vertices taken
 // bit-exact from the host, triangles emitted to reach them, and how many of
 // the open-boundary vertices ended up being prescribed ones.
 size_t frozen_vertices=0,frozen_triangles=0,frozen_shell_vertices=0;
 // Read from the grid signs before any Hermite work, so a host sees the shape
 // of the refusal (how much topology is ambiguous, how much the patch would
 // have cost) even when the patch is refused immediately.
 size_t crossing_edges=0,ambiguous_faces=0,projected_samples=0;
 IVec unresolved_edge{},ambiguous_face{};
 int unresolved_axis=-1,unresolved_crossings=0,ambiguous_axis=-1;
 uint64_t fingerprint=1469598103934665603ull;
 Failure failure() const {return failure_from_reason(reason);}
};

// What one grid-sign pass already knows, without a single Hermite refinement.
// `projected_samples` is a strict LOWER bound on the field evaluations `build`
// would spend: the whole grid, three quarter-edge taps per lattice edge, and at
// least three evaluations per crossing edge for its bracketed intersection.
struct Scan {
 size_t crossing_edges=0,ambiguous_faces=0,axis_edges=0,projected_samples=0;
 IVec ambiguous_face{};
 int ambiguous_axis=-1;
};
// What a caller may learn about a candidate patch for the cost of the grid
// alone — one evaluation per lattice point, no bisection, no QEF, no topology.
struct Survey {
 bool ok=false;
 std::string reason;
 size_t samples=0;
 Scan scan;
 Failure failure() const {return failure_from_reason(reason);}
};
namespace detail {
inline IVec corner(int i){return {i&1,(i>>1)&1,(i>>2)&1};}
inline IVec add(IVec a,const IVec& b){for(int i=0;i<3;i++)a[i]+=b[i];return a;}
inline int edge_axis(int edge){return edge/4;}
inline IVec edge_corner(int edge){IVec p{};const int axis=edge_axis(edge);p[(axis+1)%3]=edge&1;p[(axis+2)%3]=(edge>>1)&1;return p;}
inline int edge_index(int axis,const IVec& p){return axis*4+p[(axis+1)%3]+2*p[(axis+2)%3];}
inline int root(std::vector<int>& links,int i){while(links[i]!=i){links[i]=links[links[i]];i=links[i];}return i;}
inline Vec cross(const Vec& a,const Vec& b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
struct Cell {std::array<int,12> vertices;Cell(){vertices.fill(-1);}};

// One shared admission test, so a survey and a build never disagree about
// which settings this extractor accepts.
inline bool valid(const Settings& settings){
 const int n=settings.cells;
 if(n<2||n>64||(n&(n-1))||!hermite::finite(settings.minimum)||!std::isfinite(settings.spacing)||
    settings.spacing<.001||settings.spacing>1||!(settings.intersection_error>0)||
    settings.intersection_error>settings.spacing*.05||
    !(settings.plane_error>0)||!std::isfinite(settings.plane_error))return false;
 if(settings.frozen.faces){
  if(settings.frozen.faces>0x3Fu||!settings.frozen.vertex)return false;
  if(!(settings.frozen.tolerance>0)||!(settings.frozen.tolerance<=.5))return false;
 }
 // "Every open-boundary vertex is the host's" is only a statement a caller can
 // make when the host owns every face of the patch.
 if(settings.frozen.require_complete&&settings.frozen.faces!=0x3Fu)return false;
 return true;
}
inline bool frozen_face(const Settings& settings,int axis,int side){
 return ((settings.frozen.faces>>(axis*2+side))&1u)!=0;
}

// Which end of its own lattice edge a prescribed crossing sits on: 0 for
// `origin`, 1 for `origin + axis`, -1 for anywhere in between.
//
// A surface that passes exactly through a lattice corner puts a crossing on
// EVERY lattice edge that ends there, and each of those crossings interpolates
// onto the corner itself. Each is computed as `that edge's own corner +
// t*spacing`, so the SAME point comes back with different last bits depending
// on which edge asked: on the z face of the terrain fixture the corner
// (-5, 0, -8) arrives as (-5, -1.1102230246251565e-16, -8) from the y edge
// below it and as (-4.9999999999999991, 0, -8) from the x edge beside it, nine
// ulps apart. Welding by exact bits cannot see that those are one point, so the
// band triangle joining them has no area and `qualify` discards the whole
// patch. Surfaces planed to a datum put this everywhere -- caprock levelled to
// one height, a built floor at integer metres -- so it is a property of the
// world, not of one fixture.
//
// The remedy is to name the CORNER instead of the bits, which is a statement
// about the lattice and costs no tolerance between patch and host: every
// crossing that lands on a corner shares that corner's single vertex, and the
// band triangle across it then meets the zero-length-segment case `extract`
// already skips. Welding rather than skipping is what keeps the ring closed:
// dropping the triangle alone would leave its two ends with one boundary edge
// each, which is a hole, not a repair.
//
// The bound is relative to the corner's own magnitude because a lattice ten
// million metres from the origin has ulps ten million times coarser than one at
// it, and it is thousands of ulps wide: a crossing a bisection placed on purpose
// cannot land that close to a corner without being it (`intersection_error` is
// bounded below by nothing, but no host asks for a spacing anywhere near
// 1e-12 of a metre).
inline int lattice_end(const Settings& settings,const IVec& origin,int axis,const Vec& supplied){
 const double low=settings.minimum[size_t(axis)]+origin[size_t(axis)]*settings.spacing;
 const double high=low+settings.spacing;
 const double span=1e-12*std::max(settings.spacing,std::max(std::abs(low),std::abs(high)));
 if(std::abs(supplied[size_t(axis)]-low)<=span)return 0;
 if(std::abs(supplied[size_t(axis)]-high)<=span)return 1;
 return -1;
}

// The cheap half of a caller's field. A host that can answer a density sign for
// much less than a full Hermite sample exposes `density(const Vec&)`; everything
// that only needs a sign then costs that instead. Detected with C++17 traits
// because this header is compiled at C++17 by every one of its hosts.
template<class F,class=void> struct has_density_probe : std::false_type {};
template<class F> struct has_density_probe<F,
 std::void_t<decltype(double(std::declval<F&>().density(std::declval<const hermite::Vec&>())))>> : std::true_type {};
template<class F> inline double probe_density(F& field,const hermite::Vec& p,std::true_type){return field.density(p);}
template<class F> inline double probe_density(F& field,const hermite::Vec& p,std::false_type){return field(p).density;}
template<class F> inline double probe_density(F& field,const hermite::Vec& p){
 return probe_density(field,p,has_density_probe<F>{});
}

// Everything the grid signs already decide. Integer work only: no field is
// touched, so this is the cheap half of a refusal.
inline Scan scan(int n,const std::vector<double>& grid){
 Scan out;
 auto index=[n](const IVec& p){return size_t((p[2]*(n+1)+p[1])*(n+1)+p[0]);};
 auto crossing=[&](const IVec& p,int axis){IVec q=p;++q[axis];return (grid[index(p)]<0)!=(grid[index(q)]<0);};
 out.axis_edges=size_t(3)*size_t(n)*size_t(n+1)*size_t(n+1);
 for(int axis=0;axis<3;axis++)for(int z=0;z<=n;z++)for(int y=0;y<=n;y++)for(int x=0;x<=n;x++){
  const IVec p={x,y,z};if(p[axis]==n)continue;
  if(crossing(p,axis))++out.crossing_edges;
 }
 // Four crossings on one finest face leave the connection inside the cell
 // ambiguous; `build` refuses such a patch rather than guessing. Enumerated
 // over unique lattice faces, so a shared interior face counts once.
 for(int axis=0;axis<3;axis++){
  const int u=(axis+1)%3,v=(axis+2)%3;IVec p{};
  for(p[axis]=0;p[axis]<=n;++p[axis])for(p[v]=0;p[v]<n;++p[v])for(p[u]=0;p[u]<n;++p[u]){
   IVec next_u=p;++next_u[u];IVec next_v=p;++next_v[v];
   const int crossings=int(crossing(p,u))+int(crossing(next_v,u))+int(crossing(p,v))+int(crossing(next_u,v));
   if(crossings!=4)continue;
   if(!out.ambiguous_faces){out.ambiguous_face=p;out.ambiguous_axis=axis;}
   ++out.ambiguous_faces;
  }
 }
 out.projected_samples=size_t(n+1)*size_t(n+1)*size_t(n+1)+3*out.axis_edges+3*out.crossing_edges;
 return out;
}

// Qualify the actual emitted simplicial surface, not just its cell cases.
// Interior links must be cycles; boundary links must be paths. This catches
// bow-tie vertices that an edge-incidence-only check would accept.
inline bool qualify(Patch& out){
 struct EdgeUse {
  int count=0,winding=0;
  uint64_t owner=0,boundary=0;
  int material=-1;
  bool domain=false;
 };
 std::map<std::pair<uint32_t,uint32_t>,EdgeUse> edges;
 out.shell.clear();
 out.shell_loops.clear();
 out.boundary_edges=0;
 out.nonmanifold_edges=0;
 out.nonmanifold_vertices=0;
 std::vector<std::vector<std::pair<uint32_t,uint32_t>>> links(out.vertices.size());
 for(const auto& triangle:out.triangles){
  const auto& v=triangle.vertices;
  if(v[0]>=out.vertices.size()||v[1]>=out.vertices.size()||v[2]>=out.vertices.size()) {out.reason="invalid_triangle_index";return false;}
  if(v[0]==v[1]||v[1]==v[2]||v[2]==v[0]){out.reason="degenerate_triangle";return false;}
  const Vec area=cross(hermite::minus(out.vertices[v[1]],out.vertices[v[0]]),hermite::minus(out.vertices[v[2]],out.vertices[v[0]]));
  if(hermite::dot(area,area)<1e-24){out.reason="degenerate_triangle";return false;}
  for(int i=0;i<3;i++){
   const uint32_t a=v[i],b=v[(i+1)%3];auto& edge=edges[std::minmax(a,b)];
   ++edge.count;edge.winding+=a<b?1:-1;
   if(!edge.domain){edge.owner=triangle.owner;edge.boundary=triangle.boundary;edge.material=triangle.material;edge.domain=true;}
   links[a].push_back({v[(i+1)%3],v[(i+2)%3]});
  }
 }
 std::vector<int> boundary(out.vertices.size());
 for(const auto& item:edges){
  if(item.second.count==1){
   ++out.boundary_edges;++boundary[item.first.first];++boundary[item.first.second];
   out.shell.push_back({item.first.first,item.first.second,item.second.owner,item.second.boundary,item.second.material});
  }
  else if(item.second.count!=2||item.second.winding!=0)++out.nonmanifold_edges;
 }
 for(size_t vertex=0;vertex<links.size();vertex++){
  if(links[vertex].empty())continue;
  std::map<uint32_t,std::vector<uint32_t>> graph;
  for(auto edge:links[vertex]){graph[edge.first].push_back(edge.second);graph[edge.second].push_back(edge.first);}
  size_t ends=0;bool valid=boundary[vertex]==0||boundary[vertex]==2;
  for(const auto& item:graph){ends+=item.second.size()==1;valid=valid&&(item.second.size()==1||item.second.size()==2);}
  valid=valid&&(boundary[vertex]==0?ends==0:ends==2);
  std::set<uint32_t> seen;std::vector<uint32_t> pending={graph.begin()->first};
  while(!pending.empty()){auto v=pending.back();pending.pop_back();if(!seen.insert(v).second)continue;for(auto next:graph[v])pending.push_back(next);}
  if(!valid||seen.size()!=graph.size())++out.nonmanifold_vertices;
 }
 if(out.nonmanifold_edges||out.nonmanifold_vertices){out.reason="nonmanifold_topology";return false;}

 // A qualified 2-manifold patch has degree two at every boundary vertex, so
 // its open shell decomposes into disjoint cycles. Emit those cycles in stable
 // order for host-side shell matching.
 if(!out.shell.empty()){
  std::map<uint32_t,std::vector<uint32_t>> adjacency;
  for(const auto& edge:out.shell){adjacency[edge.a].push_back(edge.b);adjacency[edge.b].push_back(edge.a);}
  for(auto& item:adjacency)std::sort(item.second.begin(),item.second.end());
  std::set<std::pair<uint32_t,uint32_t>> used;
  auto edge_key=[](uint32_t a,uint32_t b){return std::pair<uint32_t,uint32_t>{std::min(a,b),std::max(a,b)};};
  for(const auto& start_item:adjacency){
   const uint32_t start=start_item.first;
   bool has_unused=false;
   for(uint32_t next:start_item.second)if(!used.count(edge_key(start,next))){has_unused=true;break;}
   if(!has_unused)continue;
   std::vector<uint32_t> loop;
   uint32_t previous=~uint32_t(0),current=start;
   for(size_t guard=0;guard<=out.shell.size();++guard){
    loop.push_back(current);
    uint32_t chosen=~uint32_t(0);
    for(uint32_t next:adjacency[current]){
     if(next==previous&&adjacency[current].size()>1)continue;
     if(!used.count(edge_key(current,next))){chosen=next;break;}
    }
    if(chosen==~uint32_t(0)){
     // The only remaining edge may be the closing edge back to the previous
     // ordering choice.
     for(uint32_t next:adjacency[current])if(!used.count(edge_key(current,next))){chosen=next;break;}
    }
    if(chosen==~uint32_t(0)){out.reason="nonmanifold_topology";return false;}
    used.insert(edge_key(current,chosen));
    previous=current;current=chosen;
    if(current==start)break;
   }
   if(current!=start||loop.size()<3){out.reason="nonmanifold_topology";return false;}
   out.shell_loops.push_back(std::move(loop));
  }
  if(used.size()!=out.shell.size()){out.reason="nonmanifold_topology";return false;}
 }
 return true;
}
} // namespace detail

// The cheap refusal path. One evaluation per lattice point answers whether a
// candidate patch is worth a full extraction at all: an ambiguous finest face
// and an unaffordable Hermite pass are both visible here, at roughly a
// thousandth of the cost of finding them inside `build`. A host running this
// per candidate block spends the grid instead of the whole budget on the
// patches it is going to refuse anyway.
template<class Field>
Survey survey(const Settings& settings,Field&& field){
 Survey out;const int n=settings.cells;
 if(!detail::valid(settings)){out.reason="invalid_settings";return out;}
 const size_t points=size_t(n+1)*size_t(n+1)*size_t(n+1);
 if(points>settings.max_samples){out.reason="sample_budget";return out;}
 std::vector<double> grid(points);
 size_t poll=0;
 for(int z=0;z<=n;z++)for(int y=0;y<=n;y++)for(int x=0;x<=n;x++){
  if(settings.cancel&&poll++>=settings.cancel_interval){
   poll=0;if(settings.cancel->load(std::memory_order_relaxed)){out.reason="cancelled";return out;}
  }
  Vec point;for(int i=0;i<3;i++)point[i]=settings.minimum[i]+(i==0?x:i==1?y:z)*settings.spacing;
  // Sign-only by construction, so it never asks for a Hermite sample.
  const double density=detail::probe_density(field,point);++out.samples;
  if(!std::isfinite(density)){out.reason="invalid_field";return out;}
  grid[size_t((z*(n+1)+y)*(n+1)+x)]=density;
 }
 out.scan=detail::scan(n,grid);
 if(settings.project_budget&&out.scan.projected_samples>settings.max_samples){out.reason="sample_budget";return out;}
 if(out.scan.ambiguous_faces){out.reason="ambiguous_finest_face";return out;}
 out.ok=true;
 if(!out.scan.crossing_edges)out.reason="empty_surface";
 return out;
}

// Bounded contour extraction from one immutable caller-captured field. Integer
// lattice addresses own shared samples and intersections. Separate contour
// components in a finest cell get separate QEF vertices. Ambiguous faces and
// unresolved multiple edge crossings at the refinement floor fail explicitly.
//
// Adaptive collapse is deliberately conservative: it is permitted only where
// every represented sample/intersection certifies the SAME plane and domain.
// Corners, curvature, material boundaries and complex topology retain their
// finest cells. It does not infer empty cells from an uncertified SDF distance.
//
// Open patches expose their boundary count, the boundary edges themselves and
// the loops those edges close into. The runtime must retain its old product
// until a caller matches those boundaries to the frozen Transvoxel shell; this
// extractor alone does not qualify a terrain/transition seam.
//
// Work is bounded three ways and every one of them is a typed refusal, never a
// truncated mesh: `max_samples` caps the field evaluations, `project_budget`
// refuses from the grid signs when that cap provably cannot be met, and
// `cancel` abandons a patch the host has stopped wanting. A caller that cannot
// afford even the grid should run `survey` first — it is roughly a tenth of an
// extraction, and it refuses ambiguous faces and unaffordable patches without
// touching the Hermite pass at all.
//
// A refused patch publishes no geometry at all. Several refusals — a degenerate
// triangle, a nonmanifold link, an ambiguous face found mid-extraction — are
// only reachable after some vertices or triangles exist; handing those back
// would be handing a host a partial mesh with an `ok` of false on it, which is
// exactly the product this kernel exists to refuse. The counters and the
// located reason survive; the geometry does not.
namespace detail {
template<class Field>
Patch extract(const Settings& settings,Field&& field){
 Patch out;const int n=settings.cells;
 if(!detail::valid(settings)){out.reason="invalid_settings";return out;}
 bool exhausted=false,invalid=false,cancelled=false;
 size_t poll=0;
 // One polled flag covers both halves of the work: the field evaluations,
 // which dominate a dense patch, and the cell/triangle passes, which dominate
 // a sparse one. Neither can outlive the host's interest in this patch.
 auto abandoned=[&]{
  if(!settings.cancel||cancelled)return cancelled;
  if(settings.cancel->load(std::memory_order_relaxed))cancelled=true;
  return cancelled;
 };
 auto evaluate=[&](const Vec& p){
  if(settings.cancel&&poll++>=settings.cancel_interval){poll=0;abandoned();}
  if(cancelled||out.samples>=settings.max_samples){
   if(!cancelled)exhausted=true;
   std::decay_t<decltype(field(p))> sample{};sample.density=std::numeric_limits<double>::quiet_NaN();return sample;}
  auto sample=field(p);++out.samples;++out.hermite_samples;
  invalid=invalid||!std::isfinite(sample.density);
  return sample;
 };
 // Everything that only needs a sign goes through here: the grid, the
 // quarter-edge taps and the bisection. Against a field that answers a density
 // for less than a full Hermite sample this is the whole cost of a patch bar
 // one evaluation per crossing edge.
 auto evaluate_density=[&](const Vec& p)->double{
  if(settings.cancel&&poll++>=settings.cancel_interval){poll=0;abandoned();}
  if(cancelled||out.samples>=settings.max_samples){
   if(!cancelled)exhausted=true;
   return std::numeric_limits<double>::quiet_NaN();}
  const double density=detail::probe_density(field,p);++out.samples;
  invalid=invalid||!std::isfinite(density);
  return density;
 };
 auto interrupted=[&](const char* fallback){
  return cancelled?"cancelled":exhausted?"sample_budget":fallback;
 };
 auto position=[&](const IVec& p){Vec point;for(int i=0;i<3;i++)point[i]=settings.minimum[i]+p[i]*settings.spacing;return point;};
 auto grid_index=[&](const IVec& p){return (p[2]*(n+1)+p[1])*(n+1)+p[0];};
 auto cell_index=[&](const IVec& p){return (p[2]*n+p[1])*n+p[0];};
 auto edge_key=[&](const IVec& p,int axis){return grid_index(p)*3+axis;};
 std::vector<double> grid(size_t(n+1)*(n+1)*(n+1));
 for(int z=0;z<=n;z++)for(int y=0;y<=n;y++)for(int x=0;x<=n;x++){
  const IVec p={x,y,z};grid[grid_index(p)]=evaluate_density(position(p));
  if(cancelled||exhausted||invalid){out.reason=interrupted("invalid_field");return out;}
 }
 // Everything the signs alone decide, recorded before the Hermite pass so a
 // refusal carries its own diagnosis. The taps below cost three evaluations
 // per lattice edge whether or not that edge crosses, so a budget that cannot
 // cover them is refused here rather than after spending it.
 const auto scanned=detail::scan(n,grid);
 out.crossing_edges=scanned.crossing_edges;out.ambiguous_faces=scanned.ambiguous_faces;
 out.projected_samples=scanned.projected_samples;
 out.ambiguous_face=scanned.ambiguous_face;out.ambiguous_axis=scanned.ambiguous_axis;
 if(settings.project_budget&&scanned.projected_samples>settings.max_samples){out.reason="sample_budget";return out;}
 auto negative=[&](const IVec& p){return grid[grid_index(p)]<0;};
 std::map<int,hermite::Point> intersections;
 for(int axis=0;axis<3;axis++)for(int z=0;z<=n;z++)for(int y=0;y<=n;y++)for(int x=0;x<=n;x++){
  IVec a={x,y,z},b=a;if(a[axis]==n)continue;++b[axis];
  const Vec p=position(a),q=position(b);bool prior=negative(a);int crossings=0;
  // Quarter-edge checks catch represented thin parts without pretending that
  // endpoint signs certify a single crossing. Smaller unresolved topology
  // remains outside the sampling guarantee of this bounded refinement floor.
  for(int tap=1;tap<=4;tap++){
   const bool next=tap==4?negative(b):evaluate_density(hermite::plus(p,hermite::scale(hermite::minus(q,p),tap*.25)))<0;
   crossings+=next!=prior;prior=next;
  }
  if(cancelled||exhausted||invalid){out.reason=interrupted("invalid_field");return out;}
  if(crossings>1){out.reason="unresolved_edge_crossings";out.unresolved_edge=a;out.unresolved_axis=axis;out.unresolved_crossings=crossings;return out;}
  if(negative(a)==negative(b))continue;
  const auto edge=hermite::intersection_probed(p,q,evaluate,evaluate_density,settings.intersection_error);
  if(!edge.ok||cancelled||exhausted||invalid){out.reason=interrupted("invalid_intersection");return out;}
  intersections.emplace(edge_key(a,axis),edge.point);++out.hermite_edges;
 }
 std::vector<detail::Cell> cells(size_t(n)*n*n);
 std::vector<int> remap;
 for(int z=0;z<n;z++)for(int y=0;y<n;y++)for(int x=0;x<n;x++){
  if(abandoned()){out.reason="cancelled";return out;}
  const IVec origin={x,y,z};auto& cell=cells[cell_index(origin)];
  std::vector<int> components(12);std::array<const hermite::Point*,12> points{};
  for(int edge=0;edge<12;edge++){
   components[edge]=edge;auto found=intersections.find(edge_key(detail::add(origin,detail::edge_corner(edge)),detail::edge_axis(edge)));
   if(found!=intersections.end())points[edge]=&found->second;
  }
  for(int axis=0;axis<3;axis++)for(int side=0;side<2;side++){
   std::vector<int> face;
   for(int edge=0;edge<12;edge++)if(detail::edge_axis(edge)!=axis&&detail::edge_corner(edge)[axis]==side&&points[edge])face.push_back(edge);
   if(face.size()==4){
    // Name the face that refused, on the same lattice the scan above uses.
    out.reason="ambiguous_finest_face";out.ambiguous_face=origin;out.ambiguous_face[axis]+=side;out.ambiguous_axis=axis;return out;
   }
   if(face.size()==2)components[detail::root(components,face[0])]=detail::root(components,face[1]);
   else if(!face.empty()){out.reason="invalid_face_crossings";return out;}
  }
  std::map<int,std::vector<hermite::Point>> sets;
  for(int edge=0;edge<12;edge++)if(points[edge])sets[detail::root(components,edge)].push_back(*points[edge]);
  for(const auto& set:sets){
   const auto vertex=hermite::vertex(set.second,position(origin),position(detail::add(origin,{1,1,1})),settings.qef_truncation);
   if(!vertex.ok){out.reason="invalid_qef";return out;}
   const int id=int(out.vertices.size());out.vertices.push_back(vertex.position);remap.push_back(id);++out.qef_vertices;
   for(int edge=0;edge<12;edge++)if(points[edge]&&detail::root(components,edge)==set.first)cell.vertices[edge]=id;
  }
 }
 if(settings.adaptive)for(int size=2;size<=n;size*=2)for(int z=0;z<n;z+=size)for(int y=0;y<n;y+=size)for(int x=0;x<n;x+=size){
  const IVec low={x,y,z},high={x+size,y+size,z+size};
  // Freeze the outer finest-cell ring for later Transvoxel boundary matching.
  if(x==0||y==0||z==0||high[0]==n||high[1]==n||high[2]==n)continue;
  if(abandoned()){out.reason="cancelled";return out;}
  std::set<int> children,edge_ids;
  for(int iz=z;iz<high[2];iz++)for(int iy=y;iy<high[1];iy++)for(int ix=x;ix<high[0];ix++){
   IVec cell={ix,iy,iz};for(int e=0;e<12;e++)if(cells[cell_index(cell)].vertices[e]>=0){
    children.insert(detail::root(remap,cells[cell_index(cell)].vertices[e]));edge_ids.insert(edge_key(detail::add(cell,detail::edge_corner(e)),detail::edge_axis(e)));
   }
  }
  if(children.size()<2||edge_ids.empty())continue;
  ++out.adaptive_attempts;
  const auto& plane=intersections.at(*edge_ids.begin());bool planar=true;
  for(int key:edge_ids){const auto& point=intersections.at(key);
   if(point.owner!=plane.owner||point.boundary!=plane.boundary||point.material!=plane.material||hermite::dot(point.normal,plane.normal)<1-1e-10||
      std::abs(hermite::dot(plane.normal,hermite::minus(point.position,plane.position)))>settings.plane_error){planar=false;break;}
  }
  if(!planar)continue;
  // A plane is a topological certificate only if all retained grid signs also
  // agree. A cavity/handle or second sheet cannot disappear through collapse.
  for(int iz=z;iz<=high[2]&&planar;iz++)for(int iy=y;iy<=high[1]&&planar;iy++)for(int ix=x;ix<=high[0];ix++){
   const IVec p={ix,iy,iz};const double distance=hermite::dot(plane.normal,hermite::minus(position(p),plane.position));
   if(std::abs(distance)>settings.intersection_error*2&&negative(p)!=(distance<0)){planar=false;break;}
  }
  if(!planar)continue;
  // Deterministic plane projection of the parent centre; retain the bounded
  // QEF interface for cells where the plane reaches a face near a corner.
  std::vector<hermite::Point> constraints;
  for(int e=0;e<12;e++){
   IVec a=detail::edge_corner(e);for(int i=0;i<3;i++)a[i]=low[i]+a[i]*size;
   IVec b=a;b[detail::edge_axis(e)]+=size;
   if(negative(a)==negative(b))continue;
   const auto edge=hermite::intersection_probed(position(a),position(b),evaluate,evaluate_density,settings.intersection_error);
   if(!edge.ok){planar=false;break;}constraints.push_back(edge.point);
  }
  if(cancelled||exhausted){out.reason=interrupted("invalid_field");return out;}
  if(!planar||constraints.empty())continue;
  const auto vertex=hermite::vertex(constraints,position(low),position(high),settings.qef_truncation);if(!vertex.ok)continue;
  const int id=int(out.vertices.size());out.vertices.push_back(vertex.position);remap.push_back(id);++out.qef_vertices;
  for(int child:children)remap[child]=id;
  ++out.collapsed_cells;
 }
 // Prescribed boundary, step one: one host vertex per crossing lattice edge of
 // every frozen face, taken bit-exact and only validated against the edge it is
 // declared to lie on. A corner edge lies on two faces and is resolved once.
 //
 // The crossing edges are gathered by lattice-edge key first and resolved in
 // ascending key order, so that when several crossings weld onto one vertex it
 // is the lattice, not the order the six faces happen to be walked in, that
 // decides which of them supplies it. `fixtures::frozen_interface` keys its own
 // weld the same way, which is what lets the two sides agree vertex for vertex
 // without either measuring a distance to the other.
 const uint8_t frozen_faces=settings.frozen.faces;
 std::map<int,int> frozen_ids;
 std::map<std::array<uint64_t,3>,int> frozen_points;
 // Lattice corner -> the one vertex every crossing that lands on it shares.
 // See `detail::lattice_end` for why a corner needs its own weld.
 std::map<int,int> frozen_corners;
 if(frozen_faces){
  const double slack=settings.spacing*settings.frozen.tolerance;
  std::map<int,std::pair<IVec,int>> wanted;
  for(int face_axis=0;face_axis<3;face_axis++)for(int side=0;side<2;side++){
   if(!detail::frozen_face(settings,face_axis,side))continue;
   for(int w=0;w<3;w++){
    if(w==face_axis)continue;
    const int other=3-face_axis-w;
    IVec p{};p[face_axis]=side?n:0;
    for(p[other]=0;p[other]<=n;++p[other])for(p[w]=0;p[w]<n;++p[w]){
     IVec q=p;++q[w];
     if(negative(p)==negative(q))continue;
     wanted.emplace(edge_key(p,w),std::pair<IVec,int>{p,w});
    }
   }
  }
  for(const auto& item:wanted){
   const int key=item.first;const IVec& p=item.second.first;const int w=item.second.second;
   if(abandoned()){out.reason="cancelled";return out;}
   Vec supplied{};
   if(!settings.frozen.vertex(settings.frozen.context,p,w,supplied)){
    out.reason="missing_frozen_vertex";out.unresolved_edge=p;out.unresolved_axis=w;return out;}
   bool placed=hermite::finite(supplied);
   for(int i=0;i<3&&placed;i++){
    const double low=settings.minimum[size_t(i)]+p[size_t(i)]*settings.spacing;
    const double high=i==w?low+settings.spacing:low;
    if(supplied[size_t(i)]<low-slack||supplied[size_t(i)]>high+slack)placed=false;
   }
   if(!placed){out.reason="invalid_frozen_vertex";out.unresolved_edge=p;out.unresolved_axis=w;return out;}
   // Two welds, in this order. A crossing that lands ON a lattice corner is
   // that corner, however its last bits came out, and shares the corner's
   // vertex (`detail::lattice_end`). A crossing anywhere else still welds by
   // exact position: a sample sitting exactly on the isosurface puts the
   // vertices of both lattice edges meeting at it on that lattice point, and a
   // host with vertex reuse presents ONE vertex there rather than two
   // coincident ones with a crack between them.
   int corner=-1;
   {
    const int end=detail::lattice_end(settings,p,w,supplied);
    if(end>=0){IVec at=p;at[size_t(w)]+=end;corner=grid_index(at);}
   }
   int id=-1;
   if(corner>=0){const auto shared=frozen_corners.find(corner);if(shared!=frozen_corners.end())id=shared->second;}
   if(id<0){
    std::array<uint64_t,3> bits{};
    for(int i=0;i<3;i++)std::memcpy(&bits[size_t(i)],&supplied[size_t(i)],sizeof(uint64_t));
    const auto welded=frozen_points.find(bits);
    if(welded!=frozen_points.end())id=welded->second;
    else{
     id=int(out.vertices.size());out.vertices.push_back(supplied);remap.push_back(id);
     frozen_points.emplace(bits,id);++out.frozen_vertices;
    }
   }
   if(corner>=0)frozen_corners.emplace(corner,id);
   frozen_ids.emplace(key,id);
  }
 }
 std::set<std::vector<uint32_t>> emitted;
 for(int axis=0;axis<3;axis++)for(int z=0;z<=n;z++)for(int y=0;y<=n;y++)for(int x=0;x<=n;x++){
  IVec a={x,y,z};const int u=(axis+1)%3,v=(axis+2)%3;
  if(a[axis]>=n)continue;
  // A dual cell outside the lattice is either the end of the patch -- skip, as
  // this loop always did -- or, on a frozen face, the prescribed vertex of this
  // very edge: the edge lies in that face's plane, so the quad degenerates onto
  // the host's boundary instead of being dropped.
  bool bounded=true;int substitute=-1;
  for(int i=0;i<2&&bounded;i++){
   const int w=i?v:u;
   for(int side=0;side<2;side++){
    if(a[w]!=(side?n:0))continue;
    if(!detail::frozen_face(settings,w,side)){bounded=false;break;}
    const auto placed=frozen_ids.find(edge_key(a,axis));
    if(placed==frozen_ids.end()){
     if(intersections.count(edge_key(a,axis))){out.reason="missing_frozen_vertex";out.unresolved_edge=a;out.unresolved_axis=axis;return out;}
     bounded=false;break;
    }
    substitute=placed->second;
   }
  }
  if(!bounded)continue;
  auto found=intersections.find(edge_key(a,axis));if(found==intersections.end())continue;
  if(abandoned()){out.reason="cancelled";return out;}
  std::vector<uint32_t> polygon;
  const int offsets[4][2]={{-1,-1},{0,-1},{0,0},{-1,0}};
  for(auto offset:offsets){IVec cell=a;cell[u]+=offset[0];cell[v]+=offset[1];IVec local{};local[u]=-offset[0];local[v]=-offset[1];
   uint32_t mapped;
   if(cell[u]<0||cell[u]>=n||cell[v]<0||cell[v]>=n){
    if(substitute<0){out.reason="missing_frozen_vertex";out.unresolved_edge=a;out.unresolved_axis=axis;return out;}
    mapped=uint32_t(substitute);
   }else{
    const int id=cells[cell_index(cell)].vertices[detail::edge_index(axis,local)];
    if(id<0){out.reason="missing_incident_contour";return out;}
    mapped=uint32_t(detail::root(remap,id));
   }
   if(polygon.empty()||polygon.back()!=mapped)polygon.push_back(mapped);
  }
  if(polygon.size()>1&&polygon.front()==polygon.back())polygon.pop_back();if(polygon.size()<3)continue;
  if(!negative(a))std::reverse(polygon.begin(),polygon.end());
  auto key=polygon;std::sort(key.begin(),key.end());if(!emitted.insert(key).second)continue;
  if(std::unique(key.begin(),key.end())!=key.end()){out.reason="pinched_adaptive_face";return out;}
  for(size_t i=1;i+1<polygon.size();i++)out.triangles.push_back({{polygon[0],polygon[i],polygon[i+1]},found->second.owner,found->second.boundary,found->second.material});
  if(substitute>=0)++out.frozen_triangles;
 }
 // Prescribed boundary, step two: close the band between the dual layer and the
 // host's ring. Each boundary cell whose outer face carries a crossing pair
 // contributes one triangle from its own contour vertex to the two prescribed
 // vertices; the open edge of that triangle IS the host's segment across that
 // face, which is what makes the composed mesh watertight rather than merely
 // close. Orientation is taken from the grid signs -- the solid side of the
 // face -- never from a neighbour's winding, so it stays a pure function of the
 // captured field and the cell's coordinates.
 if(frozen_faces)for(int face_axis=0;face_axis<3;face_axis++)for(int side=0;side<2;side++){
  if(!detail::frozen_face(settings,face_axis,side))continue;
  const int u=(face_axis+1)%3,v=(face_axis+2)%3;
  const int plane=side?n:0;
  IVec origin{};origin[face_axis]=side?n-1:0;
  for(origin[v]=0;origin[v]<n;++origin[v])for(origin[u]=0;origin[u]<n;++origin[u]){
   if(abandoned()){out.reason="cancelled";return out;}
   IVec ends[2];int end_axis[2]={-1,-1};int crossings=0;
   for(int i=0;i<2;i++){
    const int w=i?v:u,t=i?u:v;
    for(int offset=0;offset<2;offset++){
     IVec p=origin;p[face_axis]=plane;p[t]+=offset;
     IVec q=p;++q[w];
     if(negative(p)==negative(q))continue;
     if(crossings<2){ends[crossings]=p;end_axis[crossings]=w;}
     ++crossings;
    }
   }
   if(!crossings)continue;
   // Four crossings on one lattice face is the ambiguity `scan` already
   // refused; an odd count cannot happen around a four-cycle.
   if(crossings!=2){out.reason="invalid_face_crossings";return out;}
   uint32_t prescribed[2];uint32_t centre=0;int domain_key=0;
   for(int i=0;i<2;i++){
    const int key=edge_key(ends[i],end_axis[i]);
    const auto placed=frozen_ids.find(key);
    if(placed==frozen_ids.end()){out.reason="missing_frozen_vertex";out.unresolved_edge=ends[i];out.unresolved_axis=end_axis[i];return out;}
    prescribed[i]=uint32_t(placed->second);
    IVec local=ends[i];for(int c=0;c<3;c++)local[size_t(c)]-=origin[size_t(c)];
    const int id=cells[cell_index(origin)].vertices[detail::edge_index(end_axis[i],local)];
    if(id<0){out.reason="missing_incident_contour";return out;}
    const uint32_t mapped=uint32_t(detail::root(remap,id));
    // Both crossings of one lattice face are unioned into a single contour
    // component by the face pass above, so a disagreement here is a broken
    // invariant, not a legitimate two-component boundary cell.
    if(i&&mapped!=centre){out.reason="invalid_face_crossings";return out;}
    centre=mapped;
    if(!i||key<domain_key)domain_key=key;
   }
   const auto domain=intersections.find(domain_key);
   if(domain==intersections.end()){out.reason="missing_incident_contour";return out;}
   int solid[3]={0,0,0};
   for(int du=0;du<2;du++)for(int dv=0;dv<2;dv++){
    IVec p=origin;p[face_axis]=plane;p[u]+=du;p[v]+=dv;
    if(!negative(p))continue;
    solid[u]+=2*du-1;solid[v]+=2*dv-1;
   }
   // A zero-length segment: both crossings of this face resolved onto the same
   // welded host vertex, so the host's own polyline has nothing to close here
   // and neither does the band.
   if(prescribed[0]==prescribed[1])continue;
   const Vec& first=out.vertices[prescribed[0]];const Vec& second=out.vertices[prescribed[1]];
   const double mu=second[size_t(u)]-first[size_t(u)],mv=second[size_t(v)]-first[size_t(v)];
   // cross(outward, second-first) must point away from the solid corners, which
   // is the same convention the dual quads are wound with.
   const double orientation=(side?1.:-1.)*(-mv*double(solid[u])+mu*double(solid[v]));
   if(!(orientation>0)&&!(orientation<0)){
    out.reason="unorientable_frozen_face";out.ambiguous_face=origin;out.ambiguous_axis=face_axis;return out;}
   const uint32_t from=orientation>0?prescribed[0]:prescribed[1];
   const uint32_t to=orientation>0?prescribed[1]:prescribed[0];
   if(from==to||from==centre||to==centre){out.reason="degenerate_triangle";return out;}
   out.triangles.push_back({{from,centre,to},domain->second.owner,domain->second.boundary,domain->second.material});
   ++out.frozen_triangles;
  }
 }
 // Drop unused descendants after collapse. All later consumers use exactly
 // this qualified surface for render and collision.
 std::map<uint32_t,uint32_t> used;std::vector<Vec> compact;
 for(auto& triangle:out.triangles)for(auto& index:triangle.vertices){if(index>=out.vertices.size()){out.reason="invalid_triangle_index";return out;}auto found=used.find(index);if(found==used.end()){uint32_t next=uint32_t(compact.size());compact.push_back(out.vertices[index]);found=used.emplace(index,next).first;}index=found->second;}
 out.vertices=std::move(compact);
 std::set<uint32_t> prescribed_vertices;
 for(const auto& item:frozen_ids){
  const auto placed=used.find(uint32_t(item.second));
  if(placed!=used.end())prescribed_vertices.insert(placed->second);
 }
 if(!qualify(out))return out;
 {
  std::set<uint32_t> boundary_vertices;
  for(const auto& edge:out.shell){boundary_vertices.insert(edge.a);boundary_vertices.insert(edge.b);}
  for(uint32_t index:boundary_vertices)if(prescribed_vertices.count(index))++out.frozen_shell_vertices;
  if(settings.frozen.require_complete&&out.frozen_shell_vertices!=boundary_vertices.size()){
   out.reason="unfrozen_shell_vertex";return out;}
 }
 // Place every open edge on the frozen ring. `qualify` works on triangles
 // alone and has no lattice, so the classification belongs here, where the
 // patch bounds are known.
 for(auto& edge:out.shell){
  edge.faces=0;
  for(int axis=0;axis<3;axis++)for(int side=0;side<2;side++){
   const double plane=settings.minimum[size_t(axis)]+(side?double(n):0.)*settings.spacing;
   bool both=true;
   for(uint32_t index:{edge.a,edge.b})
    both=both&&std::abs(out.vertices[index][size_t(axis)]-plane)<=settings.spacing*(1+1e-9);
   if(both)edge.faces|=uint8_t(1u<<(axis*2+side));
  }
 }
 auto hash=[&](uint64_t value){for(int byte=0;byte<8;byte++){out.fingerprint^=uint8_t(value>>(byte*8));out.fingerprint*=1099511628211ull;}};
 for(const auto& vertex:out.vertices)for(double value:vertex){uint64_t bits;std::memcpy(&bits,&value,sizeof(bits));hash(bits);}
 for(const auto& triangle:out.triangles){for(auto index:triangle.vertices)hash(index);hash(triangle.owner);hash(triangle.boundary);hash(uint64_t(triangle.material));}
 out.ok=true;out.reason=out.triangles.empty()?"empty_surface":out.boundary_edges?"open_boundary_requires_shell":"qualified_closed_topology";return out;
}
} // namespace detail

template<class Field>
Patch build(const Settings& settings,Field&& field){
 Patch out=detail::extract(settings,std::forward<Field>(field));
 if(!out.ok){
  out.vertices.clear();out.triangles.clear();out.shell.clear();out.shell_loops.clear();
  out.vertices.shrink_to_fit();out.triangles.shrink_to_fit();out.shell.shrink_to_fit();
 }
 return out;
}
} // namespace yomi::contour
