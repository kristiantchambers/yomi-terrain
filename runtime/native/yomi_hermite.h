#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace yomi::hermite {
using Vec = std::array<double,3>;
inline double dot(const Vec& a,const Vec& b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline Vec minus(const Vec& a,const Vec& b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
inline Vec plus(const Vec& a,const Vec& b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
inline Vec scale(const Vec& a,double v){return {a[0]*v,a[1]*v,a[2]*v};}
inline bool finite(const Vec& v){return std::isfinite(v[0])&&std::isfinite(v[1])&&std::isfinite(v[2]);}
struct Point {
 Vec position{},normal{};
 uint64_t owner=0,boundary=0;
 int material=-1;
};
struct Edge {
 bool ok=false;
 // The field located the crossing but had no normal of its own to give (see
 // intersection_seeded's `normal_optional`); `point.normal` is then zero.
 bool normal_missing=false;
 Point point;
 double bracket_m=0;
 int evaluations=0;
};
// Refine against one immutable, caller-captured field. The stop condition is
// physical bracket width, not density residual: the world is not a certified
// distance field. Shared edges use identical endpoints and iteration order.
//
// `density` is the cheap half of the field: the bracket only ever reads a sign,
// so a host whose full sample costs several evaluations (an analytic normal it
// has to finite-difference, an owner/material fold it has to walk) should hand
// one in and pay the full price only for the single sample that carries the
// Hermite normal. `intersection` below is exactly this with the density taken
// from the full sample, so the two agree evaluation for evaluation.
template<class Field,class Density>
Edge intersection_probed(const Vec& a,const Vec& b,Field&& field,Density&& density,double error_m) {
 Edge result;
 if(!finite(a)||!finite(b)||!(error_m>0)||!std::isfinite(error_m))return result;
 const Vec axis=minus(b,a);const double length=std::hypot(axis[0],axis[1],axis[2]);
 if(!finite(axis)||!(length>0)||!std::isfinite(length))return result;
 double lo=0,hi=1;
 double low=density(a);const double high=density(b);result.evaluations=2;
 if(!std::isfinite(low)||!std::isfinite(high))return result;
 if(low==0)hi=0;
 else if(high==0)lo=1;
 else if((low<0)==(high<0))return result;
 for(int step=0;step<24&&(hi-lo)*length>error_m;step++){
  const double t=(lo+hi)*0.5;
  const double value=density(plus(a,scale(axis,t)));++result.evaluations;
  if(!std::isfinite(value))return result;
  if(value==0){lo=hi=t;break;}
  if((value<0)==(low<0)){lo=t;low=value;}else hi=t;
 }
 result.bracket_m=(hi-lo)*length;
 if(result.bracket_m>error_m)return result;
 const Vec position=plus(a,scale(axis,(lo+hi)*0.5));
 if(!finite(position))return result;
 const auto value=field(position);++result.evaluations;
 if(!std::isfinite(value.density)||!value.normal_valid||!finite(value.normal))return result;
 const double n=std::hypot(value.normal[0],value.normal[1],value.normal[2]);
 if(!(n>1e-12)||!std::isfinite(n))return result;
 result.point={position,scale(value.normal,1/n),value.owner,value.boundary,value.material};
 result.ok=true;return result;
}
// The same refinement for a caller that already holds a lattice: it knows which
// endpoint is inside (`a_negative`) and where a straight line between the two
// lattice values puts the crossing (`seed`, in [0,1]). On a field that is close
// to linear along the edge -- most of a terrain, every flat wall -- the crossing
// IS at the seed, and two density probes half a bracket either side of it prove
// that: a sign change between them is a bracket of exactly `error_m`. That is
// two evaluations where the blind bisection spends two on the endpoints and
// about log2(length/error) more. When the probes agree the crossing lies on the
// far side of both, the far endpoint is checked against the lattice's claim
// (a field that disagrees with the lattice there is refused, not guessed at),
// and ordinary bisection finishes over what is left.
template<class Field,class Density>
Edge intersection_seeded(const Vec& a,const Vec& b,bool a_negative,double seed,Field&& field,Density&& density,double error_m,bool normal_optional=false) {
 Edge result;
 if(!finite(a)||!finite(b)||!(error_m>0)||!std::isfinite(error_m)||!std::isfinite(seed))return result;
 const Vec axis=minus(b,a);const double length=std::hypot(axis[0],axis[1],axis[2]);
 if(!finite(axis)||!(length>0)||!std::isfinite(length))return result;
 const double half=std::min(.5,.5*error_m/length);
 const double centre=std::clamp(seed,half,1-half);
 double lo=centre-half,hi=centre+half;
 const double below=density(plus(a,scale(axis,lo))),above=density(plus(a,scale(axis,hi)));result.evaluations=2;
 if(!std::isfinite(below)||!std::isfinite(above))return result;
 const bool below_negative=below<0,above_negative=above<0;
 if(below_negative!=above_negative){
  if(below_negative!=a_negative)return result;          // crossed the wrong way round: not this edge's crossing
 }else{
  // Both probes on one side. The crossing is beyond them, toward whichever
  // endpoint the lattice says has the other sign; confirm that endpoint.
  const bool toward_b=below_negative==a_negative;
  const double far=density(toward_b?b:a);++result.evaluations;
  if(!std::isfinite(far)||(far<0)==below_negative)return result;
  if(toward_b){lo=hi;hi=1;}else{hi=lo;lo=0;}
  for(int step=0;step<24&&(hi-lo)*length>error_m;step++){
   const double t=(lo+hi)*0.5;
   const double value=density(plus(a,scale(axis,t)));++result.evaluations;
   if(!std::isfinite(value))return result;
   if((value<0)==a_negative)lo=t;else hi=t;
  }
 }
 result.bracket_m=(hi-lo)*length;
 if(result.bracket_m>error_m*(1+1e-9))return result;
 const Vec position=plus(a,scale(axis,(lo+hi)*0.5));
 if(!finite(position))return result;
 const auto value=field(position);++result.evaluations;
 if(!std::isfinite(value.density))return result;
 if(!value.normal_valid||!finite(value.normal)){
  // A host whose normals are finite differences of an expensive field can decline
  // to make one: the position and identity found here are still the field's, and
  // the caller supplies a normal from the lattice it already holds.
  if(!normal_optional)return result;
  result.point={position,Vec{0,0,0},value.owner,value.boundary,value.material};
  result.normal_missing=true;result.ok=true;return result;
 }
 const double n=std::hypot(value.normal[0],value.normal[1],value.normal[2]);
 if(!(n>1e-12)||!std::isfinite(n))return result;
 result.point={position,scale(value.normal,1/n),value.owner,value.boundary,value.material};
 result.ok=true;return result;
}
// The same refinement again, for a caller whose lattice holds the FIELD'S OWN
// values at the two endpoints (a streaming host's SDF buffer is the field, scaled
// by a constant it knows). Nothing is spent on the endpoints, the first probe goes
// where a straight line between the true values puts the crossing, and the search
// is a bracketed secant (Illinois) that stops when the step a Newton iteration
// would still take, measured along the edge, is under half the error -- or when
// the bracket itself is under the error, whichever comes first. On a field that is
// near linear along the edge that is ONE probe; the bisection spends about
// log2(length/error). The bracket is kept throughout, so a field that is not a
// distance function cannot send the estimate outside the edge.
template<class Field,class Density>
Edge intersection_scaled(const Vec& a,const Vec& b,double value_a,double value_b,Field&& field,Density&& density,double error_m,bool normal_optional=false) {
 Edge result;
 if(!finite(a)||!finite(b)||!(error_m>0)||!std::isfinite(error_m)||!std::isfinite(value_a)||!std::isfinite(value_b))return result;
 if(value_a==0||value_b==0||(value_a<0)==(value_b<0))return result;
 const Vec axis=minus(b,a);const double length=std::hypot(axis[0],axis[1],axis[2]);
 if(!finite(axis)||!(length>0)||!std::isfinite(length))return result;
 double lo=0,hi=1,flo=value_a,fhi=value_b,t=.5;int side=0;bool settled=false;
 for(int step=0;step<16;step++){
  t=lo+(hi-lo)*(flo/(flo-fhi));
  if(!(t>lo&&t<hi))t=(lo+hi)*.5;
  const double value=density(plus(a,scale(axis,t)));++result.evaluations;
  if(!std::isfinite(value))return result;
  const double slope=(fhi-flo)/(hi-lo);
  if(value==0){lo=hi=t;settled=true;break;}
  if(slope!=0&&std::abs(value/slope)*length<=error_m*.5){
   // One Newton correction inside the bracket, then done.
   const double corrected=t-value/slope;
   if((value<0)==(value_a<0)){lo=t;flo=value;}else{hi=t;fhi=value;}
   t=(corrected>lo&&corrected<hi)?corrected:t;settled=true;break;
  }
  if((value<0)==(value_a<0)){lo=t;flo=value;if(side==-1)fhi*=.5;side=-1;}
  else{hi=t;fhi=value;if(side==1)flo*=.5;side=1;}
  if((hi-lo)*length<=error_m){t=(lo+hi)*.5;settled=true;break;}
 }
 if(!settled)return result;
 result.bracket_m=(hi-lo)*length;
 const Vec position=plus(a,scale(axis,t));
 if(!finite(position))return result;
 const auto value=field(position);++result.evaluations;
 if(!std::isfinite(value.density))return result;
 if(!value.normal_valid||!finite(value.normal)){
  if(!normal_optional)return result;
  result.point={position,Vec{0,0,0},value.owner,value.boundary,value.material};
  result.normal_missing=true;result.ok=true;return result;
 }
 const double n=std::hypot(value.normal[0],value.normal[1],value.normal[2]);
 if(!(n>1e-12)||!std::isfinite(n))return result;
 result.point={position,scale(value.normal,1/n),value.owner,value.boundary,value.material};
 result.ok=true;return result;
}
template<class Field>
Edge intersection(const Vec& a,const Vec& b,Field&& field,double error_m=0.00005) {
 return intersection_probed(a,b,field,[&field](const Vec& p){return field(p).density;},error_m);
}

struct Vertex {
 bool ok=false;
 Vec position{};
 double error2=0,max_plane_error=0;
 int rank=0;
};
using Matrix = std::array<Vec,3>;
// Symmetric 3x3 pseudoinverse, retaining null-space coordinates of `anchor`.
// Rank-one walls and rank-two roof ridges therefore remain stable; an ordinary
// inverse is singular for precisely those architectural surfaces.
// `truncation` is the singular-value floor, relative to the largest. The
// architectural default (1e-10) keeps every direction the normals constrain at
// all, which is right for a wall or a ridge and wrong for natural rock: there
// the ordinary small disagreement between neighbouring normals is promoted to a
// crease in every cell and the surface comes out machined. A terrain caller
// passes about 0.1, so weakly constrained directions fall back to `anchor` (the
// mass point: a smooth surface) and only a genuinely strong edge stays sharp.
inline Vec solve(Matrix matrix,const Vec& rhs,const Vec& anchor,int& rank,double truncation=1e-10) {
 Matrix eigen={Vec{1,0,0},Vec{0,1,0},Vec{0,0,1}};
 const Matrix original=matrix;
 for(int iteration=0;iteration<24;iteration++){
  int p=0,q=1;
  if(std::abs(matrix[0][2])>std::abs(matrix[p][q])){p=0;q=2;}
  if(std::abs(matrix[1][2])>std::abs(matrix[p][q])){p=1;q=2;}
  if(std::abs(matrix[p][q])<1e-14)break;
  const double angle=0.5*std::atan2(2*matrix[p][q],matrix[q][q]-matrix[p][p]);
  const double c=std::cos(angle),s=std::sin(angle);
  // Columns of R are (c,-s) and (s,c); A' = R^T A R.
  for(int k=0;k<3;k++){
   const double ap=matrix[k][p],aq=matrix[k][q];matrix[k][p]=c*ap-s*aq;matrix[k][q]=s*ap+c*aq;
   const double ep=eigen[k][p],eq=eigen[k][q];eigen[k][p]=c*ep-s*eq;eigen[k][q]=s*ep+c*eq;
  }
  for(int k=0;k<3;k++){
   const double ap=matrix[p][k],aq=matrix[q][k];matrix[p][k]=c*ap-s*aq;matrix[q][k]=s*ap+c*aq;
  }
 }
 Vec adjusted=rhs;
 for(int i=0;i<3;i++)adjusted[i]-=dot(original[i],anchor);
 const double largest=std::max({matrix[0][0],matrix[1][1],matrix[2][2],1.0});
 Vec result=anchor;rank=0;
 for(int i=0;i<3;i++){
  if(matrix[i][i]<=largest*truncation)continue;
  const Vec axis={eigen[0][i],eigen[1][i],eigen[2][i]};
  result=plus(result,scale(axis,dot(axis,adjusted)/matrix[i][i]));++rank;
 }
 return result;
}
// Bounded cell QEF. Work relative to the cell origin before arithmetic, keeping
// distant-world precision. Enumerating the 27 free/low/high active sets finds a
// constrained solution without simply clamping a sharp corner onto an unrelated
// cell face. The points/planes keep ownership for later material-domain splitting.
//
// `bias` is a Tikhonov pull toward the mass point of the constraint positions,
// added as `bias*N` rows of the identity: the solved system becomes
// `(AtA + bias*N*I) x = Atb + bias*N*mass`. It is NOT a substitute for
// `truncation`. Truncation drops weakly constrained DIRECTIONS globally and, on
// natural rock, promotes ordinary normal disagreement into a crease; the bias
// leaves the well-constrained directions alone and only regularises where the
// normals already agree. A caller that has classified a vertex as smooth (a
// narrow normal cone) passes about 0.2 here and takes fewer slivers and lower
// error; a caller that has classified it as an edge or a corner passes 0, which
// is exactly the historical solve.
//
// `bias == 0` is bit-identical to the unbiased kernel: the branch is not taken,
// so `vertex` below still computes what it always computed.
//
// One consequence worth stating: a non-zero bias makes `AtA` full rank, so the
// reported `rank` is 3 for every biased solve and must not be read as a feature
// classifier there.
//
// The cell-relative points are kept in two fixed arrays rather than a vector.
// The guard above already bounds the input at 64, so the storage is bounded at
// compile time, and a `std::vector` here was one malloc/free pair PER PUBLISHED
// VERTEX -- tens of thousands per 32-cell block, on the path a streaming host
// runs for every block whether or not it ever asks the field (#131). Only the
// position and the unit normal are needed after the accumulation loop, and both
// are trivially constructible, so the arrays cost nothing to enter.
inline Vertex vertex_biased(const std::vector<Point>& points,const Vec& minimum,const Vec& maximum,
                            double truncation,double bias) {
 Vertex best;best.error2=std::numeric_limits<double>::infinity();
 if(points.empty()||points.size()>64||!finite(minimum)||!finite(maximum))return best;
 const Vec extent=minus(maximum,minimum);
 if(!finite(extent))return best;
 for(double e:extent)if(!(e>0))return best;
 Matrix matrix{};Vec rhs{},mass{};
 Vec local_position[64],local_normal[64];size_t count=0;
 for(auto point:points){
  if(!finite(point.position)||!finite(point.normal))return best;
  const double length=std::hypot(point.normal[0],point.normal[1],point.normal[2]);if(!(length>1e-12)||!std::isfinite(length))return best;
  point.position=minus(point.position,minimum);point.normal=scale(point.normal,1/length);
  if(!finite(point.position))return best;
  local_position[count]=point.position;local_normal[count]=point.normal;++count;
  mass=plus(mass,point.position);
  const double plane=dot(point.normal,point.position);
  for(int i=0;i<3;i++){rhs[i]+=point.normal[i]*plane;for(int j=0;j<3;j++)matrix[i][j]+=point.normal[i]*point.normal[j];}
 }
 mass=scale(mass,1/double(count));
 if(bias>0&&std::isfinite(bias)){
  const double weight=bias*double(count);
  for(int i=0;i<3;i++){matrix[i][i]+=weight;rhs[i]+=weight*mass[i];}
 }
 int unconstrained_rank=0;(void)solve(matrix,rhs,mass,unconstrained_rank,truncation);
 double best_distance=std::numeric_limits<double>::infinity();
 for(int combination=0;combination<27;combination++){
  int encoded=combination;bool fixed[3];Vec anchor=mass;
  for(int i=0;i<3;i++){int state=encoded%3;encoded/=3;fixed[i]=state!=0;if(fixed[i])anchor[i]=state==1?0:extent[i];}
  Matrix reduced=matrix;Vec target=rhs;
  for(int i=0;i<3;i++){
   for(int j=0;j<3;j++)if(fixed[j])target[i]-=matrix[i][j]*anchor[j];
   if(fixed[i])target[i]=0;
   for(int j=0;j<3;j++)if(fixed[i]||fixed[j])reduced[i][j]=0;
  }
  Vec free_anchor=anchor;for(int i=0;i<3;i++)if(fixed[i])free_anchor[i]=0;
  int rank=0;Vec position=solve(reduced,target,free_anchor,rank,truncation);
  bool inside=finite(position);
  for(int i=0;i<3;i++){
   if(fixed[i])position[i]=anchor[i];
   inside=inside&&position[i]>=-1e-10&&position[i]<=extent[i]+1e-10;
   position[i]=std::clamp(position[i],0.,extent[i]);
  }
  if(!inside)continue;
  double error=0,max_error=0;
  for(size_t k=0;k<count;k++){const double d=dot(local_normal[k],minus(position,local_position[k]));error+=d*d;max_error=std::max(max_error,std::abs(d));}
  const Vec displacement=minus(position,mass);const double distance=dot(displacement,displacement);
  if(error<best.error2-1e-16||(std::abs(error-best.error2)<=1e-16&&distance<best_distance)){
   best={true,plus(position,minimum),error,max_error,unconstrained_rank};best_distance=distance;
  }
  // Combination 0 is the unconstrained minimiser. When it lies inside the cell no
  // constrained candidate can beat it: each of those minimises the same error
  // over a subset of the space, and among equal errors the pseudo-inverse
  // solution is already the one nearest the mass point. The other 26 solves
  // exist for the vertex that wants to leave its cell, and only for that one.
  if(combination==0)break;
 }
 return best;
}
inline Vertex vertex(const std::vector<Point>& points,const Vec& minimum,const Vec& maximum,double truncation=1e-10) {
 return vertex_biased(points,minimum,maximum,truncation,0.);
}
} // namespace yomi::hermite
