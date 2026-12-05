#pragma once
#include "yomi_dual_block.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

// A bounded, shared store of field-refined Hermite crossings for
// `yomi::dual::Settings::crossing_cache`.
//
// WHY. The measured cost of a dual block is the composed field, at about 20 us
// an evaluation, and a block pays it for edges that are not its own: with an
// apron of 2/1 a 32-cell block refines the crossings of a 36-cell lattice, so
// roughly a third of what it refines lies in the cell layers its neighbours
// refine again from their own side. A remesh caused by a neighbour's LOD change
// re-refines a whole block for a field that did not move. Neither is a
// scheduling problem and neither is fixed by a cheaper search: the same answer
// is simply computed twice (#131).
//
// WHAT MAKES IT SOUND. `yomi::dual::build` keys a crossing by the GLOBAL
// lattice edge alone, which is only a key if everything else that decides the
// answer is constant across the entries that share a table. Those are: the
// field itself (its revision), the spacing -- which also fixes the band-limited
// member of the field family AND `intersection_error` -- and the search
// settings `lattice_scale` and `field_normals_optional`. This store puts all of
// that in a caller-supplied `Scope::stamp`, compares it per entry, and mixes it
// into the hash, so entries from two revisions or two LODs neither answer for
// each other nor evict each other wholesale. A caller that forgets to move the
// stamp gets stale geometry, which is why `Scope` takes it rather than
// defaulting it.
//
// WHAT IT IS NOT. Not an LRU and not a growing map: it is direct-mapped, one
// slot per hash, a store overwrites whatever is there. A fixed table has a
// fixed footprint a memory budget can state, needs no eviction policy to agree
// with a streaming one, and cannot become the thing that runs a worker out of
// memory. The price is that a collision loses an entry; the counters report
// hits, misses and overwrites so a host can see whether its table is big enough
// rather than assume it.
//
// Thread safety: mesh workers run concurrently, and a `Point` is 72 bytes, far
// past anything atomic. Each slot belongs to one of `kShards` mutexes by index,
// so two workers collide only when their edges collide.
namespace yomi::dual {

class CrossingStore {
public:
 // One build's view of the store: which table, and which (revision, spacing,
 // settings) the entries it reads and writes belong to. It must outlive the
 // `build` call that uses it, and a stamp must be distinct for any two of those
 // that would give an edge a different crossing.
 struct Scope {
  CrossingStore* store=nullptr;
  uint64_t stamp=0;
 };

 CrossingStore()=default;
 explicit CrossingStore(size_t entries){resize(entries);}
 CrossingStore(const CrossingStore&)=delete;
 CrossingStore& operator=(const CrossingStore&)=delete;

 // Entries, rounded down to a power of two so the index is a mask. 0 disables
 // the store: every lookup misses and every store is dropped, which is exactly
 // a null `Settings::crossing_cache` except that the counters still run.
 void resize(size_t entries){
  std::lock_guard<std::mutex> guard(_resize);
  size_t capacity=0;
  if(entries>=2){capacity=1;while(capacity*2<=entries&&capacity<(size_t(1)<<40))capacity*=2;}
  for(size_t i=0;i<kShards;i++)_shard[i].lock();
  _entry.assign(capacity,Entry{});
  _mask.store(capacity?capacity-1:0,std::memory_order_relaxed);
  for(size_t i=kShards;i>0;i--)_shard[i-1].unlock();
  _hits.store(0,std::memory_order_relaxed);_misses.store(0,std::memory_order_relaxed);
  _stores.store(0,std::memory_order_relaxed);_overwrites.store(0,std::memory_order_relaxed);
  _retired.store(0,std::memory_order_relaxed);
 }
 size_t capacity()const{const size_t mask=_mask.load(std::memory_order_relaxed);return mask?mask+1:0;}
 size_t bytes()const{return capacity()*sizeof(Entry);}
 uint64_t hits()const{return _hits.load(std::memory_order_relaxed);}
 uint64_t misses()const{return _misses.load(std::memory_order_relaxed);}
 uint64_t stores()const{return _stores.load(std::memory_order_relaxed);}
 uint64_t overwrites()const{return _overwrites.load(std::memory_order_relaxed);}
 uint64_t retired()const{return _retired.load(std::memory_order_relaxed);}

 // Drop every entry whose stamp is not one of `keep`, and return how many went.
 //
 // WHY A STREAMING HOST NEEDS THIS. The table is direct-mapped and never
 // evicts, which is what makes its footprint a number a budget can state. When
 // the field MOVES -- a construction publication, a player excavation -- every
 // entry stamped with the old revision pair becomes unreadable, but it stays in
 // its slot until a live edge happens to hash there and overwrite it. Between
 // those two moments the table is full of answers to questions nobody will ask
 // again, and the live working set collides against them. The stamps a host
 // keeps are exactly the ones its live window can still ask for: the current
 // revision pair at each LOD it meshes. Linear in the table, so this belongs on
 // a revision change, never on a block.
 size_t retire_except(const uint64_t* keep,size_t count){
  size_t dropped=0;
  for(size_t shard=0;shard<kShards;shard++){
   std::lock_guard<std::mutex> guard(_shard[shard]);
   for(size_t i=shard;i<_entry.size();i+=kShards){
    Entry& entry=_entry[i];
    if(entry.state==0)continue;
    bool live=false;
    for(size_t k=0;k<count;k++)if(entry.stamp==keep[k]){live=true;break;}
    if(live)continue;
    entry=Entry{};++dropped;
   }
  }
  _retired.fetch_add(dropped,std::memory_order_relaxed);
  return dropped;
 }

 // Mix one caller's identifying values into a stamp. Any distinct tuple has to
 // give a distinct stamp, so this is a hash rather than an arithmetic blend.
 static uint64_t stamp_of(uint64_t revision,uint64_t second_revision,uint32_t level){
  uint64_t out=1469598103934665603ull;
  auto fold=[&out](uint64_t item){
   for(int byte=0;byte<8;byte++){out^=uint8_t(item>>(byte*8));out*=1099511628211ull;}
  };
  fold(revision);fold(second_revision);fold(uint64_t(level));
  return out?out:1ull;                       // 0 is the "never written" stamp
 }

 // The function-pointer view `Settings::crossing_cache` takes. `scope` must
 // outlive the settings that carry the result.
 static CrossingCache view(Scope& scope){
  CrossingCache cache;
  cache.context=&scope;
  cache.lookup=&lookup_entry;
  cache.store=&store_entry;
  return cache;
 }

private:
 struct Entry {
  LVec minimum{0,0,0};
  Point point;
  uint64_t stamp=0;
  int32_t axis=-1;
  uint8_t state=0;
 };
 static constexpr size_t kShards=64;

 static uint64_t hash_of(const LVec& minimum,int axis,uint64_t stamp){
  uint64_t out=stamp;
  auto fold=[&out](uint64_t item){
   for(int byte=0;byte<8;byte++){out^=uint8_t(item>>(byte*8));out*=1099511628211ull;}
  };
  for(int i=0;i<3;i++)fold(uint64_t(minimum[size_t(i)]));
  fold(uint64_t(uint32_t(axis)));
  return out;
 }

 bool read(const LVec& minimum,int axis,uint64_t stamp,Point& point,uint8_t& state){
  const size_t mask=_mask.load(std::memory_order_relaxed);
  if(!mask){_misses.fetch_add(1,std::memory_order_relaxed);return false;}
  const size_t index=size_t(hash_of(minimum,axis,stamp))&mask;
  std::lock_guard<std::mutex> guard(_shard[index%kShards]);
  // A `resize` between the load above and this lock leaves a stale index.
  if(index>=_entry.size()){_misses.fetch_add(1,std::memory_order_relaxed);return false;}
  const Entry& entry=_entry[index];
  if(entry.state==0||entry.stamp!=stamp||entry.axis!=axis||entry.minimum!=minimum){
   _misses.fetch_add(1,std::memory_order_relaxed);return false;}
  point=entry.point;state=entry.state;
  _hits.fetch_add(1,std::memory_order_relaxed);
  return true;
 }
 void write(const LVec& minimum,int axis,uint64_t stamp,const Point& point,uint8_t state){
  const size_t mask=_mask.load(std::memory_order_relaxed);
  if(!mask||state==0)return;
  const size_t index=size_t(hash_of(minimum,axis,stamp))&mask;
  std::lock_guard<std::mutex> guard(_shard[index%kShards]);
  if(index>=_entry.size())return;
  Entry& entry=_entry[index];
  if(entry.state!=0&&(entry.stamp!=stamp||entry.axis!=axis||entry.minimum!=minimum))
   _overwrites.fetch_add(1,std::memory_order_relaxed);
  entry.minimum=minimum;entry.point=point;entry.stamp=stamp;
  entry.axis=axis;entry.state=state;
  _stores.fetch_add(1,std::memory_order_relaxed);
 }

 static bool lookup_entry(void* context,const LVec& minimum,int axis,Point& point,uint8_t& state){
  Scope& scope=*static_cast<Scope*>(context);
  if(!scope.store)return false;
  return scope.store->read(minimum,axis,scope.stamp,point,state);
 }
 static void store_entry(void* context,const LVec& minimum,int axis,const Point& point,uint8_t state){
  Scope& scope=*static_cast<Scope*>(context);
  if(scope.store)scope.store->write(minimum,axis,scope.stamp,point,state);
 }

 std::vector<Entry> _entry;
 std::atomic<size_t> _mask{0};
 std::mutex _shard[kShards];
 std::mutex _resize;
 std::atomic<uint64_t> _hits{0},_misses{0},_stores{0},_overwrites{0},_retired{0};
};

} // namespace yomi::dual
