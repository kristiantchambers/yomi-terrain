// The caves' random numbers, the same on every platform and compiler (the owner, 27 Oct: "Is this something that can
// generate the same caves in the same locations we revisit?"). The standard library's distributions are not: libc++,
// libstdc++ and MSVC each turn a generator's output into normals and uniforms their own way, so the same seed made
// different caves on a Mac and a Windows build. Here: xoshiro256** seeded by SplitMix64; uniforms from the top 53 bits;
// normals as the sum of twelve uniforms less six (Irwin-Hall: only exact IEEE operations, so bit-identical everywhere;
// bounded at +-6, close enough to a normal for noise and jitter). Seeds: region_seed(world, rx, ry, stream), so a
// region's caves follow from where it is, never from the order regions are baked in.
#pragma once
#include <cstdint>

namespace caves {

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// A region's seed for one random stream: the world's seed, the region's coordinates and a stream number, hashed.
inline uint64_t region_seed(uint64_t world, int64_t rx, int64_t ry, uint64_t stream) {
    uint64_t x = world;
    uint64_t a = splitmix64(x);
    x = a ^ (uint64_t(rx) * 0xD1342543DE82EF95ULL);
    uint64_t b = splitmix64(x);
    x = b ^ (uint64_t(ry) * 0xAF251AF3B0F025B5ULL);
    uint64_t c = splitmix64(x);
    x = c ^ (stream * 0x9E6C63D0676A9A99ULL);
    return splitmix64(x);
}

struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        uint64_t x = seed;
        for (auto& v : s) v = splitmix64(x);
    }
    static uint64_t rotl(uint64_t v, int k) { return (v << k) | (v >> (64 - k)); }
    uint64_t next() {   // xoshiro256**
        const uint64_t r = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    double uniform() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }   // [0, 1)
    double uniform(double a, double b) { return a + (b - a) * uniform(); }
    double normal() {   // Irwin-Hall: twelve uniforms less six
        double acc = 0.0;
        for (int k = 0; k < 12; ++k) acc += uniform();
        return acc - 6.0;
    }
    double normal(double mean, double sd) { return mean + sd * normal(); }
    uint64_t below(uint64_t n) { return n ? uint64_t(uniform() * double(n)) % n : 0; }
};

}  // namespace caves
