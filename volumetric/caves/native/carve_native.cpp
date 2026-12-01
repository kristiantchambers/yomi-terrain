// The caves in the rock, native: the signed distance (negative in the void) on a block of the voxel grid, as the game's
// density stage would evaluate it, block by block as the world streams (the owner, 27 Oct: "make sure everything is c++
// and fast"). It ports carve.py's numba kernel (each passage's section by its kind, the mouths' recesses, the shafts'
// blend, a tube's roof on a bed's underside, roof collapse, open stretches) and puts in it the wall rule the offline
// dissolution found (dissolve.py, now only a reference):
// - each bed retreats from the passage by its own depth: a hard bed a little (it stands as a sharp ledge or a flat
//   roof), a soft bed far (a notch); the depth varies along each bed at ~40 m, so no notch is one depth for long;
// - the beds undulate (+-0.4 m at ~30 m, 0.15 m at ~8 m) and the blocks between joints sit a little up or down
//   (+-0.3 m): no ledge runs ruler-straight along a wall (the reviewer's "stacked horizontal slices");
// - partings are grooves, joints slots, pockets dissolve into the rock (never bulges);
// - a sediment floor stays flat.
// Giant chambers (giants.py's rows): one void each, a smooth dome stepping in at a few big ledges of their own depths,
// a breakdown mound and, under a shaft, a debris cone; three forms (a hall along a joint, a collapse dome, a river hall
// with a flatter roof); the shaft's rim worn into a funnel.
// Composition with the ground: 'void' (the void under the ground, for maps) or 'rock' (the rock under the ground and
// outside the void; on steep ground only the thick hard beds stand out as cliff bands, broken by gullies).
// Deterministic, platform-independent noise (integer hashes, IEEE operations). Standard library only.
//
// FITTED TO THE GRID THAT ASKS (AT135). The field is sampled at the block's step h (0.5 m by the eye, up to 8 m far
// off), and a mesh of it can hold nothing narrower than two samples: a thinner plate, slot or bump comes out as a
// loose shard, a pinhole or a tooth. So every part of the shape is given at least two samples, or faded out:
// - a passage's section, its canyon, its tube and its headroom are at least 2.2 h (a crawl of 0.7 m is drawn 1.1 m
//   wide by the eye; a mouse hole seen from afar stays a tube, not a row of holes);
// - the beds' retreat is the mean over 1.25 h up and down (a tent), so a 0.6 m hard bed between soft ones is a rib two
//   samples thick and never a one-sample plate; far off, the wall is its mean retreat;
// - grooves at partings and the joints' fissures are as wide as the step can hold, with the rock removed kept;
// - every noise loses the octaves under four samples a wavelength (caves_noise.h's band).
// A fine block's field is the coarse block's with detail added.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "caves_giant.h"
#include "caves_noise.h"
#include "caves_rng.h"

using namespace caves;

// a grown hall's grid row (carve.sparse_grids) and the distance its sparse form is clamped to: far beyond the walls'
// detail band (+-6 m) and any voxel's reach, so the carve is the same whatever the clamp
constexpr int GRID_ROW = 9;
constexpr double GRID_CLAMP = 12.0;

namespace {



}  // namespace

extern "C" {

struct CarveRock {
    double k_smooth, rough, collapse, detail;          // as carve.py
    double retreat;                                    // the dissolution's reach, metres (a soft bed's ~0.7-1 x)
    double und_amp, und_wl, throw_amp, joint_spacing;  // the beds' undulation and the joint blocks' throws
    double groove, pocket, scallop;                    // partings' grooves, pockets, scallops (metres)
    double outcrop;                                    // the cliff bands' reach on steep ground (rock mode)
    double jn[4];                                      // the two joint sets' normals (x, y each)
    int n_joints;
    uint64_t seed;
};

}  // extern "C"

namespace {

struct Rock {
    const CarveRock& p;
    const double* part; int np;
    const double* rate; const uint8_t* hard;
    const double* hz; int nhz;
    double h;                       // the asking grid's step
    std::vector<double> rate_sum;   // the beds' rates summed over height up to each parting (the far mean)
    // one column's bed rates, kept while the column is walked (a bed's rate is the column's own: its place and block)
    mutable std::vector<double> col_rate; mutable std::vector<uint32_t> col_at; mutable uint32_t col = 0;
    void column() const { if (col_at.empty()) { col_rate.resize(np + 1); col_at.assign(np + 1, 0); } ++col; }

    // the joint block (one interval between planes for each set) a point is in, and that plane's distance and aperture
    void joints(double x, double y, int64_t* block, double* dist, double* ap) const {
        *dist = 1e9; *ap = 0;
        for (int k = 0; k < p.n_joints; ++k) {
            double t = x * p.jn[2 * k] + y * p.jn[2 * k + 1];
            int64_t i0 = int64_t(std::floor(t / p.joint_spacing));
            int64_t blk = i0;
            for (int64_t i = i0 - 1; i <= i0 + 1; ++i) {
                double off = (hash3(i, k, 71, p.seed) * 0.5 + 0.5) * 0.6 * p.joint_spacing;
                double pos = i * p.joint_spacing + off;
                double d = std::fabs(t - pos);
                if (d < *dist) { *dist = d; *ap = 0.3 + 0.7 * (hash3(i, k, 13, p.seed) * 0.5 + 0.5); }
                if (i == i0 && t < pos) blk = i0 - 1;
            }
            block[k] = blk;
        }
    }
    // the beds' height offset at (x, y): undulation and the joint block's throw
    double und(double x, double y) const {
        double u = p.und_amp * fbm2s(x, y, p.und_wl, p.seed + 101, h) + 0.15 * fbm2s(x, y, 8.0, p.seed + 202, h, 2);
        if (p.n_joints >= 2 && p.throw_amp > 0) {
            int64_t blk[2]; double d, a;
            joints(x, y, blk, &d, &a);
            double h = hash3(blk[0], blk[1], 5, p.seed);
            if (std::fabs(h) > 0.4) u += p.throw_amp * h;   // (most blocks thrown a little, some not at all)
        }
        return u;
    }
    int bed(double ze) const { return int(std::upper_bound(part, part + np, ze) - part); }
    double dpart(double ze) const {
        int b = bed(ze); double d = 1e9;
        if (b < np) d = part[b] - ze;
        if (b > 0) d = std::min(d, ze - part[b - 1]);
        return d;
    }
    // a bed's dissolution rate at (x, y): its own, varying along it at ~40 m and from one joint block to the next (the
    // joints feed the water: a ledge's depth changes at a joint, so no seam runs at one depth along a whole wall)
    double bed_rate(double x, double y, int b, const int64_t* blk) const {
        b = std::min(std::max(b, 0), np);
        if (blk && col_at[b] == col) return col_rate[b];
        double r = rate[b];
        r *= 1.0 + 0.35 * fbm2(x, y, 40.0, p.seed + 7919ULL * uint64_t(b + 1), 2);
        if (blk) r *= 1.0 + 0.45 * hash3(blk[0] * 131 + b, blk[1], 211, p.seed);
        r = std::max(r, 0.02);
        if (blk) { col_rate[b] = r; col_at[b] = col; }
        return r;
    }
    // the integral of the beds' own rates from the lowest parting up to ze (below it and above the top: the end beds')
    double rate_to(double ze) const {
        if (np == 0) return rate[0] * ze;
        int b = bed(ze);
        if (b == 0) return rate[0] * (ze - part[0]);
        return rate_sum[b - 1] + rate[b] * (ze - part[b - 1]);
    }
    // how far the rock has retreated from the passage at (x, y, ze): each bed by its own depth (a hard bed a little, a
    // soft one far), taken as the mean over a tent of 1.25 h up and down, so that what stands out or is cut in is two
    // samples thick on the grid that asks (at 0.15 m at least: a hard bed's ledge is crisp, never a knife). Where the
    // tent holds many beds (a coarse block), their mean alone.
    double retreat_at(double x, double y, double ze, const int64_t* blk) const {
        const double a = std::max(1.25 * h, 0.15);
        int b0 = bed(ze - a), b1 = bed(ze + a);
        if (b1 - b0 > 10) return p.retreat * std::max((rate_to(ze + a) - rate_to(ze - a)) / (2.0 * a), 0.02);
        auto cdf = [](double u) { u = clamp(u, -1.0, 1.0); return u < 0 ? 0.5 * (1.0 + u) * (1.0 + u) : 1.0 - 0.5 * (1.0 - u) * (1.0 - u); };
        double r = 0.0, lo = 0.0;
        for (int b = b0; b <= b1; ++b) {
            double hi = b < b1 ? cdf((part[b] - ze) / a) : 1.0;
            if (hi > lo) r += (hi - lo) * bed_rate(x, y, b, blk);
            lo = hi;
        }
        return p.retreat * r;
    }
    double horizon_above(double z0, double z1) const {
        for (int i = 0; i < nhz; ++i) if (hz[i] >= z0 && hz[i] <= z1) return hz[i];
        return 1e9;
    }
    double parting_above(double z0, double z1) const {
        const double* it = std::lower_bound(part, part + np, z0);
        if (it < part + np && *it <= z1) return *it;
        return 1e9;
    }
};

// carve.py's _section; m the least half-size the asking grid can hold (the canyon, the tube and the air over a
// sediment floor are each two samples at least)
double section(int kind, double u, double v, double e, double W, double H, double fl, double tb, double groove, double m) {
    double a = 0.5 * W + groove;
    if (kind == VADOSE) {
        double b = 0.5 * H, vv = v - (b - 0.3);
        double lo = clamp((v + 0.3) / std::max(0.35 * H, 0.5), 0.0, 1.0);
        double at = std::max(a * (0.42 + 0.58 * lo * lo * (3.0 - 2.0 * lo)), m);
        return (std::cbrt(std::pow(std::fabs(u / at), 3) + std::pow(std::fabs(vv / b), 3) + std::pow(std::fabs(e / a), 3)) - 1.0) * std::min(at, b);
    }
    if (kind == KEYHOLE) {
        double ht = std::max(tb * H, 2.0 * m), vt = H - 0.3 - 0.5 * ht;
        double f_t = (std::sqrt((u / a) * (u / a) + ((v - vt) / (0.5 * ht)) * ((v - vt) / (0.5 * ht)) + (e / a) * (e / a)) - 1.0) * std::min(a, 0.5 * ht);
        double ac = std::max(std::max(0.35 * a, 0.35), m), hc = 0.5 * (vt + 0.3) + 0.3, vc = 0.5 * (vt - 0.3);
        double f_c = (std::cbrt(std::pow(std::fabs(u / ac), 3) + std::pow(std::fabs((v - vc) / hc), 3) + std::pow(std::fabs(e / ac), 3)) - 1.0) * std::min(ac, hc);
        return smin(f_t, f_c, 0.4);
    }
    double b = 0.5 * H, vv = v - (b - 0.3);
    double f = (std::sqrt((u / a) * (u / a) + (vv / b) * (vv / b) + (e / a) * (e / a)) - 1.0) * std::min(a, b);
    double r = std::min(std::fabs(u) / std::max(a, 0.3), 1.0);
    double floor = std::min(fl * H - 0.3 + 0.10 * H * r * r - 0.06 * H * (1.0 - r * r), H - 0.3 - 2.0 * m);
    return std::max(f, floor - v);
}

double ground_at(const double* G, int gny, int gnx, double gdx, double x, double y) {
    double c = x / gdx - 0.5, r = y / gdx - 0.5;
    c = clamp(c, 0.0, gnx - 1.0); r = clamp(r, 0.0, gny - 1.0);
    int c0 = std::min(int(c), gnx - 2), r0 = std::min(int(r), gny - 2);
    double fc = c - c0, fr = r - r0;
    const double* p = G + size_t(r0) * gnx + c0;
    return (p[0] * (1 - fc) + p[1] * fc) * (1 - fr) + (p[gnx] * (1 - fc) + p[gnx + 1] * fc) * fr;
}

}  // namespace

extern "C" {

// The field on a block of the grid (nx x ny x nz from (ox, oy, oz), voxel h; x fastest-varying in `out` as
// out[(ix * ny + iy) * nz + iz], the numpy (nx, ny, nz) C order). Segments as carve.segments makes them; `cand` the
// candidates for this block, sorted by passage. Giants as rows of 20 (GiantRow). mode 0: the void under the ground
// (negative inside); 1: the rock (positive in rock); 2: the void alone.
void carve_block(double ox, double oy, double oz, int nx, int ny, int nz, double h,
                 const double* A, const double* B, const double* W, const double* H, const double* W1, const double* H1,
                 const double* FL, const double* TB,
                 const int32_t* KD, const int32_t* BR, const double* G, const double* ACT, const double* OPN,
                 int n_cand, const int32_t* cand,
                 const CarveRock* rp, int np, const double* partings, const double* rates, const uint8_t* hard,
                 int nhz, const double* horizons,
                 int n_giants, const double* giants, int giant_shaft,
                 const double* ground, int gny, int gnx, double gdx, const double* tan_slope, const double* roof_ground,
                 int n_grids, const double* grid_meta, const float* grid_data, int mode, double* out) {
    const CarveRock& P = *rp;
    Rock rock{P, partings, np, rates, hard, horizons, nhz, h, {}};
    rock.rate_sum.resize(np > 0 ? np : 0);
    for (int b = 1; b < np; ++b) rock.rate_sum[b] = rock.rate_sum[b - 1] + rates[b] * (partings[b] - partings[b - 1]);
    // what the grid can hold: the least half-size of anything open or standing (two samples and a little, to 2 m steps:
    // farther off a narrow passage is under the grid whatever is done, and is not seen), the bands' widths, the joints'
    const double hm = 1.1 * std::min(h, 2.0);
    const double gw_part = std::max(0.12, 0.8 * h), gw_hz = std::max(0.18, 0.8 * h), gw_groove = std::max(0.07, 0.8 * h);
    const double k_union = std::max(P.k_smooth, 1.5 * std::min(h, 2.0));
    const double joint_w = 0.8 * h;                                   // the fissure as a flute of this half-width
    const double scallop_cell = std::max(0.8, 3.0 * h), scallop_amp = clamp((1.5 - h) / 0.75, 0.0, 1.0);
    const double pocket_wl = std::max(1.5, 4.0 * h);
    // A BED FOR THE WATER. Where a passage carries a stream its floor is cut by a trough: a parabola 0.8 m deep at the
    // middle, back at the floor's level 0.77 of the water's width out, so the game's water (YomiCaveWater.cpp MakeRun:
    // that width, 0.3 m over the floor under its line) lies in banks 0.5 m high and meets them under its own edge, not as
    // a ribbon on a flat floor.
    const GiantRow* gr = reinterpret_cast<const GiantRow*>(giants);
    for (int ix = 0; ix < nx; ++ix) for (int iy = 0; iy < ny; ++iy) {
        double qx = ox + ix * h, qy = oy + iy * h;
        double und = P.detail > 0 ? rock.und(qx, qy) : 0.0;
        double gz = ground ? ground_at(ground, gny, gnx, gdx, qx, qy) : 1e9;
        // (the chambers' roofs under the ground smoothed over ~40 m: under the ground itself they took its 7.5 m grid,
        // a vault of flat patches)
        double rgz = roof_ground ? ground_at(roof_ground, gny, gnx, gdx, qx, qy) : 1e18;
        double ts = (tan_slope && mode == 1) ? ground_at(tan_slope, gny, gnx, gdx, qx, qy) : 0.0;
        int64_t blk[2] = {0, 0}; double dj = 1e9, ap = 0.0;
        if (P.detail > 0) rock.joints(qx, qy, blk, &dj, &ap);
        rock.column();
        for (int iz = 0; iz < nz; ++iz) {
            double qz = oz + iz * h;
            double ze = qz + und;
            double dp = rock.dpart(ze);
            double dh = 1e9;
            for (int k = 0; k < nhz; ++k) dh = std::min(dh, std::fabs(horizons[k] - ze));
            double groove = (0.10 * (0.12 / gw_part) * std::exp(-(dp / gw_part) * (dp / gw_part)) +
                             0.22 * (0.18 / gw_hz) * std::exp(-(dh / gw_hz) * (dh / gw_hz))) * P.detail;
            double best = 1e9, cur = 1e9;
            int32_t cur_br = INT32_MIN;
            double size_w = 0, wsum = 0, act_w = 0, zfloor = -1e9, fmin = 1e9;
            for (int jj = 0; jj < n_cand; ++jj) {
                int32_t j = cand[jj];
                if (BR[j] != cur_br) {
                    if (cur < 1e8) best = best < 1e8 ? smin(best, cur, k_union) : cur;
                    cur = 1e9; cur_br = BR[j];
                }
                double ax = A[3 * j], ay = A[3 * j + 1], az = A[3 * j + 2];
                double bx = B[3 * j] - ax, by = B[3 * j + 1] - ay, bz = B[3 * j + 2] - az;
                double L2 = bx * bx + by * by + bz * bz;
                double dx = qx - ax, dy = qy - ay, dz = qz - az;
                double reach = 0.6 * std::max(std::max(W[j], H[j]), std::max(W1[j], H1[j])) + 2.0;
                if (KD[j] == RECESS) {
                    if (dx * dx + dy * dy > reach * reach || qz < az - reach) continue;
                } else if (dx * dx + dy * dy + dz * dz > L2 + 2.0 * std::sqrt(L2) * reach + reach * reach) continue;
                double t = (dx * bx + dy * by + dz * bz) / std::max(L2, 1e-12), excess = 0.0;
                if (t < 0) { excess = -t * std::sqrt(L2); t = 0; } else if (t > 1) { excess = (t - 1) * std::sqrt(L2); t = 1; }
                double cx = dx - t * bx, cy = dy - t * by, cz = dz - t * bz;
                double L = std::sqrt(std::max(L2, 1e-24));
                double tx = bx / L, ty = by / L, tz = bz / L;
                // (the section blends from the segment's start to its end: one size a segment made a step at every
                // point, 8 cm typical and up to 40 cm on a 5 m passage, a seam across the wall every metre)
                double Wj = std::max(W[j] + t * (W1[j] - W[j]), 2.0 * hm), Hj = std::max(H[j] + t * (H1[j] - H[j]), 2.0 * hm);
                double hn = std::sqrt(tx * tx + ty * ty);
                double perp = std::sqrt(cx * cx + cy * cy + cz * cz);
                double f_round = perp - 0.5 * std::sqrt(Wj * Hj) - groove;
                double f, wgt_u = 0.0;
                if (KD[j] == RECESS) {
                    // a mouth's alcove: an overhanging half-dome over the mouth's floor (weathered back into the
                    // valley side; no pit under the river's level and no upright cut)
                    double R = 0.5 * Wj;
                    double ex = dx, ey = dy, ez = qz - (az - 0.3 + 0.35 * R);
                    double fe = (std::sqrt((ex / R) * (ex / R) + (ey / R) * (ey / R) + (ez / (0.85 * R)) * (ez / (0.85 * R))) - 1.0) * 0.85 * R;
                    fe += 0.08 * R * fbm3s(qx, qy, qz, 4.0, P.seed + 33, h, 2);
                    f = std::max(fe, (az - 0.3) - qz);
                } else if (KD[j] == CHAMBER) {
                    double u = std::sqrt(cx * cx + cy * cy);
                    f = (std::sqrt((u / (0.5 * Wj)) * (u / (0.5 * Wj)) + ((cz - 0.5 * Hj + 0.3) / (0.5 * Hj)) * ((cz - 0.5 * Hj + 0.3) / (0.5 * Hj))) - 1.0) * std::min(0.5 * Wj, 0.5 * Hj);
                } else if (hn < 1e-3) {
                    f = f_round;
                } else {
                    double nx_ = ty / hn, ny_ = -tx / hn;
                    double u = cx * nx_ + cy * ny_;
                    double ux = -tz * tx / hn, uy = -tz * ty / hn, uz = hn;
                    double v = cx * ux + cy * uy + cz * uz;
                    wgt_u = u;
                    f = section(KD[j], u, v, excess, Wj, Hj, FL[j], TB[j], groove, hm);
                    // (the mouth's and the thin roof's slots end round with the segment: across them alone they ran on past
                    // its ends, a straight-sided slot tens of metres long that read as a rectangle in plan)
                    double ua = excess > 0 ? std::sqrt(u * u + excess * excess) : std::fabs(u);
                    if (KD[j] != VADOSE) {   // a tube's roof on a bed's underside: flat
                        double zf = az + t * bz - 0.3;
                        double hzv = rock.horizon_above(zf + 0.5 * Hj + und, zf + Hj + 1.0 + und);
                        if (hzv > 1e8 && P.detail > 0) hzv = rock.parting_above(zf + 0.75 * Hj + und, zf + Hj + 0.5 + und);
                        // (only where two samples of air are left under it)
                        if (hzv < 1e8 && hzv - und - (zf + (KD[j] == PHREATIC ? FL[j] * Hj : 0.0)) >= 2.0 * hm) f = -smin(-f, -(ze - hzv), 0.12);
                    }
                    double wb = clamp((std::fabs(tz) - 0.7) / 0.2, 0.0, 1.0);
                    wb = wb * wb * (3 - 2 * wb);
                    f = (1.0 - wb) * f + wb * f_round;
                    if (ACT[j] >= 0.5 && std::fabs(tz) <= 0.6) {
                        const double ww = clamp(0.45 * Wj, 0.8, 7.0) * 1.2 + 0.4;   // (the water's width, MakeRun's)
                        // (no wider than the passage's own floor: a canyon's foot is its bed, and a trough wider than it
                        // undercut the walls in a slot a sample tall)
                        const double ca = std::min(0.77 * ww, (KD[j] == VADOSE ? 0.42 : 1.0) * 0.5 * Wj + 0.1), cd = 0.8, ru = ua / ca;
                        if (ca >= hm && ru < 1.3) {
                            const double zc = az + t * bz - 0.3 + (KD[j] == PHREATIC ? (FL[j] - 0.06) * Hj : 0.0);
                            const double sl = 2.0 * cd * ru / ca;
                            const double fb = (zc - cd * (1.0 - ru * ru) - qz) / std::sqrt(1.0 + sl * sl);
                            f = smin(f, std::max(fb, qz - (zc + 0.3)), 0.2);
                        }
                    }
                    if (OPN[j] > 0.5) f = std::min(f, std::max(ua - 0.5 * Wj - 2.0, (az + t * bz - 0.3 + FL[j] * Hj) - qz));
                    if (P.collapse > 0 && wb < 0.5) {
                        double roof = az + t * bz - 0.3 + Hj, thick = G[j] - roof;
                        double hold = P.collapse * Wj * (1.0 + 0.7 * fbm3(qx + 311.0, qy - 97.0, 0.0, 30.0, P.seed + 44));
                        if (thick < hold && v > 0.5 * Hj)
                            f = std::min(f, ua - 0.42 * Wj - 0.15 * Wj * (v - 0.5 * Hj) / std::max(thick + 0.5 * Hj, 1.0));
                    }
                }
                (void)wgt_u;
                double wgt = std::exp(-std::max(f, 0.0) / 2.0);
                size_w += wgt * std::min(Wj, Hj); wsum += wgt; act_w += wgt * ACT[j];
                if (f < fmin) { fmin = f; zfloor = az + t * bz - 0.3 + (KD[j] == PHREATIC ? FL[j] * Hj : 0.0); }
                cur = std::min(cur, f);
            }
            if (cur < 1e8) best = best < 1e8 ? smin(best, cur, k_union) : cur;
            if (wsum > 0 && P.detail > 0) {
                double size = size_w / wsum;
                // the dissolution: each bed retreated by its own depth, above the floor's sediment
                double above = smooth01(clamp((qz - zfloor) / 0.6, 0.0, 1.0));
                // (and a ragged edge and face to every bed: +-0.12 m at ~2.5 m; without it a hard bed stood as a slab
                // of poured concrete, flat-faced and straight-edged)
                double ragged = 0.12 * fbm3s(qx, qy, qz, 2.5, P.seed + 88, h);
                // (as deep as the passage is large: a soft bed ~5 % of a 5 m tube's width back, its full depth only in
                // trunks over 16 m; a metre's ledge in a 5 m tube stacked its walls in slabs)
                best -= (rock.retreat_at(qx, qy, ze, P.detail > 0 ? blk : nullptr) * std::min(1.0, size / 16.0) + ragged) * above;
                // a parting's groove
                best -= P.groove * (0.07 / gw_groove) * std::exp(-(dp / gw_groove) * (dp / gw_groove)) * above;
                // pockets: dissolved into the rock where a slow 1.5 m noise runs high (never a bulge)
                if (P.pocket > 0 && best > -0.6 && best < 0.6)
                    best -= P.pocket * std::max(0.0, fbm3s(qx, qy, qz, pocket_wl, P.seed + 55, h) - 0.2) / 0.8 * above;
                if (P.rough > 0) best += P.rough * 0.5 * size * fbm3s(qx, qy, qz * 1.6, 3.0, P.seed + 66, 1.6 * h);
                // joints: fissures along the two sets, open only in stretches along each plane and closing within
                // a metre of the wall. Each is 0.2 m wide at most: under any grid here, so it is drawn as a flute as
                // wide as the step holds with the fissure's rock removed (0.2 m by 0.8 m deep), a line down the wall
                // by the eye and nothing far off (as slots they were rows of pinholes and loose slivers)
                if (best > -0.3 && best < 0.9 && qz > zfloor + 0.5) {
                    double open = smooth01(clamp((fbm3s(qx, qy, qz, 6.0, P.seed + 99, h, 2) + 0.05) / 0.3, 0.0, 1.0));
                    if (open > 0) {
                        double depth = std::max(best, 0.0);
                        double cut = ap * open * std::max(0.0, 1.0 - depth / 0.8) * 0.16 / (1.7725 * joint_w);
                        best -= std::min(cut, 0.5 * h) * std::exp(-(dj / joint_w) * (dj / joint_w));
                    }
                }
                // scallops where water runs
                if (P.scallop > 0 && scallop_amp > 0 && act_w / wsum > 0.5 && best > -0.4 && best < 0.4) {
                    double cell = scallop_cell;
                    int64_t a0 = int64_t(std::floor(qx / cell)), b0 = int64_t(std::floor(qy / cell)), c0 = int64_t(std::floor(qz / cell * 1.4));
                    double dmin = 1e9;
                    for (int64_t a = a0 - 1; a <= a0 + 1; ++a) for (int64_t b = b0 - 1; b <= b0 + 1; ++b) for (int64_t cc = c0 - 1; cc <= c0 + 1; ++cc) {
                        double fx = (a + 0.5 + 0.4 * hash3(a, b, cc, 1)) * cell, fy = (b + 0.5 + 0.4 * hash3(b, cc, a, 2)) * cell;
                        double fz = (cc + 0.5 + 0.4 * hash3(cc, a, b, 3)) * cell / 1.4;
                        double dd = (qx - fx) * (qx - fx) + (qy - fy) * (qy - fy) + (qz - fz) * (qz - fz) * 1.96;
                        dmin = std::min(dmin, dd);
                    }
                    double r = std::sqrt(dmin) / (0.62 * cell);
                    best -= P.scallop * scallop_amp * std::max(0.0, 1.0 - r * r);
                }
            }
            // the grown chambers (chambers.py: each a signed distance grid, + in rock), trilinear; the passages the
            // chamber's pile buried filled first (the band between the pile's bottom and top over each column). A grid
            // row is GRID_ROW values: origin, voxel, nx, ny, nz, its offset into grid_data, and its brick size: 0, the
            // distances whole then the pile's two planes; or B, the pile's planes, then one index per B^3 brick (-1 all
            // rock, -2 all open, else the brick's number) and the stored bricks, the distances clamped to
            // +-GRID_CLAMP (carve.sparse_grids: an 18 % share of a deep site's bricks, where the whole grids were
            // 1.2 GB in the game)
            for (int q = 0; q < n_grids; ++q) {
                const double* M = grid_meta + GRID_ROW * q;
                int cx = int(M[4]), cy = int(M[5]), cz = int(M[6]), bs = int(M[8]);
                double fx = (qx - M[0]) / M[3], fy = (qy - M[1]) / M[3], fz = (qz - M[2]) / M[3];
                const float* base = grid_data + size_t(M[7]);
                const float* lo = bs ? base : base + size_t(cx) * cy * cz;
                const float* hi = lo + size_t(cx) * cy;
                if (fx >= 0 && fy >= 0 && fx <= cx - 1 && fy <= cy - 1) {
                    size_t col = size_t(int(fx + 0.5)) * cy + size_t(int(fy + 0.5));
                    if (qz >= lo[col] && qz <= hi[col]) best = std::max(best, double(hi[col]) - qz);
                }
                if (fx < 0 || fy < 0 || fz < 0 || fx > cx - 1 || fy > cy - 1 || fz > cz - 1) continue;
                int i0 = std::min(int(fx), cx - 2), j0 = std::min(int(fy), cy - 2), k0 = std::min(int(fz), cz - 2);
                double ax = fx - i0, ay = fy - j0, az = fz - k0;
                const float* D = base;
                const int nby = bs ? (cy + bs - 1) / bs : 0, nbz = bs ? (cz + bs - 1) / bs : 0;
                const float* index = hi + size_t(cx) * cy;
                const float* pool = index + size_t(bs ? (cx + bs - 1) / bs : 0) * nby * nbz;
                auto at = [&](int i, int j, int k) {
                    if (!bs) return double(D[(size_t(i) * cy + j) * cz + k]);
                    float b = index[(size_t(i / bs) * nby + j / bs) * nbz + k / bs];
                    if (b < 0) return b < -1.5f ? -GRID_CLAMP : GRID_CLAMP;
                    return double(pool[size_t(b) * bs * bs * bs + (size_t(i % bs) * bs + j % bs) * bs + k % bs]);
                };
                double v = (1 - ax) * ((1 - ay) * ((1 - az) * at(i0, j0, k0) + az * at(i0, j0, k0 + 1)) +
                                       ay * ((1 - az) * at(i0, j0 + 1, k0) + az * at(i0, j0 + 1, k0 + 1))) +
                           ax * ((1 - ay) * ((1 - az) * at(i0 + 1, j0, k0) + az * at(i0 + 1, j0, k0 + 1)) +
                                 ay * ((1 - az) * at(i0 + 1, j0 + 1, k0) + az * at(i0 + 1, j0 + 1, k0 + 1)));
                // (the hall's walls as broken rock, not the 2 m grid's smooth faces: fracture relief at ~14 m and ~4 m,
                // each bed's own retreat with a ragged edge as the passages' walls have, and the joints open; where the
                // grid's surface is near)
                if (P.detail > 0 && v > -6.0 && v < 6.0) {
                    double ze_ = qz + und;
                    v += 2.2 * fbm3s(qx, qy, qz, 14.0, P.seed + 301, h, 3) + 0.8 * fbm3s(qx, qy, qz, 4.0, P.seed + 303, h, 2);
                    v -= 1.5 * rock.retreat_at(qx, qy, ze_, blk) + 0.25 * fbm3s(qx, qy, qz, pocket_wl, P.seed + 305, h, 2);
                    // (no open joints here: 0.35 m slots under 1.5 m voxels aliased into holes the daylight leaked
                    // through in flecks)
                }
                best = std::min(best, v);
            }
            // the giant chambers drawn by giants.py's rows (none where the chambers are grown)
            for (int k = 0; k < n_giants; ++k) best = std::min(best, giant_sdf(gr[k], qx, qy, qz, partings, np, giant_shaft != 0, rgz));
            double v;
            if (mode == 0) v = std::max(best, qz - gz);                // the void under the ground
            else if (mode == 1) {                                      // the rock
                double gt = gz - qz;
                if (P.outcrop > 0 && P.detail > 0) {
                    // on steep ground the thick hard beds stand out as cliff bands, gullies breaking them
                    double steep = clamp((ts - 0.47) / 0.3, 0.0, 1.0);
                    if (steep > 0) {
                        int b = rock.bed(ze);
                        double thick = (b > 0 && b < np) ? partings[b] - partings[b - 1] : 0.0;
                        double band = (hard[std::min(b, np)] && thick > 1.4) ? 1.0 : -0.25;
                        double gully = smooth01(clamp((fbm2(qx, qy, 70.0, P.seed + 77) + 0.15) / 0.3, 0.0, 1.0));
                        gt += P.outcrop * band * steep * gully * std::min(ts, 3.0);
                    }
                }
                v = std::min(gt, best);
            } else v = best;
            out[(size_t(ix) * ny + iy) * nz + iz] = v;
        }
    }
}

// The beds between the limestone's base and top: partings every 0.6-2.4 m (the inception horizons among them), each bed
// hard (a third: retreat rate 0.08-0.2, it stands as a ledge or a flat roof) or soft (1.0-1.4; an inception horizon's bed
// 1.6). Returns the number of partings (np; rates and hard have np + 1 entries), or -1 if cap is too small.
int carve_beds(double z_base, double z_top, int nhz, const double* horizons, uint64_t seed, int cap,
               double* partings, double* rates, uint8_t* hard) {
    caves::Rng r(seed);
    std::vector<double> z;
    double zz = z_base;
    while (zz < z_top) { zz += r.uniform(0.6, 2.4); z.push_back(zz); }
    for (int k = 0; k < nhz; ++k) z.push_back(horizons[k]);
    std::sort(z.begin(), z.end());
    int np = int(z.size());
    if (np + 1 > cap) return -1;
    for (int i = 0; i < np; ++i) partings[i] = z[i];
    for (int b = 0; b <= np; ++b) {
        bool h = r.uniform() < 0.33;
        hard[b] = h ? 1 : 0;
        rates[b] = h ? r.uniform(0.08, 0.2) : r.uniform(1.0, 1.4);
    }
    for (int k = 0; k < nhz; ++k) {
        int b = int(std::upper_bound(partings, partings + np, horizons[k]) - partings);
        if (b <= np) { rates[b] = 1.6; hard[b] = 0; }
    }
    return np;
}

// One joint set's planes with indices i0..i1: their positions (along the set's normal) and apertures.
void carve_joint_planes(const CarveRock* rp, int k, int64_t i0, int64_t i1, double* pos, double* ap) {
    const CarveRock& P = *rp;
    for (int64_t i = i0; i <= i1; ++i) {
        pos[i - i0] = i * P.joint_spacing + (hash3(i, k, 71, P.seed) * 0.5 + 0.5) * 0.6 * P.joint_spacing;
        ap[i - i0] = 0.3 + 0.7 * (hash3(i, k, 13, P.seed) * 0.5 + 0.5);
    }
}

// The giants' signed distance at points (n x 3) (for the maps, routes and explore's hubs).
void carve_giants(int n, const double* Q, int n_giants, const double* giants, int np, const double* partings, int shaft,
                  double* out) {
    const GiantRow* gr = reinterpret_cast<const GiantRow*>(giants);
    for (int i = 0; i < n; ++i) {
        double best = 1e9;
        for (int k = 0; k < n_giants; ++k) best = std::min(best, giant_sdf(gr[k], Q[3 * i], Q[3 * i + 1], Q[3 * i + 2], partings, np, shaft != 0));
        out[i] = best;
    }
}

// A giant chamber's floor height at points (n x 2).
void carve_giant_floor(int n, const double* XY, const double* giant, double* out) {
    const GiantRow& g = *reinterpret_cast<const GiantRow*>(giant);
    for (int i = 0; i < n; ++i) out[i] = giant_floor(g, XY[2 * i], XY[2 * i + 1]);
}

// The beds' height offset (undulation and joint-block throws) on a grid of columns, for the renderer's bed images.
void carve_undulation(double ox, double oy, int nx, int ny, double h, const CarveRock* rp, double* out) {
    Rock rock{*rp, nullptr, 0, nullptr, nullptr, nullptr, 0};
    for (int iy = 0; iy < ny; ++iy) for (int ix = 0; ix < nx; ++ix) out[size_t(iy) * nx + ix] = rock.und(ox + ix * h, oy + iy * h);
}

// A chamber's features for the views: the bridge (u, v, width, top; zeros if none) and its standing pillars
// (u, v, radius at mid-height) in the chamber's frame, at most max_p. Returns the pillar count.
int carve_giant_features(const double* row, double* bridge, int max_p, double* pillars) {
    const GiantRow& g = *reinterpret_cast<const GiantRow*>(row);
    bridge[0] = bridge[1] = bridge[2] = bridge[3] = 0.0;
    if (g.chasm_w > 0 && g.chasm_z < g.zb - 5.0) {
        GiantBridge br = giant_bridge(g);
        bridge[0] = br.u; bridge[1] = br.v; bridge[2] = br.w; bridge[3] = br.top;
    }
    int n = 0;
    if (g.pillar_d > 0 && g.pillar_r > 0) {
        int lim = int(std::ceil(g.a / g.pillar_d)) + 2;
        for (int j = 0; j < 2; ++j) for (int i = -lim; i <= lim && n < max_p; ++i) {
            double ui, vj, rs;
            if (giant_pillar(g, i, j, &ui, &vj, &rs)) {
                pillars[3 * n] = ui; pillars[3 * n + 1] = vj; pillars[3 * n + 2] = 0.85 * g.pillar_r * rs; ++n;
            }
        }
    }
    return n;
}

}  // extern "C"
