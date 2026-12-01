// The passage step's helpers (passages_native.cpp, and the post-process that seats the passages in the ground): the
// fine centreline's geometry (resample by a natural spline, legs along the joints, wander, stairs, meanders), scipy's
// filters ('reflect', 'nearest', 'wrap' edges, Gaussian truncated at 4 sigma), numpy's gradient, the standard normal's
// inverse, and bilinear sampling of a grid as scipy's map_coordinates(order=1, mode='nearest'). Standard library only.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "caves_rng.h"

namespace caves {

enum { PHREATIC_K = 0, VADOSE_K = 1, KEYHOLE_K = 2 };
using Vec = std::vector<double>;
enum Mode { REFLECT, NEAREST, WRAP };

inline int edge_index(int i, int n, Mode m) {
    if (i >= 0 && i < n) return i;
    if (m == NEAREST) return i < 0 ? 0 : n - 1;
    if (m == WRAP) { int r = i % n; return r < 0 ? r + n : r; }
    // reflect: d c b a | a b c d | d c b a
    int period = 2 * n;
    int r = i % period; if (r < 0) r += period;
    return r < n ? r : period - 1 - r;
}

inline Vec gauss1d(const Vec& x, double sigma, Mode m) {
    int n = int(x.size());
    if (n == 0 || sigma <= 0) return x;
    int rad = int(4.0 * sigma + 0.5);
    Vec w(2 * rad + 1); double sum = 0;
    for (int k = -rad; k <= rad; ++k) { w[k + rad] = std::exp(-0.5 * k * k / (sigma * sigma)); sum += w[k + rad]; }
    for (double& v : w) v /= sum;
    Vec y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double acc = 0;
        for (int k = -rad; k <= rad; ++k) acc += w[k + rad] * x[edge_index(i + k, n, m)];
        y[i] = acc;
    }
    return y;
}

inline Vec gradient(const Vec& f) {   // numpy.gradient, unit spacing
    int n = int(f.size()); Vec g(n, 0.0);
    if (n < 2) return g;
    g[0] = f[1] - f[0]; g[n - 1] = f[n - 1] - f[n - 2];
    for (int i = 1; i < n - 1; ++i) g[i] = 0.5 * (f[i + 1] - f[i - 1]);
    return g;
}

inline Vec gradient_x(const Vec& f, const Vec& x) {   // numpy.gradient with coordinates x (second order, uneven spacing)
    int n = int(f.size()); Vec g(n, 0.0);
    if (n < 2) return g;
    g[0] = (f[1] - f[0]) / (x[1] - x[0]); g[n - 1] = (f[n - 1] - f[n - 2]) / (x[n - 1] - x[n - 2]);
    for (int i = 1; i < n - 1; ++i) {
        double hl = x[i] - x[i - 1], hr = x[i + 1] - x[i];
        g[i] = (hl * hl * f[i + 1] - hr * hr * f[i - 1] + (hr * hr - hl * hl) * f[i]) / (hl * hr * (hl + hr));
    }
    return g;
}

inline Vec cumlen(const Vec& X, const Vec& Y, const Vec& Z, bool plan) {
    int n = int(X.size()); Vec s(n, 0.0);
    for (int i = 1; i < n; ++i) {
        double dx = X[i] - X[i - 1], dy = Y[i] - Y[i - 1], dz = plan ? 0.0 : Z[i] - Z[i - 1];
        s[i] = s[i - 1] + std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    return s;
}

inline double interp(double t, const Vec& xp, const Vec& fp) {   // numpy.interp
    int n = int(xp.size());
    if (t <= xp[0]) return fp[0];
    if (t >= xp[n - 1]) return fp[n - 1];
    int j = int(std::upper_bound(xp.begin(), xp.end(), t) - xp.begin()) - 1;
    double d = xp[j + 1] - xp[j];
    return d > 0 ? fp[j] + (fp[j + 1] - fp[j]) * (t - xp[j]) / d : fp[j];
}

// a natural cubic spline through (d, y), evaluated at t
inline Vec spline(const Vec& d, const Vec& y, const Vec& t) {
    int n = int(d.size());
    Vec M(n, 0.0);
    if (n >= 3) {
        Vec a(n, 0.0), b(n, 1.0), c(n, 0.0), r(n, 0.0);
        for (int i = 1; i < n - 1; ++i) {
            double h0 = d[i] - d[i - 1], h1 = d[i + 1] - d[i];
            a[i] = h0 / 6.0; b[i] = (h0 + h1) / 3.0; c[i] = h1 / 6.0;
            r[i] = (y[i + 1] - y[i]) / h1 - (y[i] - y[i - 1]) / h0;
        }
        for (int i = 1; i < n; ++i) { double m = a[i] / b[i - 1]; b[i] -= m * c[i - 1]; r[i] -= m * r[i - 1]; }
        M[n - 1] = r[n - 1] / b[n - 1];
        for (int i = n - 2; i >= 0; --i) M[i] = (r[i] - c[i] * M[i + 1]) / b[i];
        M[0] = 0; M[n - 1] = 0;
    }
    Vec out(t.size());
    for (size_t k = 0; k < t.size(); ++k) {
        double tt = std::min(std::max(t[k], d[0]), d[n - 1]);
        int j = int(std::upper_bound(d.begin(), d.end(), tt) - d.begin()) - 1;
        j = std::min(std::max(j, 0), n - 2);
        double h = d[j + 1] - d[j], A = (d[j + 1] - tt) / h, B = (tt - d[j]) / h;
        out[k] = A * y[j] + B * y[j + 1] + ((A * A * A - A) * M[j] + (B * B * B - B) * M[j + 1]) * h * h / 6.0;
    }
    return out;
}

struct Path { Vec x, y, z; size_t size() const { return x.size(); } };

// sections.resample_branch
inline Path resample(const Path& Q, double step, Vec& t) {
    Vec d = cumlen(Q.x, Q.y, Q.z, false);
    int n = int(Q.size());
    bool strict = true;
    for (int i = 1; i < n; ++i) if (d[i] - d[i - 1] < 1e-9) strict = false;
    Path out;
    if (n < 3 || d[n - 1] < 2 * step || !strict) {
        int m = std::max(2, int(d[n - 1] / step) + 1);
        t.resize(m);
        for (int i = 0; i < m; ++i) t[i] = d[n - 1] * i / (m - 1);
        for (double tt : t) { out.x.push_back(interp(tt, d, Q.x)); out.y.push_back(interp(tt, d, Q.y)); out.z.push_back(interp(tt, d, Q.z)); }
        return out;
    }
    int m = int(d[n - 1] / step) + 1;
    t.resize(m);
    for (int i = 0; i < m; ++i) t[i] = m > 1 ? d[n - 1] * i / (m - 1) : 0.0;
    out.x = spline(d, Q.x, t); out.y = spline(d, Q.y, t); out.z = spline(d, Q.z, t);
    double zlo = *std::min_element(Q.z.begin(), Q.z.end()), zhi = *std::max_element(Q.z.begin(), Q.z.end());
    for (double& v : out.z) v = std::min(std::max(v, zlo), zhi);
    return out;
}

// sections.kinked
inline Path kinked(const Path& C, const Vec& joints, caves::Rng& rng, double median = 70.0, double sigma = 0.6,
            double lo = 25.0, double hi = 220.0, double reach_deg = 35.0, double off_max = 20.0) {
    int n = int(C.size());
    Vec s = cumlen(C.x, C.y, C.z, true);
    if (n < 2 || s[n - 1] < 2 * lo) return C;
    std::vector<std::pair<double, double>> J;
    for (double a : joints) { J.push_back({std::sin(a), std::cos(a)}); J.push_back({-std::sin(a), -std::cos(a)}); }
    auto N01 = [&](caves::Rng& r) { return r.normal(); };
    auto U = [&](double a, double b) { return rng.uniform(a, b); };
    auto on_path = [&](double t) { return std::make_pair(interp(t, s, C.x), interp(t, s, C.y)); };
    auto rot = [](std::pair<double, double> v, double deg) {
        double a = deg * M_PI / 180.0;
        return std::make_pair(v.first * std::cos(a) + v.second * std::sin(a), -v.first * std::sin(a) + v.second * std::cos(a));
    };
    std::vector<std::pair<double, double>> pts{{C.x[0], C.y[0]}};
    Vec prog{0.0};
    double cur = 0.0;
    bool have_prev = false; std::pair<double, double> prev{0, 0};
    for (int it = 0; it < 400; ++it) {
        double Lg = std::min(std::max(std::exp(std::log(median) + sigma * N01(rng)), lo), hi);
        double ts = std::min(s[n - 1], cur + Lg);
        auto tgt = on_path(ts);
        double dx = tgt.first - pts.back().first, dy = tgt.second - pts.back().second, dist = std::hypot(dx, dy);
        if (ts >= s[n - 1] && dist < 1.2 * Lg) break;
        if (dist < 1e-6) { cur = ts; continue; }
        std::pair<double, double> u{dx / dist, dy / dist};
        int kbest = 0; double cb = -2;
        for (size_t k = 0; k < J.size(); ++k) { double c = J[k].first * u.first + J[k].second * u.second; if (c > cb) { cb = c; kbest = int(k); } }
        std::pair<double, double> v; double step_len;
        if (cb >= std::cos(reach_deg * M_PI / 180.0)) { v = rot(J[kbest], U(-8, 8)); step_len = std::min(Lg, dist * cb); }
        else { v = rot(u, std::min(std::max(16.0 * N01(rng), -30.0), 30.0)); step_len = std::min(Lg, dist); }
        if (have_prev && v.first * prev.first + v.second * prev.second < -0.35) { v = u; step_len = std::min(Lg, dist); }
        double nx = pts.back().first + v.first * step_len, ny = pts.back().second + v.second * step_len;
        int w0 = int(std::lower_bound(s.begin(), s.end(), cur) - s.begin());
        int w1 = int(std::lower_bound(s.begin(), s.end(), std::min(s[n - 1], cur + 2 * hi)) - s.begin()) + 1;
        w1 = std::min(std::max(w1, w0 + 1), n);
        int j = w0; double bd = 1e300;
        for (int i = w0; i < w1; ++i) { double d2 = (C.x[i] - nx) * (C.x[i] - nx) + (C.y[i] - ny) * (C.y[i] - ny); if (d2 < bd) { bd = d2; j = i; } }
        double ox = nx - C.x[j], oy = ny - C.y[j], dn = std::hypot(ox, oy);
        if (dn > off_max) { nx = C.x[j] + ox * off_max / dn; ny = C.y[j] + oy * off_max / dn; }
        if (s[j] <= cur + 1.0) { cur = ts; continue; }
        pts.push_back({nx, ny}); prog.push_back(s[j]); cur = s[j]; prev = v; have_prev = true;
        if (cur >= s[n - 1] - 1e-6) break;
    }
    if (prog.back() >= s[n - 1] - 1e-6) { pts.pop_back(); prog.pop_back(); }
    pts.push_back({C.x[n - 1], C.y[n - 1]}); prog.push_back(s[n - 1]);
    Vec px, py;
    for (auto& p : pts) { px.push_back(p.first); py.push_back(p.second); }
    Path out = C;
    for (int i = 0; i < n; ++i) { out.x[i] = interp(s[i], prog, px); out.y[i] = interp(s[i], prog, py); }
    if (n > 12) {
        Vec sx = gauss1d(out.x, 4.0, NEAREST), sy = gauss1d(out.y, 4.0, NEAREST);
        for (int i = 0; i < n; ++i) {
            double ramp = std::min(std::max(std::min(i, n - 1 - i) / 6.0, 0.0), 1.0);
            out.x[i] = out.x[i] * (1 - ramp) + sx[i] * ramp; out.y[i] = out.y[i] * (1 - ramp) + sy[i] * ramp;
        }
    }
    Vec so = cumlen(out.x, out.y, out.z, false);
    int m = std::max(2, int(std::lround(so[n - 1])) + 1);
    Path res;
    for (int i = 0; i < m; ++i) {
        double tt = so[n - 1] * i / (m - 1);
        res.x.push_back(interp(tt, so, out.x)); res.y.push_back(interp(tt, so, out.y)); res.z.push_back(interp(tt, so, out.z));
    }
    return res;
}

// sections.wander
inline void wander(Path& C, caves::Rng& rng, const Vec& lams, const Vec& amps) {
    int n = int(C.size());
    if (n < 8) return;
    Vec s = cumlen(C.x, C.y, C.z, false);
    Vec bx = gauss1d(C.x, 15.0, NEAREST), by = gauss1d(C.y, 15.0, NEAREST);
    Vec tx = gradient(bx), ty = gradient(by);
    Vec gz = gradient(C.z), gs = gradient(s);
    Vec off(n, 0.0);
    for (size_t k = 0; k < lams.size(); ++k) {
        double lam = lams[k], sig = std::max(lam / 4.0, 1.0);
        int m = n + int(8 * sig);
        Vec x(m); for (double& v : x) v = rng.normal();
        Vec f = gauss1d(x, sig, WRAP);
        f.resize(n);
        double mean = 0; for (double v : f) mean += v; mean /= n;
        double var = 0; for (double v : f) var += (v - mean) * (v - mean);
        double sd = std::max(std::sqrt(var / n), 1e-9);
        for (int i = 0; i < n; ++i) {
            double taper = std::min(std::max(std::min(s[i], s[n - 1] - s[i]) / (0.5 * lam), 0.0), 1.0);
            off[i] += amps[k] * lam * f[i] / sd * taper;
        }
    }
    for (int i = 0; i < n; ++i) {
        double tn = std::max(std::hypot(tx[i], ty[i]), 1e-9);
        double nxv = -ty[i] / tn, nyv = tx[i] / tn;
        double dz = std::fabs(gz[i]) / std::max(gs[i], 1e-9);
        double flat = std::min(std::max(1.5 - 2.5 * dz, 0.0), 1.0);
        C.x[i] += nxv * off[i] * flat; C.y[i] += nyv * off[i] * flat;
    }
}

// A shaft as a series of pitches, as alpine shafts are: a vertical run of the path (a lattice shaft, plumb for hundreds of
// metres) broken into drops of 6-90 m (log-normal, median 22 m), each a few degrees off vertical, with a ledge or a
// meander between them that runs 5-45 m sideways along a joint and falls 0.3-1 of that. The run's ends stay where they
// were (the galleries above and below meet it there). The path comes back resampled at 1 m (its point count changes, as
// kinked's does). Native only: the Python reference has no pitches.
inline Path pitches(const Path& C, const Vec& joints, caves::Rng& rng, double steep = 0.85, int min_run = 15) {
    int n = int(C.size());
    if (n < min_run) return C;
    Vec gz(n);
    for (int i = 0; i < n; ++i) {
        int a = std::max(i - 1, 0), b = std::min(i + 1, n - 1);
        double dl = std::sqrt((C.x[b] - C.x[a]) * (C.x[b] - C.x[a]) + (C.y[b] - C.y[a]) * (C.y[b] - C.y[a]) + (C.z[b] - C.z[a]) * (C.z[b] - C.z[a]));
        gz[i] = dl > 1e-9 ? std::fabs(C.z[b] - C.z[a]) / dl : 0.0;
    }
    auto U = [&](double a, double b) { return rng.uniform(a, b); };
    auto N01 = [&]() { return rng.normal(); };
    Path out;
    bool changed = false;
    int i = 0;
    while (i < n) {
        if (gz[i] <= steep) { out.x.push_back(C.x[i]); out.y.push_back(C.y[i]); out.z.push_back(C.z[i]); ++i; continue; }
        int i0 = i; while (i < n && gz[i] > steep) ++i; int i1 = i - 1;
        if (i1 - i0 + 1 < min_run) {
            for (int k = i0; k <= i1; ++k) { out.x.push_back(C.x[k]); out.y.push_back(C.y[k]); out.z.push_back(C.z[k]); }
            continue;
        }
        // the run's own line (its points by height), and the pitches' nodes along it
        double zt = C.z[i0], zb = C.z[i1], sg = zb < zt ? -1.0 : 1.0, D = std::fabs(zb - zt);
        auto base = [&](double z) {   // the run's x, y at height z
            double f = D > 1e-9 ? std::fabs(z - zt) / D : 0.0;
            int k = std::min(i0 + int(f * (i1 - i0)), i1 - 1); k = std::max(k, i0);
            double t = (f * (i1 - i0)) - (k - i0); t = std::min(std::max(t, 0.0), 1.0);
            return std::make_pair(C.x[k] * (1 - t) + C.x[k + 1] * t, C.y[k] * (1 - t) + C.y[k + 1] * t);
        };
        std::vector<std::array<double, 3>> nodes;   // (offset x, offset y, depth below the run's top)
        double d = 0, ox = 0, oy = 0;
        nodes.push_back({0, 0, 0});
        while (true) {
            double L = std::min(std::max(std::exp(std::log(22.0) + 0.6 * N01()), 6.0), 90.0);
            if (d + L > D - 6.0) break;
            double tilt = U(0.02, 0.12) * L, ta = U(0, 2 * M_PI);
            d += L; ox += tilt * std::cos(ta); oy += tilt * std::sin(ta);
            nodes.push_back({ox, oy, d});
            double j = joints.empty() ? 0.0 : joints[size_t(rng.below(joints.size()))];
            // (the meander between two pitches 5-45 m along a joint, as in an alpine shaft series: at 3-18 m a 2 km
            // series stood plumb at a site's scale, a scaffold of verticals)
            double m = U(5.0, 45.0) * (rng.below(2) ? 1.0 : -1.0);
            double jx = std::sin(j), jy = std::cos(j);   // (a joint's strike: its azimuth from north)
            // (falling 0.3-1 of its run, 17-45 degrees: at a fifth, about 11, the shafts drew as right-angled stairs and
            // the deep site had 11 % of its length at 10-45 degrees to Migovec's 45 %, reviewer round 8)
            double fall = std::min(U(0.3, 1.0) * std::fabs(m), std::max(D - 6.0 - d, 0.0));
            d += fall; ox += m * jx; oy += m * jy;
            nodes.push_back({ox, oy, d});
        }
        nodes.push_back({0, 0, D});
        // the offsets pinned at both ends: the drift taken back evenly with depth
        double ex = nodes[nodes.size() - 2][0], ey = nodes[nodes.size() - 2][1], ed = std::max(nodes[nodes.size() - 2][2], 1e-9);
        if (nodes.size() > 2) {
            for (size_t k = 1; k + 1 < nodes.size(); ++k) { double f = nodes[k][2] / ed; nodes[k][0] -= ex * f * 0.7; nodes[k][1] -= ey * f * 0.7; }
        }
        // the nodes as a 1 m path
        for (size_t k = 0; k + 1 < nodes.size(); ++k) {
            auto b0 = base(zt + sg * nodes[k][2]), b1 = base(zt + sg * nodes[k + 1][2]);
            double x0 = b0.first + nodes[k][0], y0 = b0.second + nodes[k][1], z0 = zt + sg * nodes[k][2];
            double x1 = b1.first + nodes[k + 1][0], y1 = b1.second + nodes[k + 1][1], z1 = zt + sg * nodes[k + 1][2];
            double len = std::sqrt((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0) + (z1 - z0) * (z1 - z0));
            int m = std::max(1, int(std::lround(len)));
            for (int q = 0; q < m; ++q) {
                double t = double(q) / m;
                out.x.push_back(x0 + (x1 - x0) * t); out.y.push_back(y0 + (y1 - y0) * t); out.z.push_back(z0 + (z1 - z0) * t);
            }
        }
        out.x.push_back(C.x[i1]); out.y.push_back(C.y[i1]); out.z.push_back(C.z[i1]);
        changed = true;
    }
    return changed ? out : C;
}

// sections.stairs
inline void stairs(Path& C, caves::Rng& rng, double steep = 0.45, double dlo = 6.0, double dhi = 20.0) {
    int n = int(C.size());
    if (n < 2) return;
    Vec s = cumlen(C.x, C.y, C.z, true);
    Vec xs(n); for (int i = 0; i < n; ++i) xs[i] = s[i] + 1e-9 * i;
    Vec zf(n);
    for (int i = 0; i < n; ++i) { double acc = 0; for (int k = -4; k <= 4; ++k) acc += C.z[edge_index(i + k, n, REFLECT)]; zf[i] = acc / 9.0; }
    Vec g = gradient_x(zf, xs);
    std::vector<uint8_t> run(n);
    for (int i = 0; i < n; ++i) run[i] = std::fabs(g[i]) > steep;
    auto dil = [&](const std::vector<uint8_t>& a) { std::vector<uint8_t> b(n, 0); for (int i = 0; i < n; ++i) b[i] = a[i] || (i > 0 && a[i - 1]) || (i < n - 1 && a[i + 1]); return b; };
    auto ero = [&](const std::vector<uint8_t>& a) { std::vector<uint8_t> b(n, 0); for (int i = 0; i < n; ++i) b[i] = a[i] && i > 0 && a[i - 1] && i < n - 1 && a[i + 1]; return b; };
    for (int k = 0; k < 3; ++k) run = dil(run);
    for (int k = 0; k < 3; ++k) run = ero(run);
    Vec z = C.z;
    auto U = [&](double a, double b) { return rng.uniform(a, b); };
    int i = 0;
    while (i < n) {
        if (!run[i]) { ++i; continue; }
        int i0 = i; while (i < n && run[i]) ++i; int i1 = i - 1;
        if (i1 - i0 < 4) continue;
        double z0 = z[i0], z1 = z[i1], D = z0 - z1;
        if (std::fabs(D) < 4) continue;
        double sgn = D > 0 ? 1.0 : -1.0; D = std::fabs(D);
        int steps = std::max(1, int(std::lround(D / U(dlo, dhi))));
        Vec edges;
        if (steps > 1) { for (int k = 0; k < steps; ++k) edges.push_back(U(0.15, 0.85)); std::sort(edges.begin(), edges.end()); }
        else edges.push_back(0.5);
        for (int k = i0; k <= i1; ++k) {
            double frac = (s[k] - s[i0]) / std::max(s[i1] - s[i0], 1e-9), level = 0;
            for (double e : edges) level += 1.0 / (1.0 + std::exp(-(frac - e) / 0.012));
            level /= steps;
            z[k] = z0 - sgn * D * level;
        }
    }
    C.z = z;
}

// sections.meander (with W and fac per point)
inline void meander(Path& C, const double* W, const double* fac, caves::Rng& rng, const double* scales, int n_scales) {
    int n = int(C.size());
    if (n < 8) return;
    Vec Tx = gradient(C.x), Ty = gradient(C.y), Tz = gradient(C.z);
    Vec bx = gauss1d(C.x, 8.0, NEAREST), by = gauss1d(C.y, 8.0, NEAREST);
    Vec tbx = gradient(bx), tby = gradient(by);
    auto radius = [&](double smooth) {
        Vec qx = gauss1d(C.x, smooth, NEAREST), qy = gauss1d(C.y, smooth, NEAREST);
        Vec tx = gradient(qx), ty = gradient(qy);
        Vec ang(n); for (int i = 0; i < n; ++i) ang[i] = std::atan2(ty[i], tx[i]);
        for (int i = 1; i < n; ++i) {   // numpy.unwrap
            double d = ang[i] - ang[i - 1];
            double dd = std::fmod(d + M_PI, 2 * M_PI); if (dd < 0) dd += 2 * M_PI; dd -= M_PI;
            if (dd == -M_PI && d > 0) dd = M_PI;
            ang[i] = ang[i - 1] + dd;
        }
        Vec ga = gradient(ang), cv(n);
        for (int i = 0; i < n; ++i) cv[i] = std::fabs(ga[i]) / std::max(std::hypot(tx[i], ty[i]), 1e-6);
        Vec R(n);
        for (int i = 0; i < n; ++i) {
            double mx = 0; for (int k = std::max(0, i - 7); k <= std::min(n - 1, i + 7); ++k) mx = std::max(mx, cv[k]);
            R[i] = 1.0 / std::max(mx, 1e-6);
        }
        return R;
    };
    Vec R8 = radius(8.0), R2 = radius(2.0);
    Vec s = cumlen(C.x, C.y, C.z, false);
    Vec off(n, 0.0);
    for (int k = 0; k < n_scales; ++k) {
        double wpw = scales[3 * k], apw = scales[3 * k + 1], shortest = scales[3 * k + 2];
        Vec lam(n), dphase(n), noise(n);
        for (int i = 0; i < n; ++i) lam[i] = std::max(wpw * W[i], shortest);
        for (int i = 0; i < n; ++i) dphase[i] = 2 * M_PI * (i == 0 ? s[0] : s[i] - s[i - 1]) / lam[i] + rng.normal(0.0, 0.10);
        double ph0 = rng.uniform(0, 2 * M_PI);
        for (double& v : noise) v = rng.normal(0.0, 3.0);
        Vec drift = gauss1d(noise, 25.0, REFLECT);
        // a negative amplitude: straight legs between kinks instead of a wave. Each leg about half a wavelength (0.6-1.4
        // of it), its far end thrown 0.4-1 of the amplitude to one side, usually the other side from the last (a
        // passage along two joint sets: the survey's straight runs and corners. As a sine at 12 m the small passages'
        // wiggle read as a uniform sawtooth, noise, round 8)
        Vec wave(n);
        if (apw < 0) {
            double at = 0.0, next = 0.0, prev_s = s[0], prev_v = 0.0, next_v = 0.0;
            int side = rng.uniform(0, 1) < 0.5 ? -1 : 1;
            for (int i = 0; i < n; ++i) {
                while (s[i] >= next) {
                    prev_s = next; prev_v = next_v; at = next;
                    next = at + 0.5 * lam[i] * rng.uniform(0.6, 1.4);
                    side = rng.uniform(0, 1) < 0.75 ? -side : side;
                    next_v = side * rng.uniform(0.4, 1.0);
                }
                wave[i] = prev_v + (next_v - prev_v) * (s[i] - prev_s) / std::max(next - prev_s, 1e-9);
            }
        } else {
            double phase = ph0;
            for (int i = 0; i < n; ++i) { phase += dphase[i]; wave[i] = std::sin(phase); }
        }
        for (int i = 0; i < n; ++i) {
            double tn = std::max(std::sqrt(Tx[i] * Tx[i] + Ty[i] * Ty[i] + Tz[i] * Tz[i]), 1e-9);
            double flat = std::min(std::max(1.5 - 3.0 * std::fabs(Tz[i]) / tn, 0.0), 1.0);
            double A = std::fabs(apw) * lam[i] * flat * std::min(std::max(1.0 + 0.35 * drift[i], 0.3), 1.7) * (fac ? fac[i] : 1.0);
            double taper = std::min(std::max(std::min(s[i], s[n - 1] - s[i]) / std::max(0.5 * lam[i], 1.0), 0.0), 1.0);
            off[i] += A * wave[i] * taper;
        }
    }
    for (int i = 0; i < n; ++i) {
        double cap = 0.5 * std::min(R8[i], R2[i]);
        double o = std::min(std::max(off[i], -cap), cap);
        double tn = std::max(std::hypot(tbx[i], tby[i]), 1e-9);
        C.x[i] += -tby[i] / tn * o; C.y[i] += tbx[i] / tn * o;
    }
}



inline double norm_ppf(double p) {   // the standard normal's inverse CDF (Acklam's rational approximation, rel. error < 1.2e-9)
    static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
    static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
    const double pl = 0.02425;
    if (p < pl) { double q = std::sqrt(-2 * std::log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    if (p > 1 - pl) { double q = std::sqrt(-2 * std::log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    double q = p - 0.5, r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

inline double bilinear(const double* G, int ny, int nx, double dx, double x, double y) {   // scipy map_coordinates order 1, 'nearest'
    double c = x / dx - 0.5, r = y / dx - 0.5;
    c = std::min(std::max(c, 0.0), nx - 1.0); r = std::min(std::max(r, 0.0), ny - 1.0);
    int c0 = std::min(int(c), nx - 2), r0 = std::min(int(r), ny - 2);
    if (nx < 2 || ny < 2) return G[0];
    double fc = c - c0, fr = r - r0;
    const double* q = G + size_t(r0) * nx + c0;
    return (q[0] * (1 - fc) + q[1] * fc) * (1 - fr) + (q[nx] * (1 - fc) + q[nx + 1] * fc) * fr;
}

inline Vec uniform1d(const Vec& x, int size) {   // scipy uniform_filter1d, 'reflect'
    int n = int(x.size()); Vec y(n, 0.0);
    int lo = -(size / 2), hi = size - 1 - size / 2;
    for (int i = 0; i < n; ++i) { double a = 0; for (int k = lo; k <= hi; ++k) a += x[edge_index(i + k, n, REFLECT)]; y[i] = a / size; }
    return y;
}

}  // namespace caves
