"""Cliff retreat above a debris-covered slope on a height grid.

The rule set of Ward, Berlin & Anderson (2011), "Sediment dynamics below retreating cliffs", Earth Surf. Process.
Landforms 36, 1023-1043, written anew from the paper's appendix and Tables II and III. The authors' code was not read.
The paper says of its own constants that they "are chosen to produce the desired behavior and have no direct physical
meaning".

State per cell: bedrock height, rockfall debris thickness (a rock of its own class), regolith thickness.
One step, in this order:

1. D-infinity slopes and upstream areas (Tarboton 1997) on the surface.
2. Regolith production from the rock at the surface, falling off exponentially with regolith thickness.
3. Regolith removal: a mobile layer (at most `mobile_h`) moves at `kappa * S + kt * A * S`; a share is taken out of
   the system in suspension, in proportion to `A * S` up to a reference. No more than the regolith present can leave.
4. Stream-power incision of the rock at the surface, `k * A * S * (W / dx)` with `W = c1 * sqrt(A)`, for the part
   of the step in which the cell is bare. What it cuts joins the regolith.
5. Cliff failure, by one of two rules (see `RULES`), and the spreading of the failed rock as debris.

Choices the paper does not fix are listed in docs/atlas_deviations.md (D5 onwards).

Cells flagged `fixed` are held: they keep their height (or move at `fixed_rate`), carry no regolith or debris, and
whatever reaches them leaves the system. The grid is periodic in x; `shift` rows of offset at the wrap make a strip
that is periodic along a direction turned from the grid axis (a cell at column c + W is the cell at column c,
`shift` rows lower).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from physics.engine import RockClass

# The two failure rules compared at contract step 1.3. The one that fails the canonical tests is deleted.
RULES = {"slope_threshold": 0, "undermining": 1}


@dataclass(frozen=True)
class RetreatParams:
    """Table II of Ward et al. (2011) unless a line says otherwise."""

    dt_yr: float = 1.0
    stream_width_coeff: float = 0.01      # W = c1 * A^0.5
    kappa_m_yr: float = 0.1               # regolith transport coefficient, linear in slope
    kt: float = 0.001                     # fluvial bedload transport efficiency, 1/(m/yr); area and slope exponents 1
    mobile_h_m: float = 0.05              # maximum thickness of the mobile layer
    susp_area_m2: float = 7.0e4           # reference area for suspension
    susp_slope: float = 0.1               # slope at which the whole mobile layer is suspended at the reference area
    source_curv: float = 0.0              # curvature below which a cell can be a rockfall source, 1/m
    depo_angle_deg: float = 30.0          # debris lands within this angle of the source's aspect
    depo_dist_star_m: float = 100.0       # e-folding distance of debris weight
    depo_curv_star: float = 0.25          # curvature scale of debris weight, 1/m
    depo_slope_max: float = 1.1           # no debris lands on steeper ground
    depo_slope_floor: float = 0.1         # not in the paper: floor on slope in the 1/slope weight (deviation D7)
    depo_reach_m: float = 1000.0          # not in the paper: debris weight is cut off here, at exp(-10) (deviation D9)
    # The undermining rule of physics/native/yomi_cliff_bench.h, constants as they stand there. None has a source.
    um_rate: float = 0.00045              # notch advance per metre of undercut per year
    um_undercut_m: float = 2.0            # a neighbour's rock must lie this far below the unit's base
    um_buttress_m: float = 4.0            # debris standing this far above the base stops the notch


@njit(cache=True, nogil=True)
def _neighbours(H, W, shift):
    """Index of each cell's eight neighbours, counter-clockwise from east; -1 outside the grid."""
    dc = np.array([1, 1, 0, -1, -1, -1, 0, 1])
    dr = np.array([0, 1, 1, 1, 0, -1, -1, -1])
    nb = np.full((H * W, 8), -1, np.int32)
    for r in range(H):
        for c in range(W):
            for k in range(8):
                cc = c + dc[k]
                rr = r + dr[k]
                if cc >= W:
                    cc -= W
                    rr -= shift
                elif cc < 0:
                    cc += W
                    rr += shift
                if 0 <= rr < H:
                    nb[r * W + c, k] = rr * W + cc
    return nb


# Tarboton's eight facets: slot of the cardinal neighbour, slot of the diagonal neighbour.
_F1 = np.array([0, 2, 2, 4, 4, 6, 6, 0])
_F2 = np.array([1, 1, 3, 3, 5, 5, 7, 7])
_UX = np.array([1.0, 1.0, 0.0, -1.0, -1.0, -1.0, 0.0, 1.0])
_UY = np.array([0.0, 1.0, 1.0, 1.0, 0.0, -1.0, -1.0, -1.0])


@njit(cache=True, nogil=True)
def _dinf(i, z, nb, inv_dx):
    """Steepest downward facet of cell i: slope, the two receivers, the share to the second, the unit direction."""
    z0 = z[i]
    best = 0.0
    bf = -1
    bflag = 0
    bs1 = 0.0
    bs2 = 0.0
    for f in range(8):
        j1 = nb[i, _F1[f]]
        j2 = nb[i, _F2[f]]
        if j1 < 0 or j2 < 0:
            continue
        s1 = (z0 - z[j1]) * inv_dx
        s2 = (z[j1] - z[j2]) * inv_dx
        if s2 <= 0.0:
            s = s1
            flag = 0
        elif s2 >= s1:
            s = (z0 - z[j2]) * inv_dx * 0.7071067811865476
            flag = 2
        else:
            s = math.sqrt(s1 * s1 + s2 * s2)
            flag = 1
        if s > best:
            best = s
            bf = f
            bflag = flag
            bs1 = s1
            bs2 = s2
    if bf < 0:
        return 0.0, -1, -1, 0.0, 0.0, 0.0
    k1 = _F1[bf]
    k2 = _F2[bf]
    # Unit vectors along the cardinal edge and across it, towards the diagonal neighbour.
    ux = _UX[k1]
    uy = _UY[k1]
    px = _UX[k2] - ux
    py = _UY[k2] - uy
    if bflag == 0:
        p2 = 0.0
        dx_ = ux
        dy_ = uy
    elif bflag == 2:
        p2 = 1.0
        dx_ = (ux + px) * 0.7071067811865476
        dy_ = (uy + py) * 0.7071067811865476
    else:
        # kernel: Tarboton (1997) shares flow between the two receivers by the angle within the facet
        p2 = math.atan2(bs2, bs1) / 0.7853981633974483
        dx_ = (bs1 * ux + bs2 * px) / best
        dy_ = (bs1 * uy + bs2 * py) / best
    return best, nb[i, k1], nb[i, k2], p2, dx_, dy_


@njit(cache=True, nogil=True)
def _laplacian(i, z, nb, inv_dx2):
    """Four-neighbour curvature; positive in a hollow."""
    e = nb[i, 0]
    n = nb[i, 2]
    w = nb[i, 4]
    s = nb[i, 6]
    if e < 0 or n < 0 or w < 0 or s < 0:
        return 0.0
    return (z[e] + z[n] + z[w] + z[s] - 4.0 * z[i]) * inv_dx2


@njit(cache=True, nogil=True)
def _unit_of(zs, contacts):
    u = 0
    for k in range(contacts.shape[0]):
        if zs > contacts[k]:
            u = k + 1
    return u


@njit(cache=True, nogil=True)
def _spread(i, vol_h, ax, ay, z_src, z, slope, nb, fixed, H, W, shift, dx, reach_cells, cos_cut,
            dist_star, curv_star, slope_max, slope_floor, dnew, tgt, wgt):
    """Spread a failed thickness `vol_h` from cell i over the cells below it, by the paper's weights.

    Returns (placed, exported thickness). `placed` is False when no cell qualifies; nothing is changed then.
    """
    r0 = i // W
    c0 = i - r0 * W
    inv_dx2 = 1.0 / (dx * dx)
    n = 0
    wsum = 0.0
    R2 = reach_cells * reach_cells
    for dr in range(-reach_cells, reach_cells + 1):
        for dc in range(-reach_cells, reach_cells + 1):
            d2 = dr * dr + dc * dc
            if d2 == 0 or d2 > R2:
                continue
            d = math.sqrt(d2)
            if dc * ax + dr * ay < cos_cut * d:
                continue
            cc = c0 + dc
            rr = r0 + dr
            while cc >= W:
                cc -= W
                rr -= shift
            while cc < 0:
                cc += W
                rr += shift
            if rr < 0 or rr >= H:
                continue
            j = rr * W + cc
            if z[j] >= z_src:
                continue
            sj = slope[j]
            if sj > slope_max:
                continue
            if sj < slope_floor:
                sj = slope_floor
            lap = 0.0 if fixed[j] else _laplacian(j, z, nb, inv_dx2)
            # kernel: Ward et al. (2011) appendix, debris weight: exp(-distance / distStar) / slope, times a
            # curvature term that goes to 0 at -curvStar and to 1 at +curvStar (logistic form: deviation D6)
            w = math.exp(-d * dx / dist_star) / sj / (1.0 + math.exp(-4.0 * lap / curv_star))
            if w <= 0.0:
                continue
            tgt[n] = j
            wgt[n] = w
            wsum += w
            n += 1
    if n == 0 or wsum <= 0.0:
        return False, 0.0
    out = 0.0
    for k in range(n):
        share = vol_h * wgt[k] / wsum
        j = tgt[k]
        if fixed[j]:
            out += share
        else:
            dnew[j] += share
    return True, out


@njit(cache=True, nogil=True)
def _run(zb, hd, hr, off, contacts, uk, urdot, urstar, urf, uthick, dk, drdot, drstar,
         fixed, fixed_rate, uplift, H, W, shift, dx, n_steps, rule, seed, snap_steps, p):
    (dt, c1, kappa, kt, mobile, sus_a, sus_s, src_curv, depo_ang, dist_star, curv_star, slope_max, slope_floor,
     reach_m, um_rate, um_uc, um_but) = p
    N = H * W
    inv_dx = 1.0 / dx
    inv_dx2 = inv_dx * inv_dx
    cell = dx * dx
    nb = _neighbours(H, W, shift)
    # kernel: Ward et al. (2011) appendix, sources fail one by one at random
    np.random.seed(seed)
    # kernel: Ward et al. (2011) Table II, DepoAngleCutoff, the half-angle of the debris wedge
    cos_cut = math.cos(depo_ang * math.pi / 180.0)
    reach_cells = int(reach_m / dx)
    box = (2 * reach_cells + 1) * (2 * reach_cells + 1)
    tgt = np.empty(box, np.int64)
    wgt = np.empty(box, np.float64)

    z = np.empty(N)
    slope = np.zeros(N)
    area = np.empty(N)
    r1 = np.empty(N, np.int32)
    r2 = np.empty(N, np.int32)
    p2 = np.zeros(N)
    inflow = np.zeros(N)
    dnew = np.zeros(N)
    notch = np.zeros(N)
    cls = np.empty(N, np.int32)
    cand = np.empty(N * 4 + 16, np.int64)
    for i in range(N):
        z[i] = zb[i] + hd[i] + hr[i]
    order = np.argsort(-z).astype(np.int32)

    snaps = np.empty((snap_steps.shape[0], N))
    n_snap = 0
    # Ledger, in m3: 0 rock removed, 1 suspended out, 2 bedload out, 3 debris out, 4 uplift in, 5 fixed-cell change,
    # 6 failures, 7 failures cancelled for want of a place to put debris, 8 failed volume, 9 event-loop overflows
    led = np.zeros(10)
    # Failures in each thousand steps: how many, and the most in any one step.
    fail_count = np.zeros(n_steps // 1000 + 1)
    fail_peak = np.zeros(n_steps // 1000 + 1)

    for step in range(n_steps):
        in_step = 0.0
        # Surface, and its cells in falling order (few change places from one step to the next).
        for i in range(N):
            z[i] = zb[i] + hd[i] + hr[i]
        for a in range(1, N):
            oi = order[a]
            zi = z[oi]
            b = a - 1
            while b >= 0 and z[order[b]] < zi:
                order[b + 1] = order[b]
                b -= 1
            order[b + 1] = oi

        for i in range(N):
            area[i] = cell
            if fixed[i]:
                slope[i] = 0.0
                r1[i] = -1
                r2[i] = -1
                p2[i] = 0.0
            else:
                s, a1, a2, q, _dx, _dy = _dinf(i, z, nb, inv_dx)
                slope[i] = s
                r1[i] = a1
                r2[i] = a2
                p2[i] = q
        for a in range(N):
            i = order[a]
            if slope[i] > 0.0:
                area[r1[i]] += area[i] * (1.0 - p2[i])
                area[r2[i]] += area[i] * p2[i]

        for i in range(N):
            if fixed[i]:
                cls[i] = -2
                continue
            if hd[i] > 0.0:
                cls[i] = -1
                k = dk
                rdot = drdot
                rstar = drstar
            else:
                u = _unit_of(zb[i] - off[i], contacts)
                cls[i] = u
                k = uk[u]
                rdot = urdot[u]
                rstar = urstar[u]
            # kernel: Ward et al. (2011) appendix, regolith production rdot * exp(-H / rstar), integrated exactly
            # over the step
            prod = rstar * math.log1p(rdot * dt / rstar * math.exp(-hr[i] / rstar))
            if cls[i] == -1:
                if prod > hd[i]:
                    prod = hd[i]
                hd[i] -= prod
            else:
                zb[i] -= prod
                led[0] += prod * cell
            h1 = hr[i] + prod

            s = slope[i]
            a = area[i]
            hm = h1 if h1 < mobile else mobile
            f_out = (kappa * s + kt * a * s) * dt * inv_dx
            f_sus = a * s / (sus_a * sus_s)
            if f_sus > 1.0:
                f_sus = 1.0
            f_sus *= dt
            demand = (f_out + f_sus) * hm
            bare = 0.0
            rem = demand
            if h1 <= 0.0:
                bare = 1.0
                rem = 0.0
            elif demand >= h1:
                rem = h1
                bare = 1.0 - h1 / demand
            if rem > 0.0:
                sus = rem * f_sus / (f_out + f_sus)
                bed = rem - sus
                led[1] += sus * cell
                inflow[r1[i]] += bed * (1.0 - p2[i])
                inflow[r2[i]] += bed * p2[i]
            cut = 0.0
            if bare > 0.0 and s > 0.0:
                wf = c1 * math.sqrt(a) * inv_dx
                if wf > 1.0:
                    wf = 1.0
                cut = k * a * s * wf * bare * dt
                lo = z[r1[i]]
                if z[r2[i]] < lo:
                    lo = z[r2[i]]
                if cut > z[i] - lo:
                    cut = z[i] - lo
                if cls[i] == -1:
                    if cut > hd[i]:
                        cut = hd[i]
                    hd[i] -= cut
                else:
                    zb[i] -= cut
                    led[0] += cut * cell
            hr[i] = h1 - rem + cut

        for i in range(N):
            if inflow[i] != 0.0:
                if fixed[i]:
                    led[2] += inflow[i] * cell
                else:
                    hr[i] += inflow[i]
                inflow[i] = 0.0
            z[i] = zb[i] + hd[i] + hr[i]

        # Cliff failure.
        if rule == 0:
            nc = 0
            for i in range(N):
                u = cls[i]
                if u >= 0 and slope[i] > urf[u]:
                    cand[nc] = i
                    nc += 1
            events = 0
            while nc > 0:
                if events > 20 * N:
                    led[9] += 1.0
                    break
                # kernel: Ward et al. (2011) appendix, sources fail one by one at random
                pick = int(np.random.random() * nc)
                if pick >= nc:
                    pick = nc - 1
                i = cand[pick]
                nc -= 1
                cand[pick] = cand[nc]
                if fixed[i] or hd[i] > 0.0:
                    continue
                u = _unit_of(zb[i] - off[i], contacts)
                s, a1, a2, q, ax, ay = _dinf(i, z, nb, inv_dx)
                slope[i] = s
                if not (s > urf[u]) or not (_laplacian(i, z, nb, inv_dx2) < src_curv):
                    continue
                zt = -1.0e30
                for k8 in range(8):
                    j = nb[i, k8]
                    if j >= 0 and z[j] < z[i] and z[j] > zt:
                        zt = z[j]
                fall = z[i] - zt
                ok, out = _spread(i, fall, ax, ay, z[i], z, slope, nb, fixed, H, W, shift, dx, reach_cells, cos_cut,
                                  dist_star, curv_star, slope_max, slope_floor, dnew, tgt, wgt)
                events += 1
                if not ok:
                    led[7] += 1.0
                    continue
                zb[i] -= fall
                z[i] = zt
                led[0] += fall * cell
                led[3] += out * cell
                led[6] += 1.0
                led[8] += fall * cell
                in_step += 1.0
                for k8 in range(8):
                    j = nb[i, k8]
                    if j >= 0 and not fixed[j]:
                        sj, b1, b2, bq, bx, by = _dinf(j, z, nb, inv_dx)
                        slope[j] = sj
                        if nc < cand.shape[0] - 1:
                            cand[nc] = j
                            nc += 1
                sj, b1, b2, bq, bx, by = _dinf(i, z, nb, inv_dx)
                slope[i] = sj
                if nc < cand.shape[0] - 1:
                    cand[nc] = i
                    nc += 1
        else:
            for i in range(N):
                u = cls[i]
                if u < 0 or urf[u] == np.inf:
                    continue
                z_base = off[i] + (contacts[u - 1] if u > 0 else -1.0e30)
                col = zb[i] - z_base
                if col <= 0.5:
                    continue
                best = 0.0
                vx = 0.0
                vy = 0.0
                for k8 in range(8):
                    j = nb[i, k8]
                    if j < 0:
                        continue
                    under = z_base - zb[j]
                    clear = z_base + um_but - z[j]
                    if under > um_uc and clear > 0.0:
                        eff = under if under < 2.5 * clear else 2.5 * clear
                        if eff > best:
                            best = eff
                        wk = eff if (k8 % 2 == 0) else eff * 0.7071067811865476
                        vx += wk * _UX[k8]
                        vy += wk * _UY[k8]
                if best <= 0.0:
                    continue
                notch[i] += um_rate * best * dt
                frac = col / uthick[u]
                if frac < 0.04:
                    frac = 0.04
                if frac > 1.0:
                    frac = 1.0
                if notch[i] < dx * math.sqrt(frac):
                    continue
                vn = math.sqrt(vx * vx + vy * vy)
                if vn <= 0.0:
                    continue
                ok, out = _spread(i, col, vx / vn, vy / vn, z[i], z, slope, nb, fixed, H, W, shift, dx, reach_cells,
                                  cos_cut, dist_star, curv_star, slope_max, slope_floor, dnew, tgt, wgt)
                if not ok:
                    led[7] += 1.0
                    continue
                notch[i] = 0.0
                zb[i] = z_base
                z[i] = zb[i] + hd[i] + hr[i]
                led[0] += col * cell
                led[3] += out * cell
                led[6] += 1.0
                led[8] += col * cell
                in_step += 1.0

        # New debris joins the regolith where it is the thinner of the two; otherwise the regolith joins the debris.
        for i in range(N):
            d = dnew[i]
            if d > 0.0:
                if d < hr[i]:
                    hr[i] += d
                else:
                    hd[i] += d + hr[i]
                    hr[i] = 0.0
                dnew[i] = 0.0
            if fixed[i]:
                if fixed_rate[i] != 0.0:
                    zb[i] += fixed_rate[i] * dt
                    led[5] += fixed_rate[i] * dt * cell
            elif uplift != 0.0:
                zb[i] += uplift * dt
                led[4] += uplift * dt * cell

        fail_count[step // 1000] += in_step
        if in_step > fail_peak[step // 1000]:
            fail_peak[step // 1000] = in_step

        if n_snap < snap_steps.shape[0] and step + 1 == snap_steps[n_snap]:
            for i in range(N):
                snaps[n_snap, i] = zb[i] + hd[i] + hr[i]
            n_snap += 1

    for i in range(N):
        z[i] = zb[i] + hd[i] + hr[i]
        if fixed[i]:
            slope[i] = 0.0
        else:
            s, a1, a2, q, _dx, _dy = _dinf(i, z, nb, inv_dx)
            slope[i] = s
    return area, slope, snaps, led, fail_count, fail_peak


def run_retreat(
    bedrock_m: np.ndarray,
    strat_offset_m: np.ndarray,
    contacts_m: np.ndarray,
    unit_classes: list[RockClass],
    unit_thickness_m: list[float],
    debris_class: RockClass,
    fixed: np.ndarray,
    dx_m: float,
    n_steps: int,
    *,
    rule: str,
    params: RetreatParams = RetreatParams(),
    shift_rows: int = 0,
    fixed_rate_m_yr: np.ndarray | None = None,
    uplift_m_yr: float = 0.0,
    seed: int = 1,
    snapshot_steps: tuple[int, ...] = (),
) -> dict:
    """Run `n_steps` steps and return the state, the last routing and the volume ledger.

    `contacts_m` are the stratigraphic heights of the unit tops, lowest first, for all units but the last;
    a cell's stratigraphic height is its bedrock height minus `strat_offset_m`. Rows run south to north.
    """
    H, W = bedrock_m.shape
    zb = np.ascontiguousarray(bedrock_m, np.float64).ravel().copy()
    hd = np.zeros(H * W)
    hr = np.zeros(H * W)
    z0 = zb.copy()
    fr = np.zeros(H * W) if fixed_rate_m_yr is None else np.ascontiguousarray(fixed_rate_m_yr, np.float64).ravel()
    p = params
    packed = (p.dt_yr, p.stream_width_coeff, p.kappa_m_yr, p.kt, p.mobile_h_m, p.susp_area_m2, p.susp_slope,
              p.source_curv, p.depo_angle_deg, p.depo_dist_star_m, p.depo_curv_star, p.depo_slope_max,
              p.depo_slope_floor, p.depo_reach_m, p.um_rate, p.um_undercut_m, p.um_buttress_m)
    area, slope, snaps, led, fail_count, fail_peak = _run(
        zb, hd, hr, np.ascontiguousarray(strat_offset_m, np.float64).ravel(),
        np.ascontiguousarray(contacts_m, np.float64),
        np.array([c.k_fluvial for c in unit_classes]), np.array([c.regolith_rate_m_yr for c in unit_classes]),
        np.array([c.regolith_depth_m for c in unit_classes]), np.array([c.rockfall_slope for c in unit_classes]),
        np.array(unit_thickness_m, np.float64),
        debris_class.k_fluvial, debris_class.regolith_rate_m_yr, debris_class.regolith_depth_m,
        np.ascontiguousarray(fixed, np.bool_).ravel(), fr, float(uplift_m_yr),
        H, W, int(shift_rows), float(dx_m), int(n_steps), RULES[rule], int(seed),
        np.array(snapshot_steps, np.int64), packed,
    )
    cell = dx_m * dx_m
    stored = float((hd.sum() + hr.sum()) * cell)
    exported = float(led[1] + led[2] + led[3])
    fall = float((z0 - (zb + hd + hr)).sum() * cell)
    return {
        "bedrock": zb.reshape(H, W), "debris": hd.reshape(H, W), "regolith": hr.reshape(H, W),
        "surface": (zb + hd + hr).reshape(H, W), "area_m2": area.reshape(H, W), "slope": slope.reshape(H, W),
        "snapshots": snaps.reshape(-1, H, W),
        "ledger_m3": {
            "rock_removed": float(led[0]), "suspended_out": float(led[1]), "bedload_out": float(led[2]),
            "debris_out": float(led[3]), "uplift_in": float(led[4]), "fixed_cells": float(led[5]),
            "stored_regolith_and_debris": stored, "exported": exported, "fall_in_total_volume": fall,
            "failed_volume": float(led[8]),
        },
        "failures_per_kyr": fail_count, "failures_peak_in_one_step_per_kyr": fail_peak,
        "failures": int(led[6]), "failures_cancelled": int(led[7]), "event_loop_overflows": int(led[9]),
    }
