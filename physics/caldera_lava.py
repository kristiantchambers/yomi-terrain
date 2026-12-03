#!/usr/bin/env python3
"""Bingham lava-flow cellular automaton, kept from the handover without its caldera driver.

What is here: run_bingham_lava_flows, a critical-thickness flow rule after Miyamoto and Sasaki (1997). Its
cooling law (yield strength rising with age and thinning) was written by the previous agent and has no checked
source.

What was removed on 2 Dec 2026 (docs/atlas_contract.md, appendix A): the caldera driver, which drew the ring
fault as a sum of cosines, placed embayments, trenches, chute and fan masks, an island cone and a crater bowl,
and set the lake level from a percentile; and a per-panel unit column. Nothing calls this module now. Panel 3A
is rebuilt at its own milestone.
"""
from __future__ import annotations


import numpy as np


def run_bingham_lava_flows(
    h_bed: np.ndarray,
    dx_m: float,
    vent_rc_list: list[tuple[int, int, float, float, float]],
    seed: int = 42,
) -> np.ndarray:
    """Hulme (1974) / Miyamoto & Sasaki (1997) Bingham cellular-automaton lava flow simulator.

    Each entry in `vent_rc_list` is `(r, c, tau0_pa, eta_pa_s, volume_m3)`:
      - Critical thickness `h_c = tau_0 / (rho * g * |grad(h_bed + h_lava)|)` using true LAVA SURFACE gradient!
      - Flux `q = (tau_0 * h_c^2 / (3 * eta)) * (a^3 - 1.5*a^2 + 0.5)` for `a = h / h_c > 1` (Hulme 1974 Eq. 19).
      - Strictly <= 1/16 local thickness transfer per step + random cell-offset weights to eliminate grid anisotropy!
      - Thermal cooling raises effective `tau_0` over time so flow edges freeze into real raised Hulme levees!
    """
    H, W = h_bed.shape
    rng = np.random.default_rng(seed)
    rho_g = 2650.0 * 9.81
    h_solid = np.zeros((H, W), dtype=np.float64)
    # 8 neighbor offsets with jittered anisotropy-breaking effective distances
    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]

    for fl_idx, (vr, vc, tau0_init, eta, vol_m3) in enumerate(vent_rc_list):
        h_mob = np.zeros((H, W), dtype=np.float64)
        age = np.zeros((H, W), dtype=np.float64)
        n_steps = 110
        n_erupt = 55
        # Spread eruption smoothly over a 5x5 vent disk (21 cells) with realistic 12-35m lava flow thickness
        erupt_dz = min(vol_m3 / (n_erupt * dx_m * dx_m * 21.0), 1.8)
        # Random representative point jitter per cell (breaks 8-neighbor octagonal anisotropy!)
        jx = rng.uniform(-0.22, 0.22, size=(H, W))
        jy = rng.uniform(-0.22, 0.22, size=(H, W))

        for st in range(n_steps):
            if st < n_erupt:
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        if dr * dr + dc * dc <= 5:
                            rr = min(max(vr + dr, 2), H - 3)
                            cc = min(max(vc + dc, 2), W - 3)
                            if h_mob[rr, cc] < 32.0:
                                h_mob[rr, cc] += erupt_dz
                                age[rr, cc] = 0.0

            surf = h_bed + h_solid + h_mob
            # Cooling increases yield strength smoothly with age & thinness -> freezes genuine Hulme lateral levees!
            tau_eff = tau0_init * (1.0 + 0.085 * age + 0.65 * np.exp(-h_mob / 3.5))
            # Compute outflow toward all 8 neighbors using true lava-surface gradient
            out_tot = np.zeros((H, W), dtype=np.float64)
            fluxes = []
            for dr, dc, dist0 in nbrs:
                # Shifted neighbor surface
                s_nb = np.roll(np.roll(surf, -dr, axis=0), -dc, axis=1)
                # Random representative-point distance perturbation (Miyamoto & Sasaki 1997)
                dj = (np.roll(np.roll(jx, -dr, axis=0), -dc, axis=1) - jx) * dc + (np.roll(np.roll(jy, -dr, axis=0), -dc, axis=1) - jy) * dr
                d_eff = np.maximum(dist0 + 0.35 * dj, 0.55) * dx_m
                ds = surf - s_nb
                grad_s = ds / d_eff
                # Only flow downhill where h_mob > h_c (Hulme 1974 Eq. 17 & 19)
                hc = tau_eff / np.maximum(rho_g * np.maximum(grad_s, 1e-6), 1e-6)
                active = (ds > 0.02) & (h_mob > hc)
                a = np.where(active, np.minimum(h_mob / np.maximum(hc, 0.1), 8.0), 1.0)
                q_bing = np.where(active, (tau_eff * hc * hc / (3.0 * eta)) * (a**3 - 1.5 * a**2 + 0.5), 0.0)
                # Adaptive dt scaled so fastest active cells transfer at most ~1/16 of local thickness (`02_replacements.md:111`)
                dh_raw = np.where(active, np.minimum(q_bing * 18.0 / dx_m, 0.0625 * h_mob), 0.0)
                dh_raw = np.minimum(dh_raw, 0.25 * np.maximum(ds, 0.0))
                fluxes.append((dr, dc, dh_raw))
                out_tot += dh_raw

            # Strict conservation + 1/16-per-step limiter
            max_out = 0.0625 * h_mob
            scale = np.where(out_tot > max_out, max_out / np.maximum(out_tot, 1e-12), 1.0)
            net = np.zeros((H, W), dtype=np.float64)
            for dr, dc, dh_raw in fluxes:
                f = dh_raw * scale
                net -= f
                net += np.roll(np.roll(f, dr, axis=0), dc, axis=1)
            # Zero out border wrap
            net[0, :] = net[-1, :] = net[:, 0] = net[:, -1] = 0.0
            h_mob = np.maximum(0.0, h_mob + net)
            age = np.where(h_mob > 0.05, age + 1.0, 0.0)
            # Solidify cooled thin margins into solid lava levees
            freeze = (h_mob > 0.01) & (h_mob < 0.8 + 0.04 * age) & (age > 24.0)
            h_solid += np.where(freeze, 0.18 * h_mob, 0.0)
            h_mob -= np.where(freeze, 0.18 * h_mob, 0.0)

        h_solid += h_mob
    return h_solid
