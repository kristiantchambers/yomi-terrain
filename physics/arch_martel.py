"""Two rules for rock under stress, kept from the arch panel that was deleted on 2 Dec 2026.

The panel cut its fin and its opening from formulas before any stress was solved, and added ledges, joint planes
and fallen blocks by hand, so all of that is gone (docs/atlas_contract.md, rule R2 and appendix A). The stress
field itself comes from physics.engine.run_stress_weathering, which is unchanged. The two rules below take that
field as input and place nothing. Nothing calls them until the arch milestone.

The constants and the form of both rules are as found in the file at the handover. They have not yet been checked
against the sources. That check belongs to the milestone (rule R4).

    Sheeting joints open where compression along a convex surface outweighs the rock's own weight:
        Martel 2006, Geophys. Res. Lett. 33, L01308.
    Rock under compression above a threshold weathers far more slowly than unloaded rock: the two-rate switch
        of the 2 Dec review, part 2.
"""

from __future__ import annotations

import numpy as np

ROCK_UNIT_WEIGHT_N_M3 = 2400.0 * 9.81
LOCK_STRESS_PA = 0.14e6
LOCKED_RATE = 0.01


def sheeting_drive_pa_per_m(comp_pa: np.ndarray, phi: np.ndarray, step_m: float,
                            unit_weight: float = ROCK_UNIT_WEIGHT_N_M3) -> np.ndarray:
    """Compression times surface curvature, less the weight term. Positive where a slab can lift off.

    comp_pa is surface-parallel compression in Pa. phi is a signed distance in metres on the same grid
    (axes x, y, z with z up), negative inside rock.
    """
    gx, gy, gz = np.gradient(phi.astype(np.float64), step_m)
    gmag = np.maximum(np.sqrt(gx * gx + gy * gy + gz * gz), 1e-9)
    nx, ny, nz = gx / gmag, gy / gmag, gz / gmag
    curvature = np.gradient(nx, step_m, axis=0) + np.gradient(ny, step_m, axis=1) + np.gradient(nz, step_m, axis=2)
    return comp_pa * np.maximum(curvature, 0.0) - unit_weight * nz


def weathering_rate_factor(comp_pa: np.ndarray, lock_stress_pa: float = LOCK_STRESS_PA,
                           locked_rate: float = LOCKED_RATE) -> np.ndarray:
    """1 where rock is unloaded, locked_rate where compression holds it together."""
    return np.where(comp_pa < lock_stress_pa, 1.0, locked_rate)
