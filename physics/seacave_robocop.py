"""Two rules for a sea cliff, kept from the sea cave panel that was deleted on 2 Dec 2026.

The panel built its headland, joints, cave vault, collapse sites and fallen blocks from formulas, so all of that
is gone (docs/atlas_contract.md, rule R2 and appendix A). These two rules take state as input and place nothing.
Nothing calls them until the sea cave milestone.

The constants are the ones found in the file at the handover. They have not yet been checked against the two
papers. That check belongs to the milestone (rule R4).

    Wave height at the cliff foot after crossing a platform: Hurst, Rood & Ellis 2017, Earth Surf. Dynam. 5:67,
        after Trenhaile 2000.
    Longest overhang a rock mass carries before it breaks off: Kogure et al. 2003, as cited in the 2 Dec review.
"""

from __future__ import annotations

import numpy as np

SURF_DECAY_PER_M = 0.02
ROCK_MASS_TENSILE_PA = 0.24e6
ROCK_UNIT_WEIGHT_N_M3 = 2600.0 * 9.81


def wave_height_at_cliff_m(breaking_height_m, surf_width_m):
    """Wave height left after a breaking wave has crossed surf_width_m of platform."""
    # kernel: exponential loss of wave height across the surf zone (Trenhaile 2000 in Hurst et al. 2017)
    return np.asarray(breaking_height_m) * np.exp(-SURF_DECAY_PER_M * np.asarray(surf_width_m))


def cantilever_limit_m(thickness_m, tensile_pa=ROCK_MASS_TENSILE_PA, unit_weight=ROCK_UNIT_WEIGHT_N_M3):
    """Overhang length at which a rock beam of this thickness fails in tension at its root."""
    return np.sqrt(np.asarray(thickness_m) * tensile_pa / (3.0 * unit_weight))
