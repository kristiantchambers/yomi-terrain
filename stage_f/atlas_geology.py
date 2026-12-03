"""Drawings of the world's rock units for the atlas evidence (docs/atlas_contract.md, step 1.1).

A cross-section shows which unit of the world's rock column lies at each point under a straight line on the map,
with the world's ground surface drawn over it. Nothing here changes a height. The units come from the one lithology
function (physics.engine.eval_lithology_surface and unit_index) and the surface from the cascade as it stands.

    python stage_f/atlas_geology.py sections2a    # two sections through the 2A pin, and the column table
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics import engine as PH
from stage_f.atlas_frame import PINS

COARSE_CELL_M = 240.0
COARSE_CELLS = 128        # 30.72 km, the square of the 240 m level ladder
FINE_CELL_M = 30.0
FINE_CELLS = 334          # the 10 km square of the framing rule
SECTION_STEP_M = 60.0     # spacing of the columns of a section
SECTION_DZ_M = 4.0        # spacing of its rows
VERTICAL_EXAGGERATION = 4.0

# One colour per unit, oldest first. Dark colours are the cliff class, pale ones the slope class.
CLIFF_COLOURS = ("#5b3a29", "#7a4a2a", "#96602f", "#b3552b", "#8c2f1b", "#a8431f", "#c2622d", "#d98a3a", "#e3a857")
SLOPE_COLOURS = ("#d9d2c5", "#cdd6c2", "#e6dcc3", "#d6c9d6", "#c9d3dc", "#e2d5cf")


def column_table(cfg: PH.LithologyConfig) -> list[dict]:
    """One row per unit, youngest first, with the stratigraphic height of its base and top."""
    contacts = PH.column_contacts(cfg)
    rows = []
    for i, u in enumerate(cfg.column):
        cls = PH.ROCK_CLASSES[u.rock_class]
        rows.append({
            "index": i, "name": u.name, "range_ft": u.thickness_ft, "thickness_m": u.thickness_m,
            "base_m": float(contacts[i - 1]) if i > 0 else None,
            "top_m": float(contacts[i]) if i < len(contacts) else None,
            "class": u.rock_class, "k_fluvial": cls.k_fluvial, "regolith_rate_m_yr": cls.regolith_rate_m_yr,
            "rockfall_slope": cls.rockfall_slope, "joint_spacing_m": u.joint_spacing_m, "parting_m": u.parting_m,
            "basis": u.basis,
        })
    return rows[::-1]


def units_on_section(cfg: PH.LithologyConfig, start: tuple[float, float], axis: str, n: int,
                     z_lo: float, z_hi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit index on a vertical plane. axis "x": the line runs east from `start`; "y": north.

    Returns (unit[nz, n], distance along the line of each column in m, height of each row in m).
    """
    zs = np.arange(z_lo + 0.5 * SECTION_DZ_M, z_hi, SECTION_DZ_M)
    dist = (np.arange(n) + 0.5) * SECTION_STEP_M
    unit = np.empty((len(zs), n), dtype=np.int16)
    for k, z in enumerate(zs):
        if axis == "x":
            h = np.full((1, n), z)
            ox, oy = start[0], start[1] - 0.5 * SECTION_STEP_M
        else:
            h = np.full((n, 1), z)
            ox, oy = start[0] - 0.5 * SECTION_STEP_M, start[1]
        unit[k] = PH.eval_lithology_surface(h, ox, oy, SECTION_STEP_M, cfg)["unit"].ravel()
    return unit, dist, zs


def surface_profiles(uw, pin: tuple[float, float], axis: str) -> dict:
    """The world's surface along the line through the pin's 240 m cell, at 240 m cells and, mid-line, at 30 m."""
    h240, ox, oy = uw.query_centered(COARSE_CELL_M, pin[0], pin[1], COARSE_CELLS, COARSE_CELLS)
    h240 = np.asarray(h240, dtype=np.float64)
    h30, fx, fy = uw.query_centered(FINE_CELL_M, pin[0], pin[1], FINE_CELLS, FINE_CELLS)
    h30 = np.asarray(h30, dtype=np.float64)
    if axis == "x":
        r = int((pin[1] - oy) // COARSE_CELL_M)
        line = oy + (r + 0.5) * COARSE_CELL_M            # the section's northing
        rf = int((line - fy) // FINE_CELL_M)
        return {"start": (ox, line), "fixed": line, "pin_at": pin[0] - ox,
                "coarse": ((np.arange(COARSE_CELLS) + 0.5) * COARSE_CELL_M, h240[r]),
                "fine": (fx - ox + (np.arange(FINE_CELLS) + 0.5) * FINE_CELL_M, h30[rf])}
    c = int((pin[0] - ox) // COARSE_CELL_M)
    line = ox + (c + 0.5) * COARSE_CELL_M                # the section's easting
    cf = int((line - fx) // FINE_CELL_M)
    return {"start": (line, oy), "fixed": line, "pin_at": pin[1] - oy,
            "coarse": ((np.arange(COARSE_CELLS) + 0.5) * COARSE_CELL_M, h240[:, c]),
            "fine": (fy - oy + (np.arange(FINE_CELLS) + 0.5) * FINE_CELL_M, h30[:, cf])}


def draw_sections(uw, pin: tuple[float, float], out_png: Path, title: str) -> dict:
    """Two sections through the pin, west to east and south to north. Returns what each section shows in numbers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cfg = uw.world.lithology_cfg
    names = [u.name for u in cfg.column]
    colours, n_cliff, n_slope = [], 0, 0
    for u in cfg.column:
        if u.rock_class == "cliff":
            colours.append(CLIFF_COLOURS[n_cliff % len(CLIFF_COLOURS)]); n_cliff += 1
        else:
            colours.append(SLOPE_COLOURS[n_slope % len(SLOPE_COLOURS)]); n_slope += 1
    cmap = ListedColormap(colours)

    span = COARSE_CELLS * COARSE_CELL_M
    n = int(span / SECTION_STEP_M)
    profs = {axis: surface_profiles(uw, pin, axis) for axis in ("x", "y")}
    z_lo = 100.0 * np.floor(min(p["coarse"][1].min() for p in profs.values()) / 100.0) - 100.0
    z_hi = 100.0 * np.ceil(max(p["coarse"][1].max() for p in profs.values()) / 100.0) + 100.0

    fig, axes = plt.subplots(2, 1, figsize=(18, 7.6), dpi=100)
    report = {}
    for ax, axis, label in ((axes[0], "x", "West to east"), (axes[1], "y", "South to north")):
        p = profs[axis]
        unit, dist, zs = units_on_section(cfg, p["start"], axis, n, z_lo, z_hi)
        ground = np.interp(dist, p["coarse"][0], p["coarse"][1])
        shown = np.ma.masked_where(zs[:, None] > ground[None, :], unit)
        ax.imshow(shown, origin="lower", extent=(0.0, span / 1000.0, z_lo, z_hi), cmap=cmap,
                  vmin=-0.5, vmax=len(names) - 0.5, interpolation="nearest", aspect="auto")
        ax.plot(p["coarse"][0] / 1000.0, p["coarse"][1], color="black", lw=1.6, label="world surface, 240 m cells")
        ax.plot(p["fine"][0] / 1000.0, p["fine"][1], color="#0044cc", lw=1.0, label="world surface, 30 m cells")
        ax.axvline(p["pin_at"] / 1000.0, color="black", lw=0.8, ls=":")
        ax.text(p["pin_at"] / 1000.0, z_hi - 20.0, " pin", va="top", fontsize=10)
        dx, dy, dz = cfg.datum_xyz_m
        off, along = (dy - p["fixed"], dx - p["start"][0]) if axis == "x" else (dx - p["fixed"], dy - p["start"][1])
        if abs(off) <= 500.0:
            ax.plot([along / 1000.0], [dz], marker="v", color="black", ms=7, ls="none",
                    label=f"datum: top of the {cfg.datum_unit}, {abs(off):.0f} m off this line")
        ax.set_xlim(0.0, span / 1000.0); ax.set_ylim(z_lo, z_hi)
        ax.set_aspect(VERTICAL_EXAGGERATION / 1000.0)
        fixed = "northing" if axis == "x" else "easting"
        ax.set_title(f"{label} at {fixed} {p['fixed'] / 1000.0:.2f} km, from "
                     f"{(p['start'][0] if axis == 'x' else p['start'][1]) / 1000.0:.2f} km. "
                     f"Heights drawn {VERTICAL_EXAGGERATION:g} times too tall.", fontsize=11, loc="left")
        ax.set_xlabel("distance along the section (km)"); ax.set_ylabel("height (m)")
        ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
        at_ground = unit[np.clip(np.searchsorted(zs, ground) - 1, 0, len(zs) - 1), np.arange(n)]
        report[axis] = {
            "fixed_m": p["fixed"], "start_m": list(p["start"]),
            "surface_min_m": float(p["coarse"][1].min()), "surface_max_m": float(p["coarse"][1].max()),
            "units_at_surface": [names[i] for i in sorted(set(at_ground.tolist()))],
            "oldest_at_surface": names[int(at_ground.min())], "youngest_at_surface": names[int(at_ground.max())],
        }
    present = sorted({i for r in report.values() for i in (names.index(x) for x in r["units_at_surface"])} |
                     set(range(1, len(names) - 1)))
    handles = [Patch(facecolor=colours[i], edgecolor="black", lw=0.4,
                     label=f"{names[i]} ({cfg.column[i].rock_class})") for i in present[::-1]]
    fig.legend(handles=handles, loc="center right", fontsize=9, title="Units, youngest first", frameon=False)
    fig.suptitle(title, fontsize=13, x=0.01, ha="left")
    fig.subplots_adjust(left=0.045, right=0.77, top=0.92, bottom=0.07, hspace=0.32)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return report


def surface_shares(uw, pin: tuple[float, float]) -> list[tuple[str, float]]:
    """Share of the 10 km square's surface, at 30 m cells, on each unit. Youngest first."""
    cfg = uw.world.lithology_cfg
    h30, fx, fy = uw.query_centered(FINE_CELL_M, pin[0], pin[1], FINE_CELLS, FINE_CELLS)
    unit = PH.eval_lithology_surface(np.asarray(h30, dtype=np.float64), fx, fy, FINE_CELL_M, cfg)["unit"]
    idx, count = np.unique(unit, return_counts=True)
    return [(cfg.column[int(i)].name, 100.0 * float(c) / unit.size) for i, c in zip(idx[::-1], count[::-1])]


def sections_2a(out_dir: Path) -> None:
    from stage_f.atlas_sheet import save_jpeg
    from stage_f.unified_world import UnifiedWorld

    out_dir.mkdir(parents=True, exist_ok=True)
    pin = PINS["2A"]
    with UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane") as uw:
        cfg = uw.world.lithology_cfg
        table = column_table(cfg)
        png = out_dir / "sections_2a.png"
        report = draw_sections(uw, pin, png, "Rock units under the yomi_prime world at the 2A pin "
                               f"({pin[0] / 1000.0:.1f} km, {pin[1] / 1000.0:.1f} km), as the world stands. No height changed.")
        shares = surface_shares(uw, pin)
        datum = {"unit": cfg.datum_unit, "xyz_m": list(cfg.datum_xyz_m),
                 "dip_x": cfg.dip_x, "dip_y": cfg.dip_y, "fold_amp_m": cfg.fold_amp_m, "fold_wl_m": cfg.fold_wl_m}
    jpg = save_jpeg(png)
    (out_dir / "sections_2a.json").write_text(json.dumps(
        {"pin": list(pin), "datum": datum, "column": table, "sections": report, "surface_shares_10km_30m": shares}, indent=1))
    print(f"wrote {jpg} and {out_dir / 'sections_2a.json'}")
    print("\n| Unit | Printed range (ft) | Used (m) | Base (m) | Top (m) | Class |\n|---|---:|---:|---:|---:|---|")
    for r in table:
        rng = "none" if r["range_ft"] is None else (f"{r['range_ft'][0]:g}" if r["range_ft"][0] == r["range_ft"][1] else f"{r['range_ft'][0]:g} to {r['range_ft'][1]:g}")
        used = "open" if not np.isfinite(r["thickness_m"]) else f"{r['thickness_m']:.1f}"
        base = "" if r["base_m"] is None else f"{r['base_m']:.0f}"
        top = "" if r["top_m"] is None else f"{r['top_m']:.0f}"
        print(f"| {r['name']} | {rng} | {used} | {base} | {top} | {r['class']} |")
    print("\nShare of the 10 km square's surface at 30 m cells:")
    for name, pct in shares:
        print(f"  {pct:5.1f} %  {name}")
    for axis, r in report.items():
        print(f"section {axis}: surface {r['surface_min_m']:.0f} to {r['surface_max_m']:.0f} m, "
              f"oldest at surface {r['oldest_at_surface']}, youngest {r['youngest_at_surface']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sections2a"])
    ap.add_argument("--out-dir", default=str(ROOT / "build/atlas/m1/sections"))
    args = ap.parse_args()
    sections_2a(Path(args.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
