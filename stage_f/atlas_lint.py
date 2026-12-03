"""Lint for the atlas production path (docs/atlas_contract.md, rules R1 and R2).

It lists every shaping call on the production path: trigonometric, hyperbolic, exponential, Gaussian or other blur,
noise, random, percentile, tile and zoom. Each call must carry a tag that says which allowed input it is:

    kernel:     a term of a cited solver equation
    lithology:  rock structure defined in world coordinates
    boundary:   a forcing in physical units
    numeric:    interpolation, windowing, coordinate maths, measurement
    render:     camera, light or image composition

The tag is a comment on the call's own lines, or on a line above it in the same paragraph (no blank line between).
A tag is a declaration by the author, not proof. The ledger exists so that a reader can check each one.

Files that define the trained cascade and its conditioning are governed by docs/training_recipe.md and are not edited
by the atlas work. Their calls are counted under the file-level declaration in AS_TRAINED, not tagged inline.

The lint also scans the render files for material and effect nodes (R1).

Usage:
    python stage_f/atlas_lint.py                  # ledger for the whole production path
    python stage_f/atlas_lint.py --panel 2A       # same, and exit 1 if the panel's path has an untagged call
    python stage_f/atlas_lint.py --untagged FILE  # print each untagged call in FILE ("all" for every file)
"""

from __future__ import annotations

import argparse
import ast
import glob
import io
import re
import sys
import tokenize
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GROUPS: dict[str, list[str]] = {
    "atlas": [
        "stage_f/yomi_prime_atlas.py",
        "stage_f/yomi_prime_map.py",
        "stage_f/pure_renderer.py",
        "stage_f/atlas_frame.py",
        "stage_f/atlas_sheet.py",
        "stage_f/atlas_geology.py",
        "stage_f/atlas_canonical.py",
    ],
    "panel physics": ["physics/*.py"],
    "native physics": ["physics/native/*.h", "physics/native/*.cpp"],
    "world": ["stage_f/unified_world.py", "stage_g/world_builder.py"],
    "cascade calls": ["stage_f/infinite_streamer.py"],
    "cascade as trained": [
        "stage_f/hybrid_hydro.py",
        "stage_f/level_inputs.py",
        "stage_f/level_net.py",
        "stage_f/lv30_inputs.py",
        "stage_f/lv_walk_inputs.py",
        "stage_g/g2_net.py",
        "stage_g/geometry.py",
    ],
    "rock volumes": [
        "volumetric/caves/engine.py",
        "volumetric/caves/dual_contour.py",
        "volumetric/caves/render_blender.py",
        "volumetric/caves/native/*.h",
        "volumetric/caves/native/*.cpp",
    ],
}

AS_TRAINED = "numeric: trained cascade and its conditioning, governed by docs/training_recipe.md, not edited here"

# Files a panel's geometry passes through. An untagged call in one of these fails the lint for that panel.
PANEL_PATHS: dict[str, list[str]] = {
    "2A": [
        "stage_f/yomi_prime_atlas.py",
        "stage_f/pure_renderer.py",
        "stage_f/atlas_frame.py",
        "stage_f/atlas_sheet.py",
        "stage_f/atlas_geology.py",
        "stage_f/atlas_canonical.py",
        "volumetric/caves/render_blender.py",
        "stage_f/unified_world.py",
        "stage_f/infinite_streamer.py",
        "physics/__init__.py",
        "physics/engine.py",
        "physics/cliff_retreat.py",
        "physics/native/yomi_common.h",
        "physics/native/yomi_lithology.h",
        "physics/native/yomi_cliff_bench.h",
        "physics/native/yomi_physics.h",
        "physics/native/yomi_physics.cpp",
    ],
}

RENDER_FILES = ["stage_f/pure_renderer.py", "stage_f/yomi_prime_atlas.py", "stage_f/yomi_prime_map.py"]

TAGS = ("kernel", "lithology", "boundary", "numeric", "render")
TAG_RE = re.compile(r"\b(" + "|".join(TAGS) + r"):\s*\S")

PY_LAST = {
    "trig": {"sin", "cos", "tan", "sinc"},
    "hyperbolic": {"tanh", "sinh", "cosh"},
    "exponential": {"exp", "expm1", "exp2"},
    "percentile": {"percentile", "nanpercentile", "quantile", "nanquantile", "median", "nanmedian"},
    "tile": {"tile"},
    "zoom": {"zoom", "resize", "interpolate", "map_coordinates"},
}
PY_BLUR_LAST = {
    "gaussian_filter", "gaussian_filter1d", "uniform_filter", "uniform_filter1d", "median_filter",
    "convolve", "convolve1d", "convolve2d", "fftconvolve",
}
PY_RANDOM_LAST = {
    "default_rng", "RandomState", "randn", "rand", "randint", "standard_normal", "seed", "shuffle", "permutation",
}
NOISE_WORDS = ("noise", "fbm", "perlin", "simplex", "worley", "voronoi")
BLUR_WORDS = ("gauss", "blur", "smooth")

CPP_PATTERNS = [
    ("trig", re.compile(r"\b(?:std::)?(?:sin|cos|tan)f?\s*\(")),
    ("hyperbolic", re.compile(r"\b(?:std::)?(?:tanh|sinh|cosh)f?\s*\(")),
    ("exponential", re.compile(r"\b(?:std::)?(?:exp|expm1|exp2)f?\s*\(")),
    ("noise", re.compile(r"\b\w*(?:noise|fbm|perlin|simplex|worley|voronoi)\w*\s*\(", re.I)),
    ("random", re.compile(r"\b(?:rand|srand|drand48)\s*\(|\bmt19937|_distribution\b|\b\w*(?:hash|rng|rand01|random)\w*\s*\(", re.I)),
    ("blur", re.compile(r"\b\w*(?:gauss|blur|smooth)\w*\s*\(", re.I)),
    ("percentile", re.compile(r"\b(?:nth_element|\w*percentile\w*|\w*median\w*)\s*\(", re.I)),
]

R1_RE = re.compile(
    r"Bump|Displace|AmbientOcclusion|\bAO\b|[Mm]ist|ShaderNodeTex|Musgrave|Voronoi|ShaderNodeVolume|Glossy|"
    r"Principled|Emission|MixShader|[Dd]ecal|Subsurface|Sheen|Transparent|Glass"
)


def expand(patterns: list[str]) -> list[str]:
    out: list[str] = []
    for pat in patterns:
        hits = sorted(glob.glob(str(ROOT / pat)))
        out.extend(str(Path(h).relative_to(ROOT)) for h in hits)
    return out


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def classify_py(name: str) -> str | None:
    if not name:
        return None
    parts = name.split(".")
    last = parts[-1]
    low = last.lower()
    if any(w in low for w in NOISE_WORDS):
        return "noise"
    for cat, names in PY_LAST.items():
        if last in names:
            return cat
    if last in PY_BLUR_LAST or any(w in low for w in BLUR_WORDS):
        return "blur"
    owners = [p.lower() for p in parts[:-1]]
    if last in PY_RANDOM_LAST or any(p == "random" or p.startswith("rng") or p.endswith("rng") for p in owners):
        return "random"
    return None


def _tag_in(text: str) -> str | None:
    m = TAG_RE.search(text)
    return m.group(1) if m else None


def _find_tag(lines: list[str], comments: dict[int, str], first: int, last: int) -> tuple[str | None, str]:
    """Tag on the call's own lines, else on a line above in the same paragraph. Lines are 1-based."""
    for ln in range(first, last + 1):
        tag = _tag_in(comments.get(ln, ""))
        if tag:
            return tag, comments[ln].strip()
    ln = first - 1
    while ln >= 1 and lines[ln - 1].strip():
        tag = _tag_in(comments.get(ln, ""))
        if tag:
            return tag, comments[ln].strip()
        ln -= 1
    return None, ""


def scan_python(rel: str) -> list[dict]:
    src = (ROOT / rel).read_text()
    lines = src.splitlines()
    comments: dict[int, str] = {}
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            comments[tok.start[0]] = tok.string
    hits = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        cat = classify_py(name)
        if cat is None:
            continue
        tag, text = _find_tag(lines, comments, node.lineno, getattr(node, "end_lineno", node.lineno))
        hits.append({"file": rel, "line": node.lineno, "cat": cat, "call": name, "tag": tag, "tag_text": text})
    hits.sort(key=lambda h: (h["line"], h["call"]))
    return hits


def scan_cpp(rel: str) -> list[dict]:
    src = (ROOT / rel).read_text(errors="replace")
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    lines = src.splitlines()
    code: list[str] = []
    comments: dict[int, str] = {}
    for i, line in enumerate(lines, start=1):
        cut = line.find("//")
        if cut >= 0:
            comments[i] = line[cut:]
            code.append(line[:cut])
        else:
            code.append(line)
    hits = []
    for i, text in enumerate(code, start=1):
        for cat, pat in CPP_PATTERNS:
            m = pat.search(text)
            if not m:
                continue
            tag, tag_text = _find_tag(lines, comments, i, i)
            hits.append({"file": rel, "line": i, "cat": cat, "call": m.group(0).rstrip("( ").strip(), "tag": tag, "tag_text": tag_text})
    return hits


def scan_r1(rel: str) -> list[dict]:
    path = ROOT / rel
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    comments = {i: ln[ln.find("#"):] for i, ln in enumerate(lines, start=1) if "#" in ln}
    hits = []
    for i, line in enumerate(lines, start=1):
        code = line.split("#", 1)[0]
        m = R1_RE.search(code)
        if not m:
            continue
        tag, tag_text = _find_tag(lines, comments, i, i)
        hits.append({"file": rel, "line": i, "cat": "R1", "call": m.group(0), "tag": tag, "tag_text": tag_text})
    return hits


def scan(rel: str) -> list[dict]:
    return scan_python(rel) if rel.endswith(".py") else scan_cpp(rel)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--panel", choices=sorted(PANEL_PATHS), help="fail if this panel's path has an untagged call")
    ap.add_argument("--untagged", metavar="FILE", help='print untagged calls in FILE, or "all"')
    args = ap.parse_args()

    per_file: dict[str, list[dict]] = {}
    group_of: dict[str, str] = {}
    for group, patterns in GROUPS.items():
        for rel in expand(patterns):
            if rel in per_file or rel == "stage_f/atlas_lint.py":
                continue
            per_file[rel] = scan(rel)
            group_of[rel] = group
    r1 = {rel: scan_r1(rel) for rel in RENDER_FILES}

    if args.untagged:
        for rel, hits in per_file.items():
            if args.untagged != "all" and rel != args.untagged:
                continue
            if group_of[rel] == "cascade as trained":
                continue
            for h in hits:
                if h["tag"] is None:
                    print(f"{rel}:{h['line']}: {h['cat']}: {h['call']}")
        for rel, hits in r1.items():
            if args.untagged in ("all", rel):
                for h in hits:
                    if h["tag"] is None:
                        print(f"{rel}:{h['line']}: R1: {h['call']}")
        return 0

    panel_files = set(PANEL_PATHS.get(args.panel, []))
    print("| Group | File | Calls | " + " | ".join(TAGS) + " | Untagged | Effect nodes (R1) |")
    print("|---|---|---:|" + "---:|" * len(TAGS) + "---:|---:|")
    totals: Counter = Counter()
    group_untagged: dict[str, int] = defaultdict(int)
    failing = 0
    for rel, hits in per_file.items():
        group = group_of[rel]
        tags = Counter(h["tag"] for h in hits if h["tag"])
        untagged = sum(1 for h in hits if h["tag"] is None)
        if group == "cascade as trained":
            tags, untagged = Counter({"numeric": len(hits)}), 0
        r1_hits = r1.get(rel, [])
        r1_untagged = sum(1 for h in r1_hits if h["tag"] is None)
        if not hits and not r1_hits:
            continue
        mark = " *" if rel in panel_files else ""
        r1_cell = f"{len(r1_hits)} ({r1_untagged} untagged)" if rel in r1 else ""
        print(f"| {group} | `{rel}`{mark} | {len(hits)} | " + " | ".join(str(tags.get(t, 0)) for t in TAGS)
              + f" | {untagged} | {r1_cell} |")
        totals["calls"] += len(hits)
        totals["untagged"] += untagged
        for t in TAGS:
            totals[t] += tags.get(t, 0)
        group_untagged[group] += untagged
        if rel in panel_files:
            failing += untagged + r1_untagged
    print(f"| **total** | | {totals['calls']} | " + " | ".join(str(totals[t]) for t in TAGS)
          + f" | {totals['untagged']} | |")
    print()
    print("Untagged by group: " + ", ".join(f"{g} {n}" for g, n in group_untagged.items()))
    print(f'"cascade as trained" files carry one file-level declaration: "{AS_TRAINED}".')
    if args.panel:
        missing = [f for f in sorted(panel_files) if not (ROOT / f).exists()]
        print(f"Panel {args.panel} path (marked *): {len(panel_files)} files, {failing} untagged calls or effect nodes."
              + (f" Not yet written: {', '.join(missing)}." if missing else ""))
        return 1 if failing else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
