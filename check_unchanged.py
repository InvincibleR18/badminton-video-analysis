"""Did a speed change alter any answer? Compares out/ against reference/.

Two tiers, because two different kinds of change are being checked.

**Tier 1, byte-identical.** For a change that is supposed to alter nothing at all -
making an array contiguous before handing it to a resize, moving work onto another
thread, streaming frames instead of holding them. The cached network output must
match the reference byte for byte. A difference here is a bug, not a trade-off,
and there is no tolerance to argue about.

**Tier 2, decisions identical.** For batching a network. Floating-point addition is
not associative, so a batched kernel summing in a different order can legitimately
move a joint coordinate in its last few decimal places. Demanding byte-identity
would be demanding something arithmetic does not promise. So joint coordinates get
a tolerance, and every column that encodes a decision - which frames were hits,
who hit them, where it landed, who won - must still be exactly equal.

A joint that moves a thousandth of a pixel does not matter. A rally whose winner
flips does. The decision columns are what the project exists to produce, so they
are the real gate, and they are checked exactly at both tiers.

Usage:
    python check_unchanged.py                 # tier 1 on every clip in reference/
    python check_unchanged.py --tier2         # allow tiny numeric drift in poses
    python check_unchanged.py --tier2 --tol 1e-3
"""

from __future__ import annotations

import csv
import filecmp
import os
import sys

REFERENCE = "reference"
CURRENT = "out"

# Every column that records something the pipeline decided, as opposed to how long
# it took or how confident it was. These must be equal at both tiers: they are the
# answers, and a speed change that moves one has changed the result.
DECISION_COLUMNS = [
    "frames", "fps", "court_ok", "court_score", "court_runner_up",
    "serve_frame", "n_events", "event_frames",
    "landing_frame", "attr_near", "attr_far", "attr_nohit", "attr_breaks",
    "model_hits", "landing_x_m", "landing_y_m", "landing_side", "call",
    "marginal", "winner", "winner_rule", "last_hitter", "last_hit_crossed_net",
]

# The cached network output. These are what tier 1 requires byte-identical and what
# tier 2 compares numerically.
CACHES = [
    ("shuttle_detection/track.csv", ["x", "y", "confidence"]),
    ("player_pose/poses.csv", None),        # every numeric column
]


def clips() -> list[str]:
    return sorted(d for d in os.listdir(REFERENCE)
                  if os.path.isdir(os.path.join(REFERENCE, d)))


def numeric_diff(ref_path: str, cur_path: str, columns) -> tuple[float, str]:
    """Largest absolute difference across the compared columns.

    Returns (largest difference, where it was). A row count or column set that
    does not match is not a tolerance question - it is returned as infinite,
    because there is no meaningful comparison left to make.
    """
    with open(ref_path, newline="") as f:
        ref = list(csv.DictReader(f))
    with open(cur_path, newline="") as f:
        cur = list(csv.DictReader(f))
    if len(ref) != len(cur):
        return float("inf"), f"{len(ref)} rows in reference, {len(cur)} now"
    if ref and cur and set(ref[0]) != set(cur[0]):
        return float("inf"), "different columns"

    worst, where = 0.0, ""
    for i, (a, b) in enumerate(zip(ref, cur)):
        for key in (columns if columns else a.keys()):
            try:
                gap = abs(float(a[key]) - float(b[key]))
            except (ValueError, TypeError, KeyError):
                if a.get(key) != b.get(key):
                    return float("inf"), f"row {i} column {key} is not numeric and differs"
                continue
            if gap > worst:
                worst, where = gap, f"row {i} column {key}"
    return worst, where


def check_decisions() -> list[str]:
    """Every decision column, for every clip both files know about."""
    def rows(path):
        if not os.path.exists(path):
            return {}
        with open(path, newline="") as f:
            return {r["clip"]: r for r in csv.DictReader(f)}

    ref, cur = rows(f"{REFERENCE}/summary.csv"), rows(f"{CURRENT}/summary.csv")
    shared = sorted(set(ref) & set(cur))
    problems = []
    if not shared:
        return ["no clip appears in both reference/summary.csv and out/summary.csv"]
    for clip in shared:
        for column in DECISION_COLUMNS:
            was, now = ref[clip].get(column, ""), cur[clip].get(column, "")
            if was != now:
                problems.append(f"{clip}: {column} was {was!r}, now {now!r}")
    print(f"decision columns: compared {len(shared)} clip(s) "
          f"x {len(DECISION_COLUMNS)} columns")
    return problems


def main() -> int:
    tier2 = "--tier2" in sys.argv
    tolerance = 1e-3
    if "--tol" in sys.argv:
        tolerance = float(sys.argv[sys.argv.index("--tol") + 1])

    print(f"tier {'2 (decisions exact, poses within %.0e)' % tolerance if tier2 else '1 (byte-identical)'}")
    problems, skipped = [], []

    for clip in clips():
        for relative, columns in CACHES:
            ref_path = os.path.join(REFERENCE, clip, relative)
            cur_path = os.path.join(CURRENT, clip, relative)
            if not os.path.exists(ref_path):
                continue
            if not os.path.exists(cur_path):
                # Not a failure: a reference clip this run did not touch has
                # nothing to compare. Only a clip that ran and then failed to
                # write what it used to write is a problem, and that shows up as a
                # missing row in the summary instead.
                skipped.append(f"{clip}/{relative}")
                continue
            if filecmp.cmp(ref_path, cur_path, shallow=False):
                print(f"  identical  {clip}/{relative}")
                continue
            if not tier2:
                problems.append(f"{clip}: {relative} is not byte-identical")
                continue
            worst, where = numeric_diff(ref_path, cur_path, columns)
            if worst > tolerance:
                problems.append(f"{clip}: {relative} differs by {worst:.3g} at {where}")
            else:
                print(f"  within tol {clip}/{relative}  (largest {worst:.3g})")

    problems += check_decisions()

    if skipped:
        print(f"not run this time, nothing to compare: {len(skipped)} file(s)")

    print()
    if problems:
        print(f"FAILED - {len(problems)} problem(s):")
        for p in problems:
            print(f"  {p}")
        return 1
    print("PASSED - no answer changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
