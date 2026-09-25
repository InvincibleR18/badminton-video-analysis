"""Check the pipeline's verdict - who won the rally - against the hand labels.

    venv/bin/python -m evaluate.evaluate_outcome

Every clip with a label file is checked, so a newly labelled clip is picked up without
editing anything here. The companion report, evaluate_hits, scores the events inside a
rally; this one scores the single answer the project exists to produce.

WHAT IS COMPARED. Two things are labelled about the end of a rally and neither was
being checked anywhere:

    winner  near or far. The pipeline's own answer is in out/summary.csv's winner
            column, decided by outcome_prediction from where the shuttle landed and,
            for an out call, who hit it there.
    result  how the rally ended: correct means the last shot came down inside the
            opponent's court, fault means it went out or into the net. The pipeline's
            nearest equivalent is its in/out call, so correct is scored against a call
            of in and fault against a call of out.

A rally that ended in the net is counted on its own line rather than as a wrong call.
Nothing in the pipeline detects a net hit, so the shuttle it sees is one that dropped
at the net and landed inside the lines: reporting that as a bad in/out call would be
blaming the call for a rule that is not implemented. The labels say which rallies
these are, because the shot that fails to get over is marked with a net mark.

WHY THIS READS out/summary.csv INSTEAD OF RECOMPUTING. evaluate_hits deliberately
re-runs both hit detectors from current source rather than reading what the last run
saved, so its report cannot describe code that no longer exists. That is not available
here: the verdict needs the court, and court detection is reached through run_court in
run_pipeline.py along with its tie-breaking and its diagnostic pictures, not through a
function this could call. So the verdict is taken from the run that produced it, which
makes this report exactly as old as the last pipeline run over these clips. Run the
pipeline first, then this.

The guard against reading a stale answer is the same one evaluate_hits uses on a saved
track: the frame count in the summary row must equal the frame count the clip was
labelled with. A row from a different cut of the clip is skipped and named.

WHAT IT WRITES, under out/evaluation/:

    outcome.csv   one row per labelled clip: what was labelled, what the pipeline
                  called, and whether that was right

The terminal gets two count tables. The winner is split by collection, because a
collection is one camera at one frame rate and a single pooled row averages that
difference away. The ending table is not: its rows are already the kinds of ending,
and splitting those by collection would leave counts too small to read.
"""

from __future__ import annotations

import csv
import os

from run_pipeline import OUT_ROOT, clip_label
from utils import rally_labels_path, read_rally_labels

from .evaluate_hits import labelled_clips, source_of

OUTCOME_CSV = f"{OUT_ROOT}/evaluation/outcome.csv"
SUMMARY_CSV = f"{OUT_ROOT}/summary.csv"

OUTCOME_FIELDS = ["clip", "source", "labelled_winner", "called_winner", "winner_result",
                  "labelled_result", "ends_in_net", "call", "marginal", "winner_rule",
                  "error"]

# What a labelled result expects the in/out call to be. A rally that ended in the net
# is not in here: see the module docstring for why it is counted apart.
CALL_FOR_RESULT = {"correct": "in", "fault": "out"}


def read_summary_rows(path: str = SUMMARY_CSV) -> dict[str, dict]:
    """The pipeline's last answer for every clip it has run, keyed by clip label."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} does not exist - run run_pipeline.py first")
    with open(path) as f:
        return {row["clip"]: row for row in csv.DictReader(f)}


def score_clip(clip: str, source: str, labels: dict, row: dict) -> dict:
    """One clip's row: what was labelled, what was called, and whether it was right.

    winner_result is correct, wrong or no call. No call is kept apart from wrong on
    purpose - a pipeline that declines to answer and one that answers wrongly fail
    differently, and only the second is dangerous.
    """
    called = row["winner"]
    labelled = labels.get("winner")
    return {
        "clip": clip,
        "source": source,
        "labelled_winner": labelled or "",
        "called_winner": called or "",
        "winner_result": ("no call" if not called
                          else "correct" if called == labelled else "wrong"),
        "labelled_result": labels.get("result") or "",
        "ends_in_net": int(any(m["kind"] == "net" for m in labels["marks"])),
        "call": row["call"] or "",
        "marginal": row["marginal"] or "",
        "winner_rule": row["winner_rule"] or "",
        "error": row["error"] or "",
    }


def winner_table(rows: list[dict]) -> list[str]:
    """Rallies, correct, wrong and no call - one line per collection, then the total."""
    def counts(group: list[dict]) -> tuple[int, int, int, int]:
        return (len(group),
                sum(r["winner_result"] == "correct" for r in group),
                sum(r["winner_result"] == "wrong" for r in group),
                sum(r["winner_result"] == "no call" for r in group))

    groups = [(s, [r for r in rows if r["source"] == s])
              for s in sorted({r["source"] for r in rows})]
    if len(groups) < 2:
        groups = []
    width = max([len(s) for s, _ in groups] + [len("all clips")]) + 2

    lines = ["WINNER (against the hand-labelled winner)",
             f"{'':<{width}}{'rallies':>9}{'correct':>10}{'wrong':>8}{'no call':>10}"]
    for name, group in groups + [("all clips", rows)]:
        n, ok, bad, none = counts(group)
        lines.append(f"{name:<{width}}{n:>9}{ok:>10}{bad:>8}{none:>10}")
    return lines


def ending_table(rows: list[dict]) -> list[str]:
    """How the rally was labelled as ending, against the in/out call the pipeline made.

    Rows are (labelled result, ended in the net), because those are the two things the
    label says about the ending and the pipeline can only answer the first of them.
    """
    kinds = sorted({(r["labelled_result"], r["ends_in_net"]) for r in rows})
    width = max(len("fault, into the net"), len("labelled")) + 2
    lines = ["HOW THE RALLY ENDED (labelled) against the pipeline's in/out call",
             f"{'labelled':<{width}}{'clips':>7}{'called in':>12}{'called out':>13}"
             f"{'no call':>10}{'as expected':>14}"]
    for result, in_net in kinds:
        group = [r for r in rows if (r["labelled_result"], r["ends_in_net"]) == (result, in_net)]
        name = f"{result or 'unlabelled'}{', into the net' if in_net else ''}"
        wanted = CALL_FOR_RESULT.get(result)
        # A net ending has no expected call: nothing detects a net hit, so the number
        # would be scoring a rule that is not implemented.
        expected = "n/a" if in_net else sum(r["call"] == wanted for r in group)
        lines.append(f"{name:<{width}}{len(group):>7}"
                     f"{sum(r['call'] == 'in' for r in group):>12}"
                     f"{sum(r['call'] == 'out' for r in group):>13}"
                     f"{sum(not r['call'] for r in group):>10}{str(expected):>14}")
    return lines


def main():
    summary = read_summary_rows()
    rows, skipped = [], []
    for video_path in labelled_clips():
        clip = clip_label(video_path)
        labels = read_rally_labels(rally_labels_path(video_path))
        row = summary.get(clip)
        if row is None:
            skipped.append(f"{clip}: no row in {SUMMARY_CSV} - run run_pipeline.py on it")
            continue
        # The same guard evaluate_hits puts on a saved track: a different frame count
        # means the saved answer came from a different cut of the clip, and nothing
        # about it can be compared with these labels.
        if row["frames"] and int(row["frames"]) != labels["frames"]:
            skipped.append(f"{clip}: summary says {row['frames']} frames, "
                           f"labelled with {labels['frames']}")
            continue
        rows.append(score_clip(clip, source_of(video_path), labels, row))

    for line in skipped:
        print(f"SKIPPED {line}")
    if not rows:
        print("No clips could be checked.")
        return

    print()
    print("\n".join(winner_table(rows)))
    print()
    print("\n".join(ending_table(rows)))

    os.makedirs(os.path.dirname(OUTCOME_CSV), exist_ok=True)
    with open(OUTCOME_CSV, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=OUTCOME_FIELDS)
        out.writeheader()
        out.writerows(rows)
    print(f"\nsaved {OUTCOME_CSV}")


if __name__ == "__main__":
    main()
