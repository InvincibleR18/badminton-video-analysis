"""Where a run's time actually goes, recorded as spans rather than durations.

A span is one piece of work with a label, the moment it started, the moment it
ended, and the thread that ran it. Durations can be derived from spans; spans
cannot be derived from durations, so nothing is thrown away by recording them
this way. Today nothing in the pipeline overlaps and the derived numbers are
exactly what a stopwatch would give. Once a stage reads frames on one thread
while the GPU works on another, a list of durations stops being addable and
these numbers keep meaning what they say.

Three things this file exists to get right:

**The clock is monotonic.** time.perf_counter() only counts forward from an
arbitrary zero. The time of day can step backwards when the machine syncs with a
time server, which produces negative durations in a table nobody re-reads.

**GPU work is asynchronous.** Asking the GPU to run a network does not run it: the
CPU writes a description of the work, hands it to the driver and returns, often
in well under a millisecond, while the work itself takes hundreds. A stopwatch
around that call measures how long it took to *ask*. The answer is not slightly
wrong, it is wrong by a factor of thousands and wrong in the flattering
direction - the GPU looks instant, so every stage looks CPU-bound. gpu_span waits
for the GPU to drain before it stops its clock.

**That wait is not free.** Draining the GPU is exactly what a pipelined design
exists to avoid, so leaving fine-grained GPU timing switched on would slow the
run down and then report the slowed-down version as if it were the real one.
Hence two grains: stage spans, which sit at boundaries where the next stage needs
the results anyway and so cost nothing, and detail spans inside a stage, which
force serialisation and are opt-in (PIPELINE_TIMING_DETAIL=1).
"""

from __future__ import annotations

import csv
import os
import resource
import sys
import threading
import time
from contextlib import contextmanager

# Sub-stage spans force the CPU to wait for the GPU, which suppresses the overlap
# they would otherwise be measuring. Off by default, so a normal run is timed but
# not slowed; on when the question is where the time inside one stage goes.
DETAIL = os.environ.get("PIPELINE_TIMING_DETAIL") == "1"

_current: "Spans | None" = None


def _sync_gpu() -> None:
    """Block until the GPU has finished everything queued.

    Imported lazily: a clip that never reaches a network stage should not pay for
    loading torch, and a machine without it should not fail here. onnxruntime
    needs no equivalent - its run() already blocks until the answer is ready.
    """
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
    except Exception:
        pass


class Spans:
    """Every piece of work in one clip, as (label, start, end, thread)."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, float, float, str]] = []
        self.started = time.perf_counter()

    def record(self, label: str, start: float, end: float) -> None:
        self.rows.append((label, start, end, threading.current_thread().name))

    # -- derived numbers -------------------------------------------------

    def wall(self) -> float:
        """Elapsed time for the clip. Not the sum of the spans once work overlaps."""
        return max((r[2] for r in self.rows), default=self.started) - self.started

    def busy(self, label: str) -> float:
        """Total time spent inside spans with exactly this label.

        Exactly, not by prefix: a stage span named "poses" and the detail spans
        named "poses.joints" that sit inside it cover the same seconds, so summing
        by prefix counts that time twice and the stage columns stop adding up to
        the wall clock.

        May still exceed wall() once work genuinely overlaps, and that is the
        point: two threads each busy ten seconds over the same ten seconds is
        twenty seconds of work done in ten.
        """
        return sum(r[2] - r[1] for r in self.rows if r[0] == label)

    def inside(self, prefix: str) -> list[tuple[str, float]]:
        """Detail spans within one stage, as (label, total seconds), largest first.

        Only the sub-spans - the stage's own span is excluded, so these sum to at
        most the stage total rather than to twice it.
        """
        totals: dict[str, float] = {}
        for label, start, end, _ in self.rows:
            if label.startswith(prefix + "."):
                totals[label] = totals.get(label, 0.0) + (end - start)
        return sorted(totals.items(), key=lambda item: -item[1])

    def _covered(self, rows) -> float:
        """Wall-clock time during which at least one of these spans was running.

        Overlapping spans are merged rather than added, so this answers "how much
        of the clock was this busy", which is what idle time is measured against.
        """
        intervals = sorted((r[1], r[2]) for r in rows)
        total, end = 0.0, None
        for start, stop in intervals:
            if end is None or start > end:
                total += stop - start
                end = stop
            elif stop > end:
                total += stop - end
                end = stop
        return total

    def gpu_busy(self) -> float:
        return self._covered([r for r in self.rows if r[0].endswith(".gpu")])

    def gpu_idle(self) -> float:
        """The number this whole exercise is trying to drive down."""
        return self.wall() - self.gpu_busy()

    def overlap(self) -> float:
        """How much work was done concurrently. Zero while everything is serial."""
        return sum(r[2] - r[1] for r in self.rows) - self._covered(self.rows)

    def peak_rss_gb(self) -> float:
        """Largest resident memory *this process* has reached, in GB.

        A high-water mark for the process, not for the clip, and it cannot be reset.
        A run of many clips therefore reports the same figure against every clip
        from the worst one onwards - it says how close the run came to the machine's
        16 GB, not which clip got there. Read it per run, or run one clip, and read
        the timing_spans file for anything per clip.

        macOS reports ru_maxrss in bytes; Linux reports kilobytes.
        """
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return raw / 1e9 if sys.platform == "darwin" else raw * 1024 / 1e9

    def write(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["label", "start_s", "end_s", "seconds", "thread"])
            for label, start, end, thread in sorted(self.rows, key=lambda r: r[1]):
                out.writerow([label, f"{start - self.started:.3f}",
                              f"{end - self.started:.3f}", f"{end - start:.3f}",
                              thread])


@contextmanager
def clip(spans: Spans):
    """Make spans the recorder that span() and gpu_span() write to."""
    global _current
    previous, _current = _current, spans
    try:
        yield spans
    finally:
        _current = previous


@contextmanager
def span(label: str):
    """Time a piece of CPU work."""
    start = time.perf_counter()
    try:
        yield
    finally:
        if _current is not None:
            _current.record(label, start, time.perf_counter())


@contextmanager
def gpu_span(label: str):
    """Time work that ends on the GPU, waiting for it before stopping the clock.

    The label is suffixed .gpu so idle time can be computed without a separate
    list of which stages use the GPU.
    """
    _sync_gpu()
    start = time.perf_counter()
    try:
        yield
    finally:
        _sync_gpu()
        if _current is not None:
            _current.record(label + ".gpu", start, time.perf_counter())


@contextmanager
def detail(label: str, gpu: bool = False):
    """A span inside a stage, recorded only when PIPELINE_TIMING_DETAIL=1.

    Opt-in because a GPU detail span drains the GPU mid-stage, which is precisely
    the overlap a pipelined stage is built to create.
    """
    if not DETAIL:
        yield
        return
    with (gpu_span(label) if gpu else span(label)):
        yield
