"""Where a run's time goes: three clocks per piece of work, recorded as spans.

A span is one region of code with a label, and for that region: how much time
passed, how much CPU was spent, and whether the region contains GPU work.

**The instrument does not touch what it measures.** Every span is two clock reads
at each end - nanoseconds against stages measured in seconds - and nothing else.
In particular nothing here ever tells the GPU to wait.

An earlier version did: spans containing GPU calls drained the GPU queue before
stopping their clock, on the reasoning that a GPU call returns before its work
runs, so timing it naively measures the queueing. That reasoning was right about
GPU calls and wrong about this pipeline, and the cure was worse than the disease -
blocking the CPU until the GPU finishes is exactly what a pipelined design exists
to avoid, so the instrument could suppress the overlap it was there to measure.

It was also unnecessary. Every region timed here already ends where its results
are back in CPU memory, which forces the wait as a side effect of real work:
onnxruntime's run() is synchronous; the shuttle stage ends
`model(...).cpu().numpy()` and `.cpu()` cannot finish before the GPU has produced
the data; the joint model returns arrays numpy will accept, which is only possible
once they are off the GPU. So elapsed time around those regions already *is* the
GPU's duration, with no help needed.

WHY THREE CLOCKS. One number cannot tell computing apart from waiting, and that
gap has already cost real time on this project: the rally that spent 1255s
swapping looked merely slow, and the cause was only found by comparing it against
a rally of similar length. Together the three separate every case:

- cpu / elapsed is the average number of cores in use. 1.0 is serial on one core,
  8.0 means a thread pool is working. This is how threading gets verified
  directly instead of inferred from a before-and-after time.
- elapsed - gpu is how long the GPU sat idle inside a stage.
- High elapsed, low cpu, low gpu means stalled on memory or disk. That is the swap
  signature, and it is the one case a single clock cannot tell apart from
  GPU-bound work, which looks identical on elapsed alone.

WHAT THE CLOCKS ARE, EXACTLY.

- elapsed: time.perf_counter(), monotonic. Only counts forward, so it cannot
  produce negative durations the way a time-of-day clock can when the machine
  syncs with a time server.
- cpu: time.process_time(), user + system CPU for the whole process, summed over
  every thread. A stage using 8 cores for 1 second therefore reports 8 seconds of
  CPU - that is the measurement, not an error. It counts no GPU work at all,
  because the GPU is not the CPU.
- gpu: the elapsed time of spans tagged gpu=True. This is time spent inside GPU
  calls, including launch and host-to-device transfer - not silicon busy time. For
  that, cross-check with `powermetrics --samplers gpu_power` alongside a run.
"""

from __future__ import annotations

import csv
import os
import resource
import sys
import threading
import time
from contextlib import contextmanager

_current: "Spans | None" = None


class Span:
    """One timed region: what it was, how long it took, what it cost."""

    __slots__ = ("label", "start", "end", "cpu_start", "cpu_end", "thread", "gpu")

    def __init__(self, label: str, start: float, cpu_start: float, gpu: bool):
        self.label = label
        self.start = start
        self.cpu_start = cpu_start
        self.gpu = gpu
        self.end = start
        self.cpu_end = cpu_start
        self.thread = threading.current_thread().name

    @property
    def elapsed(self) -> float:
        return self.end - self.start

    @property
    def cpu(self) -> float:
        return self.cpu_end - self.cpu_start

    @property
    def cores(self) -> float:
        """Average cores in use across the region. 1.0 is one core, fully busy."""
        return self.cpu / self.elapsed if self.elapsed > 1e-9 else 0.0


class Spans:
    """Every timed region of one clip."""

    def __init__(self) -> None:
        self.rows: list[Span] = []
        self.started = time.perf_counter()
        self.cpu_started = time.process_time()

    # -- recording -------------------------------------------------------

    def add(self, span: Span) -> None:
        self.rows.append(span)

    # -- per-label numbers -----------------------------------------------

    def _with(self, label: str) -> list[Span]:
        return [s for s in self.rows if s.label == label]

    def elapsed(self, label: str) -> float:
        """Time passed inside spans with exactly this label.

        Exactly, not by prefix: a stage span "poses" and the sub-spans
        "poses.joints" inside it cover the same seconds, so matching by prefix
        counts that time twice and the stage totals stop adding up to the clock.
        """
        return sum(s.elapsed for s in self._with(label))

    def cpu(self, label: str) -> float:
        return sum(s.cpu for s in self._with(label))

    def calls(self, label: str) -> int:
        return len(self._with(label))

    def gpu_within(self, label: str) -> float:
        """GPU time of this label - itself if it is gpu-tagged, plus anything
        gpu-tagged nested under it.

        Both halves are needed. Asked about a stage like "poses" the answer lives in
        its sub-spans; asked about "poses.joints", which is itself the gpu-tagged
        region, the answer is that span. Counting only the nested case reports 0%
        for every sub-span that actually is the GPU work.
        """
        return sum(s.elapsed for s in self.rows
                   if s.gpu and (s.label == label
                                 or s.label.startswith(label + ".")))

    def sub_labels(self, label: str) -> list[str]:
        """Sub-span labels of one stage, longest-running first."""
        seen = {s.label for s in self.rows if s.label.startswith(label + ".")}
        return sorted(seen, key=lambda name: -self.elapsed(name))

    def labels(self) -> list[str]:
        out, seen = [], set()
        for s in self.rows:
            if s.label not in seen:
                seen.add(s.label)
                out.append(s.label)
        return out

    # -- whole-clip numbers ----------------------------------------------

    def wall(self) -> float:
        return max((s.end for s in self.rows), default=self.started) - self.started

    def total_cpu(self) -> float:
        return time.process_time() - self.cpu_started

    def _covered(self, spans: list[Span]) -> float:
        """Clock time during which at least one of these spans was running.

        Overlapping spans are merged rather than added, so this answers "how much
        of the clock was this busy" - which is what idle time measures against.
        """
        total, end = 0.0, None
        for start, stop in sorted((s.start, s.end) for s in spans):
            if end is None or start > end:
                total += stop - start
                end = stop
            elif stop > end:
                total += stop - end
                end = stop
        return total

    def gpu_busy(self) -> float:
        return self._covered([s for s in self.rows if s.gpu])

    def gpu_idle(self) -> float:
        return self.wall() - self.gpu_busy()

    def overlap(self) -> float:
        """Work done concurrently. Zero while everything is serial."""
        return sum(s.elapsed for s in self.rows) - self._covered(self.rows)

    def run_peak_rss_gb(self) -> float:
        """Largest resident memory *this process* has reached, in GB.

        A high-water mark for the process, not the clip, and it cannot be reset:
        a run of many clips repeats the worst clip's figure against all the rest.
        It says how close a run came to the machine's memory, not which clip got
        there. macOS reports bytes; Linux reports kilobytes.
        """
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return raw / 1e9 if sys.platform == "darwin" else raw * 1024 / 1e9

    # -- output ----------------------------------------------------------

    def write(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["label", "start_s", "end_s", "elapsed_s", "cpu_s",
                          "cores", "gpu", "thread"])
            for s in sorted(self.rows, key=lambda s: s.start):
                out.writerow([s.label, f"{s.start - self.started:.3f}",
                              f"{s.end - self.started:.3f}", f"{s.elapsed:.3f}",
                              f"{s.cpu:.3f}", f"{s.cores:.2f}",
                              1 if s.gpu else 0, s.thread])


@contextmanager
def clip(spans: Spans):
    """Make spans the recorder that span() writes to."""
    global _current
    previous, _current = _current, spans
    try:
        yield spans
    finally:
        _current = previous


@contextmanager
def span(label: str, gpu: bool = False):
    """Time a region of code.

    gpu=True only tags the span so GPU time can be summed later. It changes
    nothing about how the region runs - see this file's header for why no
    synchronisation happens here.
    """
    recorder = _current
    if recorder is None:
        yield
        return
    s = Span(label, time.perf_counter(), time.process_time(), gpu)
    try:
        yield
    finally:
        s.end = time.perf_counter()
        s.cpu_end = time.process_time()
        recorder.add(s)
