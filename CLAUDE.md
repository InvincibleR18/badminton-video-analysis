# Badminton rally-winner analysis

Given a video of a single badminton rally, decide who won it: the player nearer the
camera or the player further away. `plan.md` holds the problem statement and the
case breakdown; read it first.

Only **case 1a** is in scope right now: a rally won by a clean shot landing inside
the opponent's court, away from the lines. That scope is what makes the current
approach viable, so check a change is still needed for 1a before building it.

---

## Working practices

1. **When asked how something is normally done, search rather than derive.**
   Reasoning from first principles yields a plausible design that can be wrong in
   ways a short search catches immediately. It feels like work, so the skipped
   step goes unnoticed.
2. **Verify a subagent's output as rigorously as your own work.** Delegating a
   design does not delegate responsibility for checking it, and a subagent
   reasoning from first principles has the same blind spot you do.
3. **Before adding a validation check, construct an input it should reject and
   confirm it does.** A check that cannot fail gives false confidence, and it is
   easy to write one by accident when the check sounds meaningful.
4. **State measured facts and predictions differently.** If something is checkable
   in one command, check it before asserting it.
5. **Cross-check an interpretation of data against something independently known
   before building on it.** A wrong interpretation early propagates silently
   through everything after.
6. **Answer the question asked first, in one sentence.** If the premise is out of
   date, say so before explaining anything else.
7. **Stage files explicitly** rather than with broad staging commands, which sweep
   in changes you did not make and were not asked to commit.

## Code guidelines

1. **Separate computation from I/O.** Functions in `court_detection/` take data in
   and return data out; reading video and writing debug images is the runner's job.
2. **One function, one pipeline stage.**
3. **No premature scaffolding**: no classes, config files, CLI args or test suite
   until the approach is proven to work.
4. **Every stage's output inspectable on disk**, in its own subfolder under `out/`.
5. **Never use the ball CSV or on-screen scorecard from the dataset**, even for
   prototyping. The real pipeline must work on generic video where neither exists.
6. **Build one small increment at a time**, run it, and look at the actual output
   before writing the next piece.
7. **Avoid hard-coded numbers that only work for one input size.** If a value
   depends on the size of the input, compute it from that size, so the code works
   unchanged on larger or smaller inputs.
8. **Name a function for what it produces and the method it uses**, so competing
   approaches are distinguishable without reading the body.
9. **Before adding a cleanup or smoothing step, check what it removes at the
   extremes**, not just the typical case. A step tuned for one part of the data can
   destroy another entirely.
10. **Label assumptions about the input as assumptions**, distinct from facts that
    follow from the domain, so a later reader knows which lines break on different
    input.
11. **Throwaway diagnostic scripts go in the scratchpad, not the repo.**
12. **Prefer raising over returning a result that looks valid.** Silent
    plausible-but-wrong output is worse than stopping.

---

## Current state

**Court detection is complete and verified.** Shuttle tracking has not been started.

```
run_spike.py              runner: all I/O, debug images, CSV
utils.py                  sample_frames
court_detection/
  background.py           isolate_static_background_median
  line_mask.py            create_line_mask_by_local_contrast
  line_segments.py        detect_line_segments_hough
  line_merging.py         Line, merge_collinear_segments
  court_model.py          court geometry in metres
  boundary.py             Court, select_court_boundary, CourtCalibrationError
```

Run with `venv/bin/python3 run_spike.py` (~4.5s). Writes `out/background/`,
`out/mask/`, `out/lines/` (incl. `merged_lines.csv`), `out/court/`.

Dependencies are only `opencv-python` and `numpy`.

### Results on the sample clip
`TrackNetV2_dataset/Professional/match1/video/1_01_00.mp4`

175 segments → 46 merged lines → of 26,022 candidate quadrilaterals, exactly one
explains all 8 held-out court lines. Runner-up explains 7. Reprojection error on
lines *not* used to build the homography: under ~1px.

---

## Decisions that look wrong unless you know why

**No aspect-ratio or "is it court-shaped" check on the four corners.** A homography
maps any four points onto any rectangle, so such a test passes every candidate and
proves nothing. Do not add one.

**No assumption about how much of the frame the court fills.** An earlier version
required the quad to cover a minimum area and frame height. It worked on this clip
but would not survive a different venue or framing, and it was masking a scoring
flaw rather than fixing it.

**Scoring counts *distinct* detected lines explained, not pixel coverage.** Asking
only "does a predicted line land on line pixels" rewards any hypothesis that
squeezes the whole court model into a small pixel-dense area, since everything then
lands on something. Five hypotheses tied at a perfect pixel score, four of them
degenerate slivers over advertising boards. Requiring eight *distinct* matches, in
eight different places, drops those to 0.125–0.375.

**Background frames are sampled from 55–95% of the clip, not the whole clip.**
Rallies open with a low-motion serve setup. Sampling uniformly over-represents it,
players barely move during it, and the per-pixel median then keeps a player ghost.

**The homography is anchored to the centre of the paint, not the court edge.**
Detected lines sit at the middle of the 40mm stripe (verified: fits land within
~0.5px of measured paint centres). So boundary corners map to 0.02 / 6.08 / 0.02 /
13.38 rather than 0 / 6.10 / 0 / 13.40. The true edges stay correct for in/out
tests, which matters because a shuttle touching a line is in.

**No morphological cleanup on the line mask.** Lines running across the court are
only 2–3px thick after foreshortening; a 3×3 erosion erases them completely.
Speckle is left for the length filter in line detection to remove.

---

## Measured facts about the sample clip

Horizontal court lines, image y → world y (metres):

| image y | line | world y |
|---|---|---|
| 380 | far back boundary | 0 |
| 391 | far doubles long service | 0.76 |
| 454 | far short service | 4.72 |
| 536 | near short service | 8.68 |
| 642 | near doubles long service | 12.64 |
| 667 | near back boundary | 13.40 |

Vertical lines at row y=600: x = 302 (left doubles), 354 (left singles), 637
(centre), 920 (right singles), 971 (right doubles).

Court line widths: 4–6px for lines running away from the camera, 2–3px for lines
running across it — foreshortening makes cross-court lines *thinner*, not thicker.

---

## Gotchas

**The net's top edge projects *above* the far baseline** (y≈352 vs y≈380), because
it is elevated ~1.55m. Any rule of the form "the extreme horizontal line is the
baseline" selects the net.

**The floor homography is valid only for points on the floor.** It is a 2D→2D plane
map and never encodes camera pose. Even with a fully calibrated camera, one pixel
back-projects to a *ray*, not a point — "this point is on the floor" is the extra
constraint that collapses that ray. The net's foot is on the plane and is predicted
correctly at (351, 494) and (926, 493); the net's top is not, and appears 142px
higher than the predicted foot.

---

## Next: shuttle tracking

**Shuttle detection is the prerequisite, not landing detection.** Every landing
signal — trajectory stopping, motion blur, going stationary — presupposes knowing
where the shuttle is.

Open questions from the last session, unresolved:
- The landing was **not locatable by eye** in the sample clip's final frames. The
  shuttle is a few pixels and fast.
- The sample clip **may not be a case 1a rally at all** — both players converge at
  the net at the end, suggesting a net shot. Pick a clip that clearly shows a
  mid-court landing before building detection against it.
- Landing cannot be **extrapolated**, only observed: predicting where a trajectory
  meets the floor needs height, which one camera does not give.

For case 1a specifically, note that **hit detection may be unnecessary**: if the
shuttle lands in bounds, the player on that side failed to return it and loses.
Landing point plus which half of the court it is in is sufficient. Last-hitter
inference is only needed for out-of-bounds, which is outside 1a.

---

## Research already done — do not repeat

- [MonoTrack](https://openaccess.thecvf.com/content/CVPR2022W/CVSports/papers/Liu_MonoTrack_Shuttle_Trajectory_Reconstruction_From_Monocular_Badminton_Video_CVPRW_2022_paper.pdf)
  (CVPR 2022 W) — recovers 3D shuttle trajectory from one camera using 4 court
  corners **+ the 2 net pole tips** for full DLT calibration, projectile motion with
  drag, and player foot positions as endpoint priors. The route to 3D if ever needed.
- [Towards Structured Analysis of Broadcast Badminton Videos](https://ar5iv.labs.arxiv.org/html/1712.08714)
  (WACV 2018) — determines the rally winner **without tracking the shuttle**: the
  player who serves next won the previous rally. 94.14% accuracy. Needs the
  *following* rally, so it does not work on per-rally clips, but would on a full
  match, and is an independent cross-check.
- [Enhancing Badminton Game Analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC11244353/)
  (Sensors 2024) — hit detection by 2D trajectory direction reversal. Trajectory
  alone: 58.8% precision / 93.6% recall. Cross-checking against whether a player was
  swinging: 89.7% / 91.3%. Recall is easy, precision is not.
- [Automatic Shuttlecock Fall Detection](https://pmc.ncbi.nlm.nih.gov/articles/PMC9655598/)
  (Sensors 2022) — deployed line-call system. Trajectory-stop is unreliable because
  shuttles do not bounce and may slide; they use **variance of the Laplacian**
  (motion blur) as the primary landing signal, since speed changes more sharply than
  position. 15 cameras, 62% automatic accuracy — but for millimetre line calls, a far
  harder task than case 1a.
- Badminton VLM benchmarks — [FineBadminton](https://arxiv.org/html/2508.07554)
  (best model 38.6%) and [RefereeBench](https://arxiv.org/html/2604.15736v1) (best
  61.1%, badminton among the hardest sports). Neither isolates the binary
  near/far-won question.
- **No public multi-view badminton rally dataset exists** (searched Aug 2026).
  YO-CSA-T has two synchronised cameras but is not released; BadmintonGRF and
  MultiSenseBadminton are lab biomechanics rigs capturing isolated strokes;
  ShuttleSet is the largest public rally set but single-view broadcast.
- Tennis court detection via CNN keypoints
  ([TennisCourtDetector](https://github.com/yastrebksv/TennisCourtDetector), weights
  and 8,841 labelled images available) exists but targets tennis court layout, which
  does not transfer to badminton without retraining.
