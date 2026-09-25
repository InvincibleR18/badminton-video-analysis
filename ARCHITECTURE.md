# Architecture

What each module does and why it does it that way. `plan.md` is the problem and the
approach; `GUIDELINES.md` is how to work on it; this is what currently exists.

## The shape of the whole thing

One pipeline runner, [run_pipeline.py](run_pipeline.py), five packages, plus
[utils.py](utils.py) for file I/O, and two folders of tools run by hand:

```
annotate/   cut_rallies             a session video -> one video per rally
            portrait_to_landscape   a clip filmed upright -> the same clip, letterboxed
            label_rally             a rally's hits and landing, marked by hand
evaluate/   evaluate_hits           the pipeline's hits scored against those labels
            evaluate_outcome        the pipeline's winner scored against those labels
```

Those are run as modules, because a script inside a folder cannot import the
packages at the root any other way:

```
venv/bin/python -m annotate.cut_rallies <match video>
venv/bin/python -m annotate.portrait_to_landscape <clip.mp4 or folder of clips>
venv/bin/python -m annotate.label_rally <clip.mp4>
venv/bin/python -m evaluate.evaluate_hits
venv/bin/python -m evaluate.evaluate_outcome
venv/bin/python -m court_detection.diagnose_court <video> [frame]
```

The five packages hold the computation and, with one exception, never read or write
files — that is the runner's job (GUIDELINES, code guideline 1). The exception is
[diagnose_court.py](court_detection/diagnose_court.py), a hand tool kept with the
stages it exercises rather than at the root. The packages import only downwards:

```
court_detection   <- player_pose (needs the homography to know who is on court)
shuttle_detection <- hit_detection, hit_attribution
player_pose       <- hit_attribution
```

Per clip, `process_clip` runs seven stages, each in its own `try` so one failure costs
only its own output:

```
read_all_frames + run_background   whole clip in memory (~1.8 GB), plus empty court
run_court                          background -> homography          (Court or None)
run_shuttle                        frames -> position per frame      CACHED
run_poses                          frames + court -> two skeletons   CACHED, needs court
run_hits                           track -> hit frames + landing
run_attribution                    track + poses -> who hit each one
write_demo_video                   all of it drawn over the video, whatever succeeded
```

Only two hard dependencies: no court means no poses and no attribution (deliberate —
see `keep_boxes_on_court`), and no track means nothing after it. The two network
stages are cached to `track.csv` and `poses.csv`; delete the clip's folder under
`out/` to force a fresh run of everything.

---

## 1. `court_detection` — pixels to a homography

Five steps, each writing its own picture so a wrong answer says *which* step was
wrong.

| module | what it does inside |
| --- | --- |
| [background.py](court_detection/background.py) | Per-pixel median of 40 frames. Anything moving averages out. `BACKGROUND_SAMPLING` restricts to 55–95% of the clip: players stand still before the serve, and on one clip the near player occupied the same patch in 72% of frames, so the median showed the player rather than the floor. |
| [line_mask.py](court_detection/line_mask.py) | Finds line pixels by *structure*, not colour: a pixel qualifies if it is `contrast_margin` brighter than the pixels `0.007 * height` away on both sides, horizontally or vertically. Floor colour is therefore irrelevant, and big bright things (advertising boards, painted logos, white shirts) reject themselves because their interiors are surrounded by more brightness, not less. An Otsu threshold drops dark crowd speckle. No morphology — far-court lines are 2–3px once foreshortened and a 3×3 erode erases them. |
| [line_segments.py](court_detection/line_segments.py) | `cv2.HoughLinesP` on the mask. Each pixel votes for the lines it could lie on, so a line broken by an occlusion still scores well. `min_length_frac=0.08` of height is what separates court lines from advertising text and crowd speckle. |
| [line_merging.py](court_detection/line_merging.py) | Collapses the many segments per painted line into one `Line`. Each segment becomes (normal angle, signed distance from image centre); segments agreeing within 2.5° and 1.2% of height group together, **and** must come within 6% of width of the cluster's existing span *measured along the line* — two patches of floor text on opposite sides of the court can be exactly collinear and would otherwise merge. Each survivor is re-fitted by least squares (`cv2.fitLine`) to mask pixels within 4px, which puts it at the centre of the painted stripe rather than wherever the Hough accumulator peaked. `coverage` records what fraction of the span is actually backed by pixels. |
| [court_dimensions.py](court_detection/court_dimensions.py) | Pure facts, no image involved: 13.40 × 6.10 m to the outer edges, 40 mm lines. `BOUNDARY_CORNERS_M` is inset by half a line width because detected lines sit at stripe centres. `VERIFICATION_LINES` is the eight lines *not* used to build the homography. |
| [find_court_boundary_lines.py](court_detection/find_court_boundary_lines.py) | The search. Splits lines into horizontal/vertical at 45°, then tries **every pair of horizontals × every pair of verticals**, intersects them into four corners, rejects non-convex or far-off-frame quads, and builds a homography with `cv2.getPerspectiveTransform`. Scores each by `_count_distinct_matches`: project the eight verification lines and count how many land on *different* detected lines (angle within 5°, midpoint within 6px, and within the detected line's real extent, not its infinite extension). Distinctness is the load-bearing part — scoring pixel hits alone let five degenerate hypotheses that squash the model into a pixel-dense area tie at a perfect score; distinct matching drops them to 0.125–0.375 while the real court stays at 1.0. **Ties on line score are broken by corners on paint**: the guess with the most corners lying within the painted span of both lines that meet there wins, measured in court metres through that guess's own homography with a tolerance of half a doubles alley (0.23 m). `test_match2` is why: two guesses each explain all eight lines. The green mat's edge sits one doubles alley outside each sideline, so a court stretched sideways onto the mat reads the real doubles sidelines as its own singles sidelines, and a sideways stretch leaves every horizontal line and the centre line where they were — no line threshold can separate them, since the only paint outside the singles sidelines is the doubles sidelines, which are the boundary and excluded from scoring. But to reach the mat edge, the baselines must be extended past their paint: three of that guess's four corners sit 0.44–0.47 m past it, against at most 0.045 m for every real corner whose paint was detected. It is a tie-break and not a rule every court must pass because a real corner's paint can go undetected — on `professional_match2` the far baseline runs under floor lettering against the net tape, and the true far-right corner sits 2.2 m past its detected paint. Corners are checked only for guesses at the current best line score, so the check adds no noticeable cost. Raises `CourtCalibrationError` if the best is under 0.80, still **ties** on both lines and corners (handing the tying candidates back for the runner to draw), or beats the runner-up by under 0.05. A court chosen by the corner tie-break carries its rivals in `Court.tied_candidates`, so the close call is drawn too. |
| [diagnose_court.py](court_detection/diagnose_court.py) | The one thing here that reads and writes files, and the only way to run court detection without the rest of the pipeline. Takes one frame of any video — not the 40-frame median the pipeline uses, which exists to remove players a still court does not have — and writes a picture after every step, so a failure on an unfamiliar camera angle says which step broke rather than only that one did. |
| [drawing.py](court_detection/drawing.py) | `draw_court_lines` (paint only, goes under play in the demo video) and `draw_court_model_overlay` (adds red corners, the yellow net foot, captions — the standalone calibration picture). `zoom_court_corners` magnifies each corner 4× because a 1px gap between prediction and paint is invisible at full scale. `draw_boundary_candidate` adds the four detected lines a candidate was built from, in cyan along their evidence span only, and rings any corner that is off its lines' paint — for a tie, where every candidate sits on the paint by definition and the choice of boundary lines, and where their paint stops, is the only thing that differs. The runner writes one per tied candidate as `tied_candidate_N.png`, whether or not the corners then decided. |

**Known limitation** (`plan.md`, `issues.md` #2): when the net is close to the far
baseline, the net is picked as the far boundary — `professional_match2` and
`professional_match20`.

---

## 2. `shuttle_detection` — TrackNetV3

| module | what it does inside |
| --- | --- |
| [tracknet_model.py](shuttle_detection/tracknet_model.py) | The network graph, copied unmodified from qaz812345/TrackNetV3 so it can be diffed against the source if that changes. A U-Net: three double/triple conv blocks down with max-pooling, a 512-channel bottleneck, three up-blocks with skip concatenations, a 1×1 predictor and a sigmoid. Also holds `InpaintNet`, **defined but never instantiated** — it fills trajectory gaps by inventing positions that make the path look smooth, and hit detection exists to find the moment a trajectory stops being smooth. |
| [heatmaps.py](shuttle_detection/heatmaps.py) | Runs it. Frames go to RGB 512×288 via **Pillow bicubic** (cv2's bilinear default would hand the network slightly different pixels than it trained on) and channels-first. The checkpoint's `bg_mode` is `concat`, so each input is the background image plus 8 consecutive frames = 27 channels, scaled only by /255 — no mean or standard deviation step. Windows slide one frame at a time (`WINDOW_STEP=1`), so every frame is predicted 8 times and the predictions averaged with weights 1,2,3,4,4,3,2,1: a frame at a window's edge has neighbours on one side only. Output stays **unrounded**; TrackNetV3's own script does `heatmap > 0.5`, which throws away the fact that a detection was shaky, and a position wrong by a few pixels for a couple of frames looks exactly like a sudden change of direction. The peak of each averaged heatmap becomes a `ShuttlePeak` scaled back to video pixels with a half-pixel centre correction. Runs on `mps` with no CPU fallback on purpose, and prints the largest GPU-vs-CPU disagreement on the first window. |
| [drawing.py](shuttle_detection/drawing.py) | Frame beside its heatmap. The only place the detector's uncertainty is visible — the track keeps one position per frame and cannot distinguish "never saw it" from "saw it faintly and something brighter outscored it". |

**Known limitation:** when the shuttle leaves frame the peak latches onto something
else (a player's sock, on one clip) at the same confidence a faint shuttle would get.

**Known limitation, phone footage:** the network never becomes confident on the
OnePlus recordings, in either orientation. Its confidence caps at 0.57 there and 53%
of `rec_2_portrait` frames sit in a 0.2–0.5 band — neither seen nor rejected. On the
professional reference clip it peaks at 0.77 with 26% of frames above 0.7 and only
3.7% in that middle band, so it either sees the shuttle or it does not. Spot checks
against raw pixels show the positions it reports on phone footage are often right
anyway (within ~5 px at `rally_03` frame 109), so this is a confidence problem, not a
position one — but every downstream gate is keyed to confidence.

**The input is a fixed 512x288 and the frame is squeezed into it whatever shape it
arrived in**, which makes the shape of the footage part of the interface. A 2160x3840
clip from a phone held upright is squeezed 0.237x across and 0.075x down — 3.16x
harder vertically — so the court arrives short and fat and the shuttle arrives as a
horizontal streak, and neither is anything the network was trained on. That is what
[portrait_to_landscape.py](annotate/portrait_to_landscape.py) exists for: it cuts 15%
off each end of the frame and centres what is left on a 1920x1080 canvas with black
either side. Black rather than a stretched or mirrored edge, because a mirror would
hand this detector a second shuttle. The crop decides everything after it: at 15% each
end the picture fills 45% of the final width, so the court keeps its proportions but
has fewer pixels across than before.

**What that bought, measured on `rec_2_portrait_rallies`.** Court detection went from
failing (75% against the 80% it needs) to 1.0 on all three rallies, both players were
found where before no pose stage ran at all, and a winner was called on 3/3. Two
things it did not fix, both worth knowing before reusing it:

- *The stages after it are calibrated in pixels.* Hit detection's two size gates are
  stated in the detector's own grid step — the shuttle must move ≥ 2 steps per frame
  and the path bend by ≥ 4 steps, which on a 1920x1080 frame is 7.5 px and 15 px. The
  grid is spread over the whole frame including the bars, but the play only occupies
  45% of it, so the same stroke covers about 2.2x fewer pixels than in footage where
  the court fills the frame. On `rally_03` that ends the rally early: of the 128
  measurable frames after the landing it called at 151 of 282, 54 failed the first
  gate and 59 the second, and only 2 reached a hit test at all.
- *The top crop clips the shuttle.* See that module's docstring — a clear flies up the
  back wall well above the far baseline, and 15% off the top cuts into it.

---

## 3. `player_pose` — two networks, then badminton

A clean split: `body_joints` runs models and knows nothing about badminton;
`near_and_far` knows badminton and runs no models.

| module | what it does inside |
| --- | --- |
| [body_joints.py](player_pose/body_joints.py) | Top-down pose estimation. **YOLOX-m** (ONNX via rtmlib/onnxruntime) finds every person box at 640×640, threshold 0.3 — deliberately low, because the court filter is what removes the crowd and a missed player cannot be recovered later while a spectator can. Then **HRNet-w48 at 384×288** (MMPose, `POSE_MODEL = "hrnet"`) places 17 COCO joints per surviving box. The crop is upscaled to 384px tall, which is the entire point of doing it top-down: the far player is perhaps 60px tall in the frame. RTMPose-x is a drop-in alternative (`estimate_joints_rtmpose`, about twice as fast) but HRNet is what kwyoke's downstream classifier was trained against, and joint placement offsets are part of what that model learned. Both run on `mps` (CoreML): 516s → 59s per clip. Weights land under `weights/` via `TORCH_HOME` rather than in `~/.cache/rtmlib`. |
| [near_and_far.py](player_pose/near_and_far.py) | The badminton. `keep_boxes_on_court` maps each box's bottom-centre through the inverse homography into court metres and keeps those within 1.5 m sideways / 2.5 m lengthwise — asymmetric because a player chases a clear well behind their baseline, but sideways it is the feet that are measured and they stay near the line even on a wide lunge. This runs **before** the joint model, taking the reference clip's nineteen people down to a handful. `assign_near_far` then ranks by **metres outside the court**, not confidence: on `professional_match2` frame 115 the umpire scored 0.61 against the real far player's 0.32, so confidence-ranking handed the far player's slot to the umpire for the rest of the clip. `to_court_metres` returns NaN where the perspective divide passes through zero, so a spectator high in the stand cannot come back as a plausible-looking court position. Near vs far is decided by comparing the two players to each other rather than against the halfway line — a jumping player's feet are off the floor and the homography reads height as distance, which shifts both the same way. `carry_forward_missing` repeats the last pose into gaps and flags it `carried`, because the classifier reads 14 consecutive frames and one hole spoils 14 windows. Nothing is carried backwards. |
| [drawing.py](player_pose/drawing.py) | Green near, blue far, orange when the pose is carried, joints drawn hollow below score 0.3 so a guessed wrist is visibly a guess. `draw_players_plain` is the demo video's lighter version: no box, no score, black outline. `pose_frame` exists but is **never called**. |

---

## 4. `hit_detection` — hits from the trajectory alone

[hits.py](hit_detection/hits.py) carries the physics and every measured threshold in
its docstring. Three independent checks, **any one** sufficient, measured over a
±0.067 s window either side of each frame (a single frame is shorter than the
detector's grid step, so its direction would be mostly rounding):

1. **direction turned ≥ 100°**
2. **speed changed ≥ 45%**
3. **fell down the picture then rose** — ≥ 2 grid steps each way

The first two are free of scale (an angle and a percentage), which matters because
the same stroke covers 12 px/frame at the far end of the court and 78 near the
camera. The third exists because the first two need a *large* change before they can
be trusted, and the apex fakes that: at the top of an arc the shuttle is briefly
almost still in the picture and a little rounding reads as a large angle and a large
percentage. Falling-then-rising is the one motion free flight cannot produce at any
camera angle — the camera is above the court, so height in the picture turns at most
once and always the same way — so it needs no size guard, and it is the check that
reaches the far court, where pixels are few.

Gates around them: `MOTION_GATE_QUANTA=2.0` requires real motion on *one* side (both
would discard every landing, since a landing is the motion ending);
`MIN_CHANGE_QUANTA=4.0` is the apex guard, exempted for check 3; and
`MIN_TRACKED_CONFIDENCE=0.4` is applied to a **rolling median over 0.5 s at frames
i−span, i and i+span**, not to the frame itself — the detector fails at impact, so a
real hit sits at 0.24 with its neighbours at 0.7, while untracked stretches sit at
0.04–0.20 throughout. Without it the reference clip reported 25 hits in the pre-serve
stillness.

`_keep_strongest_per_cluster` collapses each burst to its largest `change_px`, walked
largest-first over a 0.25 s refractory so a weak early frame cannot claim a burst a
stronger later frame should own. `find_serve_by_first_flight` handles the serve
separately, since before it there is no motion to change: the first run where the
shuttle is both confidently seen and moving ≥ 8 grid steps/frame, reported one frame
earlier (the shuttle is already clear of the racket on the run's first frame).
`find_events` merges the two rules, marking a serve inside the refractory of a
velocity event as `found_by="both"` rather than reporting two hits a frame apart.

`find_landing` is **`events[-1]`**. The floor bends the path exactly as a racket
does, so hit detection already found the moment; what separates them is position in
the sequence, because once the shuttle is down the rally is over. Checked on all
eight clips: the last event is the frame the shuttle reaches the floor on five of
them, and the three that are not are failures of an earlier stage.

[drawing.py](hit_detection/drawing.py) holds what the pictures of play share:
`draw_caption` on its dark chip, the large top banner, and the colours — orange
kept for the landing wherever it is marked. The banner is centred in the stills, where
it is read on its own, and right-aligned above the diagnostic panel in the demo video,
where the middle of the frame is where the play is.

---

## 5. `hit_attribution` — who hit it

The model is kwyoke's, trained on their data, not ours. Fed their published features
this code reproduces their probabilities to 1e-5 and scores mAP 0.689 against their
published 0.670; swapping near and far collapses that to 0.176. Expect ~0.46 on
automatically detected joints, which is what their own detector-fed figure was.

| module | what it does inside |
| --- | --- |
| [features.py](hit_attribution/features.py) | 70 numbers per frame in *their* exact order and units: shuttle xy, then the near player's 17 joints, then the far player's, every value divided by frame width/height. A missing detection is written as literally `(0, 0)` — the code the model was taught to read as "not detected", so nothing here may interpolate over a gap. Shuttle below confidence 0.3 counts as missing; that floor was set by measuring how far the reported point *jumps* between frames (teleporting is confined below 0.2), which is independent of the model and of the confidence number itself. Windows are 14 frames and a window's answer is about its **last** frame (`WINDOW_OFFSET = 13`); an off-by-one here shifts every hit by up to half a second and still looks reasonable. |
| [hit_classifier.py](hit_attribution/hit_classifier.py) | Their graph transcribed layer for layer — Dense(32) → GRU(32, sequences) → GRU(32) → Dropout(0.4) → Dense(3, softmax), 15,043 parameters. Runs on **tf-keras (Keras 2)**, not the Keras bundled with TF 2.20, because Keras 3 changed how variables are named inside a checkpoint. Deliberately not reimplemented in torch: Keras and torch order GRU gates differently, and a mismatch there produces confident nonsense rather than an error. `load_hit_classifier` calls `assert_existing_objects_matched`, because loading a mismatched checkpoint is not an error in TensorFlow — it silently leaves those layers at their random starting values. |
| [attribution.py](hit_attribution/attribution.py) | Turns per-window probabilities into one verdict per hit *we already found*, so the trajectory signal and the model signal stay independent and disagreements are visible. Each hit picks its own anchor within band `(-1, +9)` — the frame most confident about a **specific player** (max of near, far), not most confident that something happened (near+far saturates at 1.0 across the whole response and so picks out its beginning; at the reference serve the model reads near 0.79 at frame 331 and far 0.86 at 335, and the far player served). Then averages ±2 frames and renormalises. **No confidence bar**, measured deliberately: a 0.8 bar lifts the share of answers that are correct from 88% to 92% but drops the share of hits answered at all from 94% to 79%, and the hit this pipeline exists to attribute is the last one of a rally, where "no opinion" is no answer. `detect_model_hits` runs the same model as an independent detector (≥0.90 sustained for ≥3 frames) so its own claims can be drawn beside ours. `alternation_breaks` reports consecutive same-player hits, which cannot happen, without correcting them. |
| [drawing.py](hit_attribution/drawing.py) | Only the two player colours, which the winner banner names a player in. |

**Measured caveat:** at the landing the model claims a player hit it about half the
time, so it cannot be used to confirm a landing.

---

## The four ML models

Four trained networks run, none of them ours. Parameter counts below are measured
from the checkpoints and ONNX graphs in `weights/`, not quoted from papers.

| model | answers | family | how it handles time | params |
| --- | --- | --- | --- | --- |
| TrackNet (V3) | where is the shuttle | 2D CNN, U-Net | 8 frames stacked as **channels** | 11.34 M |
| YOLOX-m | where are the people | 2D CNN, anchor-free detector | none — per frame | ~25 M |
| HRNet-w48 | where are the joints | 2D CNN, parallel multi-resolution | none — per crop | 63.7 M |
| kwyoke hit classifier | who hit it | **2-layer GRU** | 14-frame sequence, recurrent | 15,043 |

**Three CNNs and one GRU stack. No LSTM and no transformer anywhere in the running
pipeline.** Checked rather than assumed: the two ONNX graphs contain 107 and 98 `Conv`
nodes and zero `LSTM`/`GRU`/attention operators, and the two PyTorch/Keras models are
readable in full above.

### TrackNet — a U-Net that reads time as colour channels

18 `Conv2d`, 17 `BatchNorm2d`, 17 `ReLU`, one `Sigmoid`. Encoder 64 → 128 → 256
channels with three max-pools (288×512 → 36×64), a 512-channel bottleneck holding
5.90 M of the 11.34 M parameters, then three up-blocks that upsample and
**concatenate the matching encoder output** (the skip connections that keep a
few-pixel object locatable after three downsamples), 256 → 128 → 64, a 1×1 conv to 8
channels and a sigmoid.

The part worth understanding is that **there is no recurrence and no memory.** Time
enters as channels: the input is 27 channels — the background image (3) plus 8
consecutive frames × 3 — and the output is `(1, 8, 288, 512)`, one heatmap per frame
of the window. Everything temporal is done by ordinary 2D convolutions looking across
stacked channels. That is exactly why
[heatmaps.py](shuttle_detection/heatmaps.py) slides the window one frame at a time
and averages the 8 predictions each frame collects: the network cannot carry anything
between windows, so the ensembling has to be done outside it.

The output is a per-pixel probability, trained against a Gaussian blob at the
shuttle. Our `ShuttlePeak` is its argmax, which is why a frame with no shuttle still
returns a position — the argmax of noise.

### YOLOX-m — anchor-free, single-pass, no time at all

CSPDarknet backbone → PAFPN neck (top-down then bottom-up feature pyramid, so small
distant people keep high-resolution features) → a **decoupled head** with separate
classification and box-regression branches at three strides. Anchor-free: each grid
cell regresses box offsets directly instead of scoring preset anchor shapes. The ONNX
we run has NMS folded into the graph — input `[1, 3, 640, 640]`, outputs
`dets [1, N, 5]` and `labels [1, N]`.

Pure convolution end to end, and entirely per-frame. That is the direct cause of the
gaps `carry_forward_missing` exists to patch: nothing in this model knows a player was
there a frame ago.

### HRNet-w48 — resolution is never thrown away

The idea that distinguishes it from TrackNet's encoder-decoder shape: instead of
downsampling to a bottleneck and upsampling back, HRNet runs **four branches in
parallel** at 48 / 96 / 192 / 384 channels and 1×, ½×, ¼×, ⅛× resolution, side by
side, exchanging information between all of them at every stage. The high-resolution
representation is maintained throughout rather than recovered at the end.

From the config in [weights/hrnet](weights/hrnet/td-hm_hrnet-w48_8xb32-210e_coco-384x288.py):
stage 1 is one module of 4 bottleneck blocks; stage 2 one module, 2 branches; stage 3
**four** modules, 3 branches; stage 4 **three** modules, 4 branches — all residual
conv blocks, all `BASIC` after stage 1. No recurrence, no attention.

The head is a single 1×1 conv from the highest-resolution 48-channel branch to 17
keypoint channels, decoded as MSRA heatmaps at 96×72 with sigma 3. Inputs are
BGR→RGB with ImageNet mean/std; `flip_test=True` means each crop is run twice, normal
and mirrored, and the heatmaps averaged. Keeping full resolution is what those 63.7 M
parameters buy, and it is the reason this is worth running on a far player who is 60
pixels tall.

### The hit classifier — the only sequence model

```
Input (14, 70)
  -> Dense(32, relu)          applied per frame        2,272 params
  -> GRU(32, sequences)       reads the 14 frames      6,336
  -> GRU(32)                  keeps only the last step 6,336
  -> Dropout(0.4)             inert at inference           0
  -> Dense(3, softmax)        nohit / near / far          99
                                             total = 15,043
```

**GRU, not LSTM:** three gates — update, reset, candidate — sharing a single hidden
state, with no separate cell state. That is visible in the loaded weights: each GRU
layer carries a `(32, 96)` input kernel, a `(32, 96)` recurrent kernel and a `(2, 96)`
bias, where 96 = 3 × 32 is the three gates packed into one matrix and the two bias
rows are Keras's `reset_after=True` variant.

That packing is the concrete reason
[hit_classifier.py](hit_attribution/hit_classifier.py) refuses to reimplement this in
torch. **Keras packs the gates update-reset-candidate; torch packs them
reset-update-candidate.** Loading these weights into `torch.nn.GRU` would swap two
gates, load without complaint, and return confident nonsense.

At 15,043 parameters against TrackNet's 11.34 M and HRNet's 63.7 M, the whole clip
goes through it in about a second — which is why `run_attribution` is the one stage
not cached.

### The dormant one

RTMPose-x (`POSE_MODEL = "rtmpose"`) is the only attention-shaped thing in the repo,
and it does not run. Its head treats coordinates as **1-D classification** rather than
2-D heatmap regression — outputs `simcc_x [·, 576]` and `simcc_y [·, 768]`, two sets
of bins at twice the 288×384 input resolution — and its graph carries 7 `MatMul`
nodes, consistent with the published Gated Attention Unit in its head. HRNet is
selected instead because it is the model kwyoke's classifier was trained against, and
a wrist placed a pixel or two differently is part of what that model learned to read.

---

## 6. `camera` — not part of the pipeline

How match footage is shot; imported by nothing. See
[camera/README.md](camera/README.md).

The camera is an **Arducam B0445** — Sony IMX296, colour, global shutter,
1456×1088 at 60 fps. It connects by **MIPI CSI-2 ribbon cable and has no USB plug**,
so it cannot be attached to the laptop. It hangs off a **Raspberry Pi 4**, which
encodes the picture with `rpicam-vid` and serves it over Wi-Fi on a TCP port to one
client at a time; `camera/arducam_b0445/rally_recorder.py` on the Mac is that client,
showing the stream live and writing rallies straight to `.mp4`. Full setup and
session steps are in [camera/arducam_b0445/README.md](camera/arducam_b0445/README.md).

`camera/arducam_ov9281/` holds the scripts for the **previous** camera, a monochrome
OV9281 USB module opened through macOS AVFoundation. None of them can drive the
B0445, and every resolution and frame rate in them is the old camera's. Two parts are
worth carrying over: the Laplacian-variance focus score in `camera_check.py` for
setting an M12 lens by hand, and `live_view.py`'s split of a thread that only drains
the camera from a thread that only draws — `cv2.waitKey` drives the macOS window
event loop at ~10 ms a call, which halved a 100 fps camera to 50 when both ran on one
thread.

**Open items.** The bundled 6 mm lens sees 45° horizontally, which spans a court's
6.10 m width only from 7.4 m back, so a wider M12 lens is probably needed — and a
wider lens bows straight lines outward while `court_detection` assumes straight lines
stay straight, which needs a one-time chessboard calibration either way. The 4:3 frame is cropped to 16:9 **on the Pi** (`CROP_16_9` in `stream.sh`, sending
1456×816) rather than resized, since `heatmaps.py` scales every frame to 512×288 and
squashing 4:3 into that compresses the vertical axis 33% more than the horizontal —
the same distortion that stopped portrait phone clips finding a court. 816 rather than
16:9's exact 819 because H.264 cannot encode an odd number of rows. The Pi also drops off the network at random with no cause
yet found, and 60 fps has never been confirmed on it — the Pi 4's encoder is
officially rated for 1080p at 30 fps.

---

## Third-party inventory

| what | version | used for |
| --- | --- | --- |
| OpenCV | 5.0.0.93 | video I/O, Hough, `fitLine`, `getPerspectiveTransform`, all drawing |
| NumPy | 2.0.2 | everything numeric |
| Pillow | 11.3.0 | the one bicubic resize TrackNet expects |
| torch | 2.8.0 | TrackNetV3 only |
| onnxruntime + rtmlib | 1.19.2 / 0.0.15 | YOLOX person boxes (and RTMPose, if selected) |
| mmpose / mmcv / mmdet / mmengine | 1.3.2 / 2.1.0 / 3.3.0 / 0.10.7 | HRNet-w48 joints |
| tensorflow + tf-keras | 2.20.0 / 2.20.1 | kwyoke's hit classifier |

Three runtimes coexist because each set of borrowed weights keeps the framework it
was trained in. They never meet in memory — one stage writes a CSV and the next reads
it — so neither constrains the other's versions.

**Trained weights on disk:** `weights/ckpts/TrackNet_best.pt`,
`weights/hrnet/hrnet_w48.pth`, `weights/kwyoke_hitnet/150.*`, and
`weights/hub/checkpoints/` (YOLOX, downloaded on first use).

---

## Dead or dormant code

- `player_pose.pose_frame` — exported, never called.
- `estimate_joints_rtmpose` — reachable only by flipping `POSE_MODEL`.
- `InpaintNet` — defined, deliberately never used.

---

## What is not built yet

The pipeline answers *when* the shuttle was hit, *who* hit it, and *where the rally
ended*. Step 6 of `plan.md` — whether the landing point was inside or outside the
valid bounds, and therefore who won — has no code. Both halves it needs already
exist: `Court.homography` with `to_court_metres`, and `find_landing`. Nothing joins
them.
