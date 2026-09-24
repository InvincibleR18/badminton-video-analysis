# Badminton rally pipeline

Takes a video of one badminton rally, finds the court, the shuttle, the players and
the hits, and calls where the rally ended and who won it. Everything it found is drawn
into one demo video per clip.

Run everything from the repository root: the paths inside the code are relative to it.

## What has to be on disk

None of these are in git (see `.gitignore`), so a fresh clone has none of them:

- `venv/` — Python 3.9. Every command below uses `venv/bin/python`.
- `dataset/TrackNetV2_dataset/` — the clips, laid out as
  `<Professional|Amateur|Test>/<matchN>/video/<clip>.mp4`. Clips from our own cameras
  sit elsewhere under `dataset/` in whatever shape they were recorded in; nothing
  requires a particular layout. A clip's hand labels live beside it as
  `<clip>.labels.json`, and are the one thing inside `dataset/` that is kept in git.
- `weights/` — `ckpts/TrackNet_best.pt` (shuttle), `hrnet/` (player pose),
  `kwyoke_hitnet/` (who hit it). `hub/checkpoints/` holds the player detection and
  pose models too, but those download themselves on first use.

## Run it

Any clip or clips from the dataset:

```sh
venv/bin/python run_pipeline.py dataset/TrackNetV2_dataset/Test/match2/video/1_19_15.mp4
```

With no paths it runs the `CLIPS` list near the top of `run_pipeline.py`: the
reference clip first, then the seven clips the project's results are quoted against.

Every stage that can run does. A stage that fails costs its own output and whatever
needs it, and is recorded in the `error` column of the summary. The video is still
written with whatever was found, and if there is no call it ends by saying why. Only a
clip whose frames or shuttle track cannot be produced gets no video.

Two settings near the top of `run_pipeline.py` change the video:
`SHOW_DIAGNOSTICS = False` removes the box of numbers in the corner, and
`END_HOLD_SECONDS` is how long the last frame is held carrying the verdict.

## Where the output goes

The folder name for a clip is `<category>_<match>_<clip>`, e.g.
`Test/match2/video/1_19_15.mp4` becomes `test_match2_1_19_15`.

| | |
|---|---|
| `out/Demo Videos/<clip>.mp4` | the video |
| `out/<clip>/background/` … `outcome_prediction/` | each stage's pictures and numbers, for finding which stage went wrong |
| `out/summary.csv` | one row per clip — read this first |

A run replaces the summary rows of the clips it ran and keeps every other row, so
running one clip does not empty the table. A kept row is from whichever run last did
that clip.

## Caching

The two neural-network stages take minutes per clip, so their results are kept:
`out/<clip>/shuttle_detection/track.csv` and `out/<clip>/player_pose/poses.csv` are
reused whenever they exist. Delete `out/<clip>/` to run a clip completely from
scratch.

## More

- `ARCHITECTURE.md` — what each stage does and why.
- `GUIDELINES.md` — how to work on this project.
