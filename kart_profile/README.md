# Kart speed profile

Turns onboard (POV) karting video into a speed profile for the Live Track page: how far round the lap a kart is at each moment of its lap time. Free tools only, no GPU, no labelling, no machine learning: image matching plus dynamic time warping.

## Run

    ../.venv/bin/python kart_profile.py ../videos/onboard.mp4 --sf-time 54.7 --skip-first 0

- `--sf-time`: a second when the kart is right under the start/finish gantry. Lap starts are found by matching a short run of frames around that moment (1 s before to 0.3 s after), so a kart passing in front of the camera doesn't throw it off.
- `--skip-first 1` drops lap 1 (use it for a standing start; `0` if the video starts mid-race).
- `--save-template` saves that gantry view to `gantry_template.npz`. Later videos from the same camera mount then need no `--sf-time`. If laps are missed, lower `--min-sim` (default 0.6).
- `--labels labels.csv` also writes per-frame time, lap number and lap fraction: the training labels for `kart_model/`.
- `--merge a.json b.json ...` combines several runs (median over every lap of every file).
- `--meters 250` sets the track length used for the error figures. `--track` picks another `track.json`.

Outputs `speed_profile.json` and `diagnostics.png` (next to `--out`).

## Use the result

Commit it as `kart_profile/speed_profile.json` and run `python3 tools/sync_defaults.py`: the page loads it over HTTP, and the sync keeps the copy used when the file is opened from disk. To try one without committing, click **Load speed profile** in the page. **Realistic motion** switches between the profile and constant speed.

## Track

The track shape, start/finish position and direction come from `track.json` at the repo root, which the page also uses. Each profile stores a hash of that track; the page warns when the track no longer matches (shape edited, S/F moved, direction flipped). After editing the track in the page: **Export track.json**, replace the file, run `tools/sync_defaults.py`, then re-run this script.

## Checking it

- The script prints a leave-one-lap-out error: position error in metres with constant speed vs with the profile of the other laps. These compare laps against each other, not against true positions.
- Lap times should be consistent. One that's far off (e.g. 29 s next to 22 s) means a missed or wrong S/F pass.
- `diagnostics.png` left: video heading (thin) should have the same shape as map heading (black), stretched in time. Right: each lap's distance-vs-time curve and the median.
- If the video fits with an S/F offset far from 0, check `--sf-time` first: picking a moment 1–2 s away from the gantry shifts the offset by 5–8%.

## Current profile

`onboard.mp4`, 6 flying laps (24.1–26.2 s), S/F at 54.7 s. Leave-one-lap-out error: constant speed 7.2 m → profile 3.5 m (mean over laps, 250 m track).

## Colab

Upload `kart_profile_colab.ipynb` at colab.research.google.com, then `kart_profile.py`, `trackmap.py`, `track.json` and the video when asked.
