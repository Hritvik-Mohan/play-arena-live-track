# Roadmap and status

## 1. Live checks

| Check | Status |
|---|---|
| Browser access to MegaTiming from localhost and GitHub Pages | **Done.** The feed sends `access-control-allow-origin: *`; live data loads on both. No proxy needed. |
| Lap entries with 8 values | **Checked 12 Dec 2026:** all 252 lap rows of a full session had 7 values, so none were dropped. Rows with more are still skipped, and now logged to the browser console once. Rows are `[elapsed s, lap no, lap ms, ?, position, lap ms, ?]`. |
| S/F position | **Open, needs a visit.** The old note "the timing line is ~6% before where it's drawn" came from running the profile with `--sf-time 53`, 1.7 s before the kart reaches the gantry. Re-run at 54.7 s, the fit offset is +0.01 lap (~2.5 m). Still worth noting where the loop actually is. |
| Clock sync | **Open, needs a race.** Watch one race next to the timing screen; karts should cross S/F when a new lap appears. |

## 2. Code

| Item | Status |
|---|---|
| Track points in two places | **Done.** `track.json` is the single source: the page loads it over HTTP, `trackmap.py` reads it. The editor has **Export track.json**. `tools/sync_defaults.py` keeps the page's file:// copy in step, and CI fails if it's stale. |
| Profile pasted into the page | **Done.** The page loads `kart_profile/speed_profile.json` over HTTP; the inline copy is generated. |
| Profile ignores track edits | **Done.** Profiles store a track hash (shape + S/F + direction, same in Python and JS); the page shows a warning when they don't match. |
| History rounds lap times to whole seconds | **Done.** Crossing times are kept to the millisecond (lap ms were already exact). |
| Multi-video merge | **Done.** `kart_profile.py --merge a.json b.json` (median over every lap; profiles now include per-lap curves). |
| Manual `--sf-time` | **Done.** `--save-template` once, later videos from the same mount need no `--sf-time`. Lap detection now matches a short run of frames, which fixed a missed pass in the current video. |
| Tests, CI | **Done.** `tests/test_python.py` (17 tests) and `tests/e2e/smoke.spec.mjs` (4 Playwright tests, HTTP and file://), run by `.github/workflows/ci.yml`. A fixture-clip test of the full video pipeline isn't there yet (no small clip in the repo). |
| License | **Open: your choice.** Pick one before adding anything AGPL (Ultralytics YOLO). MIT or Apache-2.0 if you want others to reuse it freely. |

## 3. Raw data

**Done:** `recorder/record.py`. **Open:** run it somewhere always-on (see `recorder/README.md`).

## 4–5. Video and training

- Stage 1 speed profile from the current onboard video: done, 7.2 m → 3.5 m (laps vs each other).
- Single-frame position CNN: done (`kart_model/`). Leave-one-lap-out mean error 3.1 m vs 7.2 m constant speed and 3.5 m Stage 1 profile, measured against Stage 1's own labels. See its README for limits.
- Fixed-camera ground truth (detector, tracker, homography, identity from S/F crossings): not started; needs footage.
- Prediction model with traffic and pace features, Kalman live correction: not started; needs ~20 recorded sessions with video.
- Animation polish (lanes in hairpins so karts don't overlap, profile for late karts, real pit-lane path): not started.
