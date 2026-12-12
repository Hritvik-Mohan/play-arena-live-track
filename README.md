# Play Arena – Live Track

Live kart positions from MegaTiming, drawn on the Play Arena track. Between timing-loop crossings, karts are placed using a speed profile learned from onboard video.

## Run the page

Online: https://hritvik-mohan.github.io/play-arena-live-track/ (add `?demo` for simulated karts)

Locally:

```bash
python3 -m http.server 8000
```

Open http://localhost:8000/Play_Arena_Live_Track.html

- No race running → "No race on track right now". Click **Replay last session** to watch the latest race.
- Add `?demo` to the address for simulated karts at any time.
- **Realistic motion** switches between the video speed profile and constant speed.

Double-clicking the file also works (it carries a built-in copy of the track and profile).

## What's where

| Path | What |
|---|---|
| `Play_Arena_Live_Track.html` | The page |
| `track.json` | Track shape, start/finish, direction: used by the page and the video tools |
| `kart_profile/` | Speed profile from onboard video (no ML). See its README |
| `kart_model/` | CNN that predicts lap position from one frame, trained on Stage 1's labels. See its README |
| `recorder/` | Saves every MegaTiming response for exact replays and training data |
| `tools/sync_defaults.py` | Copies `track.json` and the profile into the page's built-in fallback |
| `tests/` | Python unit tests and Playwright browser tests |
| `docs/ROADMAP.md` | What's done and what's next |

Videos (`*.mp4`), model weights and recordings are git-ignored.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r kart_model/requirements.txt
npm install && npx playwright install chromium
```

`kart_profile/requirements.txt` is enough if you don't train the model.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

```bash
npx playwright test
```

## After changing the track or profile

```bash
python3 tools/sync_defaults.py
```
