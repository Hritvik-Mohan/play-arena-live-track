# Play Arena – Live Track

Live kart positions from MegaTiming, drawn on the Play Arena track. The speed profile from the onboard video is built into the page.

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

Opening the file by double-clicking also works, but some browsers block live data from `file://`. Use the server if it says it can't reach MegaTiming.

## New onboard video → better speed profile

One-time setup (already done on this machine in `.venv`):

```bash
python3 -m venv .venv && .venv/bin/pip install opencv-python-headless numpy scipy matplotlib
```

Then, from `kart_profile/`:

```bash
../.venv/bin/python kart_profile.py your_video.mp4 --sf-time 53
```

`--sf-time` is any second where the kart passes under the start/finish gantry. It writes `speed_profile.json` and `diagnostics.png`. In the page, click **Load speed profile** and pick the JSON (the browser keeps it afterwards).

No-install option: upload `kart_profile/kart_profile_colab.ipynb` to Google Colab and follow the cells. See `kart_profile/README.md` for details.
