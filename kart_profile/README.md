# Kart speed profile v0

Turns onboard (POV) karting video into a speed profile for the Play Arena Live Track page:
how far round the lap a kart is at each moment of its lap time. Free tools only, no GPU, no labelling.

## Run locally
    pip install opencv-python-headless numpy scipy matplotlib
    python kart_profile.py your_video.mp4 --sf-time 53.0

`--sf-time` is any second where the kart is passing under the start/finish gantry.
`--skip-first 1` drops lap 1 (standing start). `--meters 250` sets the track length used for error figures.

## Run in Colab
Open `kart_profile_colab.ipynb`, upload `kart_profile.py`, `trackmap.py` and the video, run all.

## Use the result
In the page, click **Load speed profile** and pick `speed_profile.json`. Toggle **Realistic motion** to compare with constant speed.

## Checking it
- The script prints a leave-one-lap-out error: position error in metres with constant speed vs with the profile.
- `diagnostics.png` left panel: if the video heading (thin lines) doesn't follow the map heading (black),
  the track shape in `trackmap.py` or the S/F time is off.
- If you change the track in the page editor, copy the new points into `PTS` in `trackmap.py` and rerun.

## Adding more videos
Run each POV video separately, or concatenate laps: more laps and drivers make the median profile more robust.
Fixed or overhead cameras need a different pipeline (detector + tracker + homography), which is the next step.
