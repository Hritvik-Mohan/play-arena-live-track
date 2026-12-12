# Kart position from a single frame

A small CNN that looks at one onboard frame and predicts where on the lap the kart is (fraction 0–1 from start/finish). Trained on automatic labels from Stage 1; no hand labelling.

## How it works

1. **Labels (Stage 1).** `kart_profile.py --labels` aligns video heading to map heading for each lap (DTW) and writes, for every frame at 10 fps, the time, lap number and lap fraction: `data/onboard_labels.csv`.
2. **Model.** ImageNet-pretrained ResNet18 (or `--arch mobilenet_v3_small`), last layer replaced with 2 outputs, input 256×144 RGB. It predicts (sin, cos) of the lap angle, so the end of the lap and the start are close together; the fraction is `atan2(sin, cos) / 2π`. Loss: MSE on (sin, cos). Augmentation: brightness, contrast and small shifts. No mirroring, because a mirrored frame is a different place on the track.
3. **Evaluation.** Leave-one-lap-out: for each lap, train on the other laps and test on it, so frames from one lap are never on both sides. Errors are distances along a 250 m lap, against two baselines that use timing instead of the image:
   - *constant speed*: fraction = time since the S/F crossing ÷ lap time
   - *Stage 1 profile*: the median profile of the other laps at that time fraction

The baselines know when the lap started and how long it took (from MegaTiming). The CNN knows neither, only the picture.

## Run

```bash
.venv/bin/pip install -r kart_model/requirements.txt
.venv/bin/python kart_profile/kart_profile.py videos/onboard.mp4 --sf-time 54.7 --skip-first 0 --labels kart_model/data/onboard_labels.csv
.venv/bin/python kart_model/train.py --run resnet18_loo --final
.venv/bin/python kart_model/export_csv.py kart_model/runs/resnet18_loo
.venv/bin/python kart_model/predict.py kart_model/runs/resnet18_loo/final.pt videos/onboard.mp4 --every 1
```

`train.py` options: `--epochs 12`, `--arch`, `--folds 3,6` (only some laps), `--scratch` (no pretrained weights), `--device cpu|mps|cuda`, `--verbose`, `--reuse` (evaluate fold models already in the run folder instead of retraining). It uses Apple MPS or CUDA when available. On an M2, 12 epochs take about 4 minutes per held-out lap.

Each run writes to `kart_model/runs/<name>/` (git-ignored): `metrics.json`, `predictions.csv`, `eval.png`, one `fold_lapN.pt` per held-out lap and, with `--final`, `final.pt` trained on every lap. Decoded frames are cached in `kart_model/cache/` (git-ignored).

## Results

ResNet18, 12 epochs, `onboard.mp4` (one driver, 6 flying laps, 1,522 frames), leave-one-lap-out. Mean error along a 250 m lap:

| Held-out lap | CNN (one frame) | Constant speed | Stage 1 profile |
|---|---|---|---|
| 1 | 3.2 m | 7.0 m | 2.2 m |
| 2 | 3.1 m | 7.1 m | 3.0 m |
| 3 | 3.5 m | 6.4 m | 4.4 m |
| 4 | 4.2 m | 8.3 m | 4.7 m |
| 5 | 2.2 m | 8.7 m | 4.6 m |
| 6 | 2.5 m | 6.0 m | 2.1 m |
| **All** | **3.1 m** (median 2.1, 95% within 9.6) | 7.2 m (95% within 18.7) | 3.5 m (95% within 11.1) |

By stretch of track (`results/zones.csv`), the CNN beats the profile most at 150–200 m (5.1 vs 9.1 m and 2.5 vs 4.5 m), where lap-to-lap speed varies most. All three methods are worst in the first 25 m and at 75–100 m (5–7 m).

`results/` has the CSVs for Google Sheets (`frames.csv`, `laps.csv`, `zones.csv`, made by `export_csv.py`) and `eval.png`. `kart_model_colab.ipynb` runs the whole pipeline on Colab's free GPU and downloads the same CSVs.

### What these numbers do and don't mean

- **The "truth" is Stage 1's alignment, not measured positions.** The CNN is learning to reproduce Stage 1's labels. If Stage 1 is off somewhere, the CNN is off in the same place and the score doesn't show it. Real ground truth needs fixed cameras (see `docs/ROADMAP.md`).
- **One driver, one session, one camera, one afternoon's light.** Held-out laps are new laps, but everything else about them matches the training data. Expect it to be worse on another driver, another camera mount, other weather, other karts in view, or another day.
- **6 laps is very little.** The CNN mostly learns "which bit of scenery is this". That works because each lap passes the same scenery, but it can't be trusted where scenery repeats or is blocked by another kart (the 26 m worst case).
- **It does not replace timing.** The baselines need the S/F crossing time and lap time; the CNN doesn't. Its real use is as a position sensor for footage without timing, or to make labels for the fixed-camera stage. For the live page, timing plus the profile is still the right approach.

