#!/usr/bin/env python3
"""Predict lap position from onboard frames with a model saved by train.py --final.

  python kart_model/predict.py kart_model/runs/resnet18_loo/final.pt videos/onboard.mp4 --every 1.0
  python kart_model/predict.py kart_model/runs/resnet18_loo/final.pt frame.jpg

Prints time (s), lap fraction and metres from S/F (250 m lap).
"""
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model'); ap.add_argument('input', help='video or image')
    ap.add_argument('--every', type=float, default=1.0, help='seconds between video frames'); ap.add_argument('--device', default='auto')
    a = ap.parse_args(argv)
    import cv2, torch
    ck = torch.load(a.model, map_location='cpu'); W, H = ck.get('size', [train.W, train.H])
    device = train.pick_device(a.device); m = train.build_model(ck['arch'], pretrained=False); m.load_state_dict(ck['state']); m.to(device)
    prep = lambda f: cv2.cvtColor(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    frames, times = [], []
    if Path(a.input).suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
        frames.append(prep(cv2.imread(a.input))); times.append(0.0)
    else:
        cap = cv2.VideoCapture(a.input); fps = cap.get(cv2.CAP_PROP_FPS) or 30; step = max(1, round(fps*a.every)); i = 0
        while True:
            ok, f = cap.read()
            if not ok: break
            if i % step == 0: frames.append(prep(f)); times.append(i/fps)
            i += 1
    p = train.predict(m, np.stack(frames), device)
    print('time_s,lap_frac,metres')
    for t, f in zip(times, p): print(f'{t:.2f},{f:.4f},{f*train.TRACK_M:.1f}')


if __name__ == '__main__':
    sys.exit(main())
