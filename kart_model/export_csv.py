#!/usr/bin/env python3
"""Turn a training run into CSV files for Google Sheets (or Excel / pandas).

  python kart_model/export_csv.py kart_model/runs/resnet18_loo

Writes to kart_model/results/:
  frames.csv  one row per held-out frame: where the kart really was (label) and where each method put it,
              with errors in metres. ~1,500 rows: filter, pivot or chart it in Sheets.
  laps.csv    one row per held-out lap: mean / median / 95th percentile / max error for each method.
  zones.csv   error by 10% stretch of the lap (where on the track each method struggles).
Plain comma-separated, header row, dot decimals, no index column: File > Import in Sheets reads it as is.
"""
import csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRACK_M = 250.0


def circ_signed(pred, true):
    """Signed distance along the lap (pred - true), wrapped to [-0.5, 0.5) lap, in metres. + = ahead of true."""
    d = (np.asarray(pred) - np.asarray(true) + 0.5) % 1 - 0.5
    return d*TRACK_M


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if not argv: sys.exit(__doc__)
    run = Path(argv[0]); out = Path(argv[1]) if len(argv) > 1 else HERE/'results'; out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run/'metrics.json').read_text())
    prof = json.loads(Path(meta['args']['profile']).read_text()); P = np.array(prof['laps']); g = np.linspace(0, 1, P.shape[1])
    rows = list(csv.DictReader(open(run/'predictions.csv')))
    t = np.array([float(r['time']) for r in rows]); lap = np.array([int(r['lap']) for r in rows])
    true = np.array([float(r['label_frac']) for r in rows]); cnn = np.array([float(r['cnn_frac']) for r in rows])
    tf = np.array([float(r['time_frac']) for r in rows])
    profp = np.zeros_like(true)
    for k in sorted(set(lap)):                               # Stage 1 profile of the OTHER laps, like train.py
        m = lap == k; profp[m] = np.interp(tf[m], g, np.median(np.delete(P, k-1, axis=0), axis=0))
    S = {'cnn': circ_signed(cnn, true), 'constant': circ_signed(tf, true), 'profile': circ_signed(profp, true)}
    A = {k: np.abs(v) for k, v in S.items()}

    with open(out/'frames.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['video_time_s', 'lap', 'lap_time_fraction', 'true_fraction', 'true_metres',
                    'cnn_fraction', 'constant_fraction', 'profile_fraction',
                    'cnn_error_m', 'constant_error_m', 'profile_error_m',
                    'cnn_signed_error_m', 'constant_signed_error_m', 'profile_signed_error_m', 'best_method'])
        names = ['cnn', 'constant', 'profile']
        for i in range(len(t)):
            best = names[int(np.argmin([A[n][i] for n in names]))]
            w.writerow([f'{t[i]:.2f}', lap[i], f'{tf[i]:.4f}', f'{true[i]:.4f}', f'{true[i]*TRACK_M:.1f}',
                        f'{cnn[i]:.4f}', f'{tf[i]:.4f}', f'{profp[i]:.4f}',
                        f'{A["cnn"][i]:.2f}', f'{A["constant"][i]:.2f}', f'{A["profile"][i]:.2f}',
                        f'{S["cnn"][i]:.2f}', f'{S["constant"][i]:.2f}', f'{S["profile"][i]:.2f}', best])

    def summ(e): return [f'{e.mean():.2f}', f'{np.median(e):.2f}', f'{np.percentile(e, 95):.2f}', f'{e.max():.2f}']
    head = ['mean_m', 'median_m', 'p95_m', 'max_m']
    with open(out/'laps.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['lap', 'frames', 'lap_time_s'] + [f'{n}_{h}' for n in ('cnn', 'constant', 'profile') for h in head])
        lt = prof.get('lapTimes') or []
        for k in sorted(set(lap)):
            m = lap == k
            w.writerow([k, int(m.sum()), lt[k-1] if k-1 < len(lt) else ''] + sum((summ(A[n][m]) for n in ('cnn', 'constant', 'profile')), []))
        w.writerow(['all', len(t), ''] + sum((summ(A[n]) for n in ('cnn', 'constant', 'profile')), []))

    with open(out/'zones.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['zone', 'from_m', 'to_m', 'frames', 'cnn_mean_m', 'constant_mean_m', 'profile_mean_m'])
        z = np.minimum((true*10).astype(int), 9)
        for k in range(10):
            m = z == k
            if not m.any(): continue
            w.writerow([f'{k*10}-{k*10+10}%', int(k*25), int(k*25+25), int(m.sum())] + [f'{A[n][m].mean():.2f}' for n in ('cnn', 'constant', 'profile')])
    print('wrote', ', '.join(str(out/n) for n in ('frames.csv', 'laps.csv', 'zones.csv')))


if __name__ == '__main__':
    main()
