#!/usr/bin/env python3
"""Train a small CNN that predicts lap position (fraction 0-1) from a single onboard frame.

Labels come from Stage 1 (kart_profile.py --labels): the DTW alignment of video heading to map heading
gives a lap fraction for every frame, with no hand labelling.

  python kart_model/train.py --video videos/onboard.mp4 --labels kart_model/data/onboard_labels.csv

Evaluation is leave-one-lap-out: for each lap, a model is trained on the other laps and tested on it.
Frames from one lap are never split between train and test. Errors are in metres along a 250 m lap,
compared with two baselines that use timing instead of the image:
  constant speed : fraction = time since S/F / lap time
  stage-1 profile: the median speed profile of the other laps, at that time fraction
Weights go to kart_model/runs/ (git-ignored).
"""
import argparse, csv, json, math, os, ssl, sys, time
from pathlib import Path
import numpy as np

# python.org builds on macOS ship no root certificates, which breaks the pretrained-weights download.
if not ssl.create_default_context().get_ca_certs() and 'SSL_CERT_FILE' not in os.environ:
    for _f in ('/etc/ssl/cert.pem', '/etc/ssl/certs/ca-certificates.crt'):
        if os.path.isfile(_f): os.environ['SSL_CERT_FILE'] = _f; break

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRACK_M = 250.0
W, H = 256, 144


# ---------------------------------------------------------------- data
def read_labels(path):
    rows = [r for r in csv.DictReader(l for l in open(path) if not l.startswith('#'))]
    return (np.array([float(r['time']) for r in rows]), np.array([int(r['lap']) for r in rows]),
            np.array([float(r['frac']) for r in rows]), np.array([float(r['time_frac']) for r in rows]))


def load_frames(video, times, cache):
    """Frames at the label times, resized to W x H RGB uint8. Cached as .npy next to the runs."""
    cache = Path(cache)
    if cache.is_file():
        X = np.load(cache)
        if len(X) == len(times): return X
    import cv2
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    want = {int(round(t*fps)): k for k, t in enumerate(times)}; X = np.zeros((len(times), H, W, 3), np.uint8)
    i, got = 0, 0
    while got < len(want):
        ok, f = cap.read()
        if not ok: break
        if i in want:
            X[want[i]] = cv2.cvtColor(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB); got += 1
        i += 1
    if got < len(want): raise SystemExit(f'only read {got}/{len(want)} frames from {video}')
    cache.parent.mkdir(parents=True, exist_ok=True); np.save(cache, X)
    return X


def circ_m(a, b):
    """Distance along the lap between fractions a and b, in metres (wraps at S/F)."""
    d = np.abs(np.asarray(a) - np.asarray(b)) % 1; return np.minimum(d, 1-d)*TRACK_M


def stats(e):
    e = np.asarray(e); return {'mean': float(e.mean()), 'median': float(np.median(e)), 'p95': float(np.percentile(e, 95)), 'max': float(e.max())}


# ---------------------------------------------------------------- model
def build_model(arch, pretrained=True):
    import torch.nn as nn, torchvision.models as tvm
    if arch == 'resnet18':
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT if pretrained else None); m.fc = nn.Linear(m.fc.in_features, 2)
    elif arch == 'mobilenet_v3_small':
        m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    else:
        raise SystemExit(f'unknown arch {arch}')
    return m


def pick_device(want='auto'):
    import torch
    if want != 'auto': return torch.device(want)
    if torch.backends.mps.is_available(): return torch.device('mps')
    if torch.cuda.is_available(): return torch.device('cuda')
    return torch.device('cpu')


MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(Xb, device, augment=False, rng=None):
    import torch
    x = torch.from_numpy(Xb).to(device).permute(0, 3, 1, 2).float()/255
    if augment:
        n = x.shape[0]
        b = torch.from_numpy(rng.uniform(0.7, 1.3, (n, 1, 1, 1)).astype(np.float32)).to(device)   # brightness
        c = torch.from_numpy(rng.uniform(0.7, 1.3, (n, 1, 1, 1)).astype(np.float32)).to(device)   # contrast
        m = x.mean((1, 2, 3), keepdim=True); x = ((x - m)*c + m)*b
        dx, dy = rng.integers(-12, 13), rng.integers(-8, 9)                                         # small shift (camera shake)
        x = torch.roll(x, (int(dy), int(dx)), (2, 3)).clamp(0, 1)
        # no horizontal flip: a mirrored frame is a different place on the track
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1); std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x - mean)/std


def predict(model, X, device, bs=64):
    import torch
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(to_tensor(X[i:i+bs], device)).float().cpu().numpy())
    y = np.concatenate(out)
    return (np.arctan2(y[:, 0], y[:, 1])/(2*np.pi)) % 1


def train_one(Xtr, ytr, args, device, seed):
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = build_model(args.arch, not args.scratch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs*math.ceil(len(Xtr)/args.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    ang = 2*np.pi*ytr; T = np.stack([np.sin(ang), np.cos(ang)], 1).astype(np.float32)
    for ep in range(args.epochs):
        model.train(); perm = rng.permutation(len(Xtr)); tot = 0
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i+args.bs]
            x = to_tensor(Xtr[idx], device, augment=True, rng=rng); t = torch.from_numpy(T[idx]).to(device)
            loss = torch.nn.functional.mse_loss(model(x), t)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()*len(idx)
        if args.verbose: print(f'    epoch {ep+1}/{args.epochs} loss {tot/len(Xtr):.4f}', flush=True)
    return model


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--video', default=str(ROOT/'videos'/'onboard.mp4'))
    ap.add_argument('--labels', default=str(HERE/'data'/'onboard_labels.csv'))
    ap.add_argument('--profile', default=str(ROOT/'kart_profile'/'speed_profile.json'), help='Stage 1 output, for the baseline')
    ap.add_argument('--arch', default='resnet18', choices=['resnet18', 'mobilenet_v3_small'])
    ap.add_argument('--epochs', type=int, default=12); ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--scratch', action='store_true', help='no pretrained weights')
    ap.add_argument('--folds', default='all', help="laps to hold out: 'all' (leave-one-lap-out) or e.g. '3,6'")
    ap.add_argument('--final', action='store_true', help='also train one model on every lap and save it for predict.py')
    ap.add_argument('--device', default='auto'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--run', default=None, help='run name (folder under kart_model/runs)'); ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--reuse', action='store_true', help='evaluate fold models already saved in the run folder instead of retraining them')
    a = ap.parse_args(argv)
    import torch
    device = pick_device(a.device); run = HERE/'runs'/(a.run or f'{a.arch}_{time.strftime("%Y%m%d_%H%M%S")}'); run.mkdir(parents=True, exist_ok=True)
    t, lap, frac, tfrac = read_labels(a.labels)
    X = load_frames(a.video, t, HERE/'cache'/(Path(a.video).stem + f'_{W}x{H}_{len(t)}.npy'))
    laps = sorted(int(x) for x in set(lap)); folds = laps if a.folds == 'all' else [int(x) for x in a.folds.split(',')]
    prof = json.loads(Path(a.profile).read_text()); P = np.array(prof.get('laps') or [])
    print(f'{len(X)} frames, {len(laps)} laps, device {device}, {a.arch}{" (scratch)" if a.scratch else " (ImageNet-pretrained)"}, {a.epochs} epochs')
    if len(P) != len(laps): print('note: profile has no per-lap curves matching the labels; profile baseline uses the full profile (optimistic)')
    g = np.linspace(0, 1, 101); res, preds = {}, []
    for k in folds:
        te = lap == k; tr = ~te; t0 = time.time()
        wpath = run/f'fold_lap{k}.pt'
        if a.reuse and wpath.is_file():                        # skip training: evaluate the saved fold model
            model = build_model(a.arch, pretrained=False).to(device); model.load_state_dict(torch.load(wpath, map_location=device))
        else:
            model = train_one(X[tr], frac[tr], a, device, a.seed + k)
        p = predict(model, X[te], device)
        loo = np.median(np.delete(P, k-1, axis=0), axis=0) if len(P) == len(laps) else np.array(prof['profile'])
        e_cnn, e_const, e_prof = circ_m(p, frac[te]), circ_m(tfrac[te], frac[te]), circ_m(np.interp(tfrac[te], g, loo), frac[te])
        res[int(k)] = {'cnn': stats(e_cnn), 'constant': stats(e_const), 'profile': stats(e_prof), 'frames': int(te.sum())}
        preds += [(float(tt), int(k), float(f), float(pp), float(tf)) for tt, f, pp, tf in zip(t[te], frac[te], p, tfrac[te])]
        print(f'  lap {k}: CNN {e_cnn.mean():5.1f} m (p95 {np.percentile(e_cnn, 95):5.1f})   constant {e_const.mean():5.1f} m   '
              f'profile {e_prof.mean():5.1f} m   [{time.time()-t0:.0f} s]', flush=True)
        if not (a.reuse and wpath.is_file()): torch.save(model.state_dict(), wpath)
    allp = np.array(preds)
    e = {'cnn': [], 'constant': [], 'profile': []}
    for k in folds:
        for n in e: e[n].append(res[k][n]['mean'])
    pooled = {'cnn': circ_m(allp[:, 3], allp[:, 2])}
    pooled['constant'] = circ_m(allp[:, 4], allp[:, 2])
    summary = {n: {'mean_of_laps': float(np.mean(v))} for n, v in e.items()}
    for n, v in pooled.items(): summary[n].update({'pooled': stats(v)})
    print(f'mean over held-out laps: CNN {summary["cnn"]["mean_of_laps"]:.1f} m · constant speed {summary["constant"]["mean_of_laps"]:.1f} m · '
          f'stage-1 profile {summary["profile"]["mean_of_laps"]:.1f} m   (track {TRACK_M:.0f} m)')
    print(f'CNN pooled: median {summary["cnn"]["pooled"]["median"]:.1f} m, p95 {summary["cnn"]["pooled"]["p95"]:.1f} m, max {summary["cnn"]["pooled"]["max"]:.1f} m')
    out = {'args': vars(a), 'device': str(device), 'per_lap': res, 'summary': summary}
    (run/'metrics.json').write_text(json.dumps(out, indent=1))
    with open(run/'predictions.csv', 'w') as f:
        f.write('time,lap,label_frac,cnn_frac,time_frac\n'); f.writelines('%.2f,%d,%.5f,%.5f,%.5f\n' % r for r in preds)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        for k in folds:
            m = allp[:, 1] == k; tt = allp[m, 4]
            ax[0].plot(tt, allp[m, 2], 'k', lw=1, alpha=.5); ax[0].plot(tt, allp[m, 3], '.', ms=2, label=f'lap {k}')
        ax[0].set_xlabel('fraction of lap time'); ax[0].set_ylabel('lap fraction'); ax[0].set_title('held-out laps: label (black) vs CNN (dots)')
        ax[0].legend(fontsize=7, markerscale=4)
        names = ['cnn', 'constant', 'profile']; x = np.arange(len(folds))
        for j, n in enumerate(names): ax[1].bar(x + (j-1)*0.27, [res[k][n]['mean'] for k in folds], 0.27, label=n)
        ax[1].set_xticks(x, [f'lap {k}' for k in folds]); ax[1].set_ylabel('mean error (m)'); ax[1].legend(); ax[1].set_title('error on held-out laps')
        plt.tight_layout(); plt.savefig(run/'eval.png', dpi=90)
    except ImportError: pass
    if a.final:
        model = train_one(X, frac, a, device, a.seed); torch.save({'arch': a.arch, 'size': [W, H], 'state': model.state_dict()}, run/'final.pt')
        print('saved', run/'final.pt')
    print('results in', run)


if __name__ == '__main__':
    sys.exit(main())
