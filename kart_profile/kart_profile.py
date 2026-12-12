"""
Kart speed profile from onboard (POV) video. Free: OpenCV + NumPy + SciPy, CPU only.

  python kart_profile.py VIDEO --sf-time 53.0 [--save-template] [--skip-first 1] [--meters 250]
  python kart_profile.py VIDEO                      # uses the saved gantry template instead of --sf-time
  python kart_profile.py --merge a.json b.json ...  # median over every lap of several runs
  python kart_profile.py VIDEO --sf-time 53 --labels labels.csv   # also save per-frame lap position (kart_model/)

--sf-time        a moment (seconds) in the video when the kart is at the start/finish gantry.
                 Every other lap is found by matching that view.
--save-template  also save that gantry view (gantry_template.npz) so later videos need no --sf-time.
Outputs speed_profile.json (load it in the page via "Load speed profile", or commit it: the page
loads kart_profile/speed_profile.json when served over HTTP) and diagnostics.png.

Method
 1. Frames at 10 fps, 320x180 grayscale.
 2. Laps: correlate the scenery band of every frame with the S/F view, peaks = laps.
 3. Yaw: phase correlation between consecutive frames on the scenery band (horizontal shift).
    Heading = cumulative shift, scaled so each lap is exactly one full turn.
 4. Map heading: the track centreline from track.json (same spline as the page).
 5. Step-constrained DTW aligns heading-by-time (video) to heading-by-distance (map),
    giving distance fraction vs time fraction for each lap. Median over laps = profile.
 6. Leave-one-lap-out error versus constant speed, in metres.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

import trackmap

FPS, NG, NOUT = 10, 200, 101
HERE = Path(__file__).resolve().parent
DEFAULT_TEMPLATE = HERE / 'gantry_template.npz'


# ---------------------------------------------------------------- video
def read_frames(path):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened(): raise SystemExit(f'cannot open video {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps/FPS)); out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % step == 0: out.append(cv2.cvtColor(cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
        i += 1
    if not out: raise SystemExit(f'no frames read from {path}')
    return np.stack(out).astype(np.float32)


def scenery_vectors(F):
    """Normalised 96x30 thumbnails of the top (scenery) band, one row per frame."""
    import cv2
    small = np.stack([cv2.resize(f[:100], (96, 30), interpolation=cv2.INTER_AREA) for f in F])
    v = small.reshape(len(small), -1).astype(np.float64); v = v - v.mean(1, keepdims=True)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)


SEQ = (-10, -5, 0, 3)          # frames (at 10 fps) around the S/F moment that make up the gantry "view"


def gantry_ref(V, sf_time, offsets=SEQ):
    """The S/F view: scenery vectors at sf_time + offsets. A short sequence is far less fooled by a kart
    passing in front of the camera than one frame."""
    i0 = int(round(sf_time*FPS)); idx = [min(len(V)-1, max(0, i0+o)) for o in offsets]
    return V[idx], np.array(offsets)


def find_laps(V, ref, offsets=(0,), min_lap=15.0, min_sim=0.6):
    """V: scenery vectors, ref: S/F view vectors (one per offset). Returns S/F pass times (s) and the similarity curve."""
    from scipy.signal import find_peaks
    ref = np.atleast_2d(ref); sim = np.zeros(len(V)); cnt = np.zeros(len(V))
    for r, o in zip(ref, offsets):
        s = V @ r; lo, hi = max(0, -o), min(len(V), len(V)-o)   # sim at t uses frame t+o
        sim[lo:hi] += s[lo+o:hi+o]; cnt[lo:hi] += 1
    sim = sim/np.maximum(cnt, 1)
    pk, _ = find_peaks(sim, distance=int(min_lap*FPS), height=min_sim)
    return [p/FPS for p in pk], sim


def save_template(path, ref, offsets=(0,)):
    np.savez_compressed(path, ref=np.atleast_2d(ref).astype(np.float32), offsets=np.array(offsets), shape=np.array([30, 96]))


def load_template(path):
    z = np.load(path); ref = np.atleast_2d(z['ref']).astype(np.float64)
    return ref, (z['offsets'] if 'offsets' in z else np.zeros(len(ref), int))


def yaw_shift(F):
    import cv2
    band = F[:, 10:95, :]; win = cv2.createHanningWindow((band.shape[2], band.shape[1]), cv2.CV_32F)
    dx = np.zeros(len(F))
    for i in range(1, len(F)): dx[i] = cv2.phaseCorrelate(band[i-1], band[i], win)[0][0]
    return dx


def lap_heading(dx, a, b):
    seg = dx[int(round(a*FPS))+1:int(round(b*FPS))+1]
    h = np.r_[0, np.cumsum(seg)]; h = h/h[-1]*2*np.pi
    return np.interp(np.linspace(0, 1, NG), np.linspace(0, 1, len(h)), h)


# ---------------------------------------------------------------- alignment
def dtw(a, b, band=0.3):
    """Step-constrained DTW (local speed ratio 1/3..3). Returns b-fraction for each index of a, and mean cost."""
    n, m = len(a), len(b); steps = [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1)]
    D = np.full((n, m), np.inf); P = {}; D[0, 0] = abs(a[0]-b[0])
    for i in range(n):
        lo = max(0, int((i/n-band)*m)); hi = min(m-1, int((i/n+band)*m))
        for j in range(lo, hi+1):
            if i == 0 and j == 0: continue
            c = abs(a[i]-b[j]); best = np.inf
            for di, dj in steps:
                pi, pj = i-di, j-dj
                if pi < 0 or pj < 0 or D[pi, pj] == np.inf: continue
                v = D[pi, pj] + c*max(di, dj) + 0.01*(di != dj)
                if v < best: best, P[(i, j)] = v, (pi, pj)
            D[i, j] = best
    path = [(n-1, m-1)]
    while path[-1] != (0, 0): path.append(P[path[-1]])
    path = path[::-1]
    return np.interp(np.arange(n), [p[0] for p in path], [p[1]/(m-1) for p in path]), D[n-1, m-1]/n


# ---------------------------------------------------------------- profile maths
def to_out_grid(curve):
    """Any-length distance-vs-time curve -> NOUT points."""
    curve = np.asarray(curve, float)
    return np.interp(np.linspace(0, 1, NOUT), np.linspace(0, 1, len(curve)), curve)


def finish_profile(curve):
    """Smooth (wrap-aware), start at 0, end at 1, never go backwards."""
    p = to_out_grid(curve); pad = np.r_[p[-3:]-1, p, p[:3]+1]
    p = np.convolve(pad, np.ones(5)/5, 'same')[3:-3]; p = p-p[0]
    return np.maximum.accumulate(p/p[-1])


def lap_error(pred, truth, meters):
    e = np.abs(np.asarray(pred)-np.asarray(truth)); e = np.minimum(e, 1-e)
    return e.mean()*meters, e.max()*meters


def loo_errors(S, meters):
    """Leave-one-lap-out: constant speed vs median of the other laps. S: laps x points."""
    S = np.asarray(S); g = np.linspace(0, 1, S.shape[1]); cs, pr = [], []
    for k in range(len(S)):
        loo = np.median(np.delete(S, k, axis=0), axis=0)
        cs.append(lap_error(g, S[k], meters)); pr.append(lap_error(loo, S[k], meters))
    return cs, pr


def write_labels(path, laps, S, video):
    """Per-frame automatic labels from the DTW alignment: time (s), lap number, lap fraction (distance, 0-1)
    and the constant-speed fraction for comparison. One row per frame at FPS, flying laps only."""
    rows = ['time,lap,frac,time_frac']
    g = np.linspace(0, 1, S.shape[1])
    for k, ((a, b), s) in enumerate(zip(laps, S)):
        for i in range(int(np.ceil(a*FPS)), int(np.floor(b*FPS))):
            t = i/FPS; tf = (t-a)/(b-a); f = float(np.interp(tf, g, s))
            rows.append(f'{t:.2f},{k+1},{f:.5f},{tf:.5f}')
    Path(path).write_text('# video: %s\n# laps (start,end s): %s\n' % (Path(video).name, [(round(float(a), 2), round(float(b), 2)) for a, b in laps])
                          + '\n'.join(rows) + '\n')
    print(f'wrote {len(rows)-1} frame labels to', path)


def track_info():
    return {'hash': trackmap.track_hash(), 'sf': trackmap.TRACK.get('sf'), 'dir': int(trackmap.TRACK.get('dir', 1))}


def write_profile(out, source, S, meta):
    S = np.asarray(S)
    p = finish_profile(np.median(S, axis=0))
    doc = {'source': source, 'n': NOUT, **meta, 'track': track_info(),
           'profile': [round(float(x), 4) for x in p],
           'laps': [[round(float(x), 4) for x in to_out_grid(s)] for s in S]}
    Path(out).write_text(json.dumps(doc))
    return p


# ---------------------------------------------------------------- commands
def merge(paths, out, meters):
    th = trackmap.track_hash(); S, sources = [], []
    for p in paths:
        d = json.loads(Path(p).read_text())
        h = (d.get('track') or {}).get('hash')
        if h and h != th:
            print(f'warning: {p} was made for track {h}, current track.json is {th}; its laps are still used', file=sys.stderr)
        laps = d.get('laps')
        if not laps:
            print(f'note: {p} has no per-lap data (older format); counting its profile as one lap', file=sys.stderr)
            laps = [d['profile']]
        S += [to_out_grid(l) for l in laps]; sources.append(d.get('source', Path(p).name))
    if len(S) < 2: raise SystemExit('need at least 2 laps in total to merge')
    cs, pr = loo_errors(S, meters)
    print(f'{len(S)} laps from {len(paths)} files')
    print(f'mean position error: constant speed {np.mean([c[0] for c in cs]):.1f} m -> profile {np.mean([q[0] for q in pr]):.1f} m')
    write_profile(out, ' + '.join(sources) + f' (merged, {len(S)} laps)', S, {'dir': int(trackmap.TRACK.get('dir', 1)), 'sfOffset': 0.0})
    print('wrote', out)


def profile_video(a):
    F = read_frames(a.video); print(f'{len(F)} frames at {FPS} fps')
    V = scenery_vectors(F)
    if a.sf_time is not None:
        ref, offs = gantry_ref(V, a.sf_time)
        if a.save_template is not None:
            tp = a.save_template or DEFAULT_TEMPLATE; save_template(tp, ref, offs); print('saved gantry template to', tp)
    else:
        tp = Path(a.template or DEFAULT_TEMPLATE)
        if not tp.is_file():
            raise SystemExit('give --sf-time (a second when the kart is under the S/F gantry), '
                             'or save a template first with --sf-time N --save-template')
        ref, offs = load_template(tp); print('using gantry template', tp)
    passes, _ = find_laps(V, ref, offs, min_sim=a.min_sim); laps = list(zip(passes, passes[1:]))[a.skip_first:]
    print('S/F passes (s):', [round(float(p), 1) for p in passes]); print('lap times (s):', [round(float(b-x), 1) for x, b in laps])
    if len(laps) < 2: raise SystemExit('need at least 2 flying laps (try a lower --min-sim if passes are missing)')
    dx = yaw_shift(F)
    H = [lap_heading(dx, x, b) for x, b in laps]; mean_h = np.mean(H, axis=0)
    xy, _ = trackmap.sample(); sf0 = trackmap.sf_frac(xy); g = np.linspace(0, 1, NG)
    best = None
    for d in (1, -1):
        for off in np.linspace(-0.15, 0.15, 31):
            hf = trackmap.heading_from(xy, (sf0+off) % 1, d); hm = np.interp(g, np.linspace(0, 1, len(hf)), hf)
            if hm[-1] < 0: hm = -hm
            cost = dtw(mean_h, hm)[1]
            if best is None or cost < best[0]: best = (cost, d, off, hm)
    cost, d, off, hm = best
    vid_sign = np.sign(sum(dx[int(x*FPS):int(b*FPS)].sum() for x, b in laps))
    print(f'best map fit: direction {d}, S/F offset {off:+.2f} lap, fit cost {cost:.3f}; video net turn {"left" if vid_sign > 0 else "right"}')
    tdir = int(trackmap.TRACK.get('dir', 1))
    if d != tdir: print(f'warning: video fits direction {d} but track.json has dir {tdir}; check the direction in the page')
    if abs(off) >= 0.03: print(f'note: the video puts start/finish {off:+.2f} lap (~{off*a.meters:+.0f} m) from track.json sf; check the loop position at the track')
    S = np.array([dtw(h, hm)[0] for h in H])
    cs, pr = loo_errors(S, a.meters)
    for k, (c, q) in enumerate(zip(cs, pr)):
        print(f'  held-out lap {k+1}: constant {c[0]:4.1f} m (max {c[1]:4.1f})  profile {q[0]:4.1f} m (max {q[1]:4.1f})')
    print(f'mean position error: constant speed {np.mean([c[0] for c in cs]):.1f} m -> profile {np.mean([q[0] for q in pr]):.1f} m')
    if a.labels: write_labels(a.labels, laps, S, a.video)
    p = write_profile(a.out, f'{Path(a.video).name} ({len(laps)} laps)', S,
                      {'dir': int(d), 'sfOffset': round(float(off), 3), 'lapTimes': [round(float(b-x), 2) for x, b in laps]})
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        for k, h in enumerate(H): ax[0].plot(g, h, lw=1, alpha=.7, label=f'lap {k+1}')
        ax[0].plot(g, hm, 'k', lw=2.5, label='map'); ax[0].set_title('heading: video (by time) vs map (by distance)'); ax[0].legend(fontsize=8)
        for s in S: ax[1].plot(g, s, lw=1, alpha=.6)
        ax[1].plot(np.linspace(0, 1, NOUT), p, 'k', lw=2.5, label='profile'); ax[1].plot(g, g, 'r--', label='constant speed')
        ax[1].set_xlabel('fraction of lap time'); ax[1].set_ylabel('fraction of lap distance'); ax[1].legend(); plt.tight_layout()
        plt.savefig(Path(a.out).with_name('diagnostics.png'), dpi=90)
    except ImportError: pass
    print('wrote', a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video', nargs='?')
    ap.add_argument('--sf-time', type=float, help='second in the video when the kart is under the S/F gantry')
    ap.add_argument('--save-template', nargs='?', const='', default=None, metavar='FILE',
                    help=f'with --sf-time: save the gantry view for later videos (default {DEFAULT_TEMPLATE.name})')
    ap.add_argument('--template', metavar='FILE', help='gantry template to use instead of --sf-time')
    ap.add_argument('--min-sim', type=float, default=0.6, help='how closely a frame must match the gantry view (0-1)')
    ap.add_argument('--merge', nargs='+', metavar='JSON', help='merge several speed_profile.json files (median over all laps)')
    ap.add_argument('--labels', metavar='CSV', help='also save per-frame time, lap and lap fraction (training labels for kart_model/)')
    ap.add_argument('--track', metavar='JSON', help='track.json to use (default: repo root)')
    ap.add_argument('--skip-first', type=int, default=1); ap.add_argument('--meters', type=float, default=250)
    ap.add_argument('--out', default='speed_profile.json'); a = ap.parse_args(argv)
    if a.track: trackmap.use_track(a.track)
    if a.merge: return merge(a.merge, a.out, a.meters)
    if not a.video: ap.error('give a video, or --merge files')
    profile_video(a)


if __name__ == '__main__': main()
