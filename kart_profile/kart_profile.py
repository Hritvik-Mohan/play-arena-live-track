"""
Kart speed profile from onboard (POV) video. Free: OpenCV + NumPy + SciPy, CPU only.

  python kart_profile.py VIDEO --sf-time 53.0 [--skip-first 1] [--meters 250]

--sf-time   a moment (seconds) in the video when the kart is at the start/finish gantry.
            Every other lap is found by matching that view.
Outputs speed_profile.json (load it in the page via "Load speed profile") and diagnostics.png.

Method
 1. Frames at 10 fps, 320x180 grayscale.
 2. Laps: correlate the scenery band of every frame with the S/F frame, peaks = laps.
 3. Yaw: phase correlation between consecutive frames on the scenery band (horizontal shift).
    Heading = cumulative shift, scaled so each lap is exactly one full turn.
 4. Map heading: the track centreline from trackmap.py (same spline as the page).
 5. Step-constrained DTW aligns heading-by-time (video) to heading-by-distance (map),
    giving distance fraction vs time fraction for each lap. Median over laps = profile.
 6. Leave-one-lap-out error versus constant speed, in metres.
"""
import argparse, json, numpy as np, cv2
from scipy.signal import find_peaks
from trackmap import sample, heading_from, sf_frac

FPS, NG = 10, 200

def read_frames(path):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps/FPS)); out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % step == 0: out.append(cv2.cvtColor(cv2.resize(f, (320,180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
        i += 1
    return np.stack(out).astype(np.float32)

def find_laps(F, sf_time, min_lap=15.0):
    small = np.stack([cv2.resize(f[:100], (96,30), interpolation=cv2.INTER_AREA) for f in F])
    v = small.reshape(len(small), -1); v = v - v.mean(1, keepdims=True); v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
    sim = v @ v[int(sf_time*FPS)]
    pk, _ = find_peaks(sim, distance=int(min_lap*FPS), height=0.6)
    return [p/FPS for p in pk], sim

def yaw_shift(F):
    band = F[:, 10:95, :]; win = cv2.createHanningWindow((band.shape[2], band.shape[1]), cv2.CV_32F)
    dx = np.zeros(len(F))
    for i in range(1, len(F)): dx[i] = cv2.phaseCorrelate(band[i-1], band[i], win)[0][0]
    return dx

def lap_heading(dx, a, b):
    seg = dx[int(round(a*FPS))+1:int(round(b*FPS))+1]
    h = np.r_[0, np.cumsum(seg)]; h = h/h[-1]*2*np.pi
    return np.interp(np.linspace(0,1,NG), np.linspace(0,1,len(h)), h)

def dtw(a, b, band=0.3):
    n, m = len(a), len(b); steps = [(1,1),(1,2),(2,1),(1,3),(3,1)]   # local speed ratio 1/3..3
    D = np.full((n, m), np.inf); P = {}; D[0,0] = abs(a[0]-b[0])
    for i in range(n):
        lo = max(0, int((i/n-band)*m)); hi = min(m-1, int((i/n+band)*m))
        for j in range(lo, hi+1):
            if i == 0 and j == 0: continue
            c = abs(a[i]-b[j]); best = np.inf
            for di, dj in steps:
                pi, pj = i-di, j-dj
                if pi < 0 or pj < 0 or D[pi,pj] == np.inf: continue
                v = D[pi,pj] + c*max(di,dj) + 0.01*(di != dj)
                if v < best: best, P[(i,j)] = v, (pi,pj)
            D[i,j] = best
    path = [(n-1, m-1)]
    while path[-1] != (0,0): path.append(P[path[-1]])
    path = path[::-1]
    return np.interp(np.arange(n), [p[0] for p in path], [p[1]/(m-1) for p in path]), D[n-1,m-1]/n

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('--sf-time', type=float, required=True)
    ap.add_argument('--skip-first', type=int, default=1); ap.add_argument('--meters', type=float, default=250)
    ap.add_argument('--out', default='speed_profile.json'); a = ap.parse_args()

    F = read_frames(a.video); print(f'{len(F)} frames at {FPS} fps')
    passes, _ = find_laps(F, a.sf_time); laps = list(zip(passes, passes[1:]))[a.skip_first:]
    print('S/F passes (s):', [round(float(p),1) for p in passes]); print('lap times (s):', [round(float(b-x),1) for x,b in laps])
    if len(laps) < 2: raise SystemExit('need at least 2 flying laps')
    dx = yaw_shift(F)
    H = [lap_heading(dx, x, b) for x, b in laps]; mean_h = np.mean(H, axis=0)
    xy, _ = sample(); sf0 = sf_frac(xy); g = np.linspace(0,1,NG)
    best = None
    for d in (1, -1):
        for off in np.linspace(-0.15, 0.15, 31):
            hf = heading_from(xy, (sf0+off) % 1, d); hm = np.interp(g, np.linspace(0,1,len(hf)), hf)
            if hm[-1] < 0: hm = -hm
            cost = dtw(mean_h, hm)[1]
            if best is None or cost < best[0]: best = (cost, d, off, hm)
    cost, d, off, hm = best
    vid_sign = np.sign(sum(dx[int(x*FPS):int(b*FPS)].sum() for x,b in laps))
    print(f'best map fit: direction {d}, S/F offset {off:+.2f} lap, fit cost {cost:.3f}; video net turn {"left" if vid_sign>0 else "right"}')
    S = np.array([dtw(h, hm)[0] for h in H]); prof = np.median(S, axis=0)
    def err(p, t): e = np.abs(p-t); e = np.minimum(e, 1-e); return e.mean()*a.meters, e.max()*a.meters
    cs, pr = [], []
    for k in range(len(S)):
        loo = np.median(np.delete(S, k, axis=0), axis=0); cs.append(err(g, S[k])); pr.append(err(loo, S[k]))
        print(f'  held-out lap {k+1}: constant {cs[-1][0]:4.1f} m (max {cs[-1][1]:4.1f})  profile {pr[-1][0]:4.1f} m (max {pr[-1][1]:4.1f})')
    print(f'mean position error: constant speed {np.mean([c[0] for c in cs]):.1f} m -> profile {np.mean([p[0] for p in pr]):.1f} m')
    p = np.interp(np.linspace(0,1,101), g, prof); pad = np.r_[p[-3:]-1, p, p[:3]+1]
    p = np.convolve(pad, np.ones(5)/5, 'same')[3:-3]; p = p-p[0]; p = np.maximum.accumulate(p/p[-1])
    json.dump({'source': f'{a.video} ({len(laps)} laps)', 'n': 101, 'dir': int(d), 'sfOffset': round(float(off),3),
               'profile': [round(float(x),4) for x in p]}, open(a.out, 'w'))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        for k, h in enumerate(H): ax[0].plot(g, h, lw=1, alpha=.7, label=f'lap {k+1}')
        ax[0].plot(g, hm, 'k', lw=2.5, label='map'); ax[0].set_title('heading: video (by time) vs map (by distance)'); ax[0].legend(fontsize=8)
        for s in S: ax[1].plot(g, s, lw=1, alpha=.6)
        ax[1].plot(np.linspace(0,1,101), p, 'k', lw=2.5, label='profile'); ax[1].plot(g, g, 'r--', label='constant speed')
        ax[1].set_xlabel('fraction of lap time'); ax[1].set_ylabel('fraction of lap distance'); ax[1].legend(); plt.tight_layout(); plt.savefig('diagnostics.png', dpi=90)
    except ImportError: pass
    print('wrote', a.out)

if __name__ == '__main__': main()
