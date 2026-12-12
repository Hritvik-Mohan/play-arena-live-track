"""Track centreline shared with the page. The shape comes from track.json (the single source of truth).

Lookup order for track.json: $TRACK_JSON, next to this file (handy in Colab), then the repo root.
"""
import json, math, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def find_track_json(path=None):
    cands = [path, os.environ.get('TRACK_JSON'), HERE / 'track.json', HERE.parent / 'track.json']
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    raise FileNotFoundError('track.json not found (looked in $TRACK_JSON, %s and %s)' % (HERE, HERE.parent))


def load_track(path=None):
    t = json.loads(find_track_json(path).read_text())
    if len(t.get('pts', [])) < 4:
        raise ValueError('track.json needs at least 4 points')
    return t


TRACK = load_track()
PTS = TRACK['pts']
SF_NEAR = tuple(TRACK.get('sfNear') or PTS[0])


def use_track(path):
    """Switch to another track.json (kart_profile.py --track)."""
    global TRACK, PTS, SF_NEAR
    TRACK = load_track(path); PTS = TRACK['pts']; SF_NEAR = tuple(TRACK.get('sfNear') or PTS[0])
    return TRACK


def sample(n=4000):
    P = np.array(PTS, float); m = len(P); out = []
    for i in range(m):                      # same closed Catmull-Rom as the page
        p0, p1, p2, p3 = P[(i-1) % m], P[i], P[(i+1) % m], P[(i+2) % m]
        c1 = p1 + (p2-p0)/6; c2 = p2 - (p3-p1)/6
        for t in np.linspace(0, 1, 60, endpoint=False):
            out.append((1-t)**3*p1 + 3*(1-t)**2*t*c1 + 3*(1-t)*t**2*c2 + t**3*p2)
    out = np.array(out); seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([out, out[:1]]), axis=0), axis=1))]
    L = seg[-1]; s = np.linspace(0, L, n, endpoint=False)
    xy = np.c_[np.interp(s, seg, np.r_[out[:, 0], out[0, 0]]), np.interp(s, seg, np.r_[out[:, 1], out[0, 1]])]
    return xy, L


def heading_from(xy, start_frac, dir=1):
    n = len(xy); k = int(round(start_frac*n)) % n
    seq = np.roll(xy, -k, axis=0) if dir > 0 else np.roll(xy[::-1], -(n-1-k), axis=0)
    d = np.diff(np.vstack([seq, seq[:1]]), axis=0)
    h = -np.unwrap(np.arctan2(d[:, 1], d[:, 0]))   # left turns positive (screen y points down)
    return h - h[0]


def sf_frac(xy):
    """Start/finish as a fraction of the lap: track.json 'sf' if set, else the point nearest 'sfNear'."""
    if TRACK.get('sf') is not None:
        return float(TRACK['sf']) % 1
    return np.argmin(np.hypot(xy[:, 0]-SF_NEAR[0], xy[:, 1]-SF_NEAR[1]))/len(xy)


def track_hash(t=None):
    """Same as trackHash() in the page: FNV-1a 32 of points, S/F (1/1000 lap) and direction."""
    t = t or TRACK
    sf = t.get('sf')
    if sf is None:
        xy, _ = sample(); sf = sf_frac(xy)
    s = 'pts:' + ';'.join('%d,%d' % (math.floor(p[0] + .5), math.floor(p[1] + .5)) for p in t['pts'])
    s += '|sf:%d|dir:%d' % (math.floor(sf*1000 + .5), int(t.get('dir', 1)))
    h = 0x811c9dc5
    for b in s.encode():
        h = ((h ^ b) * 0x01000193) & 0xffffffff
    return '%08x' % h
