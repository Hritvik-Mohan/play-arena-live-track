#!/usr/bin/env python3
"""Record every MegaTiming response for Play Arena, so live races can be replayed and matched to video later.

  python3 recorder/record.py                         # run forever, writes data/raw/YYYY-MM-DD.jsonl.gz
  python3 recorder/record.py --hours 10-23           # only poll between 10:00 and 23:00 local time
  python3 recorder/record.py --once                  # one snapshot, for testing
  python3 recorder/record.py --summary data/raw/2026-12-12.jsonl.gz   # list the sessions in a file

Standard library only. Polls running.php (data + laps) every 2.5 s while a race is running and every
15 s otherwise, like the page. A response identical to the previous one is stored as a short
{"t":..., "same":true} line, so files stay small but every poll is still timestamped.

Each line: {"t": local unix time (s, ms precision), "host": ..., "data": <data feed>, "laps": <laps feed>}
or {"t": ..., "error": "..."} when no host answered.
"""
import argparse, gzip, hashlib, json, os, signal, ssl, sys, time, urllib.request
from datetime import datetime
from pathlib import Path

CUSTOMER = 175
HOSTS = ['https://megatiming.se', 'https://megatimingab.se', 'https://megaracing.se']
LIVE_POLL, IDLE_POLL = 2.5, 15.0
UA = 'play-arena-live-track-recorder/1.0'
ROOT = Path(__file__).resolve().parent.parent


def url(host, path, file='running'):
    return (f'{host}/raas/server/pull/{file}.php?customer={CUSTOMER}&refreshcounter=0&path={path}'
            f'&refreshcounter_laps=0&refreshcounter_message=0&_={int(time.time()*1000)}')


def ssl_context():
    """Default trust store, else certifi, else the macOS/Linux system bundle (python.org builds on macOS ship none)."""
    ctx = ssl.create_default_context()
    if ctx.get_ca_certs() or ctx.cert_store_stats().get('x509_ca'):
        return ctx
    try:
        import certifi; return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    for f in ('/etc/ssl/cert.pem', '/etc/ssl/certs/ca-certificates.crt', '/etc/pki/tls/certs/ca-bundle.crt'):
        if os.path.isfile(f): return ssl.create_default_context(cafile=f)
    return ctx


SSL = ssl_context()


def fetch_json(u, timeout=10):
    req = urllib.request.Request(u, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=timeout, context=SSL) as r:
        t = r.read().decode('utf-8')
    return json.loads(t) if t.strip() else None


def snapshot(file='running'):
    """One poll of the data and laps feeds, trying each host in turn."""
    last = None
    for h in HOSTS:
        try:
            d = fetch_json(url(h, 'data', file))
            try: l = fetch_json(url(h, 'laps_data', file))
            except Exception as e: l = {'error': str(e)}
            return {'host': h, 'data': d, 'laps': l}
        except Exception as e:
            last = e
    raise ConnectionError(str(last))


def is_running(snap):
    try:
        act = snap['data']['data']['activitys'][0]['activity']
    except (KeyError, IndexError, TypeError):
        return False
    status = str(act.get('status', ''))
    return bool(act.get('participants')) and not any(w in status.lower() for w in ('finish', 'stop'))


def in_hours(spec, now=None):
    if not spec: return True
    a, b = (int(x) for x in spec.split('-'))
    h = (now or datetime.now()).hour
    return a <= h < b if a <= b else (h >= a or h < b)


def out_path(outdir, now=None):
    return Path(outdir) / f'{(now or datetime.now()):%Y-%m-%d}.jsonl.gz'


def digest(snap):
    return hashlib.sha1(json.dumps([snap.get('data'), snap.get('laps')], sort_keys=True).encode()).hexdigest()


def write_line(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'at', encoding='utf-8') as f:     # a new gzip member per line: crash-safe, still one valid .gz
        f.write(json.dumps(obj, separators=(',', ':')) + '\n')


def record(outdir, hours=None, once=False, log=print):
    last_digest, stop = None, False

    def _stop(*_):
        nonlocal stop; stop = True
    signal.signal(signal.SIGINT, _stop); signal.signal(signal.SIGTERM, _stop)
    log(f'recording to {outdir} (Ctrl+C to stop)')
    while not stop:
        if not in_hours(hours):
            time.sleep(60); continue
        t = round(time.time(), 3); running = False
        try:
            snap = snapshot(); running = is_running(snap); dg = digest(snap)
            if dg == last_digest:
                write_line(out_path(outdir), {'t': t, 'same': True})
            else:
                write_line(out_path(outdir), {'t': t, **snap}); last_digest = dg
                act = (((snap.get('data') or {}).get('data') or {}).get('activitys') or [{}])[0].get('activity', {})
                log(f'{datetime.now():%H:%M:%S} {act.get("heatname", "").strip() or "-"} · {act.get("status", "?")} · '
                    f'{len(act.get("participants") or [])} karts')
        except Exception as e:
            write_line(out_path(outdir), {'t': t, 'error': str(e)}); log(f'{datetime.now():%H:%M:%S} error: {e}')
        if once: break
        wait = LIVE_POLL if running else IDLE_POLL
        end = time.time() + wait
        while not stop and time.time() < end: time.sleep(0.2)


def read_lines(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)


def summary(path):
    """Sessions in a recording: heat, first/last time seen, polls, karts, laps."""
    sess = {}
    for r in read_lines(path):
        if 'data' not in r: continue
        try: act = r['data']['data']['activitys'][0]['activity']
        except (KeyError, IndexError, TypeError): continue
        s = sess.setdefault(act.get('id'), {'heat': (act.get('heatname') or '').strip(), 'first': r['t'], 'last': r['t'],
                                            'snapshots': 0, 'karts': 0, 'laps': 0})
        s['last'] = r['t']; s['snapshots'] += 1; s['karts'] = max(s['karts'], len(act.get('participants') or []))
        laps = sum(len(p['p'].get('laps') or []) for a in ((r.get('laps') or {}).get('laps') or {}).get('activitys', [])
                   if str(a['activity'].get('id')) == str(act.get('id')) for p in a['activity'].get('participants', []))
        s['laps'] = max(s['laps'], laps)
    return sess


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(ROOT / 'data' / 'raw'), help='folder for the daily .jsonl.gz files')
    ap.add_argument('--hours', help='local hours to poll, e.g. 10-23')
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--summary', metavar='FILE')
    a = ap.parse_args(argv)
    if a.summary:
        for sid, s in summary(a.summary).items():
            print(f'{sid}  {s["heat"] or "-":<16} {datetime.fromtimestamp(s["first"]):%H:%M:%S}–{datetime.fromtimestamp(s["last"]):%H:%M:%S}'
                  f'  {s["snapshots"]:>4} changes  {s["karts"]:>2} karts  {s["laps"]:>3} lap rows')
        return
    record(a.out, a.hours, a.once)


if __name__ == '__main__':
    sys.exit(main())
