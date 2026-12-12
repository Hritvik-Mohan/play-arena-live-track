"""Python tests: track, profile maths, merge, gantry template, page sync and recorder.

  python -m unittest discover -s tests -v       (needs numpy + scipy; opencv only for the video path)
"""
import gzip, json, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'kart_profile'), str(ROOT / 'recorder')]
import trackmap, kart_profile as kp, record  # noqa: E402


class Track(unittest.TestCase):
    def test_loads_track_json(self):
        t = json.loads((ROOT / 'track.json').read_text())
        self.assertEqual(trackmap.PTS, t['pts'])

    def test_hash_matches_page_and_profile(self):
        # The page computes the same value (trackHash in the HTML); the e2e test checks the page side.
        prof = json.loads((ROOT / 'kart_profile' / 'speed_profile.json').read_text())
        self.assertEqual(trackmap.track_hash(), prof['track']['hash'])

    def test_hash_known_value(self):
        t = {'pts': [[0, 0], [10, 0], [10, 10], [0, 10]], 'sf': 0.25, 'dir': -1}
        self.assertEqual(trackmap.track_hash(t), '%08x' % fnv(b'pts:0,0;10,0;10,10;0,10|sf:250|dir:-1'))

    def test_hash_changes_with_sf_and_dir(self):
        t = dict(trackmap.TRACK)
        h = trackmap.track_hash(t)
        self.assertNotEqual(h, trackmap.track_hash({**t, 'sf': t['sf'] + 0.01}))
        self.assertNotEqual(h, trackmap.track_hash({**t, 'dir': -t['dir']}))

    def test_sf_matches_sfnear(self):
        xy, L = trackmap.sample()
        near = np.argmin(np.hypot(xy[:, 0]-trackmap.SF_NEAR[0], xy[:, 1]-trackmap.SF_NEAR[1]))/len(xy)
        self.assertAlmostEqual(trackmap.sf_frac(xy), near, delta=0.002)
        self.assertGreater(L, 100)

    def test_heading_is_one_turn(self):
        xy, _ = trackmap.sample()
        h = trackmap.heading_from(xy, trackmap.sf_frac(xy), 1)
        self.assertAlmostEqual(abs(h[-1]), 2*np.pi, delta=0.2)


def fnv(b):
    h = 0x811c9dc5
    for x in b: h = ((h ^ x) * 0x01000193) & 0xffffffff
    return h


class Profile(unittest.TestCase):
    def test_committed_profile_is_valid(self):
        p = json.loads((ROOT / 'kart_profile' / 'speed_profile.json').read_text())['profile']
        self.assertEqual(len(p), 101); self.assertEqual(p[0], 0); self.assertEqual(p[-1], 1)
        self.assertTrue(all(b >= a for a, b in zip(p, p[1:])))

    def test_finish_profile(self):
        p = kp.finish_profile(np.linspace(0, 1, 200)**1.3)
        self.assertEqual(len(p), kp.NOUT); self.assertAlmostEqual(p[0], 0); self.assertAlmostEqual(p[-1], 1)
        self.assertTrue(np.all(np.diff(p) >= 0))

    def test_dtw_recovers_warp(self):
        g = np.linspace(0, 1, 120)
        warp = g + 0.08*np.sin(2*np.pi*g)                  # distance fraction vs time fraction
        ref = np.cumsum(np.abs(np.sin(6*g)) + 0.2); ref = ref/ref[-1]*2*np.pi   # heading by distance
        seen = np.interp(warp, g, ref)                       # heading by time
        est, cost = kp.dtw(seen, ref)
        self.assertLess(np.abs(est - warp).mean(), 0.02); self.assertLess(cost, 0.1)

    def test_loo_profile_beats_constant(self):
        rng = np.random.default_rng(0); g = np.linspace(0, 1, 101)
        base = g + 0.06*np.sin(2*np.pi*g)
        S = [base + rng.normal(0, 0.004, len(g)) for _ in range(5)]
        cs, pr = kp.loo_errors(S, 250)
        self.assertLess(np.mean([q[0] for q in pr]), np.mean([c[0] for c in cs]) / 3)

    def test_merge(self):
        g = np.linspace(0, 1, 101); th = trackmap.track_hash()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            a = {'source': 'a', 'profile': list(g), 'laps': [list(g**1.1), list(g**1.2)], 'track': {'hash': th}}
            b = {'source': 'b', 'profile': list(g**0.9)}              # older format: profile only
            (d/'a.json').write_text(json.dumps(a)); (d/'b.json').write_text(json.dumps(b))
            kp.main(['--merge', str(d/'a.json'), str(d/'b.json'), '--out', str(d/'m.json')])
            m = json.loads((d/'m.json').read_text())
        self.assertEqual(len(m['laps']), 3); self.assertEqual(m['track']['hash'], th)
        self.assertIn('merged, 3 laps', m['source']); self.assertEqual(m['profile'][-1], 1)

    def test_template_roundtrip_and_lap_finding(self):
        rng = np.random.default_rng(1)
        lap, J, D = 230, 20, 30*96                          # 23 s laps at 10 fps
        A, B = rng.normal(size=(J, D)), rng.normal(size=(J, D))
        k = (np.arange(lap*4) + 50) % lap; ph = 2*np.pi*np.outer(k, np.arange(1, J+1))/lap
        V = np.cos(ph) @ A + np.sin(ph) @ B + rng.normal(0, 0.5, (len(k), D))   # view changes smoothly round the lap
        V -= V.mean(1, keepdims=True); V /= np.linalg.norm(V, axis=1, keepdims=True)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'g.npz'; ref0, offs0 = kp.gantry_ref(V, 18.0); kp.save_template(p, ref0, offs0); ref, offs = kp.load_template(p)
        self.assertEqual(list(offs), list(kp.SEQ))
        passes, _ = kp.find_laps(V, ref, offs)
        self.assertEqual(len(passes), 4)
        self.assertTrue(np.allclose(np.diff(passes), lap/kp.FPS, atol=0.3))


class PageSync(unittest.TestCase):
    def test_page_fallback_matches_json(self):
        r = subprocess.run([sys.executable, str(ROOT/'tools'/'sync_defaults.py'), '--check'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)


class Recorder(unittest.TestCase):
    def snap(self, status, n):
        return {'data': {'data': {'activitys': [{'activity': {'id': 9, 'heatname': 'Dropin 1 ', 'status': status,
                'participants': [{'p': {'id': i}} for i in range(n)]}}]}},
                'laps': {'laps': {'activitys': [{'activity': {'id': 9, 'participants': [{'p': {'id': 0, 'laps': [[1, 1, 23000]]}}]}}]}}}

    def test_is_running(self):
        self.assertTrue(record.is_running(self.snap('Running', 3)))
        self.assertFalse(record.is_running(self.snap('Stopped', 0)))
        self.assertFalse(record.is_running(self.snap('Finished', 3)))
        self.assertFalse(record.is_running({'data': None}))

    def test_hours(self):
        from datetime import datetime
        self.assertTrue(record.in_hours('10-23', datetime(2026, 1, 1, 12)))
        self.assertFalse(record.in_hours('10-23', datetime(2026, 1, 1, 23)))
        self.assertTrue(record.in_hours('22-2', datetime(2026, 1, 1, 1)))
        self.assertTrue(record.in_hours(None))

    def test_write_and_summary(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'x.jsonl.gz'
            record.write_line(p, {'t': 100.0, **self.snap('Running', 3)})
            record.write_line(p, {'t': 102.5, 'same': True})
            record.write_line(p, {'t': 105.0, **self.snap('Running', 4)})
            self.assertEqual(len(list(record.read_lines(p))), 3)
            s = record.summary(p)[9]
        self.assertEqual((s['heat'], s['snapshots'], s['karts'], s['laps']), ('Dropin 1', 2, 4, 1))
        self.assertEqual((s['first'], s['last']), (100.0, 105.0))

    def test_digest_ignores_time(self):
        a = {'t': 1, **self.snap('Running', 2)}; b = {'t': 2, **self.snap('Running', 2)}
        self.assertEqual(record.digest(a), record.digest(b))


if __name__ == '__main__':
    unittest.main()
