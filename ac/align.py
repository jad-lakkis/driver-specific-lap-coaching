"""Fit the AC -> OCD frame (frame.json) from the game's own track borders.

    python -m rlsetup.assetto inspect --include-track > track_inspect.json     # in the game, at Monza
    python -m ac.align track_inspect.json --bundle BUNDLE --out ALIGN_DIR

Method (the same as RL-SetupOptimization-Agent scripts/ac_track_compare.py, whose helpers are copied here):
 1. AC border midpoint ((left+right)/2 of get_track_info, rows (AC Z, AC X) = the planar frame of the telemetry) and the bundle course's
    border midpoint are resampled every --step m.
 2. A rigid fit (rotation + translation, no scale, no mirror) of AC onto OCD by point-to-polyline ICP from a grid of start rotations.
 3. Diagnostics: the same fit mirrored and with a free scale (a better mirror fit = a handedness error; scale = a length mismatch),
    driving direction, lateral RMS / p95 / max, width (AC vs OCD course), curvature correlation, AC fast_lane vs the driver's reference line.

frame.json is written only when every gate passes (direction, mirror, scale, RMS); otherwise report.json says which gate failed and the run
stops: do not loosen a gate. Nothing is fitted to lap times; the frame depends on the track geometry only.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from .frame import Frame

GATES = {'centerline_rms_m': 2.0, 'lateral_p95_m': 4.0, 'scale_abs_dev': 0.01, 'mirror_margin': 1.5}


def open_loop(xy):
    xy = np.asarray(xy, float)
    return xy[:-1] if np.linalg.norm(xy[0] - xy[-1]) < 1e-6 else xy


def resample(xy, step):
    xy = open_loop(xy)
    closed = np.vstack([xy, xy[:1]])
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    n = max(16, int(round(s[-1] / step)))
    t = np.linspace(0., s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])]), float(s[-1])


def curvature(xy, smooth_m, step):
    d = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    psi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    ds = np.linalg.norm(d, axis=1)
    dpsi = (np.roll(psi, -1) - np.roll(psi, 1) + np.pi) % (2 * np.pi) - np.pi
    w = max(1, int(round(smooth_m / step)))
    k = dpsi / ds
    return np.convolve(np.r_[k[-w:], k, k[:w]], np.ones(2 * w + 1) / (2 * w + 1), mode='valid')


class Polyline:
    """Closed polyline with exact point-to-segment projection (nearest point, station, signed lateral (+ = left))."""
    def __init__(self, xy):
        self.a = open_loop(xy)
        self.d = np.roll(self.a, -1, axis=0) - self.a
        self.l2 = (self.d ** 2).sum(1)
        self.s0 = np.r_[0., np.cumsum(np.sqrt(self.l2))[:-1]]
        self.length = float(np.sqrt(self.l2).sum())

    def project(self, p, chunk=512):
        oq, os_, oe = [], [], []
        for k in range(0, len(p), chunk):
            q = p[k:k + chunk, None, :]
            t = np.clip(((q - self.a) * self.d).sum(-1) / self.l2, 0, 1)
            c = self.a + t[..., None] * self.d
            dist2 = ((q - c) ** 2).sum(-1)
            i = dist2.argmin(1)
            r = np.arange(len(i))
            cross = self.d[i, 0] * (q[r, 0, 1] - self.a[i, 1]) - self.d[i, 1] * (q[r, 0, 0] - self.a[i, 0])
            oq.append(c[r, i])
            os_.append(self.s0[i] + t[r, i] * np.sqrt(self.l2[i]))
            oe.append(np.sign(cross) * np.sqrt(dist2[r, i]))
        return np.vstack(oq), np.concatenate(os_), np.concatenate(oe)


def fit_rigid(src, dst, scale=False):
    """Least-squares rigid / similarity map src -> dst (Umeyama), proper rotation only."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    u, sig, vt = np.linalg.svd(b.T @ a / len(src))
    sgn = np.diag([1., np.sign(np.linalg.det(u @ vt))])
    rot = u @ sgn @ vt
    c = float((sig * np.diag(sgn)).sum() / ((a ** 2).sum() / len(src))) if scale else 1.
    return rot, c, mu_d - c * rot @ mu_s


def icp(src, target, rot, c, trans, scale=False, iterations=60):
    for _ in range(iterations):
        nearest, _, _ = target.project((c * (rot @ src.T)).T + trans)
        rot, c, trans = fit_rigid(src, nearest, scale)
    _, _, e = target.project((c * (rot @ src.T)).T + trans)
    return rot, c, trans, float(np.sqrt((e ** 2).mean()))


def fit(src, target, scale=False):
    """Coarse search over 24 start rotations (centroids matched), then ICP; the best RMS wins."""
    best, tc = None, target.a.mean(0)
    for ang in np.deg2rad(np.arange(0, 360, 15)):
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        r = icp(src[::4], target, rot, 1., tc - rot @ src.mean(0), False, 25)
        if best is None or r[3] < best[3]:
            best = r
    return icp(src, target, *best[:3], scale=scale)


def read_track_info(path):
    data = Path(path).read_bytes()
    text = data.decode('utf-16') if data[:2] in (b'\xff\xfe', b'\xfe\xff') else data.decode('utf-8-sig')   # PowerShell '>' writes UTF-16
    raw = json.loads(text)
    return raw['queries']['get_track_info']['data'] if 'queries' in raw else raw


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('track_json', help='output of `python -m rlsetup.assetto inspect --include-track` (or a bare get_track_info dict)')
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--step', type=float, default=2.0)
    ap.add_argument('--smooth', type=float, default=10.0)
    a = ap.parse_args(argv)
    from ..paths import configure
    configure()
    from .runtime import Bundle
    course = Bundle(a.bundle).course

    info = read_track_info(a.track_json)
    left, right = np.asarray(info['left_lane'], float), np.asarray(info['right_lane'], float)
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] < 2:
        raise SystemExit('need corresponding Nx2 left/right lanes in get_track_info')
    left, right = left[:, :2], right[:, :2]
    ocd_mid = (open_loop(course.left_xy) + open_loop(course.right_xy)) / 2
    target = Polyline(ocd_mid)
    ocd_width = np.linalg.norm(open_loop(course.left_xy) - open_loop(course.right_xy), axis=1)

    ac_mid, ac_len = resample((left + right) / 2, a.step)
    rot, _, trans, rms = fit(ac_mid, target)
    moved = (rot @ ac_mid.T).T + trans
    _, s_mid, e_mid = target.project(moved)
    same_direction = bool(np.median(np.diff(np.unwrap(s_mid / target.length * 2 * np.pi))) > 0)
    *_, rms_mirror = fit(ac_mid * np.array([1., -1.]), target)
    _, c_scale, _, rms_scale = fit(ac_mid, target, scale=True)

    rows_mid = (rot @ ((left + right) / 2).T).T + trans
    _, s_rows, _ = target.project(rows_mid)
    ac_w = np.linalg.norm(left - right, axis=1)
    ocd_w = np.interp(s_rows, np.r_[target.s0, target.length], np.r_[ocd_width, ocd_width[:1]], period=target.length)
    dw = ac_w - ocd_w

    grid = np.arange(0, target.length, a.step)
    ocd_res, _ = resample(ocd_mid, a.step)
    _, s_o, _ = target.project(ocd_res)

    def on_grid(s, k):
        o = np.argsort(s)
        return np.interp(grid, s[o], k[o], period=target.length)
    corr = float(np.corrcoef(on_grid(s_mid, curvature(ac_mid, a.smooth, a.step)), on_grid(s_o, curvature(ocd_res, a.smooth, a.step)))[0, 1])

    theta = float(math.atan2(rot[1, 0], rot[0, 0]))
    frame = Frame(theta_rad=theta, tx_m=float(trans[0]), ty_m=float(trans[1]))
    report = {
        'inputs': {'track_json': str(a.track_json), 'bundle': str(a.bundle), 'ac_rows': int(len(left)), 'step_m': a.step},
        'frame': frame.to_dict(), 'rotation_deg': math.degrees(theta),
        'alignment': {'same_driving_direction': same_direction, 'centerline_rms_m': rms, 'mirrored_rms_m': float(rms_mirror),
                      'free_scale': float(c_scale), 'free_scale_rms_m': float(rms_scale)},
        'centerline': {'ac_length_m': ac_len, 'ocd_length_m': target.length, 'lateral_rms_m': float(np.sqrt((e_mid ** 2).mean())),
                       'lateral_p95_m': float(np.percentile(abs(e_mid), 95)), 'lateral_max_m': float(abs(e_mid).max()),
                       'lateral_max_at_ocd_station_m': float(s_mid[abs(e_mid).argmax()])},
        'width': {'ac_median_m': float(np.median(ac_w)), 'ocd_median_m': float(np.median(ocd_width)), 'ac_minus_ocd_median_m': float(np.median(dw)),
                  'ac_minus_ocd_p5_m': float(np.percentile(dw, 5)), 'ac_minus_ocd_p95_m': float(np.percentile(dw, 95)),
                  'ac_narrower_by_1m_fraction': float((dw < -1).mean())},
        'curvature_correlation': corr,
    }
    if info.get('fast_lane') is not None:
        fast = open_loop(np.asarray(info['fast_lane'], float)[:, :2])
        _, _, e = Polyline(course.ref_xy).project(frame.to_ocd(fast))
        report['ac_fast_lane_vs_driver_reference'] = {'lateral_rms_m': float(np.sqrt((e ** 2).mean())), 'lateral_p95_m': float(np.percentile(abs(e), 95))}
    al, cl = report['alignment'], report['centerline']
    gates = {'same_driving_direction': al['same_driving_direction'],
             f"centerline_rms_m <= {GATES['centerline_rms_m']}": al['centerline_rms_m'] <= GATES['centerline_rms_m'],
             f"lateral_p95_m <= {GATES['lateral_p95_m']}": cl['lateral_p95_m'] <= GATES['lateral_p95_m'],
             f"|free_scale - 1| <= {GATES['scale_abs_dev']}": abs(al['free_scale'] - 1) <= GATES['scale_abs_dev'],
             f"mirrored_rms >= {GATES['mirror_margin']} x rms": al['mirrored_rms_m'] >= GATES['mirror_margin'] * al['centerline_rms_m']}
    report['gates'] = gates
    report['ok'] = all(gates.values())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'report.json').write_text(json.dumps(report, indent=1, allow_nan=False))
    print(json.dumps(report, indent=1))
    if not report['ok']:
        print(f"ALIGNMENT GATE FAILED: {[k for k, v in gates.items() if not v]}; no frame.json written. Stop and inspect report.json.",
              file=sys.stderr)
        return 2
    frame.save(out / 'frame.json', source='ac.align', track_json=str(a.track_json), centerline_rms_m=rms)
    print(f'frame.json written: theta {math.degrees(theta):.3f} deg, t ({trans[0]:.2f}, {trans[1]:.2f}) m, rms {rms:.3f} m')
    return 0


if __name__ == '__main__':
    sys.exit(main())
