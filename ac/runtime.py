"""The frozen driver from a bundle (bundle.py), without OCD, Stable-Baselines3 or torch: what runs next to the game.

Bundle layout (written by bundle.export):
    actor/            style_rl portable actor (actor.npz, manifest.json with the effective body) - a NumPy forward pass, it cannot learn
    driver.json       EnvConfig of the evaluation environment (asdict), driver name, zone profile, sources and hashes
    course.npz        the Course's station-grid arrays (line, edges, centre, QSS speeds, headings) - not recomputed here
    track.csv         the track file the Course and the style zone measure on
    targets/          style12.json, style_zone.json of the driver's target library

LapController replays DrivingEnv's evaluation episode (style_rl/drive/env.py: _sample_start, _start_and_settle, reset, step) one decision
at a time on packets that are already in the OCD frame: settle_s of the scripted driver, hand-over (body reset on the last settle command),
then the actor through the body; eval_laps timed laps by line crossings of the travelled distance; wrong way, stall and time limit as the
environment. Off track: the caller says whether the car is off (the game's tyres-out count in AC, the course test in the fake server).
"""
import dataclasses
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .frame import state_of_packet, wrap

COURSE_ARRAYS = ('ref_xy', 'left_xy', 'right_xy', 'center_xy', 'n_ref', 'v_qss', 'ref_heading')
WEIGHT_KEYS = ('latent_pi.0.weight', 'latent_pi.0.bias', 'latent_pi.2.weight', 'latent_pi.2.bias', 'latent_pi.4.weight', 'latent_pi.4.bias',
               'mu.weight', 'mu.bias', 'log_std.weight', 'log_std.bias')


def weights_sha256(w):
    """The portable manifest's digest of the actor tensors (style_rl.drive.portable.export_actor)."""
    h = hashlib.sha256()
    for k in WEIGHT_KEYS:
        h.update(np.asarray(w[k], np.float32).tobytes())
    return h.hexdigest()


def env_config(d):
    """EnvConfig from asdict(EnvConfig): nested dataclasses rebuilt, lists back to tuples where the default is a tuple."""
    from style_rl.drive.config import EnvConfig

    def build(cls, data):
        kw = {}
        for f in dataclasses.fields(cls):
            if f.name not in data:
                continue
            v = data[f.name]
            default = f.default if f.default is not dataclasses.MISSING else (f.default_factory() if f.default_factory is not dataclasses.MISSING else None)
            if dataclasses.is_dataclass(default):
                v = build(type(default), v)
            elif isinstance(default, tuple) and isinstance(v, list):
                v = tuple(v)
            kw[f.name] = v
        return cls(**kw)
    return build(EnvConfig, d)


def course_from_arrays(arrays, track_csv, meta):
    """A style_rl Course whose arrays are the bundle's (bit for bit) and whose matching uses the bundled track file."""
    from scipy.spatial import cKDTree
    from style_rl.drive.course import Course, GridTrack
    c = object.__new__(Course)
    c.track = GridTrack(track_csv)
    c.track_csv = str(track_csv)
    c.name, c.L, c.N, c.ds = meta['name'], float(meta['L']), int(meta['N']), float(meta['ds'])
    c.qss_lap_time_s = float(meta['qss_lap_time_s'])
    for k in COURSE_ARRAYS:
        setattr(c, k, np.array(arrays[k]))
    c._pts = np.stack([c.ref_xy, c.left_xy, c.right_xy], axis=1)
    c._seg = np.roll(c.ref_xy, -1, 0) - c.ref_xy
    c._ref_tree = cKDTree(c.ref_xy)
    c.corners = c.track.find_corners()
    return c


class Bundle:
    def __init__(self, path):
        from style_rl.drive.ac_obs import ACGeometry
        from style_rl.drive.portable import PortableActor
        self.path = Path(path)
        self.info = json.loads((self.path / 'driver.json').read_text())
        self.cfg = env_config(self.info['env_config'])
        with np.load(self.path / 'course.npz', allow_pickle=False) as z:
            arrays = {k: z[k] for k in COURSE_ARRAYS}
        self.course = course_from_arrays(arrays, self.path / 'track.csv', self.info['course'])
        self.actor = PortableActor(self.path / 'actor')
        self.weights_sha256 = self.info['actor_weights_sha256']
        self.check_weights()
        if self.actor.manifest.get('body') is None:
            raise ValueError('bundle actor has no body: export it with the evaluation environment body')
        self.geometry = ACGeometry.from_course(self.course)
        self._warm_up()

    def _warm_up(self):
        """First calls build lazy search structures (100+ ms); do them now, not inside the first 40 ms decision of a lap."""
        c, cfg = self.course, self.cfg
        x, y = c.ref_point(10.0)
        c.match_centre(float(x), float(y))
        c.match_ref(float(x), float(y))
        c.wheels_inside(float(x), float(y), float(c.ref_heading_at(10.0)), cfg.wheel_half_base_m, cfg.wheel_half_track_m, 0.0)
        self.geometry.project((float(x), float(y)))
        self.demo().act({'x': float(x), 'y': float(y), 'yaw': float(c.ref_heading_at(10.0)), 'speed': 20.0}, 10.0, 20.0)

    def check_weights(self):
        """Raises if the actor tensors are not the exported ones (they are read-only arrays; nothing here updates them)."""
        got = weights_sha256(self.actor.w)
        if got != self.weights_sha256 or got != self.actor.manifest['weights']['sha256']:
            raise RuntimeError(f'actor weights changed: {got} != {self.weights_sha256}')
        return got

    def body(self):
        return self.actor.body()

    def demo(self):
        from style_rl.drive.demo import DemoDriver
        return DemoDriver(self.course, self.cfg)

    def start(self, start_s=None):
        """(station, speed) of an evaluation start as DrivingEnv._sample_start: the standard start eval_run_in_m before the line, or start_s."""
        c, cfg = self.course, self.cfg
        s0 = float((-cfg.eval_run_in_m) % c.L if start_s is None else float(start_s) % c.L)
        f = cfg.eval_speed_fraction
        window = f * float(c.qss_speed(s0)) * cfg.settle_s + cfg.settle_window_margin_m
        return s0, f * c.qss_min_speed(s0, window)

    def zone_env(self):
        """The object style_rl.drive.evaluate.zone_report reads (env.unwrapped.zone / course / cfg)."""
        from style_rl.drive.zone import RunningZone, ZoneSpec
        cfg = self.cfg
        spec = ZoneSpec(cfg.reward.zone_target, targets_dir=self.path / 'targets', keys=cfg.reward.zone_keys)
        zone = RunningZone(spec, self.course.track_csv, cfg.wheelbase_m, cfg.steer_lock_rad, brake_grip=tuple(cfg.brake_grip) or None)
        u = SimpleNamespace(zone=zone, course=self.course, cfg=cfg)
        return SimpleNamespace(unwrapped=u)


class LapController:
    """One evaluation episode on a stream of OCD-frame packets: feed() once per decision, it returns the command (3 action numbers, after the
    body) to apply until the next packet, or None when the episode has ended (see .result)."""

    def __init__(self, bundle, start_s=None, start_speed=None):
        from style_rl.drive.ac_obs import ACObservation
        from style_rl.drive.config import pedal_from_action
        self.b, cfg = bundle, bundle.cfg
        self.s0, v0 = bundle.start(start_s)
        self.v0 = float(start_speed) if start_speed is not None else v0
        self.obs = ACObservation(bundle.geometry, 0.0, cfg.obs)
        self.demo = bundle.demo()
        self.demo.reset()
        self.body = bundle.body()
        self.n_settle = cfg.decisions(cfg.settle_s)
        self.pedal = lambda a: pedal_from_action(a, cfg)
        self.k_settle = 0
        self.last_action = np.array([0.0, -1.0, -1.0], np.float32)          # nothing pressed (DrivingEnv._start_and_settle)
        self.phase = 'settle'
        self.prev_rate = None
        self.trace = {k: [] for k in ('station_m', 'x', 'y', 'speed', 'e', 'steer', 'throttle', 'brake', 'time_s', 'yaw_rate', 'tyres_out',
                                      'course_inside', 'packet_step')}
        self.result = None
        self.policy_actions = []
        self.obs_log = []

    # --- per decision -------------------------------------------------------------------------------
    def _geometry(self, st):
        c = self.b.course
        q = c.match_centre(st['x'], st['y'])
        s_ref, e, h = c.match_ref(st['x'], st['y'])
        return q, float(q['progress_m']), e, wrap(st['yaw'] - h)

    def feed(self, packet, off_track):
        """packet: telemetry already in the OCD frame (frame.Frame.packet_to_ocd). off_track: True if the car is off the track now
        (AC: numberOfTyresOut >= 1, the game's own rule; the environment's rule is a wheel outside the edges, wheels_inside)."""
        if self.phase == 'done':
            return None
        st = state_of_packet(packet)
        if self.phase == 'settle':
            return self._settle(packet, st, off_track)
        return self._drive(packet, st, off_track)

    def _settle(self, packet, st, off_track):
        q, s, e, herr = self._geometry(st)
        if off_track:
            return self._end('settle_off_track', None)
        if self.k_settle == self.n_settle:                     # hand-over: the state after the last settle decision
            if self.body is not None:
                self.body.reset(self.last_action)
            L = self.b.course.L
            self.s = s
            self.dist, self.t, self.stall_s = 0.0, 0.0, 0.0
            self.t_stamp = st['time_s']
            d_line = float((L - s) % L)
            self.lines = [d_line + k * L for k in range(self.b.cfg.eval_laps + 1)]
            self.crossings = [0.0] if d_line == 0.0 else []
            self.phase = 'drive'
            return self._act(packet, st)
        self.obs.build(packet, self.last_action)               # history, as DrivingEnv._push(self._ego()) during the settle
        action = self.demo.act(st, s, self.v0)
        self.last_action = action
        self.k_settle += 1
        return action.copy()                                   # the settle commands go to the car without the body (DrivingEnv._start_and_settle)

    def _act(self, packet, st):
        o = self.obs.build(packet, self.last_action)
        if o is None:
            raise RuntimeError('observation not ready at the hand-over (too few telemetry samples)')
        a = self.b.actor.predict(o, deterministic=True)
        self.policy_actions.append(a)
        self.obs_log.append(o)
        ex = self.body.step(a, speed=st['speed'] if self.body.brake_grip else None) if self.body is not None else a
        self.last_action = np.asarray(ex, np.float32)
        self._obs_last = o
        return self.last_action.copy()

    def _drive(self, packet, st, off_track):
        cfg, L = self.b.cfg, self.b.course.L
        prev_s, d0, t0 = self.s, self.dist, self.t
        q, s, e, herr = self._geometry(st)
        self.s = s
        ds = (s - prev_s + L / 2) % L - L / 2
        self.dist += ds
        dt = st['time_s'] - self.t_stamp
        self.t_stamp = st['time_s']
        self.t += dt
        rate = None
        if self.trace['time_s']:
            rate = wrap(st['yaw'] - self._prev_yaw) / max(dt, 1e-9)
        self._prev_yaw = st['yaw']
        cmd = self.last_action                                  # the command that was applied during this decision
        for k, v in (('station_m', s), ('x', st['x']), ('y', st['y']), ('speed', st['speed']), ('e', e), ('steer', float(cmd[0])),
                     ('throttle', self.pedal(cmd[1])), ('brake', self.pedal(cmd[2])), ('time_s', self.t), ('yaw_rate', rate if rate is not None else 0.0),
                     ('tyres_out', packet.get('numberOfTyresOut')), ('course_inside', bool(self.b.course.wheels_inside(st['x'], st['y'], st['yaw'],
                      cfg.wheel_half_base_m, cfg.wheel_half_track_m, 0.0))), ('packet_step', packet.get('steps'))):
            self.trace[k].append(v)
        cause = trunc = None
        if off_track:
            cause = 'off_track'
        else:
            self.stall_s = self.stall_s + dt if st['speed'] < cfg.stall_speed_mps else 0.0
            if self.stall_s > cfg.stall_time_s:
                trunc = 'stall'
            elif abs(herr) > cfg.wrong_way_rad:
                cause = 'wrong_way'
        j = len(self.crossings)
        if cause is None and j < len(self.lines) and d0 < self.lines[j] <= self.dist:
            phi = (self.lines[j] - d0) / max(self.dist - d0, 1e-12)
            self.crossings.append(float(t0 + phi * (self.t - t0)))
        if cause is None and trunc is None and len(self.crossings) == len(self.lines):
            return self._end('lap_complete', None)
        if cause is not None:
            return self._end(cause, None)
        if trunc is None and self.t >= cfg.eval_max_s - 1e-9:
            trunc = 'time_limit'
        if trunc is not None:
            return self._end(None, trunc)
        return self._act(packet, st)

    def _end(self, termination, truncation):
        self.phase = 'done'
        c = getattr(self, 'crossings', [])
        laps = [c[i + 1] - c[i] for i in range(len(c) - 1)]
        clean = termination == 'lap_complete' and len(laps) == self.b.cfg.eval_laps
        self.result = {'clean': clean, 'termination': termination, 'truncation': truncation, 'lap_times_s': laps,
                       'lap2_s': laps[1] if len(laps) >= 2 else None, 'crossings_s': list(c), 'start_s': self.s0, 'start_speed_mps': self.v0,
                       'decisions': len(self.trace['time_s'])}
        return None

    def report(self):
        """A style_rl.drive.evaluate.LapReport of this episode (for zone_report)."""
        from style_rl.drive.evaluate import LapReport
        r = self.result
        tr = {k: np.asarray(v) for k, v in self.trace.items() if k in ('station_m', 'x', 'y', 'speed', 'e', 'steer', 'throttle', 'brake', 'time_s', 'yaw_rate')}
        return LapReport(r['clean'], r['lap_times_s'], str(r['termination']), str(r['truncation']), r['decisions'], tr, r['crossings_s'])
