"""Frozen style driver in the Assetto Corsa game: the evaluation of the paper (a standard lap and alternate starts) on the loaded setup.

No learning: the actor is style_rl's portable NumPy forward pass (runtime.Bundle); nothing here imports torch, Stable-Baselines3 or a
learner, and the actor's weight fingerprint is checked before and after every lap and stored in every result.

    python -m ac.runner preflight --host 127.0.0.1
    python -m ac.runner survey --bundle B --frame F --calibration C --heights H.npz --host 127.0.0.1 [--execute]
    python -m ac.runner drive  --bundle B --frame F --calibration C --heights H.npz --teleport-dir T --setup-id NAME --out DIR --host 127.0.0.1 [--execute]

Without --execute nothing connects: the inputs are loaded and checked. The game must run Monza with the SF70H, AC Gym's plugin with
server-side vJoy, the CSP app rl_teleport, the automatic gearbox, and the setup named by --setup-id loaded (the runner cannot read it).

Per start (runtime.LapController replays DrivingEnv's evaluation): the car is teleported onto the driver's line at the start station
with the evaluation start speed, the scripted driver drives settle_s, then the actor drives eval_laps timed laps; lap 2 is the label lap.
Off track = the game's numberOfTyresOut >= 1 (a wheel off, the rule DrivingEnv mirrors); the course's own wheel test is logged beside it.
A telemetry fault (sequence gap, timing) aborts that start; it is retried once and both attempts are kept.
"""
import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from .frame import Frame, wrap

HOLD = np.array([0.0, -1.0, -1.0], np.float32)          # wheel straight, both pedals released (action units)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rlsetup():
    """The AC Gym client of the companion package `rlsetup` (folder named by RLSETUP_DIR, or already on the path)."""
    import os
    root = os.environ.get("RLSETUP_DIR")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from rlsetup.assetto import driving, management
    return driving, management


class Heights:
    """Road height (telemetry world_position_z, the car origin) per 1 m station of the bundle's course, learnt from driving: the teleport
    needs a height and the track data is 2-D (rlsetup.assetto.driving.HeightMap, on this course)."""

    def __init__(self, path, n, digest):
        self.path, self.digest = Path(path), digest
        self.z = np.full(int(n), np.nan)
        if self.path.exists():
            with np.load(self.path, allow_pickle=False) as h:
                if str(h['digest']) != digest:
                    raise ValueError(f'{self.path} belongs to another course/frame')
                self.z = h['z'].astype(float)

    def observe(self, station, ds, e, packet):
        z = packet.get('world_position_z')
        if not isinstance(z, (int, float)) or not math.isfinite(z) or abs(e) > 2.0 or packet.get('numberOfTyresOut', 1) != 0:
            return
        i = int(station / ds) % len(self.z)
        self.z[i] = z if np.isnan(self.z[i]) else 0.9 * self.z[i] + 0.1 * z

    def at(self, station, ds):
        i = int(station / ds) % len(self.z)
        window = self.z[[(i + k) % len(self.z) for k in range(-3, 4)]]
        ok = window[np.isfinite(window)]
        return float(ok.mean()) if len(ok) else None

    def coverage(self):
        return float(np.isfinite(self.z).mean())

    def save(self):
        tmp = self.path.with_name(self.path.name + '.tmp.npz')
        np.savez(tmp, z=self.z, digest=np.array(self.digest))
        tmp.replace(self.path)


def heights_digest(bundle, frame):
    h = hashlib.sha256(bundle.geometry.ref.tobytes())
    h.update(json.dumps(frame.to_dict(), sort_keys=True).encode())
    return h.hexdigest()


def precise_teleporter(driving):
    class PreciseTeleporter(driving.Teleporter):
        """rlsetup's file channel to rl_teleport with full-precision numbers (the app parses them with Lua's tonumber): the 3-decimal speed and
        4-decimal position of the original format move a sensitive lap by up to 0.06 s (alt5 of the Attacker, fake-game test)."""

        def request(self, request_id, xy, height, tangent, speed):
            line = (f'{request_id} {xy[1]:.9f} {height:.9f} {xy[0]:.9f} {tangent[1]:.12f} 0 {tangent[0]:.12f} {speed:.9f}')
            tmp = self.dir / 'request.txt.tmp'
            tmp.write_text(line)
            tmp.replace(self.dir / 'request.txt')
            return line
    return PreciseTeleporter


class OcdGearbox:
    """OCD's automatic shift rule in the game, with the paddles (vJoy buttons 0 / 1 = GEARUP / GEARDN). The game's own automatic gearbox stops
    downshifting under hard braking and leaves the car in 4th at 3000-3700 rpm in the first chicane (driver A); OCD, where the
    drivers learned, always runs the gear its rule asks for. Same rule and numbers as the replica's gearbox (from the
    car's drivetrain.ini [AUTO_SHIFTER] UP 11500 / DOWN 7000 and engine.ini LIMITER 15000): engine speed from the rear-axle wheel speed, one
    shift at most every 0.1 s, up above 11500 rpm, down below 7000 rpm if the lower gear stays under the limiter. A press lasts one decision
    and is followed by at least one decision with the buttons released. Needs the game's AUTO_SHIFTER assist off (preflight checks it)."""
    RATIOS = (2.9688, 2.3943, 2.0411, 1.7155, 1.4800, 1.2800, 1.1400, 1.0400)
    FINAL, UP, DOWN, LIMITER, MIN_INTERVAL_S = 4.42, 11500.0, 7000.0, 15000.0, 0.1

    def __init__(self):
        self.t_shift, self.pressed, self.shifts = -1e9, False, 0

    def rpm(self, p, gear):
        w = 0.5 * (float(p.get('wheel_speed_rl') or 0.0) + float(p.get('wheel_speed_rr') or 0.0))
        return abs(w) * self.RATIOS[gear - 1] * self.FINAL * 60.0 / (2.0 * math.pi)

    def decide(self, p, now=None):
        """'up', 'down' or None for the packet p (the latest telemetry). now: the clock [s] (default the wall clock; car v3 in OCD passes its
        simulation time, so the rule runs the same in both)."""
        if self.pressed:
            self.pressed = False
            return None
        now = time.monotonic() if now is None else float(now)
        if p is None or now - self.t_shift < self.MIN_INTERVAL_S:
            return None
        ag = p.get('actualGear')
        if ag is None:
            return None
        g = int(ag) - 1                                   # actualGear 0 = R, 1 = N, 2 = 1st
        if g < 1:
            out = 'up'
        elif g < len(self.RATIOS) and self.rpm(p, g) > self.UP:
            out = 'up'
        elif g > 1 and self.rpm(p, g) < self.DOWN and self.rpm(p, g - 1) < self.LIMITER:
            out = 'down'
        else:
            return None
        self.t_shift, self.pressed = now, True
        self.shifts += 1
        return out


def make_session_class(driving):
    class StyleSession(driving.Session):
        """rlsetup's AC Gym session (fresh contiguous telemetry, release on close) with the style driver's controls: steering +-1 =
        +-steer_lock_rad road-wheel angle through the measured steering map, pedal = clip((a + 0.5) / (pedal_full_at + 0.5), 0, 1)."""

        def __init__(self, config, steering, cfg):
            super().__init__(config, steering, cfg.steer_lock_rad)
            self.cfg, self.saturated, self.sent = cfg, 0, 0
            self.gearbox = None                       # an OcdGearbox: shift with the paddles by OCD's rule (the game's automatic gearbox off)

        def command(self, action):
            from style_rl.drive.config import pedal_from_action
            a = np.asarray(action, float)
            if a.shape != (3,) or not np.isfinite(a).all():
                raise ValueError('finite action[3] required')
            angle = float(self.cfg.steer_lock_rad * np.clip(a[0], -1.0, 1.0))
            lo, hi = self.steering.angles[0], self.steering.angles[-1]
            if not lo <= angle <= hi:
                self.saturated += 1
            thr, brk = pedal_from_action(a[1], self.cfg), pedal_from_action(a[2], self.cfg)
            return dict(steer=self.steering.command(angle, saturation='clip'), acc=float(2 * thr - 1), brake=float(2 * brk - 1),
                        server_steps=int(self.last['steps']), enable_gear_shift=False, shift_up=False, shift_down=False)

        def send(self, action):
            if self.last is None or time.monotonic() - self.received > self.config.max_dt:
                raise ValueError('cannot control stale telemetry')
            cmd = self.command(action)
            if self.gearbox is not None:
                shift = self.gearbox.decide(self.last)
                if shift:
                    cmd.update(enable_gear_shift=True, shift_up=shift == 'up', shift_down=shift == 'down')
            self.sock.send(json.dumps(cmd, allow_nan=False).encode())
            self.sent += 1
            return cmd
    return StyleSession


def preflight(host, port=2347, expect_car='ks_ferrari_sf70h', expect_track='monza', timeout_s=5.0, gearbox='ac'):
    """Read-only checks of the running game (AC Gym management server). Returns (ok, report)."""
    _, management = _rlsetup()
    client = management.ManagementClient(management.ConnectionConfig(host, port=port, timeout_s=timeout_s))
    config, static = client.query('get_config'), client.query('get_static_info')
    checks = {
        'car': (static.get('CarName') == expect_car, static.get('CarName')),
        'track': (expect_track in str(static.get('TrackName', '')).lower(), f"{static.get('TrackName')} / {static.get('TrackConfiguration')}"),
        'ego_sampling_25hz': (config.get('ego_sampling_freq') == 25, config.get('ego_sampling_freq')),
        'vjoy_by_server': (config.get('vjoy_executed_by_server') is True, config.get('vjoy_executed_by_server')),
        'auto_shifter': ((static.get('autoShifterOn') in (True, 1)) == (gearbox == 'ac'), static.get('autoShifterOn')),   # --gearbox ocd: the assist must be off
    }
    report = {'checks': {k: {'ok': bool(v[0]), 'value': v[1]} for k, v in checks.items()}, 'penaltiesEnabled': static.get('penaltiesEnabled'),
              'config': config, 'static': static}
    return all(v[0] for v in checks.values()), report


class Inputs:
    def __init__(self, a, need_teleport=True):
        from .runtime import Bundle
        driving, _ = _rlsetup()
        self.driving = driving
        self.bundle = Bundle(a.bundle)
        self.frame = Frame.load(a.frame)
        self.frame_json = json.loads(Path(a.frame).read_text())
        cal = json.loads(Path(a.calibration).read_text())
        self.steering = driving.SteeringMap(cal)
        self.calibration_sha256 = _sha(a.calibration)
        self.heights = Heights(a.heights, self.bundle.course.N, heights_digest(self.bundle, self.frame))
        self.teleport = precise_teleporter(driving)(a.teleport_dir) if need_teleport else None
        self.cfg = self.bundle.cfg
        lim = float(self.cfg.steer_lock_rad)
        self.steer_domain = (float(self.steering.angles[0]), float(self.steering.angles[-1]))
        self.warnings = []
        if self.steer_domain[0] > -lim or self.steer_domain[1] < lim:
            self.warnings.append(f'steering calibration covers {self.steer_domain} rad, the driver commands up to +-{lim:.3f} rad: larger requests are clipped and counted')

    def collect_config(self, a, max_steps=100000):
        return self.driving.CollectConfig(a.host, max_steps=max_steps, steering_saturation='clip', max_wall_s=a.max_wall_s, port=a.port,
                                          management_port=a.management_port, setup_id=a.setup_id, max_dt=a.max_dt)


def _ocd(inp, p):
    po = inp.frame.packet_to_ocd(p)
    return po, int(p.get('numberOfTyresOut', 0)) >= 1


def survey(a):
    """One lap behind the scripted driver at --fraction of the QSS speed (no teleport): learns the road heights the teleport needs."""
    inp = Inputs(a, need_teleport=False)
    if not a.execute:
        print(json.dumps({'checked': True, 'heights_coverage': inp.heights.coverage(), 'warnings': inp.warnings}, indent=1))
        return
    b, c = inp.bundle, inp.bundle.course
    demo = b.demo()
    from .frame import state_of_packet
    Session = make_session_class(inp.driving)
    cfg = inp.collect_config(a)
    deadline = time.monotonic() + a.max_wall_s
    dist, prev, steps = 0.0, None, 0
    out_f = None
    if getattr(a, 'packets_out', None):                  # car v3 (request 005): every packet with EXTRA_KEYS, for the road model
        Path(a.packets_out).parent.mkdir(parents=True, exist_ok=True)
        out_f = gzip.open(a.packets_out, 'wt')
    base_keys = ('steps', 'timestamp_ac', 'world_position_x', 'world_position_y', 'world_position_z', 'yaw', 'speed', 'velocity_x',
                 'velocity_z', 'numberOfTyresOut', 'actualGear', 'tyre_slip_ratio_rl', 'tyre_slip_ratio_rr')
    with Session(cfg, inp.steering, b.cfg) as s:
        p = s.receive(deadline)
        if 'actualGear' in p and p['actualGear'] < 2:
            raise SystemExit('the car is not in a forward gear: select one (automatic gearbox) and stand on the track facing forward')
        while dist < c.L + 50.0:
            po, off = _ocd(inp, p)
            st = state_of_packet(po)
            q = c.match_centre(st['x'], st['y'])
            sm, e, _ = c.match_ref(st['x'], st['y'])
            if off:
                raise SystemExit(f'off track at {q["progress_m"]:.0f} m during the survey; heights so far saved')
            if prev is not None:
                dist += (q['progress_m'] - prev + c.L / 2) % c.L - c.L / 2
            prev = q['progress_m']
            inp.heights.observe(sm, c.ds, e, p)
            if out_f is not None:
                out_f.write(json.dumps(dict({k: p.get(k) for k in base_keys + EXTRA_KEYS}, station_m=q['progress_m'], e_ref_m=e),
                                       default=float) + '\n')
            s.send(demo.act(st, q['progress_m'], demo.lap_target(q['progress_m'], a.fraction, st['speed'])))
            p = s.receive(deadline)
            steps += 1
            if steps % 250 == 0:
                inp.heights.save()
    inp.heights.save()
    if out_f is not None:
        out_f.close()
    print(json.dumps({'decisions': steps, 'distance_m': dist, 'heights_coverage': inp.heights.coverage()}, indent=1))


# drive --extra-keys (car v3, request 003): the tyre and chassis channels logged with every packet besides the usual ones
EXTRA_KEYS = ('tyre_slip_ratio_fl', 'tyre_slip_ratio_fr', 'SlipAngle_fl', 'SlipAngle_fr', 'SlipAngle_rl', 'SlipAngle_rr', 'CamberRad', 'NdSlip',
              'tyres_load', 'dynamic_pressure', 'tyre_loaded_radius', 'wheel_speed_fl', 'wheel_speed_fr', 'wheel_speed_rl', 'wheel_speed_rr',
              'steerAngle', 'local_velocity_x', 'local_velocity_y', 'local_velocity_z', 'angular_velocity_x', 'angular_velocity_y',
              'angular_velocity_z', 'cgHeight', 'pitch', 'roll', 'SuspensionTravel', 'accelX', 'accelY', 'RPM',
              'ride_height_front', 'ride_height_rear')        # request 004: AC Gym's one-line addition (shared memory rideHeight[2])


def drive_one(inp, s, start_s, deadline, raw, tag, lift_m=0.0, arrive_m=3.0, ack_s=3.0, extra_keys=False):
    """Teleport to the start, then the evaluation episode. Returns the LapController (its .result is set)."""
    from .runtime import LapController
    b, c = inp.bundle, inp.bundle.course
    if b.check_weights() != b.weights_sha256:
        raise RuntimeError('actor weights changed')
    ctrl = LapController(b, start_s)
    target = inp.frame.to_ac(c.ref_point(ctrl.s0))
    h = inp.frame.heading_to_ac(float(c.ref_heading_at(ctrl.s0)))
    z = inp.heights.at(ctrl.s0, c.ds)
    if z is None:
        raise RuntimeError(f'no road height known at station {ctrl.s0:.0f} m: run the survey first')
    s.last = None                     # a new telemetry sequence per start: the pause between starts (file writing) is not a timing fault
    rid = f'{tag}-{int(time.time() * 1000)}'
    line = inp.teleport.request(rid, target, z + lift_m, (math.cos(h), math.sin(h)), ctrl.v0)
    raw.append({'event': 'teleport', 'request': line, 'start_s': ctrl.s0, 'start_speed_mps': ctrl.v0})
    t_req = time.monotonic()
    t_ack = t_req + ack_s
    p = s.receive(deadline)
    acked = False
    while True:                       # hold (wheel straight, pedals released) until the app acknowledged and a packet shows the car there;
        if not acked:                 # that packet is the first settle decision (DrivingEnv: placement, then the scripted driver at once)
            ack = inp.teleport.ack(rid)
            if ack is not None:
                if not ack[0]:
                    raise RuntimeError(f'teleport refused: {ack[1]}')
                acked = True
        # arrived: within arrive_m of the target plus the distance the car can have driven since the request (at speed the car is
        # already past the target when the ack is read a few packets late)
        if acked and math.dist((p['world_position_x'], p['world_position_y']), target) <= arrive_m + ctrl.v0 * (time.monotonic() - t_req):
            break
        if time.monotonic() > t_ack + (1.0 if acked else 0.0):
            raise RuntimeError('the car did not arrive at the teleport target' if acked else 'no teleport acknowledgement (is the rl_teleport app open?)')
        s.send(HOLD)
        s.last = None                 # the game may stall while it moves the car: no timing / sequence checks until the car has arrived
        p = s.receive(deadline)
    while True:                       # from the arrival packet on, telemetry must be contiguous and on time (Session.receive)
        po, off = _ocd(inp, p)
        raw.append({k: p.get(k) for k in ('steps', 'timestamp_ac', 'world_position_x', 'world_position_y', 'world_position_z', 'yaw', 'speed',
                                          'velocity_x', 'velocity_z', 'numberOfTyresOut', 'actualGear', 'tyre_slip_ratio_rl', 'tyre_slip_ratio_rr')})
        if extra_keys:
            raw[-1].update({k: p.get(k) for k in EXTRA_KEYS})
        if ctrl.phase == 'drive' and ctrl.trace['station_m']:
            inp.heights.observe(ctrl.trace['station_m'][-1], c.ds, ctrl.trace['e'][-1], p)
        cmd = ctrl.feed(po, off)
        if cmd is None:
            break
        raw[-1]['command'] = s.send(cmd)
        p = s.receive(deadline)
    if b.check_weights() != b.weights_sha256:
        raise RuntimeError('actor weights changed')
    return ctrl


def drive(a):
    from style_rl.drive.evaluate import varied_starts
    from . import score
    inp = Inputs(a)
    b = inp.bundle
    out = Path(a.out)
    n = int(b.info.get('n_starts', 8)) if a.starts is None else a.starts
    stations = varied_starts(float(b.course.L), n)
    ident = {'driver': b.info['meta'].get('driver'), 'bundle': str(Path(a.bundle).resolve()), 'actor_weights_sha256': b.weights_sha256,
             'bundle_label_job': b.info.get('label_job'), 'setup_id': a.setup_id, 'frame': inp.frame.to_dict(), 'frame_report': {k: v for k, v in inp.frame_json.items() if k != 'frame'},
             'calibration_sha256': inp.calibration_sha256, 'steer_domain_rad': inp.steer_domain, 'heights_coverage': inp.heights.coverage(),
             'n_starts': n, 'stations_m': stations, 'warnings': inp.warnings, 'no_learning': 'portable NumPy actor, weights fingerprint checked before/after each lap',
             'gearbox': a.gearbox, 'alt_indices': a.alt_indices,
             'stop_ref': a.stop_ref, 'stop_after': a.stop_after, 'style_centres': a.style_centres, 'style_own': a.style_own}
    if not a.execute:
        missing = [round(s0, 1) for s0 in [b.start(None)[0], *stations] if inp.heights.at(s0, b.course.ds) is None]
        print(json.dumps({**ident, 'checked': True, 'starts_without_height': missing}, indent=1, default=float))
        return
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty: use a new folder per (driver, setup)')
    out.mkdir(parents=True, exist_ok=True)
    ok, pre = preflight(a.host, a.management_port, gearbox=a.gearbox, expect_track=b.info['course']['name'])
    ident['preflight'] = pre['checks']
    if not ok:
        raise SystemExit('preflight failed: ' + json.dumps(pre['checks']))
    # --calibration-setup-id: the steering map of another setup (the seven measured maps differ by at most 0.0023 command units over
    # +-0.3 rad, 6 Dec 2026), so in-game tuning can drive many setups with one map; recorded in run.json
    ident['calibration_setup_id'] = a.calibration_setup_id or a.setup_id
    inp.steering.verify(pre['static'], pre['config'], a.calibration_setup_id or a.setup_id)
    (out / 'run.json').write_text(json.dumps(ident, indent=1, default=float))
    Session = make_session_class(inp.driving)
    cfg = inp.collect_config(a)
    keep = range(n) if a.alt_indices is None else a.alt_indices     # --alt-indices: a subset of the label rule's alternate starts (tuning)
    plan = [('standard', None)] + [(f'alt{i}', stations[i]) for i in keep]
    done = {}
    ref = json.loads(Path(a.stop_ref).read_text()) if a.stop_ref else None   # in-game tuning: {tag: max lap-2 s (OCD lap + margin) or null}
    good, tried = [], []
    style = None
    if ref is not None and a.style_centres:                                   # style judged against the drivers' AC centres (default setup)
        from style_rl.drive.zone import KEYS
        sc = json.loads(Path(a.style_centres).read_text())
        assert sc['keys'] == list(KEYS), 'style centres keys differ'
        spec = b.zone_env().unwrapped.zone.spec
        style = {'own': a.style_own, 'eps': float(sc['eps']), 'mask': spec.mask, 'spread': spec.spread,
                 'centres': {k: np.asarray(v, float) for k, v in sc['centres'].items()}}
        if a.style_own not in style['centres']:
            raise SystemExit(f'--style-own {a.style_own} not in {list(style["centres"])}')
    with Session(cfg, inp.steering, b.cfg) as s:
        if a.gearbox == 'ocd':
            s.gearbox = OcdGearbox()
        for tag, st in plan:
            for attempt in (1, 2):
                raw = []
                deadline = time.monotonic() + a.max_wall_s
                try:
                    ctrl = drive_one(inp, s, st, deadline, raw, tag, lift_m=a.lift_m, extra_keys=a.extra_keys)
                    err = None
                except (ValueError, TimeoutError, RuntimeError, OSError) as exc:
                    ctrl, err = None, f'{type(exc).__name__}: {exc}'
                    s.last = None                                             # a fault breaks the telemetry contiguity: start the next sequence fresh
                stem = f'{tag}_try{attempt}'
                with gzip.open(out / f'{stem}_packets.jsonl.gz', 'wt') as f:
                    for row in raw:
                        f.write(json.dumps(row, default=float) + '\n')
                rec = {'tag': tag, 'attempt': attempt, 'station_m': st, 'error': err, 'result': ctrl.result if ctrl else None,
                       'steer_saturated': s.saturated, 'actor_weights_sha256': b.check_weights()}
                if ctrl is not None:
                    np.savez_compressed(out / f'{stem}_trace.npz', **{k: np.asarray(v, float) for k, v in ctrl.trace.items()},
                                        policy_actions=np.asarray(ctrl.policy_actions, float))
                (out / f'{stem}.json').write_text(json.dumps(rec, indent=1, default=float))
                r = ctrl.result if ctrl else None
                print(f"[{tag} try {attempt}] " + (f"{r['termination'] or r['truncation']} lap2 {r['lap2_s']}" if r else err), flush=True)
                done[tag] = (st, ctrl, err)
                if err is None or 'teleport' in err or 'height' in err:
                    break                                                     # only telemetry faults are retried
            inp.heights.save()
            if ref is not None:
                time_ok = bool(r and r.get('clean') and r.get('lap2_s') and ref.get(tag) is not None and r['lap2_s'] <= ref[tag])
                sty = None
                if style is not None and r and r.get('clean'):
                    zr = score.zone_of(b, ctrl)
                    x = np.array([zr['numbers'][k] for k in KEYS], float)
                    dist = {k: float(np.mean(np.abs(x - c)[style['mask']] / style['spread'][style['mask']])) for k, c in style['centres'].items()}
                    own = dist[style['own']]
                    sty = {'D_ac': dist, 'ok': own <= style['eps'] and all(own < v for k, v in dist.items() if k != style['own'])}
                tried.append({'tag': tag, 'clean': bool(r and r.get('clean')), 'lap2_s': r.get('lap2_s') if r else None, 'max_s': ref.get(tag),
                              'time_ok': time_ok, 'style': sty})
                if time_ok and (sty is None or sty['ok']):
                    good.append({'tag': tag, 'lap2_s': r['lap2_s'], 'max_s': ref[tag], 'style': sty})
                if len(good) >= a.stop_after:
                    break
    if ref is not None:                                                       # tuning: no label rule, the score is the qualifying starts
        tune = {'stop_ref': a.stop_ref, 'ref': ref, 'stop_after': a.stop_after, 'good': good, 'tried': tried, 'driven': list(done),
                'style_centres': a.style_centres, 'style_own': a.style_own,
                'passed': len(good) >= a.stop_after, 'score_s': float(np.mean([g['lap2_s'] for g in good])) if len(good) >= a.stop_after else None,
                'identity': ident, 'actor_weights_sha256_end': b.check_weights()}
        (out / 'tuning.json').write_text(json.dumps(tune, indent=1, default=float))
        print(f"tuning: passed {tune['passed']} score {tune['score_s']} good {[g['tag'] for g in good]} driven {len(done)}")
        return
    std = done['standard'][1]
    if std is None:
        raise SystemExit(f"standard start failed: {done['standard'][2]}")
    alts = [(i, done[f'alt{i}'][0], done[f'alt{i}'][1], done[f'alt{i}'][2]) for i in keep]
    res = score.label(b, std, alts)
    res.update(identity=ident, actor_weights_sha256_end=b.check_weights())
    (out / 'label.json').write_text(json.dumps(res, indent=1, default=float))
    print(f"label: {res['label_s']}  ({res['reason']})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p0 = sub.add_parser('preflight')
    p0.add_argument('--host', required=True)
    p0.add_argument('--management-port', type=int, default=2347)
    p0.add_argument('--gearbox', choices=('ac', 'ocd'), default='ac')
    p0.add_argument('--track', default='monza', help='expected in the game\'s TrackName (request 006: barcelona)')
    for name in ('survey', 'drive'):
        p = sub.add_parser(name)
        p.add_argument('--bundle', required=True)
        p.add_argument('--frame', required=True, help='align.py output (AC -> OCD frame)')
        p.add_argument('--calibration', required=True, help="rlsetup steering calibration of this setup (validated, full range)")
        p.add_argument('--heights', required=True, help='road heights npz (written by survey, refined by drive)')
        p.add_argument('--host', required=True)
        p.add_argument('--port', type=int, default=2345)
        p.add_argument('--management-port', type=int, default=2347)
        p.add_argument('--setup-id', required=True, help='name of the setup loaded in the game (must match the calibration)')
        p.add_argument('--max-wall-s', type=float, default=600.0, help='per start (two timed laps are about 190 s)')
        p.add_argument('--max-dt', type=float, default=0.08, help="telemetry timing bound, s (rlsetup's AC value 0.08; loosen only for the fake game)")
        p.add_argument('--execute', action='store_true', help='connect and drive (otherwise only check the inputs)')
        if name == 'survey':
            p.add_argument('--fraction', type=float, default=0.4, help='share of the QSS speed for the survey lap')
            p.add_argument('--packets-out', default=None,
                           help='car v3: write every packet (with EXTRA_KEYS, station, offset from the line) to this .jsonl.gz')
        else:
            p.add_argument('--teleport-dir', required=True, help='the rl_teleport CSP app folder (request.txt / ack.txt)')
            p.add_argument('--out', required=True)
            p.add_argument('--starts', type=int, default=None, help='alternate starts (default: the bundle label rule, 8)')
            p.add_argument('--lift-m', type=float, default=0.0, help='added to the surveyed height at the teleport')
            p.add_argument('--stop-ref', default=None,
                           help='in-game tuning: JSON {tag: max lap-2 s}; drive the starts in order and stop once --stop-after starts are clean and '
                                'not slower than their max (no label rule then; result in tuning.json)')
            p.add_argument('--stop-after', type=int, default=2)
            p.add_argument('--style-centres', default=None, help='in-game tuning: JSON of the AC style centres of the drivers; a start counts only in style')
            p.add_argument('--style-own', default=None, help='key of this driver in --style-centres (e.g. real_a)')
            p.add_argument('--alt-indices', type=int, nargs='+', default=None,
                           help="drive only these alternate starts of the --starts set (in-game tuning; the label rule needs all)")
            p.add_argument('--calibration-setup-id', default=None,
                           help='setup id of the steering calibration when it was measured on another setup (recorded in run.json)')
            p.add_argument('--gearbox', choices=('ac', 'ocd'), default='ac',
                           help="ac: the game's automatic gearbox (assist on); ocd: OCD's shift rule with the paddles (assist off; OcdGearbox)")
            p.add_argument('--extra-keys', action='store_true',
                           help='car v3: also log EXTRA_KEYS (slip angles, camber, nd slip, loads, pressures, loaded radii, ride height) per packet')
    a = ap.parse_args(argv)
    if a.cmd == 'preflight':
        ok, rep = preflight(a.host, a.management_port, gearbox=a.gearbox, expect_track=a.track)
        print(json.dumps({'ok': ok, 'checks': rep['checks'], 'penaltiesEnabled': rep['penaltiesEnabled']}, indent=1, default=str))
        sys.exit(0 if ok else 1)
    if a.cmd == 'survey' and not hasattr(a, 'teleport_dir'):
        a.teleport_dir = None
    (survey if a.cmd == 'survey' else drive)(a)


if __name__ == '__main__':
    main()
