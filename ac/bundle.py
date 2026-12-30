"""Driver bundle export and the AC contract lap, inside the trainer's evaluation (call install(out) before style_rl.drive.train runs the evaluation of a policy).

At the job's evaluation (step 1: the frozen driver, before any update), before the normal evaluation runs:
 1. export: the actor (portable), the evaluation environment's body as it is at this evaluation (the feet the gate set), its EnvConfig,
    its Course arrays, the track file and the target library -> the output folder/
 2. load that folder back with runtime.Bundle (the game machine's code path) and check the rebuilt Course equals the original
 3. the contract lap: OCD's own standard flying lap (evaluate.flying_lap, trace on), then the same start driven by the AC-side stack alone:
    OCD state -> AC-style packet (frame.packet_of_state) -> runtime.LapController (ACObservation, PortableActor, Body, DemoDriver) ->
    command -> the OCD backend. Same car, same physics, so any difference comes from the AC-side code. contract.json compares lap times,
    per-decision observations / actions / commands and the style report.
Then the normal evaluation runs, so the job still writes its usual label (the contract lap does not touch the model or the env's settings).
"""
import json
import os
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .frame import packet_of_state
from .runtime import COURSE_ARRAYS, Bundle, LapController



def _git(path):
    try:
        return subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:            # noqa: BLE001 - provenance only
        return None


def export(model, env, out, meta):
    from style_rl.drive.portable import export_actor
    e = env.unwrapped
    out = Path(out)
    if (out / 'driver.json').exists():
        raise FileExistsError(f'{out} already holds a bundle')
    out.mkdir(parents=True, exist_ok=True)
    export_actor(model, out / 'actor', meta=meta, env_cfg=e.cfg, course=e.course, body=e.body)
    man = json.loads((out / 'actor' / 'manifest.json').read_text())
    c = e.course
    np.savez(out / 'course.npz', **{k: getattr(c, k) for k in COURSE_ARRAYS})
    shutil.copyfile(c.track_csv, out / 'track.csv')
    tdir = Path(os.environ.get('STYLE_TARGETS') or 'targets')
    (out / 'targets').mkdir(exist_ok=True)
    for f in ('style12.json', 'style_zone.json'):
        shutil.copyfile(tdir / f, out / 'targets' / f)
    info = {'schema': 'ac-driver-bundle', 'version': 1, 'meta': meta, 'env_config': asdict(e.cfg),
            'course': {'name': c.name, 'L': c.L, 'N': c.N, 'ds': c.ds, 'qss_lap_time_s': c.qss_lap_time_s, 'track_csv_source': c.track_csv},
            'actor_weights_sha256': man['weights']['sha256'], 'body': man.get('body'), 'style_targets_source': str(tdir.resolve())}
    (out / 'driver.json').write_text(json.dumps(info, indent=1, default=list))
    return out


def check_course(b, c):
    diffs = {k: float(np.max(np.abs(np.asarray(getattr(b.course, k)) - np.asarray(getattr(c, k))))) for k in COURSE_ARRAYS}
    probe = np.linspace(0.0, c.L, 97)[:-1]
    diffs['qss_speed'] = float(np.max(np.abs(b.course.qss_speed(probe) - c.qss_speed(probe))))
    xy = c.ref_xy[::50] + 0.7
    diffs['match_ref'] = float(max(abs(np.array(b.course.match_ref(x, y)) - np.array(c.match_ref(x, y))).max() for x, y in xy))
    diffs['match_centre_progress'] = float(max(abs(b.course.match_centre(x, y)['progress_m'] - c.match_centre(x, y)['progress_m']) for x, y in xy))
    return diffs


def contract_lap(model, env, bundle, seed):
    """(report dict, ocd LapReport, controller): OCD's standard lap vs the AC-side stack on the same OCD car."""
    from style_rl.drive.evaluate import flying_lap, zone_report
    e = env.unwrapped
    ocd_obs, ocd_act = [], []
    orig = model.predict

    def recording(obs, *a, **kw):
        act, st = orig(obs, *a, **kw)
        ocd_obs.append(np.array(obs, np.float32).copy())
        ocd_act.append(np.array(act, np.float32).copy())
        return act, st
    model.predict = recording                                          # an instance attribute shadowing the method...
    try:
        ref = flying_lap(model, env, deterministic=True, seed=seed, trace=True)
    finally:
        del model.predict                                              # ...removed again (a leftover bound method would break model.save)
    # the same start, driven by the AC side: place the car exactly as DrivingEnv does, then packets <-> commands
    env.reset(seed=int(seed), options={'evaluation': True})            # sets the evaluation randomisation (off) on the backend
    ctrl = LapController(bundle)
    x, y = e.course.ref_point(ctrl.s0)
    st = e.backend.reset(float(x), float(y), float(e.course.ref_heading_at(ctrl.s0)), float(ctrl.v0))
    steps, cmds = 0, []
    while True:
        inside = e.course.wheels_inside(st['x'], st['y'], st['yaw'], e.cfg.wheel_half_base_m, e.cfg.wheel_half_track_m, 0.0)
        cmd = ctrl.feed(packet_of_state(st, steps=steps), off_track=not inside)
        if cmd is None:
            break
        if ctrl.phase == 'drive':
            cmds.append(np.asarray(cmd, float))
        st = e.backend.step(*e._controls(cmd))
        steps += 1
    r = ctrl.result
    n = min(len(ocd_obs), len(ctrl.policy_actions))
    ac_obs = np.array(ctrl.obs_log[:n]) if hasattr(ctrl, 'obs_log') else None
    ex_ocd = np.stack([ref.trace['steer'], ref.trace['throttle'], ref.trace['brake']], 1)
    ex_ac = np.stack([ctrl.trace['steer'], ctrl.trace['throttle'], ctrl.trace['brake']], 1)
    m = min(len(ex_ocd), len(ex_ac))
    pos_ocd, pos_ac = np.stack([ref.trace['x'], ref.trace['y']], 1), np.stack([ctrl.trace['x'], ctrl.trace['y']], 1)
    z_ocd, z_ac = zone_report(ref, env), zone_report(ctrl.report(), bundle.zone_env())
    rep = {
        'ocd': {'clean': ref.clean, 'termination': ref.termination, 'lap_times_s': ref.lap_times_s, 'decisions': ref.decisions},
        'ac_side': {k: r[k] for k in ('clean', 'termination', 'truncation', 'lap_times_s', 'decisions')},
        'lap2_diff_s': (r['lap2_s'] - ref.lap2_s) if (r['lap2_s'] is not None and ref.lap2_s is not None) else None,
        'decisions_compared': m,
        'max_abs_policy_action_diff': float(np.max(np.abs(np.array(ocd_act[:n]) - np.array(ctrl.policy_actions[:n])))) if n else None,
        'max_abs_command_diff_pedal_units': float(np.max(np.abs(ex_ocd[:m] - ex_ac[:m]))) if m else None,
        'max_position_diff_m': float(np.max(np.linalg.norm(pos_ocd[:m] - pos_ac[:m], axis=1))) if m else None,
        'max_abs_obs_diff': float(np.max(np.abs(np.array(ocd_obs[:n]) - ac_obs))) if ac_obs is not None and n else None,
        'zone_ocd': z_ocd, 'zone_ac_side': z_ac,
    }
    if z_ocd and z_ac:
        rep['zone_numbers_max_abs_diff'] = max(abs(z_ocd['numbers'][k] - z_ac['numbers'][k]) for k in z_ocd['numbers'])
        rep['zone_D_diff'] = z_ac['D_zone'] - z_ocd['D_zone']
        rep['zone_same_verdict'] = (z_ocd['inside_paper'], z_ocd['nearest'], z_ocd['ratio_ok']) == (z_ac['inside_paper'], z_ac['nearest'], z_ac['ratio_ok'])
    # the actor's own check: the portable forward pass on OCD's observations against SB3's deterministic actions
    port = np.array([bundle.actor.predict(o) for o in ocd_obs])
    rep['max_abs_portable_vs_sb3_action'] = float(np.max(np.abs(port - np.array(ocd_act))))
    rep['actor_weights_sha256_after'] = bundle.check_weights()
    return rep, ref, ctrl


def install(out):
    """Hook the trainer's evaluation: the bundle is exported at the first evaluation."""
    from style_rl.drive import train
    out = Path(out)
    base = train.EvalCallback

    class BundleEvalCallback(base):
        def evaluate(self, n):
            if not (out / 'contract.json').exists():
                name = next(iter(self.eval_envs))
                env = self.eval_envs[name]
                meta = {'step': int(n), 'track': name, 'driver': os.environ.get('AC_DRIVER'), 'base_sha256': os.environ.get('AC_BASE_SHA256'),
                        'setup_digest': os.environ.get('AC_SETUP_DIGEST'), 'style_rl_commit': _git(Path.cwd()),
                        'eval_seed': int(self.cfg.eval_seed)}
                export(self.model, env, out, meta)
                bundle = Bundle(out)
                rep = {'course_rebuild_max_abs_diff': check_course(bundle, env.unwrapped.course)}
                c, ref, ctrl = contract_lap(self.model, env, bundle, self.cfg.eval_seed)
                rep.update(c)
                np.savez_compressed(out / 'contract_traces.npz', **{f'ocd_{k}': v for k, v in ref.trace.items()},
                                    **{f'ac_{k}': np.asarray(v, float) for k, v in ctrl.trace.items() if k not in ('tyres_out', 'packet_step')})
                (out / 'contract.json').write_text(json.dumps(rep, indent=1, default=float))
            super().evaluate(n)

    train.EvalCallback = BundleEvalCallback
