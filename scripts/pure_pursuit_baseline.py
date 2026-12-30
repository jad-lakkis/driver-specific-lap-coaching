"""Pure-pursuit baseline of Table I: the scripted driver of the demonstrations (pure pursuit on the driver's own line plus a speed controller) drives the evaluation lap
(run-in, two timed laps) at several shares f of the car's limit speed on the line, with no pedal limits and no style term. For each share it reports the lap-2 time and the style report
(six numbers, the style distance to every reference driver, the nearest driver, and whether the lap is inside the zone of the line's driver).

    python scripts/pure_pursuit_baseline.py --driver attacker --out pp_results.jsonl [--fractions 0.8,0.9,1.0] -- <flags of scripts/drive_train.py>

The flags after `--` build the environment as in training (car, backend, reference line, zone numbers); the training itself is replaced by the baseline laps. One json line per share is appended to --out.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import style_rl.drive.train as train  # noqa: E402


class PurePursuit:
    """Stands in for the model: its action is the scripted driver's action at the share f of the limit speed."""

    def __init__(self, env, f):
        self.env, self.f = env.unwrapped, f

    def predict(self, obs, deterministic=True):
        e = self.env
        action = e.demo.act(e.state, e.s, e.demo.lap_target(e.s, self.f, e.state["speed"]))
        return np.asarray(action, np.float32), None


def make_runner(driver, out, fractions):
    def run(cfg, resume=False, log=print):
        from style_rl.drive.evaluate import flying_lap, zone_report
        from style_rl.drive.vec import make_env
        tracks = list(cfg.tracks) or [cfg.track_csv]
        env = make_env(0, tracks[0], cfg.envelope_json, cfg.backend, cfg.env)
        for f in fractions:
            rec = {"driver": driver, "fraction": f}
            try:
                env.unwrapped.demo.reset()
                rep = flying_lap(PurePursuit(env, f), env, deterministic=True, seed=0, trace=True)
                rec.update(clean=bool(rep.clean), end=str(rep.termination), lap2=rep.lap2_s, laps=[round(float(x), 3) for x in rep.lap_times_s])
                z = zone_report(rep, env) if rep.clean else None
                if z:
                    rec.update(nearest=z["nearest"], inside=bool(z["inside_paper"]), D_to_drivers=z["D_to_drivers"], numbers=z["numbers"], angle_ratio=z["angle_ratio"], ratio_ok=bool(z["ratio_ok"]))
            except Exception as ex:                       # an off-track start is a result too
                rec["error"] = repr(ex)[:300]
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print("pure pursuit", json.dumps({k: rec.get(k) for k in ("driver", "fraction", "clean", "end", "lap2", "nearest", "inside", "error")}), flush=True)
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--driver", required=True, help="the driver whose line and zone are used (name in targets/style12.json)")
    ap.add_argument("--out", type=Path, required=True, help="jsonl file the results are appended to")
    ap.add_argument("--fractions", default="0.8,0.9,0.95,0.98,1.0", help="shares of the limit speed on the line")
    a, rest = ap.parse_known_args()
    train.run = make_runner(a.driver, a.out, [float(x) for x in a.fractions.split(",")])
    sys.argv = [str(ROOT / "scripts" / "drive_train.py")] + [x for x in rest if x != "--"]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
