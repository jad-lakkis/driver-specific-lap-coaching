"""Coaching data of one driver in the folder format of tools/lap_report.py, tools/coach_brief.py and tools/coach_live.py.

Reads DIR/laps.csv, DIR/lap_driver.csv and DIR/lap_keep.csv (the driver's lap and the RL lap in the driver's style: time, position, speed, pedals, steering)
and writes DIR/lap_fast.csv (the same lap as lap_keep.csv, the agent's selected lap is also its fastest), DIR/laps_chosen.csv and DIR/style_numbers.csv
(the 12 style numbers of the two laps, from style_rl.dstyle.features.style_vector, with the spreads of targets/style12.json).

    python scripts/build_coaching_data.py results/coaching_lap_data/real_a
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from style_rl.dstyle.features import KEYS, style_vector  # noqa: E402
from style_rl.dstyle.track import Track  # noqa: E402

STEER_RATIO, DEG = 13.4, 57.2957795          # steering wheel angle = steer * 57.3 * 13.4 degrees


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--spread", type=Path, default=ROOT / "targets" / "style12.json", help="json with the spread of each style number")
    a = ap.parse_args()
    track = Track(ROOT / "data" / "tracks" / "monza_geometry.csv")
    corners = track.find_corners()
    meta = pd.read_csv(a.dir / "laps.csv")
    nums = {}
    for k in ("driver", "keep"):
        df = pd.read_csv(a.dir / f"lap_{k}.csv")
        if k == "keep":
            df.to_csv(a.dir / "lap_fast.csv", index=False)
        q = track.project(df[["x", "y"]].to_numpy(float), s_hint=df.progress.to_numpy(float))
        lap = pd.DataFrame({"time_s": df.t, "throttle": df.throttle, "brake": df.brake, "steer_deg": df.steer * DEG * STEER_RATIO, "x": df.x, "y": df.y})
        nums[k] = style_vector(lap, track, lap_dist=df.progress.to_numpy(float), corners=corners, q=q)
    t_drv, t_rl = float(meta.lap_time_s[0]), float(meta.lap_time_s[1])
    pd.DataFrame({"lap": ["driver's lap", "RL lap in the driver's style", "RL lap in the driver's style"], "lap_time": [t_drv, t_rl, t_rl], "D": [np.nan] * 3,
                  "source": [meta.source[0], meta.source[1], meta.source[1]]}).to_csv(a.dir / "laps_chosen.csv", index=False)
    spread = np.array([json.load(open(a.spread))["spread"][k] for k in KEYS], float)
    pd.DataFrame({"number": KEYS, "driver_run": [nums["driver"][k] for k in KEYS], "style_kept": [nums["keep"][k] for k in KEYS], "fastest": [nums["keep"][k] for k in KEYS],
                  "spread": spread}).to_csv(a.dir / "style_numbers.csv", index=False)
    print(f"driver {t_drv:.2f} s, RL lap {t_rl:.3f} s -> {a.dir}")


if __name__ == "__main__":
    main()
