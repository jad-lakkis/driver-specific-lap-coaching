"""Table I of the paper (selected policy of each RL driver in OCD and in AC) from the per-start tests in results/ac_ocd_tests.json.

    python scripts/results_table.py [--json results/ac_ocd_tests.json] [--csv results/table1.csv]

Lap: mean +- standard deviation (n-1) of the lap time over the nine starts (standard start and eight others); S: mean style distance over the starts.
The nine OCD laps are the eight start laps and the lap from the standard start (`det_lap2`), the nine OCD style distances the eight starts and the standard start (`D`).
The baselines (median of ten laps of the driver model on the replica) and the pure-pursuit laps PP are fixed values of the paper (Section V and VI-C),
the latter produced by scripts/pure_pursuit_baseline.py. The key `game` of the json is Assetto Corsa.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SELECTED = {"A": "attacker_v3", "D": "wide_v3_pb05t095r09_s0k", "E": "real_a_v3_probe075_s0k"}      # policy of each driver in the json
BASELINE = {"A": 93.92, "D": 94.52, "E": 94.20}
PP = {"A": 93.54, "D": 93.45, "E": 92.46}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path, default=ROOT / "results" / "ac_ocd_tests.json")
    ap.add_argument("--csv", type=Path, default=ROOT / "results" / "table1.csv")
    a = ap.parse_args()
    d = json.loads(a.json.read_text(encoding="utf-8"))
    rows = []
    for drv, pol in SELECTED.items():
        o, g = d["ocd"][pol], d["game"][pol]
        o_laps = list(o["starts_lap2"]) + [o["det_lap2"]]
        o_s = [s["D"] for s in o["starts"] if s.get("D") is not None] + [o["D"]]
        g_laps = [s["lap2"] for s in g["starts"]]
        g_s = [s["D"] for s in g["starts"] if s.get("D") is not None]
        rows.append({"driver": drv, "policy": pol, "baseline": BASELINE[drv], "PP": PP[drv],
                     "ocd_lap": np.mean(o_laps), "ocd_sd": np.std(o_laps, ddof=1), "ocd_gain": BASELINE[drv] - np.mean(o_laps), "ocd_vs_PP": PP[drv] - np.mean(o_laps), "ocd_S": np.mean(o_s),
                     "ac_lap": np.mean(g_laps), "ac_sd": np.std(g_laps, ddof=1), "ac_gain": BASELINE[drv] - np.mean(g_laps), "ac_S": np.mean(g_s),
                     "ac_clean_starts": sum(bool(s["clean"]) for s in g["starts"]), "ac_starts": len(g["starts"])})
    t = pd.DataFrame(rows)
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    t.round(3).to_csv(a.csv, index=False)
    print(f"{'':2}{'Baseline':>9}{'PP':>7} | {'OCD lap':>16}{'Gain':>6}{'vs PP':>7}{'S':>6} | {'AC lap':>16}{'Gain':>6}{'S':>6}")
    for r in rows:
        print(f"{r['driver']:2}{r['baseline']:9.2f}{r['PP']:7.2f} | {r['ocd_lap']:9.2f} +- {r['ocd_sd']:4.2f}{r['ocd_gain']:6.2f}{r['ocd_vs_PP']:7.2f}{r['ocd_S']:6.2f} | "
              f"{r['ac_lap']:9.2f} +- {r['ac_sd']:4.2f}{r['ac_gain']:6.2f}{r['ac_S']:6.2f}")
    print(f"written {a.csv}")


if __name__ == "__main__":
    main()
