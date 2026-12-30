"""Starts scripts/drive_train.py with the flags of one of the selected drivers (configs/A_attacker.json, D_wide.json, E_real_a.json).

    python scripts/train_from_config.py configs/A_attacker.json --out runs/A [extra flags of scripts/drive_train.py, e.g. --steps 2000000 --resume]
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
cmd = [sys.executable, str(ROOT / "scripts" / "drive_train.py")] + cfg["flags"] + sys.argv[2:]
print(" ".join(cmd))
sys.exit(subprocess.call(cmd, cwd=ROOT))
