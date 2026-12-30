# Driver-Specific Lap Optimization and Coaching with Behavior-Constrained Reinforcement Learning

Code of the paper. A driver's style is measured from telemetry, a style zone is set around it, and a soft actor-critic (SAC) agent is trained to lap faster than the driver while it stays inside the zone and
inside human control limits. The agent's lap is the reference for coaching advice by section of the track. The agents are trained in Open Car Dynamics (OCD) and the same weights are tested in Assetto Corsa (AC).

## What is in the repository

| Path | Paper section | Content |
|---|---|---|
| `style_rl/dstyle/` | III-B | the style measurements of a lap (`features.py`) and the track model |
| `style_rl/drive/zone.py` | III-B, III-C | style distance, style zone, nearest-driver rule, style excess, competence gate |
| `style_rl/drive/` | IV-A, IV-B | driving environment (state, action, reward), pedal-rate limits, human control limits, SAC training, frozen actor export |
| `scripts/drive_train.py` | IV-B | training script; every option of the method is a flag |
| `configs/` | V, VI | the flags of the selected drivers A, D and E |
| `scripts/pure_pursuit_baseline.py` | VI-C | the pure-pursuit baseline of Table I |
| `ac/` | IV-D | the test in Assetto Corsa: frozen driver in the game, frame alignment, bundle export, teleport app (see `ac/README.md`) |
| `tools/` | IV-C | coaching: time lost per section, fixed rules, language-model advice with number check, replay page |
| `targets/` | III | style targets and spreads of the six reference drivers A-F, their racing lines |
| `tests/` | | unit tests (they run on a kinematic stand-in car, without OCD) |

The code calls the style distance `D`; the paper calls it `S`.

## Environment

- Python 3.10 or 3.11, `pip install -r requirements.txt` (NumPy below 2, pandas, SciPy, Gymnasium, Stable-Baselines3 with PyTorch, TensorBoard, Matplotlib, pytest).
- Training needs Open Car Dynamics (OCD, TUM; Linux, ROS 2 Humble). `docker/Dockerfile` builds it at commit `94f8fb187fb0ed22bba1d809bd74f66d1ff75af4` together with the Python stack.
  `docker build -t ocd-drive -f docker/Dockerfile docker/`, then run the container with this repository mounted.
- Training runs on CPU: `--n-envs 8 --torch-threads 1`, no GPU.
- `pytest tests` takes about 10 minutes and needs no simulator (a kinematic stand-in car, not OCD physics).

## Scope

The paper's car, the replica of the Assetto Corsa Ferrari SF70H, belongs to the companion work (Khaled et al., submitted for publication). Its package (`ocd_lap`, a patched build of the OCD commit above) is not part of this
repository. A car of that package is used through `OcdLapBackend` (`style_rl/drive/backend.py`): set `OCD_REPLICA_DIR` to a build copy and add the car as a preset in `style_rl/drive/cars.py`.
The flags in `configs/` name that car (`--car`), so the selected drivers are reproduced with the companion package. Without it, `--car f317 --backend ocd` trains on the Dallara F317 of OCD,
and `--backend mock` runs the whole code path on a stand-in car.

Not included: the frozen actors, the `rlsetup` package that the AC runner needs (`ac/README.md`), the parametric driver model of the artificial drivers A-D,
and the scripts of the separation analysis, the figures and the tables.

## Train a driver

```
python scripts/train_from_config.py configs/E_real_a.json --out runs/E
```

The flags in `configs/` are the ones of the selected policies; they include the replica car of the companion work (`--car`). The weights do not contain the pedal limits, the line and the style zone,
so a test of the weights uses the same flags. Training is staged: the gate raises the pedal-limit level and the zone radius only while the laps stay clean, reliable and fast (`--feet-gate`, `--zone-gate`).

## Pure-pursuit baseline

```
python scripts/pure_pursuit_baseline.py --driver attacker --out pp.jsonl -- --out runs/pp --car f317 --backend mock --ref-line targets/lines/attacker_monza_m2.csv \
    --zone attacker --zone-eps 0.72 --zone-keys B_apply_rate,B_release_rate,T_apply_rate,S_reversals_5deg_per_km,S_mean_abs_rate,L_outside_dist_exit_m
```

## Coaching

```
python tools/coach_brief.py DATA OUT          # facts and prompts from the driver's lap and the agent's lap
python tools/coach_live.py DATA OUT --driver NAME --formal --reference style   # one message per section, number check; needs OPENAI_API_KEY
python tools/lap_report.py DATA OUT           # replay page with the advice
```

`DATA/<driver>/` holds `lap_driver.csv` and `lap_keep.csv` (time, position, speed, pedals, steering of the two laps). The language model is reached with the OpenAI chat API (default model `gpt-6-luna`);
a message is kept only if every number in it is a number of the section's card.

## Data

The real drivers E and F come from the public Assetto Corsa dataset of Remonda et al. (AC Gym). The artificial drivers A-D are produced by a parametric driver model on the car.
