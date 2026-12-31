# Driver-Specific Lap Optimization and Coaching with Behavior-Constrained Reinforcement Learning

Code of the paper. A driver's style is measured from telemetry, a style zone is set around it, and a soft actor-critic (SAC) agent is trained to lap faster than the driver while it stays inside the zone and
inside human control limits. The agent's lap is the reference for coaching advice by section of the track. The agents are trained in Open Car Dynamics (OCD) and the same weights are tested in Assetto Corsa (AC).

## Video demonstration

[![Video: an AI drives Monza in a real driver's own style](media/video_demo.jpg)](https://youtu.be/RPFPfKExs8k)

Video: <https://youtu.be/RPFPfKExs8k> (click the picture). The agent of driver E, whose lap is the coaching reference of the paper, drives one lap of Monza in Assetto Corsa on the default setup with the weights unchanged
from the training in OCD: lap time 1:28.420, style distance 0.61 to driver E (zone radius 0.72) and 0.78 to the nearest other reference driver. On screen: the lap time, the position on the track, the road ahead
(the 20 preview stations up to 300 m that the agent receives, drawn from the track geometry and the recorded position), the pedals, the steering angle, the G-force, and the speed and pedal traces of the lap.

## Results

Table I of the paper: the selected policy of each RL driver in OCD and in AC, in seconds (mean ± standard deviation of the lap over nine starts; gain: baseline minus lap; PP: pure-pursuit lap; S: style distance, zone radius 0.72).

| Driver | Baseline | PP | OCD lap | Gain | vs PP | S | AC lap | Gain | S |
|---|---|---|---|---|---|---|---|---|---|
| A | 93.92 | 93.54 | 89.00 ± 0.04 | 4.92 | 4.54 | 0.67 | 89.50 ± 0.12 | 4.42 | 0.64 |
| D | 94.52 | 93.45 | 91.01 ± 0.05 | 3.51 | 2.44 | 0.35 | 91.19 ± 0.13 | 3.33 | 0.49 |
| E | 94.20 | 92.46 | 87.40 ± 0.17 | 6.80 | 5.06 | 0.53 | 88.43 ± 0.10 | 5.77 | 0.59 |

`python scripts/results_table.py` recomputes the OCD and AC columns from `results/ac_ocd_tests.json`, the per-start laps and style distances of all tested policies (key `ocd`: OCD, key `game`: Assetto Corsa; the selected
policies are `attacker_v3` for A, `wide_v3_pb05t095r09_s0k` for D and `real_a_v3_probe075_s0k` for E), and writes `results/table1.csv`. The baselines and PP are fixed values of the paper.

The figures of the paper are in `results/figures/` as pdf, with png previews:

<table>
<tr>
<td align="center"><a href="results/figures/fig_style_map_6_paper.pdf"><img src="results/figures/fig_style_map_6_paper.png" width="300"></a><br>Fig. 2: style map of the six reference drivers</td>
<td align="center"><a href="results/figures/fig_clustering_6_paper.pdf"><img src="results/figures/fig_clustering_6_paper.png" width="300"></a><br>Fig. 3: clustering of 140 single laps</td>
<td align="center"><a href="results/figures/fig_tradeoff_combined_paper.pdf"><img src="results/figures/fig_tradeoff_combined_paper.png" width="300"></a><br>Fig. 4: lap time against style distance</td>
</tr>
<tr>
<td align="center"><a href="results/figures/fig_coaching_map_E_paper.pdf"><img src="results/figures/fig_coaching_map_E_paper.png" width="300"></a><br>Fig. 5: time lost by driver E per section</td>
<td align="center"><a href="results/figures/fig_coaching_corner_E_paper.pdf"><img src="results/figures/fig_coaching_corner_E_paper.png" width="300"></a><br>Fig. 6: pedals and steering through Parabolica</td>
<td></td>
</tr>
</table>

The data of the coaching figures are in `results/coaching_lap_data/` (`attacker`: A, `wide`: D, `real_a`: E): the driver's lap and the RL lap in the driver's style, the data that `tools/` reads.

## Coaching interface

![Coaching view of driver E at Turn 10](media/coaching_view_E_turn10.png)

Fig. 7 of the paper: the replay of driver E's lap (grey car) and of the RL lap in the driver's style (ghost car) through Parabolica (Turn 10), with the speed and pedals of both laps, the time gained so far,
the track map and the advice of the section. The wording of the message in the picture was written for this page; its numbers are those of the section card of `tools/coach_brief.py` and pass the number check
of `tools/coach_live.py`. The page is built from the data in `results/coaching_lap_data/`:

```
python tools/coach_live.py results/coaching_lap_data out --driver real_a --reference style --formal --only S0 T1 T2 S1 T3 T4 T5 T6 S2 T7 T8 T9 S3 T10 S4 \
    --who "He is driver E, a real driver: he brakes firmly, releases the brake quickly, applies the throttle progressively and keeps his hands calm."   # needs OPENAI_API_KEY; --dry-run prints the cards only
python tools/lap_report.py results/coaching_lap_data out --drivers real_a --no-brief --title "Coaching view, driver E, Monza" --name-driver "Driver's lap" \
    --name-ref "RL lap in the driver's style" --short-driver Driver --short-ref "RL lap" --labels "real_a=Driver E"
python tools/gui/make_gui_page.py out
```

`out/coaching_view.html` opens in a browser: the space bar plays, the arrow keys step the time, and options after the address select the section (`#s=7`: Turn 10) and the time (`#t=3`).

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
| `tools/gui/` | VI-D | the coaching view of Fig. 7: renderer (`pro_view.js`) and page builder |
| `scripts/build_coaching_data.py` | IV-C | style numbers and the files that the coaching tools read, from the driver's lap and the RL lap |
| `scripts/results_table.py` | VI | Table I from the per-start tests |
| `results/` | VI | Table I data (`ac_ocd_tests.json`, `table1.csv`), the figures of the paper (`figures/`), the lap data of the coaching of A, D and E (`coaching_lap_data/`) |
| `media/` | | the pictures of this page: the video, the coaching view |
| `data/` | | track geometry of Monza, Barcelona-Catalunya, Red Bull Ring and Silverstone, the corners of Monza, the speed envelopes |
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
and the scripts of the separation analysis and of the figures (the figures and the numbers of Table I are in `results/`).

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
python tools/coach_brief.py DATA OUT --drivers NAME     # facts and prompts from the driver's lap and the agent's lap
python tools/coach_live.py DATA OUT --driver NAME --formal --reference style --who "..."   # one message per section, number check; needs OPENAI_API_KEY
python tools/lap_report.py DATA OUT --drivers NAME      # figures and replay page with the advice
```

`DATA/<driver>/` holds `lap_driver.csv` and `lap_keep.csv` (time, position, speed, pedals, steering of the two laps); `tools/coach_brief.py` and `tools/lap_report.py` also read `lap_fast.csv`, `laps_chosen.csv`
and `style_numbers.csv`, which `python scripts/build_coaching_data.py DATA/<driver>` writes from `laps.csv`, `lap_driver.csv` and `lap_keep.csv`. The folders in `results/coaching_lap_data/` are complete:
`python tools/coach_brief.py results/coaching_lap_data out --drivers attacker wide real_a`. The language model is reached with the OpenAI chat API (default model `gpt-6-luna`);
a message is kept only if every number in it is a number of the section's card.

## Data

The real drivers E and F come from the public Assetto Corsa dataset of Remonda et al. (AC Gym). The artificial drivers A-D are produced by a parametric driver model on the car.
