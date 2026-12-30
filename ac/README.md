# Tests in Assetto Corsa

The frozen driver (a NumPy forward pass of the trained actor) drives Monza in the game with the weights unchanged. Nothing learns in the game. The harness is by Ibrahim Khaled and belongs to the companion work
(Khaled et al., submitted for publication); it runs on the modules of this repository (`style_rl.drive.portable`, `ac_obs`, `body`, `course`, `zone`).

## Needs

- Assetto Corsa with the Ferrari SF70H at Monza, the automatic gearbox assist (`AUTO_SHIFTER`) off, the AC Gym plugin (https://github.com/dasGringuen/assetto_corsa_gym) with server-side vJoy.
- The Custom Shaders Patch app `csp/rl_teleport` (copy the folder into the game's apps). It places the car at a start.
- The package `rlsetup` of the companion work (the AC Gym client): set `RLSETUP_DIR` to its folder. It is not part of this repository.
- A driver bundle (actor, body, environment settings, course arrays, targets): `bundle.install(out)` exports one at the first evaluation of a trained policy and runs the contract lap
  (OCD states -> AC packets -> AC-side stack must give the OCD command).

## Run

```
python -m ac.runner preflight --host 127.0.0.1
python -m rlsetup.assetto inspect --include-track > track_inspect.json              # in the game, at Monza
python -m ac.align track_inspect.json --bundle BUNDLE --out ALIGN_DIR               # AC frame -> OCD frame; stops if the gates fail
python -m ac.runner survey --bundle BUNDLE --frame ALIGN_DIR/frame.json --calibration CAL.json --heights heights.npz --host 127.0.0.1 --execute
python -m ac.runner drive  --bundle BUNDLE --frame ALIGN_DIR/frame.json --calibration CAL.json --heights heights.npz --teleport-dir TELEPORT_APP_DIR \
                           --setup-id NAME --out OUT --host 127.0.0.1 --execute
```

`drive` runs the standard start and the alternate starts; lap 2 of each start is timed. A start is off track when the game reports a tyre out. Each result stores the weight fingerprint of the actor,
which is checked before and after every lap. Without `--execute` nothing connects: the inputs are only loaded and checked.
