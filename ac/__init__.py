"""The frozen style drivers in the Assetto Corsa game.

The driver's whole evaluation runs in the OCD Monza frame, unchanged. Each AC telemetry packet is mapped into that frame by one rigid transform (frame.Frame, fitted by align.py from the
AC track borders); the same course, observation (style_rl.drive.ac_obs), actor (style_rl.drive.portable, a NumPy forward pass) and body (style_rl.drive.body) then drive the car.
Only the teleport (car placement) is mapped back into AC coordinates. Nothing learns in the game.

    bundle.py    export the driver bundle (actor, body, EnvConfig, course arrays, targets) and run the contract lap (OCD states -> AC packets -> AC-side stack must give the OCD command)
    runtime.py   load a bundle without OCD, Stable-Baselines3 or torch (the game machine's side)
    frame.py     AC planar frame <-> OCD frame; AC-style packets from OCD states
    align.py     AC track borders -> frame and a report of how well AC Monza matches OCD Monza
    runner.py    the evaluation laps in the game (standard start and alternate starts), traces, actor fingerprint checks
    csp/         the Custom Shaders Patch app rl_teleport (places the car at a start)
"""
