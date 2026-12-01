# Laboratory 1 — Stokes drag: rising bubbles

One program, `rising_bubbles_v3.py`, that measures a rising air bubble
from a phone video and turns it into a viscosity, or — where Stokes'
law does not apply — into a drag coefficient.

On starting it asks which liquid is being analysed and takes one of two
routes:

| Choice | Liquid | What it measures |
|---|---|---|
| 1 | glycerol | viscosity from Stokes' law |
| 2 | oil | viscosity from Stokes' law, with the Oseen correction |
| 3 | water | drag coefficient, dimensionless groups, path |

Everything the two routes share — calibration, variable-frame-rate
timestamps, the constant-speed finder, the radius measurement with its
coherence test — is written once.

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python rising_bubbles_v3.py --selftest          # 29 checks, prints PASS

python rising_bubbles_v3.py                     # asks which liquid
python rising_bubbles_v3.py path/to/video.mov   # asks, suggesting from the name
python rising_bubbles_v3.py video.mov --liquid water   # no question asked
```

Run the self-tests first: they check the velocity fit, the plateau
finder, the uncertainty propagation, the densities, the Oseen closed
form and the water correlations against values that can be looked up
independently. A program that runs is not necessarily correct.

## What happens when you run it

1. It asks which liquid you are analysing. If the file name mentions
   one, that is offered as the default and Enter accepts it. The answer
   decides more than a density: it decides which of the two routes the
   program takes.
2. The syringe weighings are turned into densities, with the volume
   calibrated gravimetrically against water.
3. The program tells
   you — before any clicking — the largest bubble that keeps Re below 1
   in that liquid, and whether this video can give a viscosity at all.
4. You click two ends of a known length to set the scale (use the
   longest reference available; the uncertainty is your reading error
   divided by that length).
5. You click the bubble centre every `FRAME_STEP` frames. Mouse wheel
   zooms; `s` skip, `u` undo, `q` finish, `d` difference view, `f` reset
   view, `m` filter. The clicks are saved to CSV immediately, and a
   later run offers to reuse them.
6. The terminal velocity is fitted over a constant-speed stretch found
   automatically.
7. You measure the bubble diameter in six frames inside that stretch.
   Each reading is tested against the velocity record through v ∝ R².
8. Results are printed and saved as JSON and PNG in
   `results_<video>/`.

## Settings worth checking

At the top of `rising_bubbles_v3.py`:

| Setting | Meaning |
|---|---|
| `VIDEO_FOR_LIQUID` | the default video for each liquid when no path is given |
| `FRAME_STEP` | frames between clicks, 10; water overrides it to `WATER_FRAME_STEP` = 2 |
| `LIQUID_TEMPERATURE_C` | **set this to the real temperature** — the tabulated values it is compared against move ~5 %/°C for oil |
| `EMPTY_SYRINGE_G`, `FULL_SYRINGE_G` | the raw weighings |
| `VOLUME_CALIBRATION` | `"gravimetric"` (default) or `"nominal"` to reproduce the uncalibrated densities |
| `RADIUS_FRAMES` | how many diameters to measure (6) |
| `WATER_TEMPERATURE_C` | temperature used for the tabulated properties of water |
| `TARGET_MU_PRECISION` | used only to tell you whether the video can deliver it |

## Why two routes

Stokes' law assumes creeping flow. Eliminating the velocity from
Re = ρv(2R)/μ with the Stokes result leaves a condition on the bubble
alone:

    R < (9 μ² / 4 ρ² g)^(1/3)

which is about 4.2 mm in glycerol, 1.0 mm in oil and 0.06 mm in water.
In water that is a bubble 0.12 mm across: neither producible with a
syringe nor resolvable on the video. A 3 mm bubble in water rises at
Re ≈ 621, and inverting Stokes there returns a viscosity 25 times too
large. The water route therefore reports the drag coefficient, which
follows from the same force balance without assuming any drag law.

## Outputs

In `results_<video>/`:

```
raw_clicks_<video>.csv            clicked points, written immediately
bubble_positions_<video>.csv      positions, times, velocities
calibration_<video>.json          scale and its uncertainty
terminal_velocity_<video>.json    fit over the constant-speed stretch
bubble_radius_<video>.json/.png   the six diameters and the coherence test
viscosity_<video>.json            viscosity, Re, regime, uncertainty budget
water_drag_<video>.json           water only: C_D, Re, Eo, We, Mo, path
position_vs_time / velocity_vs_time / terminal_velocity_fit  *.png
```

## Known limitations

- Automatic bubble tracking was tried and does not work on this
  footage: the bubble is backlit and has too little contrast, and both
  background subtraction and template correlation lock onto the walls
  of the graduated cylinder. The clicking is manual by design.
- The cylindrical vessel acts as a lens, magnifying horizontal
  distances while leaving the vertical calibration unaffected. The
  radius is measured horizontally, so this is an uncorrected
  systematic. To check it, film an object of known width inside the
  filled cylinder.
- The radius carries 83–88 % of the variance of every viscosity. It
  improves only by filming closer or by averaging more frames.
