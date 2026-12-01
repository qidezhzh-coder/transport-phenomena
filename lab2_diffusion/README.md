# Laboratory 2 — Diffusion: ink spreading in water

One program, `diffusion.py`, that measures the relative ink concentration
from a video of a dye drop spreading in a Petri dish:

- **Part A** — relative concentration against time in a fixed region:
  `C_relative(t) = 1 − I_m(t) / I_r(t)`
- **Part B** — relative concentration against position along a narrow
  strip, at three or more times, with the position in centimetres.

`C_relative` is an intensity-based relative measure, not an absolute
concentration in mol/L.

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python diffusion.py --test                 # synthetic checks only

python diffusion.py                        # menu of videos; step 1 if no setup yet
python diffusion.py --video path/to/video.mov --step 1
python diffusion.py --video path/to/video.mov --step all --times 8 85 190
```

If the dependencies are missing, the script installs them with the
current interpreter on start-up, so it also runs from the VS Code
"Run Python File" button.

Without `--video` it looks for a folder `VIDEOS_DIFFUSION+REF` next to
the script (or one or two levels up) and lists the videos in it.

## Steps

| Step | What it does | Output |
|---|---|---|
| `--step 1` | choose a frame; click two ends of a known length (e.g. the 9.9 cm dish diameter) and type it → `s = L_cm / d_px`; drag the measurement region and a clear-water reference region | `setup_<video>.json`, `setup_<video>.png` |
| `--step 2` | every `--dt` s (default 1 s), mean grayscale in both regions; quality warnings | `intensities_<video>.csv/.png` |
| `--step 3` | `C_relative(t) = 1 − I_m/I_r`; optional `--subtract-baseline` | `relative_concentration_<video>.csv/.png` |
| `--step 4` | part B: ≥ 3 times (window or `--times`), one strip averaged across its short side, reference from the same frame, position in cm | `profiles_<video>.csv/.png`, `strip_<video>.png`, `profile_frame_*.png`, `profile_times_<video>.json` |
| `--step all` | steps 2, 3 and 4 in a row | all of the above |

Useful options: `--smooth N` (moving average of N px in the profile
figure only; the CSV is never smoothed), `--origin-center` (x = 0 at the
drop centre), `--no-calibration` (part A only), `--no-show`,
`--output-dir`.

Each video writes to its own folder next to the script:
`output_diffusion_cold`, `output_diffusion_hot`, `output_diffusion_warm`,
`output_diffusion_reference`, or `output_diffusion_<name>`.

## Checks built in

`--test` and the start of each step check the program against cases with
a known answer:

- regions of gray 80 and 100 return 80.000 and 100.000;
- `I_m = 80`, `I_r = 100` → `C_relative = 0.20` (Guide 2 example);
  `I_m = I_r` → 0; `I_r = 0` → no division;
- 5 cm over 250 px → `s = 0.020 cm/pixel`;
- a strip of gray 80 with reference 100 → 0.20 at every point;
  1449 px × 0.006829 cm/px ≈ 9.9 cm;
- the output-folder naming rule.

At run time it also checks the time axis (`frame = round(t·fps)`), that
each profile has one point per strip pixel, that the position axis
covers the strip length, and warns if the reference region changes,
saturates, or if the profile width does not grow with time.

## Known limitations

- Non-uniform illumination gives `C_relative` of 0–0.05 in clear water;
  `--subtract-baseline` removes the offset at t = 0 only.
- Intensity is not linear in dye concentration (Beer–Lambert); no
  intensity calibration is made.
- Results depend on where the regions and the strip are placed.
