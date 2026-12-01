"""
Rising bubbles: viscosity from Stokes drag, and drag coefficient in water.

One program for the three liquids of the laboratory. On starting it asks
which liquid is being analysed and takes one of two routes:

  glycerol, oil   Stokes' law. The terminal velocity of the bubble and
                  its radius give the viscosity through
                  mu = 2 g R^2 (rho_l - rho_g) / (9 v_t), with the Oseen
                  correction reported alongside once Re approaches 1.

  water           Stokes' law does not apply and no care can make it.
                  Eliminating the velocity from Re = rho v 2R / mu with
                  the Stokes result leaves a condition on the bubble
                  alone, R < (9 mu^2 / 4 rho^2 g)^(1/3), which in water
                  is about 0.06 m m: a bubble 0.12 mm across, neither
                  producible with a syringe nor resolvable on the video.
                  A real bubble there rises at Re of several hundred and
                  inverting Stokes returns a viscosity some 25 times too
                  large. So for water the program measures the drag
                  coefficient instead, straight from the force balance
                  and assuming no drag law, together with the
                  dimensionless groups that say which shape regime the
                  bubble is in and the sideways path it followed.

Everything the two routes share - calibration, variable-frame-rate
timestamps, the constant-speed finder, the radius measurement with its
coherence test - is written once and used by both.

Run the checks before trusting any result:

    python rising_bubbles_v3.py --selftest

A program that runs is not necessarily correct.
"""

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes


# The video analysed when none is given on the command line, one per
# liquid. Only the entry for the liquid you choose is used.
VIDEO_FOR_LIQUID = {
    "glycerol": "glycerol_cutted_1.mov",
    "oil": "oil_cutted_1.mov",
    "water": "water_cutted_1.mov",
}
CALIBRATION_FRAME = 0
START_FRAME = 0
END_FRAME = None
FRAME_STEP = 10
SHOW_DIFFERENCE = True
DIFF_MODE = "background"  # "previous" or "background"
BACKGROUND_FRAME = 0
DIFF_GAIN = 4
DIFF_BLUR = 5
DIFF_THRESHOLD = 40
MIN_BLOB_PX = 15
FILTER_DIFFERENCE = True
ROI_HALF_SIZE = 350

# Height of the clicking windows, in inches. The width follows the shape
# of the video, so a portrait recording gets a tall window. Make this
# bigger if your screen allows it.
FIGURE_HEIGHT_IN = 10.5

# How much one notch of the mouse wheel zooms.
ZOOM_STEP = 1.3

# ----------------------------------------------------------------------
#  Bubble radius
# ----------------------------------------------------------------------
# The radius is squared in the viscosity, so it is almost always the
# measurement that limits the result. Three readings taken wherever the
# bubble happened to be visible are not enough: they have to be several,
# and they have to be taken where the velocity was actually measured.
RADIUS_FRAMES = 6

# Only accept radius frames inside the constant-speed stretch that the
# terminal velocity was fitted on. Outside it the bubble is still
# accelerating, so its radius has no reason to match the one that
# belongs with the fitted velocity.
RADIUS_INSIDE_PLATEAU = True

# Coherence test. In Stokes flow v is proportional to R^2, so the
# velocity at each frame predicts what the diameter there should be.
# A reading further than this fraction from its prediction is a bad
# click, not a real change of size.
RADIUS_COHERENCE_TOLERANCE = 0.15
RADIUS_DROP_OUTLIERS = True

# Precision wanted in the viscosity, used only to tell you, before you
# start clicking, whether this video can deliver it at all.
TARGET_MU_PRECISION = 0.10

# Clicking a whole trajectory takes twenty minutes; nothing that happens
# afterwards should ever cost you those twenty minutes again.
#   "ask"  -> offer to reuse the clicks saved for this video
#   True   -> reuse them without asking
#   False  -> always click again
REUSE_SAVED_CLICKS = "ask"

# How the constant-speed stretch used for the terminal velocity is chosen:
#   "auto"   -> the program finds the straightest stretch by itself
#   "manual" -> you click its two ends on the position plot
# Choosing by eye on a velocity plot is unreliable: the point-to-point
# velocity is dominated by the noise of your own clicks, so a stretch
# that looks flat may not be, and a real plateau may look ragged.
PLATEAU_DETECTION = "auto"

# Fewest measured points a plateau is allowed to contain.
MIN_PLATEAU_POINTS = 8

# A stretch counts as straight while its fitted curvature stays below
# this many standard deviations of its own uncertainty.
PLATEAU_CURVATURE_SIGMA = 2.5

# ----------------------------------------------------------------------
#  Liquid densities, measured with a syringe and a balance
# ----------------------------------------------------------------------
# The densities are NOT written here as finished numbers: they are
# calculated from the raw weighings below, so the laboratory report can
# quote where every figure comes from.
#
#     rho = (m_full - m_empty) / V
#
# Each mass is the mean of the repeated weighings. Its uncertainty
# combines the scatter of those repetitions (standard error of the mean)
# with the resolution of the balance.

SYRINGE_VOLUME_ML = 2.0          # volume drawn into the syringe
SYRINGE_VOLUME_SIGMA_ML = 0.1    # half of one 0.2 mL division
BALANCE_SIGMA_G = 0.01           # resolution of the balance

EMPTY_SYRINGE_G = [3.93, 3.92, 3.95, 3.96, 3.92]

FULL_SYRINGE_G = {
    "oil": [5.88, 5.90, 5.93, 5.90, 5.89],
    "water": [6.06, 6.04, 6.03, 6.04, 6.05, 6.03],
    "glycerol": [6.59, 6.58, 6.63, 6.62, 6.58, 6.60],
}

RHO_GAS = 1.2                    # air at room temperature, kg/m^3
G = 9.81

# ----------------------------------------------------------------------
#  How the syringe volume is obtained
# ----------------------------------------------------------------------
#   "gravimetric" -> calibrate it by weighing the reference liquid,
#                    V = dm_reference / rho_reference(T). This removes
#                    the dead volume of the nozzle and any error in
#                    reading the plunger, which are systematic and which
#                    a +/- half-division bar does not cover.
#   "nominal"     -> trust the printed graduation, SYRINGE_VOLUME_ML.
VOLUME_CALIBRATION = "gravimetric"
VOLUME_REFERENCE_LIQUID = "water"

# Temperature of the liquids while they were weighed and filmed.
# The volume calibration barely cares (the density of water moves about
# 0.02 % per degree), but the tabulated viscosities below move about
# 2 % per degree for water and 5 to 10 % per degree for oil and
# glycerol, so write down the real value if you can.
LIQUID_TEMPERATURE_C = 22.0
TEMPERATURE_SIGMA_C = 3.0

# Rough tabulated viscosities, Pa s, near room temperature. These are
# NEVER used to compute a result: they are used before you start
# clicking, to tell you which bubble size would keep that liquid inside
# the range where Stokes drag is valid, and afterwards to put your own
# measurement in context.
TABULATED_VISCOSITY_PA_S = {
    "water": 1.0e-3,
    "oil": 65.0e-3,       # vegetable oil, 50e-3 sunflower to 85e-3 olive
    "glycerol": 0.8,      # strongly dependent on absorbed water
}

# Flow-regime thresholds, in Reynolds number.
#   below WARN          -> Stokes drag is sound
#   WARN to OSEEN_MAX   -> report the Oseen correction next to Stokes
#   above REFUSE        -> a Stokes viscosity is meaningless, say so
REGIME_WARN_RE = 0.5
OSEEN_MAX_RE = 5.0
REGIME_REFUSE_RE = 10.0

# ----------------------------------------------------------------------
#  Uncertainties of the things measured with the mouse
# ----------------------------------------------------------------------
# How far a single click typically lands from the point you aimed at,
# in pixels. Zooming in before clicking makes you better than this, so
# the value is deliberately conservative.
CLICK_SIGMA_PX = 3.0

# Uncertainty of the real length you type during the calibration, in cm.
CALIBRATION_SIGMA_CM = 0.05

# What to do when a calibration for this video has already been saved:
#   "ask"     -> ask every time whether to reuse it
#   False     -> always reuse it, no question
#   True      -> always measure a new one
#   "if_poor" -> reuse it only while it is precise enough, and measure a
#                new one otherwise. This is the useful setting: it stops
#                nagging you as soon as one good calibration exists.
RECALIBRATE = "if_poor"

# The threshold used by "if_poor": a scale factor known to better than
# this is good enough. 0.02 means 2 per cent.
CALIBRATION_MAX_RELATIVE_UNCERTAINTY = 0.02


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    total_frames: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.total_frames / self.fps


def json_safe(value):
    """
    Make numpy scalars writable by json.

    numpy.float64 inherits from float and goes through untouched, but
    numpy.bool_ and numpy.int64 do not inherit from bool and int, so the
    standard encoder refuses them. Anything that reaches here came out of
    a comparison or an index on numpy data.
    """
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(
        f"{type(value).__name__} cannot be written to JSON: {value!r}"
    )


def mean_and_uncertainty(values: list[float], resolution: float) -> tuple[float, float]:
    """
    Mean of repeated readings and its uncertainty.

    Two things limit how well the mean is known: how much the readings
    scatter, and how finely the instrument can read. They are independent,
    so they are added in quadrature.
    """
    if not values:
        raise ValueError("At least one reading is needed.")
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    if array.size > 1:
        standard_error = float(array.std(ddof=1) / math.sqrt(array.size))
    else:
        standard_error = 0.0
    return mean, float(math.hypot(standard_error, resolution))


def water_density_g_per_ml(temperature_c: float) -> float:
    """
    Density of pure water in g/mL, from the Tanaka equation.

    Good to about 1e-6 g/mL between 0 and 40 C, which is far beyond
    anything this experiment needs. It is here because the syringe
    volume has to be calibrated against something whose density is
    genuinely known, and water is the only liquid on the bench that
    qualifies.
    """
    t = float(temperature_c)
    if not -5.0 <= t <= 45.0:
        raise ValueError(
            f"LIQUID_TEMPERATURE_C = {t} C is outside the range this "
            f"formula covers (-5 to 45 C)."
        )
    rho_kg_m3 = 999.974950 * (
        1.0 - (t + 288.9414) / (508929.2 * (t + 68.12963)) * (t - 3.9863) ** 2
    )
    return rho_kg_m3 / 1000.0


def reference_density_g_per_ml() -> tuple[float, float]:
    """Density of the reference liquid and its uncertainty, from T alone."""
    if VOLUME_REFERENCE_LIQUID != "water":
        raise ValueError(
            "Only water has a tabulated density in this program; set "
            "VOLUME_REFERENCE_LIQUID to 'water' or switch "
            "VOLUME_CALIBRATION to 'nominal'."
        )
    rho = water_density_g_per_ml(LIQUID_TEMPERATURE_C)
    half = 0.5
    slope = (
        water_density_g_per_ml(LIQUID_TEMPERATURE_C + half)
        - water_density_g_per_ml(LIQUID_TEMPERATURE_C - half)
    ) / (2 * half)
    return rho, abs(slope) * TEMPERATURE_SIGMA_C


def effective_syringe_volume() -> dict:
    """
    The volume the syringe really delivers at the mark you filled it to.

    Why this is not simply SYRINGE_VOLUME_ML: the graduations of a
    syringe start above the cone, so the liquid that fills the nozzle is
    never counted by the scale, and reading the front or the back edge
    of the rubber plunger shifts the reading again. Both are systematic
    errors, identical for every liquid, and a bar of plus or minus half
    a division does not cover them: it only describes how finely you can
    read, not whether the mark means what it says.

    The symptom is unmistakable. If all the liquids come out high by the
    same percentage, the masses are fine and the volume is wrong.

    The cure is the standard gravimetric calibration, which replaces the
    printed mark by a weighing:

        V = dm_reference / rho_reference(T)

    The reference liquid then stops being a measurement and becomes the
    standard. The report has to say so. Nothing is lost by it: the
    density of water is tabulated to five figures, and the quantities
    the experiment is actually after are the other two.
    """
    empty_mean, empty_sigma = mean_and_uncertainty(EMPTY_SYRINGE_G, BALANCE_SIGMA_G)

    if VOLUME_CALIBRATION == "nominal":
        if SYRINGE_VOLUME_ML <= 0:
            raise ValueError("SYRINGE_VOLUME_ML must be positive.")
        return {
            "method": "nominal",
            "volume_ml": SYRINGE_VOLUME_ML,
            "sigma_volume_ml": SYRINGE_VOLUME_SIGMA_ML,
            "relative_uncertainty": SYRINGE_VOLUME_SIGMA_ML / SYRINGE_VOLUME_ML,
            "empty_mass_g": empty_mean,
            "sigma_empty_mass_g": empty_sigma,
            "reference_liquid": None,
        }

    if VOLUME_CALIBRATION != "gravimetric":
        raise ValueError(
            f"VOLUME_CALIBRATION must be 'gravimetric' or 'nominal', "
            f"not {VOLUME_CALIBRATION!r}."
        )
    if VOLUME_REFERENCE_LIQUID not in FULL_SYRINGE_G:
        raise ValueError(
            f"No weighings for the reference liquid "
            f"'{VOLUME_REFERENCE_LIQUID}'; add them to FULL_SYRINGE_G."
        )

    full_mean, full_sigma = mean_and_uncertainty(
        FULL_SYRINGE_G[VOLUME_REFERENCE_LIQUID], BALANCE_SIGMA_G
    )
    delta_mass = full_mean - empty_mean
    if delta_mass <= 0:
        raise ValueError(
            f"The syringe full of {VOLUME_REFERENCE_LIQUID} does not weigh "
            f"more than the empty one; check the weighings."
        )
    delta_sigma = math.hypot(full_sigma, empty_sigma)
    rho_reference, sigma_rho_reference = reference_density_g_per_ml()
    volume_ml = delta_mass / rho_reference
    relative = math.hypot(
        delta_sigma / delta_mass, sigma_rho_reference / rho_reference
    )
    return {
        "method": "gravimetric",
        "volume_ml": volume_ml,
        "sigma_volume_ml": volume_ml * relative,
        "relative_uncertainty": relative,
        "empty_mass_g": empty_mean,
        "sigma_empty_mass_g": empty_sigma,
        "reference_liquid": VOLUME_REFERENCE_LIQUID,
        "reference_density_g_per_ml": rho_reference,
        "sigma_reference_density_g_per_ml": sigma_rho_reference,
        "reference_delta_mass_g": delta_mass,
        "sigma_reference_delta_mass_g": delta_sigma,
        "nominal_volume_ml": SYRINGE_VOLUME_ML,
        "excess_over_nominal": volume_ml / SYRINGE_VOLUME_ML - 1.0,
        "temperature_c": LIQUID_TEMPERATURE_C,
    }


def liquid_densities() -> dict[str, dict]:
    """
    Turn the syringe weighings into densities in kg/m^3.

        rho = (m_full - m_empty) / V

    Relative uncertainties add in quadrature:

        sigma_rho / rho = sqrt( (sigma_dm / dm)^2 + (sigma_V / V)^2 )

    V comes from effective_syringe_volume(), which by default calibrates
    it gravimetrically rather than trusting the printed mark.

    The reference liquid is a special case. Its density is not measured
    here, it is the standard the volume was built from, so returning it
    with a propagated error would be circular. It is returned with the
    uncertainty of the tabulated value and flagged.
    """
    volume = effective_syringe_volume()
    volume_ml = volume["volume_ml"]
    sigma_volume_ml = volume["sigma_volume_ml"]
    empty_mean = volume["empty_mass_g"]
    empty_sigma = volume["sigma_empty_mass_g"]
    reference = volume["reference_liquid"]

    densities: dict[str, dict] = {}
    for liquid, readings in FULL_SYRINGE_G.items():
        full_mean, full_sigma = mean_and_uncertainty(readings, BALANCE_SIGMA_G)
        delta_mass = full_mean - empty_mean
        if delta_mass <= 0:
            raise ValueError(
                f"The full syringe of {liquid} does not weigh more than the "
                f"empty one; check the weighings."
            )
        delta_sigma = math.hypot(full_sigma, empty_sigma)
        rho = delta_mass / volume_ml * 1000.0          # g/mL -> kg/m^3
        is_reference = liquid == reference
        if is_reference:
            # rho is the tabulated value by construction; the only thing
            # not known about it is the temperature.
            relative = volume["sigma_reference_density_g_per_ml"] / volume[
                "reference_density_g_per_ml"
            ]
            mass_share = 0.0
            volume_share = 0.0
        else:
            relative = math.hypot(
                delta_sigma / delta_mass, sigma_volume_ml / volume_ml
            )
            mass_share = delta_sigma / delta_mass
            volume_share = sigma_volume_ml / volume_ml
        densities[liquid] = {
            "rho_kg_m3": rho,
            "sigma_rho_kg_m3": rho * relative,
            "relative_uncertainty": relative,
            "empty_mass_g": empty_mean,
            "sigma_empty_mass_g": empty_sigma,
            "full_mass_g": full_mean,
            "sigma_full_mass_g": full_sigma,
            "delta_mass_g": delta_mass,
            "sigma_delta_mass_g": delta_sigma,
            "n_empty_readings": len(EMPTY_SYRINGE_G),
            "n_full_readings": len(readings),
            # which of the two terms dominates the final uncertainty
            "mass_contribution": mass_share,
            "volume_contribution": volume_share,
            "volume_ml": volume_ml,
            "sigma_volume_ml": sigma_volume_ml,
            "volume_method": volume["method"],
            "is_volume_reference": is_reference,
        }
    return densities


def liquid_from_video_name(video_name: str, densities: dict) -> str:
    """
    Work out which liquid a video shows from its file name.

    Trimmed or renamed files such as 'glycerol_cutted.mov' must still be
    recognised, so the known liquid names are looked for inside the file
    name rather than demanding an exact match.
    """
    stem = Path(video_name).stem.casefold()
    if stem in densities:
        return stem
    matches = [name for name in densities if name in stem]
    if len(matches) == 1:
        print(f"Liquid recognised from the file name: {matches[0]}")
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"The file name '{video_name}' mentions several liquids "
            f"({', '.join(matches)}); rename it so only one applies."
        )
    raise ValueError(
        f"No weighings are configured for the video '{video_name}'. "
        f"Either rename the file so it contains one of "
        f"{', '.join(densities)}, or add its weighings to FULL_SYRINGE_G."
    )


def print_density_table() -> dict[str, dict]:
    """Show how each density was obtained, for the laboratory report."""
    volume = effective_syringe_volume()
    densities = liquid_densities()
    empty = next(iter(densities.values()))

    if volume["method"] == "gravimetric":
        print(
            f"\nSyringe volume, calibrated gravimetrically against "
            f"{volume['reference_liquid']} at {volume['temperature_c']:g} C"
        )
        print(
            f"  rho_{volume['reference_liquid']}(T) = "
            f"{volume['reference_density_g_per_ml']:.6f} +/- "
            f"{volume['sigma_reference_density_g_per_ml']:.6f} g/mL (tabulated)"
        )
        print(
            f"  V = dm / rho = {volume['reference_delta_mass_g']:.4f} / "
            f"{volume['reference_density_g_per_ml']:.6f} = "
            f"{volume['volume_ml']:.4f} +/- {volume['sigma_volume_ml']:.4f} mL "
            f"({100 * volume['relative_uncertainty']:.2f} %)"
        )
        print(
            f"  the mark you filled to says {volume['nominal_volume_ml']:g} mL, "
            f"so it delivers {100 * volume['excess_over_nominal']:+.1f} % more "
            f"than it claims (dead volume of the nozzle, plus which edge of "
            f"the plunger is read)"
        )
        print(
            f"  the nominal reading would have given "
            f"{100 * (SYRINGE_VOLUME_SIGMA_ML / SYRINGE_VOLUME_ML):.1f} % and a "
            f"bias of the same {100 * volume['excess_over_nominal']:+.1f} % on "
            f"every density"
        )
    else:
        print(
            f"\nSyringe volume taken from the printed mark: "
            f"V = {volume['volume_ml']:g} +/- {volume['sigma_volume_ml']:g} mL "
            f"({100 * volume['relative_uncertainty']:.1f} %)"
        )
        print(
            "  warning: this is a resolution bar only. It does not cover the "
            "dead volume of the nozzle, which biases every density the same "
            "way. Set VOLUME_CALIBRATION = 'gravimetric'."
        )

    print(f"\nLiquid densities from the syringe weighings "
          f"(balance +/- {BALANCE_SIGMA_G:g} g)")
    print(
        f"  empty syringe: {empty['empty_mass_g']:.4f} +/- "
        f"{empty['sigma_empty_mass_g']:.4f} g "
        f"({empty['n_empty_readings']} weighings)"
    )
    print(f"  {'liquid':10s} {'m_full [g]':>18s} {'dm [g]':>18s} "
          f"{'rho [kg/m3]':>20s}")
    for liquid, data in densities.items():
        tag = "  <- volume reference, not a measurement" if data[
            "is_volume_reference"
        ] else ""
        print(
            f"  {liquid:10s} "
            f"{data['full_mass_g']:10.4f} +/- {data['sigma_full_mass_g']:.4f} "
            f"{data['delta_mass_g']:10.4f} +/- {data['sigma_delta_mass_g']:.4f} "
            f"{data['rho_kg_m3']:11.1f} +/- {data['sigma_rho_kg_m3']:5.1f}{tag}"
        )
    measured = [d for d in densities.values() if not d["is_volume_reference"]]
    if measured:
        worst = max(measured, key=lambda d: d["relative_uncertainty"])
        limiting = (
            "the syringe volume"
            if worst["volume_contribution"] > worst["mass_contribution"]
            else "the weighings"
        )
        print(
            f"  the volume contributes "
            f"{100 * worst['volume_contribution']:.1f} % and the masses "
            f"{100 * worst['mass_contribution']:.1f} %, so what now limits "
            f"these densities is {limiting}"
        )
    return densities


VIDEO_SUFFIXES = (".mov", ".mp4", ".m4v", ".avi", ".mkv")


def find_video(name: str) -> Path:
    """Locate a video beside this script or in any of its subfolders."""
    here = Path(__file__).parent
    candidate = Path(name).expanduser()
    if candidate.is_file():
        return candidate
    candidate = here / name
    if candidate.is_file():
        return candidate

    matches = [
        path
        for path in sorted(here.rglob("*"))
        if path.suffix.lower() in VIDEO_SUFFIXES
        and not path.name.startswith(".")
        and path.name == name
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        listed = "\n".join(f"  {path}" for path in matches)
        raise FileNotFoundError(f"Several videos are called {name}:\n{listed}")

    available = [
        path.relative_to(here)
        for path in sorted(here.rglob("*"))
        if path.suffix.lower() in VIDEO_SUFFIXES and not path.name.startswith(".")
    ]
    listed = "\n".join(f"  {path}" for path in available) or "  (none)"
    raise FileNotFoundError(
        f"The video {name!r} was not found under {here}.\n"
        f"Videos available:\n{listed}"
    )


def load_video(video_path: Path) -> cv2.VideoCapture:
    """Open a video file, raising a clear error if it cannot be opened."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path.resolve()}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open video: {video_path.resolve()}")
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return capture


def get_video_info(capture: cv2.VideoCapture) -> VideoInfo:
    """Read and validate the video's basic metadata."""
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Video reports an invalid frame rate.")
    if total_frames <= 0 or width <= 0 or height <= 0:
        raise ValueError("Video reports invalid frame count or resolution.")

    return VideoInfo(fps, total_frames, width, height)


def read_frame(capture: cv2.VideoCapture, frame_number: int):
    """Read a zero-based frame number and return its BGR image."""
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = capture.read()
    if not success or frame is None:
        raise OSError(f"Could not read frame {frame_number}.")
    return frame


def make_image_figure(frame, window_title: str):
    """
    Open a window as large as the screen allows, shaped like the frame.

    A phone video is 2160 x 3840, so a square window wastes most of the
    space and leaves the bubble a few pixels wide. The window is given
    the same proportions as the video instead.
    """
    height, width = frame.shape[:2]
    figure_width = max(4.0, min(14.0, FIGURE_HEIGHT_IN * width / height))
    fig, axes = plt.subplots(figsize=(figure_width, FIGURE_HEIGHT_IN))
    try:
        fig.canvas.manager.set_window_title(window_title)
    except Exception:
        pass
    return fig, axes


def enable_scroll_zoom(axes, on_change=None):
    """
    Zoom with the mouse wheel, centred on the pointer.

    The magnifier of the toolbar is not usable for measuring: it swallows
    the click you meant as a measurement. With the wheel doing the zoom,
    the left button is always a measurement and never anything else.
    """
    def on_scroll(event):
        if event.inaxes is not axes:
            return
        if event.xdata is None or event.ydata is None:
            return
        factor = 1.0 / ZOOM_STEP if event.button == "up" else ZOOM_STEP
        x, y = event.xdata, event.ydata
        left, right = axes.get_xlim()
        bottom, top = axes.get_ylim()
        axes.set_xlim(x - (x - left) * factor, x + (right - x) * factor)
        axes.set_ylim(y + (bottom - y) * factor, y - (y - top) * factor)
        if on_change is not None:
            on_change()
        axes.figure.canvas.draw_idle()

    return axes.figure.canvas.mpl_connect("scroll_event", on_scroll)


def try_read_frame(capture: cv2.VideoCapture, frame_number: int):
    """Like read_frame, but return None instead of raising."""
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = capture.read()
    return frame if success and frame is not None else None


def correct_frame_count(capture: cv2.VideoCapture, info: VideoInfo) -> VideoInfo:
    """
    Find how many frames can really be read.

    Containers routinely claim more frames than they hold, and a trimmed
    file is worse: the last frames are listed in the index but cannot be
    decoded at all. Trusting the claimed number means the clicking loop
    walks off the end of the video.

    The end is probed with a widening step and then narrowed down, which
    costs a handful of seeks instead of one per frame.
    """
    reported = info.total_frames
    if reported <= 1:
        return info
    if try_read_frame(capture, reported - 1) is not None:
        return info

    # Walk backwards with a doubling step until a frame reads.
    good = -1
    bad = reported - 1
    step = 1
    while True:
        candidate = reported - 1 - step
        if candidate < 0:
            break
        if try_read_frame(capture, candidate) is not None:
            good = candidate
            break
        bad = candidate
        step *= 2

    # The doubling may overshoot past the start of the video, so the very
    # first frame still has to be tried before giving up.
    if good < 0 and bad > 0 and try_read_frame(capture, 0) is not None:
        good = 0

    if good < 0:
        print(
            f"Warning: no frame of this video could be read; keeping the "
            f"reported count of {reported}."
        )
        return info

    # Narrow the gap between the last frame that reads and the first that
    # does not.
    while bad - good > 1:
        middle = (good + bad) // 2
        if try_read_frame(capture, middle) is not None:
            good = middle
        else:
            bad = middle

    usable = good + 1
    print(
        f"Note: the file claims {reported} frames but only {usable} can be "
        f"read (frames {usable}-{reported - 1} are unreadable, which is "
        f"common in a trimmed video). Using {usable}."
    )
    return VideoInfo(info.fps, usable, info.width, info.height)


def calibration_path(video_name: str) -> Path:
    return Path(__file__).parent / f"calibration_{video_name}.json"


def save_calibration(calibration: dict, video_name: str) -> Path:
    """Save calibration details beside this script."""
    path = calibration_path(video_name)
    with path.open("w", encoding="utf-8") as calibration_file:
        json.dump(calibration, calibration_file, indent=2, default=json_safe)
    return path


def load_calibration(video_name: str, info: VideoInfo) -> dict:
    """Load a saved calibration and verify it matches this video."""
    path = calibration_path(video_name)
    try:
        with path.open(encoding="utf-8") as calibration_file:
            calibration = json.load(calibration_file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load calibration file {path}: {error}") from error

    if not isinstance(calibration, dict) or (
        calibration.get("video_name") != video_name
        or calibration.get("video_width") != info.width
        or calibration.get("video_height") != info.height
        or not isinstance(calibration.get("scale_cm_per_pixel"), (int, float))
        or not math.isfinite(calibration["scale_cm_per_pixel"])
        or calibration["scale_cm_per_pixel"] <= 0
    ):
        raise ValueError(f"Calibration file does not match this video: {path}")

    # Calibration files written before uncertainties were added carry no
    # sigma; rebuild it from the distance and length they do contain.
    if "relative_scale_uncertainty" not in calibration:
        d_pixels = float(calibration.get("d_pixels", 0.0))
        length_cm = float(calibration.get("L_cm", 0.0))
        if d_pixels > 0 and length_cm > 0:
            sigma_d_pixels = math.sqrt(2.0) * CLICK_SIGMA_PX
            relative = math.hypot(
                CALIBRATION_SIGMA_CM / length_cm, sigma_d_pixels / d_pixels
            )
            calibration["sigma_d_pixels"] = sigma_d_pixels
            calibration["sigma_L_cm"] = CALIBRATION_SIGMA_CM
            calibration["relative_scale_uncertainty"] = relative
            calibration["sigma_scale_cm_per_pixel"] = (
                calibration["scale_cm_per_pixel"] * relative
            )
            print(
                f"Added the missing uncertainty to the stored calibration: "
                f"{100 * relative:.2f} %"
            )
            save_calibration(calibration, video_name)
        else:
            raise ValueError(
                f"The saved calibration in {path} has no uncertainty and "
                f"cannot be repaired. Recalibrate (press 'c')."
            )
    return calibration


def calibrate_scale(
    capture: cv2.VideoCapture, info: VideoInfo, video_name: str
) -> dict:
    """Measure a known ruler distance and save its pixel scale."""
    if CALIBRATION_FRAME < 0 or CALIBRATION_FRAME >= info.total_frames:
        raise ValueError(
            f"CALIBRATION_FRAME {CALIBRATION_FRAME} is out of range "
            f"(0-{info.total_frames - 1})."
        )

    frame = cv2.cvtColor(read_frame(capture, CALIBRATION_FRAME), cv2.COLOR_BGR2RGB)
    fig, axes = make_image_figure(frame, f"{video_name} - calibration")
    axes.imshow(frame)
    axes.set_title(f"{video_name} - Calibration frame {CALIBRATION_FRAME}")
    axes.set_xlabel("X (pixels)")
    axes.set_ylabel("Y (pixels)")
    fig.tight_layout()
    enable_scroll_zoom(axes)
    print("Click the two ends of a distance whose real length you know.")
    print("Use the LONGEST one available: the uncertainty of the scale is")
    print("roughly (your reading error) / (that length), so a 5 cm reference")
    print("is about three times better than a 1.7 cm one.")
    print("Zoom with the MOUSE WHEEL, centred wherever the pointer is.")
    print("Do not use the magnifier of the toolbar: it would eat your click.")
    print("Every left click is a measurement; right click undoes the last one.")
    try:
        ruler_points = plt.ginput(2, timeout=0)
        if len(ruler_points) != 2:
            raise ValueError("Calibration requires two ruler clicks.")
        point_1, point_2 = ruler_points
        axes.plot(
            [point_1[0], point_2[0]],
            [point_1[1], point_2[1]],
            "r+-",
            markersize=8,
        )
        fig.canvas.draw()
        plt.pause(0.5)
    finally:
        plt.close(fig)

    d_pixels = math.dist(point_1, point_2)
    if d_pixels <= 0:
        raise ValueError("The two calibration points must be different.")

    while True:
        try:
            length_cm = float(input("Real distance between the points (cm): "))
            if not math.isfinite(length_cm) or length_cm <= 0:
                raise ValueError
            break
        except ValueError:
            print("Enter a positive distance in centimetres.")

    # Two independent clicks, each off by about CLICK_SIGMA_PX.
    sigma_d_pixels = math.sqrt(2.0) * CLICK_SIGMA_PX
    scale = length_cm / d_pixels
    relative_scale = math.hypot(
        CALIBRATION_SIGMA_CM / length_cm, sigma_d_pixels / d_pixels
    )

    calibration = {
        "video_name": video_name,
        "video_width": info.width,
        "video_height": info.height,
        "point_1": list(point_1),
        "point_2": list(point_2),
        "d_pixels": d_pixels,
        "sigma_d_pixels": sigma_d_pixels,
        "L_cm": length_cm,
        "sigma_L_cm": CALIBRATION_SIGMA_CM,
        "scale_cm_per_pixel": scale,
        "sigma_scale_cm_per_pixel": scale * relative_scale,
        "relative_scale_uncertainty": relative_scale,
    }
    print(f"Point 1: ({point_1[0]:.2f}, {point_1[1]:.2f}) pixels")
    print(f"Point 2: ({point_2[0]:.2f}, {point_2[1]:.2f}) pixels")
    print(f"d_pixels: {d_pixels:.2f} +/- {sigma_d_pixels:.2f}")
    print(f"L_cm: {length_cm:g} +/- {CALIBRATION_SIGMA_CM:g}")
    print(
        f"s: {scale:.9f} +/- {scale * relative_scale:.9f} cm/pixel "
        f"({100 * relative_scale:.2f} %)"
    )
    print(f"Check: 100 pixels correspond to {100 * scale:.4f} cm")
    if relative_scale > CALIBRATION_MAX_RELATIVE_UNCERTAINTY:
        longer_cm = 3.0 * length_cm
        longer_relative = math.hypot(
            CALIBRATION_SIGMA_CM / longer_cm,
            sigma_d_pixels / (longer_cm / scale),
        )
        print(
            f"Warning: {100 * relative_scale:.2f} % is a lot for a scale "
            f"factor, and it is caused by the reference being short. "
            f"A reference of about {longer_cm:g} cm would give "
            f"{100 * longer_relative:.2f} %."
        )
    path = save_calibration(calibration, video_name)
    print(f"Saved calibration to {path}")
    return calibration


def get_calibration(capture: cv2.VideoCapture, info: VideoInfo, video_name: str):
    """Reuse an existing calibration or create a new one."""
    path = calibration_path(video_name)
    if not path.exists():
        return calibrate_scale(capture, info, video_name)

    if RECALIBRATE is True:
        print("RECALIBRATE is True, so a new calibration will be measured.")
        return calibrate_scale(capture, info, video_name)

    if RECALIBRATE is False:
        print(f"RECALIBRATE is False, so {path.name} is reused.")
        return load_calibration(video_name, info)

    if RECALIBRATE == "if_poor":
        stored = load_calibration(video_name, info)
        relative = stored["relative_scale_uncertainty"]
        if relative <= CALIBRATION_MAX_RELATIVE_UNCERTAINTY:
            print(
                f"Reusing the stored calibration: it is known to "
                f"{100 * relative:.2f} %, within the "
                f"{100 * CALIBRATION_MAX_RELATIVE_UNCERTAINTY:.0f} % asked for."
            )
            return stored
        print(
            f"The stored calibration is known only to {100 * relative:.2f} %, "
            f"worse than the {100 * CALIBRATION_MAX_RELATIVE_UNCERTAINTY:.0f} % "
            f"asked for, so it will be measured again."
        )
        print(
            f"It used a reference of {stored['L_cm']:g} cm; a longer one will "
            f"fix it. To keep the old value instead, set RECALIBRATE = False."
        )
        return calibrate_scale(capture, info, video_name)

    while True:
        choice = input(
            "Reuse saved calibration (r) or recalibrate (c)? "
        ).strip().lower()
        if choice == "r":
            return load_calibration(video_name, info)
        if choice == "c":
            return calibrate_scale(capture, info, video_name)
        print("Enter 'r' to reuse or 'c' to recalibrate.")


def pixels_to_cm(points: list[dict], scale_cm_per_pixel: float) -> list[dict]:
    """Add horizontal position and upward height in centimetres."""
    if not points:
        return points
    y_first = points[0]["y_pixel"]
    for point in points:
        point["x_cm"] = point["x_pixel"] * scale_cm_per_pixel
        point["height_cm"] = (y_first - point["y_pixel"]) * scale_cm_per_pixel
    return points


def show_frame(axes, frame, video_name: str, frame_number: int, time_s: float) -> None:
    """Show one correctly colored frame with pixel coordinates."""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    axes.clear()
    axes.imshow(frame_rgb)
    axes.set_title(f"{video_name} - Frame {frame_number} - t = {time_s:.3f} s")
    axes.set_xlabel("X (pixels)")
    axes.set_ylabel("Y (pixels)")


def compute_difference_image(
    frame,
    reference_frame,
    threshold: int = DIFF_THRESHOLD,
    kernel_size: int = MIN_BLOB_PX,
    filter_enabled: bool = FILTER_DIFFERENCE,
):
    """Return contrast-enhanced grayscale motion, optionally keeping wide blobs."""
    current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    reference_gray = cv2.cvtColor(reference_frame, cv2.COLOR_BGR2GRAY)
    if DIFF_BLUR:
        current_gray = cv2.GaussianBlur(
            current_gray, (DIFF_BLUR, DIFF_BLUR), 0
        )
        reference_gray = cv2.GaussianBlur(
            reference_gray, (DIFF_BLUR, DIFF_BLUR), 0
        )
    difference = cv2.absdiff(current_gray, reference_gray)
    amplified = np.clip(
        difference.astype(np.float32) * DIFF_GAIN, 0, 255
    ).astype(np.uint8)
    if not filter_enabled:
        return amplified

    _, mask = cv2.threshold(amplified, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.bitwise_and(amplified, amplified, mask=mask)


def collect_clicks(capture: cv2.VideoCapture, info: VideoInfo, video_name: str):
    """Collect one bubble-centre click per selected frame."""
    end_frame = info.total_frames - 1 if END_FRAME is None else END_FRAME
    if FRAME_STEP <= 0:
        raise ValueError("FRAME_STEP must be greater than zero.")
    if START_FRAME < 0 or START_FRAME >= info.total_frames:
        raise ValueError(
            f"START_FRAME {START_FRAME} is out of range "
            f"(0-{info.total_frames - 1})."
        )
    if end_frame < 0 or end_frame >= info.total_frames:
        raise ValueError(
            f"END_FRAME {end_frame} is out of range (0-{info.total_frames - 1})."
        )
    if end_frame < START_FRAME:
        raise ValueError("END_FRAME must not be less than START_FRAME.")
    if DIFF_MODE not in ("previous", "background"):
        raise ValueError('DIFF_MODE must be "previous" or "background".')
    if DIFF_BLUR < 0 or (DIFF_BLUR > 0 and DIFF_BLUR % 2 == 0):
        raise ValueError("DIFF_BLUR must be zero or a positive odd number.")
    if DIFF_GAIN < 0:
        raise ValueError("DIFF_GAIN must not be negative.")
    if DIFF_THRESHOLD < 0 or DIFF_THRESHOLD > 255:
        raise ValueError("DIFF_THRESHOLD must be between 0 and 255.")
    if MIN_BLOB_PX <= 0 or MIN_BLOB_PX % 2 == 0:
        raise ValueError("MIN_BLOB_PX must be a positive odd number.")
    if ROI_HALF_SIZE <= 0:
        raise ValueError("ROI_HALF_SIZE must be greater than zero.")
    if DIFF_MODE == "background" and not 0 <= BACKGROUND_FRAME < info.total_frames:
        raise ValueError(
            f"BACKGROUND_FRAME {BACKGROUND_FRAME} is out of range "
            f"(0-{info.total_frames - 1})."
        )

    frame_numbers = list(range(START_FRAME, end_frame + 1, FRAME_STEP))
    points = []
    current_index = 0
    panel_count = 2 if SHOW_DIFFERENCE else 1
    figure_width = max(
        5.0,
        min(16.0, FIGURE_HEIGHT_IN * panel_count * info.width / info.height),
    )
    fig, (axes, difference_axes) = plt.subplots(
        1, 2, figsize=(figure_width, FIGURE_HEIGHT_IN)
    )
    try:
        fig.canvas.manager.set_window_title(f"{video_name} - bubble centres")
    except Exception:
        pass
    difference_visible = SHOW_DIFFERENCE
    filter_enabled = FILTER_DIFFERENCE
    zoom_enabled = True
    # View set by the mouse wheel. While it is not None it overrides the
    # automatic framing, and it survives moving to the next frame, so a
    # zoomed-in view stays put while you click your way through.
    manual_view = None
    difference_axes.set_visible(difference_visible)
    current_frame = None
    current_time_s = 0.0
    current_reference = None
    background_frame = (
        read_frame(capture, BACKGROUND_FRAME)
        if DIFF_MODE == "background"
        else None
    )
    action = None

    def set_panel_layout():
        if difference_visible:
            axes.set_position((0.04, 0.1, 0.44, 0.82))
            difference_axes.set_position((0.52, 0.1, 0.44, 0.82))
        else:
            axes.set_position((0.08, 0.1, 0.84, 0.82))

    def draw_current_frame(frame_number: int, frame) -> None:
        show_frame(axes, frame, video_name, frame_number, current_time_s)
        if difference_visible:
            difference_axes.clear()
            if current_reference is None:
                difference_axes.imshow(
                    np.zeros(frame.shape[:2], dtype=np.uint8),
                    cmap="gray",
                    vmin=0,
                    vmax=255,
                )
                difference_axes.set_title("Difference - no previous frame")
            else:
                difference_axes.imshow(
                    compute_difference_image(
                        frame,
                        current_reference,
                        DIFF_THRESHOLD,
                        MIN_BLOB_PX,
                        filter_enabled,
                    ),
                    cmap="gray",
                    vmin=0,
                    vmax=255,
                )
                difference_axes.set_title(
                    f"Difference - {DIFF_MODE}"
                    + (" (filtered)" if filter_enabled else "")
                )
            difference_axes.set_xlabel("X (pixels)")
            difference_axes.set_ylabel("Y (pixels)")

        if points:
            previous_x = points[-1]["x_pixel"]
            previous_y = points[-1]["y_pixel"]
            for panel in (axes, difference_axes):
                panel.plot(
                    previous_x,
                    previous_y,
                    marker="o",
                    markerfacecolor="none",
                    markeredgecolor="yellow",
                    markersize=9,
                    linestyle="none",
                )

        height, width = frame.shape[:2]
        if manual_view is not None:
            for panel in (axes, difference_axes):
                panel.set_xlim(*manual_view[0])
                panel.set_ylim(*manual_view[1])
            set_panel_layout()
            return
        if zoom_enabled and points:
            center_x = points[-1]["x_pixel"]
            center_y = points[-1]["y_pixel"]
            x_min = max(0, center_x - ROI_HALF_SIZE)
            x_max = min(width, center_x + ROI_HALF_SIZE)
            y_min = max(0, center_y - ROI_HALF_SIZE)
            y_max = min(height, center_y + ROI_HALF_SIZE)
        else:
            x_min, x_max = 0, width
            y_min, y_max = 0, height
        for panel in (axes, difference_axes):
            panel.set_xlim(x_min, x_max)
            panel.set_ylim(y_max, y_min)
        set_panel_layout()

    def on_click(event):
        nonlocal action
        if (
            action is None
            and event.inaxes in (axes, difference_axes)
            and event.button == 1
        ):
            if event.xdata is not None and event.ydata is not None:
                action = ("click", event.xdata, event.ydata)
                axes.plot(event.xdata, event.ydata, "r+", markersize=8)
                difference_axes.plot(
                    event.xdata, event.ydata, "r+", markersize=8
                )
                fig.canvas.draw()

    def on_scroll(event):
        """Zoom with the wheel, so the left button only ever measures."""
        nonlocal manual_view
        if event.inaxes not in (axes, difference_axes):
            return
        if event.xdata is None or event.ydata is None:
            return
        factor = 1.0 / ZOOM_STEP if event.button == "up" else ZOOM_STEP
        x, y = event.xdata, event.ydata
        left, right = event.inaxes.get_xlim()
        bottom, top = event.inaxes.get_ylim()
        new_x = (x - (x - left) * factor, x + (right - x) * factor)
        new_y = (y + (bottom - y) * factor, y - (y - top) * factor)
        manual_view = (new_x, new_y)
        for panel in (axes, difference_axes):
            panel.set_xlim(*new_x)
            panel.set_ylim(*new_y)
        fig.canvas.draw_idle()

    def on_key(event):
        nonlocal action, difference_visible, filter_enabled, zoom_enabled
        nonlocal manual_view
        if event.key == "d":
            difference_visible = not difference_visible
            difference_axes.set_visible(difference_visible)
            set_panel_layout()
            fig.canvas.draw()
        elif event.key == "m":
            filter_enabled = not filter_enabled
            if current_frame is not None:
                draw_current_frame(frame_numbers[current_index], current_frame)
            fig.canvas.draw()
        elif event.key == "f":
            # Give the automatic framing back control of the view.
            manual_view = None
            zoom_enabled = not zoom_enabled
            if current_frame is not None:
                draw_current_frame(frame_numbers[current_index], current_frame)
            fig.canvas.draw()
        elif action is None and event.key in ("s", "u", "q"):
            action = (event.key,)

    def on_close(_):
        nonlocal action
        if action is None:
            action = ("q",)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", on_close)
    plt.show(block=False)
    print(
        "Click the bubble centre; s=skip, u=undo, q=finish, "
        "d=toggle difference, f=reset the view, m=toggle filter."
    )
    print(
        "Zoom with the MOUSE WHEEL, centred on the pointer. Do not use the "
        "magnifier of the toolbar: it would swallow the click you meant as "
        "a measurement. A view you set with the wheel stays as you move "
        "from frame to frame; press f to hand the framing back."
    )

    try:
        while current_index < len(frame_numbers) and plt.fignum_exists(fig.number):
            frame_number = frame_numbers[current_index]
            # A frame that cannot be decoded must never cost you the clicks
            # you have already made: stop here and keep them.
            frame = try_read_frame(capture, frame_number)
            if frame is None:
                print(
                    f"\nFrame {frame_number} could not be read, so the video "
                    f"ends here. Keeping the {len(points)} point"
                    f"{'' if len(points) == 1 else 's'} already clicked."
                )
                break
            current_cv_time_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            action = None
            current_frame = frame
            current_time_s = current_cv_time_s
            if current_index == 0:
                current_reference = None
            elif DIFF_MODE == "previous":
                current_reference = try_read_frame(
                    capture, frame_number - FRAME_STEP
                )
            else:
                current_reference = background_frame
            draw_current_frame(frame_number, frame)
            fig.canvas.draw()

            while action is None and plt.fignum_exists(fig.number):
                plt.pause(0.1)

            if action is None or action[0] == "q":
                break
            if action[0] == "click":
                points.append(
                    {
                        "frame": frame_number,
                        # The real timestamp the video itself carries. Phone
                        # videos often have a VARIABLE frame rate, so
                        # frame_number / fps is not the true instant and
                        # would distort every velocity.
                        "time_s": current_cv_time_s,
                        "nominal_time_s": frame_number / info.fps,
                        "x_pixel": action[1],
                        "y_pixel": action[2],
                    }
                )
                current_index += 1
            elif action[0] == "s":
                current_index += 1
            elif action[0] == "u":
                if points:
                    undone_frame = points.pop()["frame"]
                    current_index = frame_numbers.index(undone_frame)
                elif current_index > 0:
                    current_index -= 1
    finally:
        plt.close(fig)

    return points


def load_saved_clicks(video_name: str):
    """
    Offer the clicks already saved for this video.

    collect_clicks writes raw_clicks_<video>.csv the moment the clicking
    ends, precisely so that a later failure cannot destroy it. Reading it
    back turns a crash in the analysis into a thirty-second re-run rather
    than another twenty minutes of clicking.
    """
    if REUSE_SAVED_CLICKS is False:
        return None
    path = results_path(video_name) / f"raw_clicks_{video_name}.csv"
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as saved_file:
            rows = list(csv.DictReader(saved_file))
    except (OSError, csv.Error):
        return None
    points = []
    for row in rows:
        try:
            points.append({
                "frame": int(row["frame"]),
                "time_s": float(row["time_s"]),
                "nominal_time_s": float(row["nominal_time_s"]),
                "x_pixel": float(row["x_pixel"]),
                "y_pixel": float(row["y_pixel"]),
            })
        except (KeyError, TypeError, ValueError):
            return None
    if not points:
        return None
    print(
        f"\n{len(points)} clicked points are already saved for this video "
        f"in {path.name}"
    )
    print(
        f"  frames {points[0]['frame']} to {points[-1]['frame']}, "
        f"{points[-1]['time_s'] - points[0]['time_s']:.2f} s of trajectory"
    )
    if REUSE_SAVED_CLICKS is True:
        print("  reusing them (REUSE_SAVED_CLICKS is True)")
        return points
    answer = input("  reuse them instead of clicking again? [Y/n]: ").strip().lower()
    if answer in ("", "y", "yes"):
        return points
    print("  clicking again; the file will be overwritten when you finish")
    return None


def compute_relative_time(points: list[dict]) -> None:
    """Add time relative to the first recorded point."""
    if not points:
        return
    first_time = points[0]["time_s"]
    for point in points:
        point["time_rel_s"] = point["time_s"] - first_time


def check_timestamps(points: list[dict], fps: float) -> None:
    """
    Report how far the real timestamps are from frame_number / fps.

    The analysis always uses the real timestamps. This check only tells you
    how wrong the naive frame_number / fps would have been, which is what
    matters for the velocities: it is the spacing between consecutive
    instants, not the absolute time, that sets every velocity.
    """
    if len(points) < 2:
        print("Not enough clicked frames to check the timestamps.")
        return

    real = np.array([point["time_s"] for point in points])
    nominal = np.array([point["nominal_time_s"] for point in points])
    print(
        f"Timestamps: largest difference between the real time and "
        f"frame/fps is {np.max(np.abs(real - nominal)):.4f} s"
    )

    real_steps = np.diff(real)
    nominal_steps = np.diff(nominal)
    usable = real_steps > 0
    if not np.any(usable):
        return
    error = np.max(np.abs(nominal_steps[usable] / real_steps[usable] - 1))
    print(
        f"            using frame/fps would have distorted the time steps, "
        f"and therefore the velocities, by up to {100 * error:.1f} %"
    )
    if error > 0.02:
        print(
            "            this video has a VARIABLE frame rate; the real "
            "timestamps are being used, as they must be."
        )


def compute_velocity(points: list[dict]) -> None:
    """Add vertical velocity in cm/s using finite differences."""
    if not points:
        return
    times = np.array([point["time_rel_s"] for point in points])
    heights = np.array([point["height_cm"] for point in points])
    if len(points) == 1:
        velocities = np.array([np.nan])
    else:
        velocities = np.gradient(heights, times)
    for point, velocity in zip(points, velocities):
        point["velocity_cm_s"] = float(velocity)


def results_path(video_name: str) -> Path:
    return Path(__file__).parent / f"results_{video_name}"


def plot_position(
    points: list[dict], video_name: str, output_dir: Path
) -> Path:
    """Plot and save bubble height against relative time."""
    fig, axes = plt.subplots()
    axes.plot(
        [point["time_rel_s"] for point in points],
        [point["height_cm"] for point in points],
        "o-",
    )
    axes.set_title(f"{video_name} - Position versus time")
    axes.set_xlabel("Time [s]")
    axes.set_ylabel("Height [cm]")
    axes.grid(True)
    path = output_dir / f"position_vs_time_{video_name}.png"
    fig.savefig(path, dpi=200)
    return path


def plot_velocity(
    points: list[dict], video_name: str, output_dir: Path
) -> tuple[Axes, Path]:
    """Plot and save vertical velocity against relative time."""
    fig, axes = plt.subplots()
    axes.plot(
        [point["time_rel_s"] for point in points],
        [point["velocity_cm_s"] for point in points],
        "o-",
    )
    axes.set_title(f"{video_name} - Velocity versus time")
    axes.set_xlabel("Time [s]")
    axes.set_ylabel("Velocity [cm/s]")
    axes.grid(True)
    path = output_dir / f"velocity_vs_time_{video_name}.png"
    fig.savefig(path, dpi=200)
    return axes, path


def find_plateau(points: list[dict], sigma_height_cm: float,
                 min_points: int = MIN_PLATEAU_POINTS,
                 curvature_sigma: float = PLATEAU_CURVATURE_SIGMA):
    """
    Find the longest stretch of the trajectory that is a straight line.

    A bubble at terminal velocity draws a straight line on a height
    against time plot. Everything else bends it: entering the field of
    view, approaching the free surface, a liquid whose viscosity is not
    the same all the way up. So every contiguous stretch of the record
    is fitted with a parabola, and a stretch is kept only while its
    curvature is too small to be told apart from the scatter of your own
    clicking. Among the stretches that survive, the longest one wins.

    This is done on the positions, never on the point-to-point velocity:
    differentiating a few clicked points amplifies the clicking noise so
    much that a perfectly constant velocity looks ragged on screen.
    """
    times = np.array([point["time_rel_s"] for point in points], dtype=float)
    heights = np.array([point["height_cm"] for point in points], dtype=float)
    n = len(times)
    if n < min_points:
        return None

    best = None
    for start in range(0, n - min_points + 1):
        for stop in range(start + min_points, n + 1):
            window_t = times[start:stop]
            window_h = heights[start:stop]
            quadratic, quad_cov = np.polyfit(window_t, window_h, 2, cov=True)
            curvature = 2 * quadratic[0]
            sigma_curvature = 2 * math.sqrt(quad_cov[0, 0])
            if sigma_curvature <= 0:
                continue
            if abs(curvature) > curvature_sigma * sigma_curvature:
                continue            # the stretch visibly bends
            line, line_cov = np.polyfit(window_t, window_h, 1, cov=True)
            residual = window_h - np.polyval(line, window_t)
            rms = float(residual.std(ddof=2))
            if sigma_height_cm > 0 and rms > 3.0 * sigma_height_cm:
                continue            # scatters far more than clicking does
            sigma_slope = math.sqrt(line_cov[0, 0])
            score = (stop - start, -sigma_slope)
            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "first_index": start,
                    "last_index": stop - 1,
                    "number_of_points": stop - start,
                    "start_s": float(window_t[0]),
                    "end_s": float(window_t[-1]),
                    "slope_cm_s": float(line[0]),
                    "sigma_slope_cm_s": float(sigma_slope),
                    "residual_rms_cm": rms,
                    "curvature_cm_s2": float(curvature),
                    "sigma_curvature_cm_s2": float(sigma_curvature),
                }
    return best


def select_segment_automatically(points: list[dict], calibration: dict):
    """Pick the constant-speed stretch without asking anything."""
    sigma_height_cm = CLICK_SIGMA_PX * calibration["scale_cm_per_pixel"]
    plateau = find_plateau(points, sigma_height_cm)
    if plateau is None:
        return None

    scale = calibration["scale_cm_per_pixel"]
    print(
        f"\nConstant-speed stretch found automatically: "
        f"t = {plateau['start_s']:.3f} to {plateau['end_s']:.3f} s, "
        f"{plateau['number_of_points']} of {len(points)} points"
    )
    print(
        f"  slope      {plateau['slope_cm_s']:.4f} +- "
        f"{plateau['sigma_slope_cm_s']:.4f} cm/s"
    )
    print(
        f"  residual   {plateau['residual_rms_cm']:.4f} cm = "
        f"{plateau['residual_rms_cm'] / scale:.1f} px, against the "
        f"{CLICK_SIGMA_PX:.0f} px expected from clicking"
    )
    print(
        f"  curvature  {plateau['curvature_cm_s2']:+.4f} +- "
        f"{plateau['sigma_curvature_cm_s2']:.4f} cm/s2 "
        f"({abs(plateau['curvature_cm_s2']) / plateau['sigma_curvature_cm_s2']:.1f} "
        f"sigma, so not distinguishable from noise)"
    )

    # Say plainly how much of the record was left out, and why that matters.
    left_out = len(points) - plateau["number_of_points"]
    if left_out:
        whole = np.polyfit(
            [p["time_rel_s"] for p in points],
            [p["height_cm"] for p in points], 1)[0]
        print(
            f"  {left_out} point(s) outside this stretch were excluded: the "
            f"bubble was not moving at a constant speed there."
        )
        print(
            f"  Fitting the whole record instead would have given "
            f"{whole:.4f} cm/s, "
            f"{100 * (whole / plateau['slope_cm_s'] - 1):+.1f} % away. Worth a "
            f"sentence in the report."
        )

    segment = points[plateau["first_index"]:plateau["last_index"] + 1]
    return plateau["start_s"], plateau["end_s"], segment


def select_segment(points: list[dict], video_name: str, calibration: dict):
    """Choose the constant-speed stretch, automatically or by hand."""
    if str(PLATEAU_DETECTION).lower() == "auto":
        found = select_segment_automatically(points, calibration)
        if found is not None:
            return found
        print(
            "\nNo stretch of constant speed could be found automatically "
            "(the trajectory bends everywhere, or there are too few points). "
            "Falling back to choosing it by hand."
        )
    return select_segment_manually(points, video_name)


def select_segment_manually(points: list[dict], video_name: str):
    """Select a time interval containing at least three measured points."""
    times = [point["time_rel_s"] for point in points]
    heights = [point["height_cm"] for point in points]
    fig, axes = plt.subplots()
    axes.plot(times, heights, "o-")
    axes.set_title(f"{video_name} - Select constant-speed segment")
    axes.set_xlabel("Time [s]")
    axes.set_ylabel("Height [cm]")
    axes.grid(True)
    plt.show(block=False)

    try:
        while True:
            print("Click the start and end times of the constant-speed segment.")
            selected = plt.ginput(2, timeout=0)
            if len(selected) != 2:
                raise ValueError("Segment selection was cancelled.")
            start_time, end_time = sorted((selected[0][0], selected[1][0]))
            segment = [
                point
                for point in points
                if start_time <= point["time_rel_s"] <= end_time
            ]
            if len(segment) >= 3:
                return start_time, end_time, segment
            print(
                f"Select a wider segment: only {len(segment)} data points "
                "are inside; at least 3 are required."
            )
    finally:
        plt.close(fig)


def add_segment_to_velocity_plot(
    axes: Axes,
    plot_path: Path,
    start_time: float,
    end_time: float,
    vt_cm_s: float,
) -> None:
    """Mark the selected interval and terminal velocity on its plot."""
    axes.axvspan(start_time, end_time, alpha=0.2, label="Selected segment")
    axes.axhline(vt_cm_s, color="tab:red", linestyle="--", label="Fitted vt")
    axes.legend()
    axes.figure.savefig(plot_path, dpi=200)


def fit_terminal_velocity(
    segment: list[dict], start_time: float, end_time: float
) -> dict:
    """Fit height versus time and calculate terminal-velocity statistics."""
    times = np.array([point["time_rel_s"] for point in segment])
    heights = np.array([point["height_cm"] for point in segment])
    coefficients, covariance = np.polyfit(times, heights, 1, cov=True)
    vt_cm_s, intercept_cm = coefficients
    fitted_heights = np.polyval(coefficients, times)
    residual_sum = np.sum((heights - fitted_heights) ** 2)
    total_sum = np.sum((heights - np.mean(heights)) ** 2)
    r_squared = 1 - residual_sum / total_sum if total_sum > 0 else float("nan")
    velocities = np.array([point["velocity_cm_s"] for point in segment])

    return {
        "segment_start_s": float(start_time),
        "segment_end_s": float(end_time),
        "number_of_points": len(segment),
        "vt_cm_s": float(vt_cm_s),
        "vt_m_s": float(vt_cm_s / 100),
        "slope_standard_error": float(np.sqrt(covariance[0, 0])),
        "intercept_cm": float(intercept_cm),
        "r_squared": float(r_squared),
        "mean_velocity_cm_s": float(np.mean(velocities)),
        "velocity_standard_deviation_cm_s": float(np.std(velocities)),
    }


def plot_fit(
    points: list[dict],
    segment: list[dict],
    fit: dict,
    video_name: str,
    output_dir: Path,
) -> Path:
    """Plot all measured positions, selected points, and the fitted line."""
    times = np.array([point["time_rel_s"] for point in points])
    heights = np.array([point["height_cm"] for point in points])
    fit_times = np.array([point["time_rel_s"] for point in segment])
    fitted_heights = fit["vt_cm_s"] * fit_times + fit["intercept_cm"]

    fig, axes = plt.subplots()
    axes.plot(times, heights, "o", label="Measured data")
    axes.plot(
        fit_times,
        [point["height_cm"] for point in segment],
        "o",
        markersize=9,
        label="Selected segment",
    )
    axes.plot(
        fit_times,
        fitted_heights,
        "-",
        label=f"Fit: vt = {fit['vt_cm_s']:.4f} cm/s",
    )
    axes.set_title(f"{video_name} - Terminal velocity fit")
    axes.set_xlabel("Time [s]")
    axes.set_ylabel("Height [cm]")
    axes.grid(True)
    axes.legend()
    path = output_dir / f"terminal_velocity_fit_{video_name}.png"
    fig.savefig(path, dpi=200)
    return path


def save_results(
    points: list[dict],
    calibration: dict,
    fit: dict,
    video_name: str,
    fps: float,
    position_plot: Path,
    velocity_plot: Path,
    fit_plot: Path,
) -> dict[str, Path]:
    """Save analysis data and calibration in the per-video results folder."""
    output_dir = results_path(video_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_points_csv(points, video_name, output_dir)
    calibration_output = output_dir / f"calibration_{video_name}.json"
    shutil.copy2(calibration_path(video_name), calibration_output)
    terminal_data = {
        "video_name": video_name,
        "fps": fps,
        "scale_cm_per_pixel": calibration["scale_cm_per_pixel"],
        "segment_start_s": fit["segment_start_s"],
        "segment_end_s": fit["segment_end_s"],
        "number_of_points": fit["number_of_points"],
        "vt_cm_s": fit["vt_cm_s"],
        "vt_m_s": fit["vt_m_s"],
        "slope_standard_error": fit["slope_standard_error"],
        "r_squared": fit["r_squared"],
        "mean_velocity_cm_s": fit["mean_velocity_cm_s"],
    }
    terminal_path = output_dir / f"terminal_velocity_{video_name}.json"
    with terminal_path.open("w", encoding="utf-8") as terminal_file:
        json.dump(terminal_data, terminal_file, indent=2, default=json_safe)
    return {
        "results_folder": output_dir,
        "csv": csv_path,
        "calibration": calibration_output,
        "terminal_velocity": terminal_path,
        "position_plot": position_plot,
        "velocity_plot": velocity_plot,
        "fit_plot": fit_plot,
    }


def velocity_at_frame(points, frame_number: int):
    """
    The clicked velocity record, interpolated at an arbitrary frame.

    Used only by the coherence test below, never by the result itself.
    """
    if not points:
        return None
    pairs = sorted(
        (point["frame"], point["velocity_cm_s"])
        for point in points
        if point.get("velocity_cm_s") is not None and point["velocity_cm_s"] > 0
    )
    if not pairs:
        return None
    frames = np.array([pair[0] for pair in pairs], dtype=float)
    speeds = np.array([pair[1] for pair in pairs], dtype=float)
    return float(np.interp(frame_number, frames, speeds))


def suggest_radius_frames(segment_frames, total_frames: int, count: int):
    """Evenly spaced frames across the stretch the velocity came from."""
    if segment_frames is None:
        first, last = 0, total_frames - 1
    else:
        first, last = segment_frames
    first = max(0, int(first))
    last = min(total_frames - 1, int(last))
    if last <= first:
        return [first] * count
    if count == 1:
        return [(first + last) // 2]
    return [
        int(round(first + (last - first) * index / (count - 1)))
        for index in range(count)
    ]


def required_diameter_px(number_of_measurements: int) -> float:
    """
    How wide the bubble must be, in pixels, for TARGET_MU_PRECISION.

    mu is proportional to R^2, so sigma_mu/mu = 2 sigma_R/R. The radius
    is half a diameter measured with two clicks, and averaging N frames
    divides the scatter by sqrt(N):

        sigma_mu/mu = 2 * (sigma_click * sqrt(2) / sqrt(N)) / diameter_px
    """
    sigma_diameter_px = CLICK_SIGMA_PX * math.sqrt(2.0)
    wanted_relative_radius = TARGET_MU_PRECISION / 2.0
    return sigma_diameter_px / (
        wanted_relative_radius * math.sqrt(max(1, number_of_measurements))
    )


def check_radius_coherence(
    measurements, points, segment_frames=None, plateau_velocity_cm_s=None
) -> list[dict]:
    """
    Test the radii against the velocity record.

    In Stokes flow v is proportional to R^2, so the velocity measured at
    each frame predicts the diameter there. Writing the prediction
    relative to the whole set,

        d_i / sqrt(v_i) = constant

    the median of that ratio is the best estimate of the constant, and
    anything far from it is a mis-clicked edge rather than a bubble that
    changed size. A bubble cannot change diameter by tens of per cent in
    one second: over 20 cm of liquid the hydrostatic expansion is a few
    tenths of a per cent.

    Which velocity to compare against matters. Inside the constant-speed
    stretch the fitted slope is used, not the point-to-point velocity,
    for two reasons. The stretch was chosen precisely because the speed
    is constant there, so the fitted value is the best estimate of it;
    and the point-to-point velocity is a difference between neighbouring
    clicks, so it carries the full click noise and, at the last point of
    the stretch, it reaches forward into whatever happens next. When the
    bubble stops at the surface just beyond the stretch, that last
    velocity collapses and would condemn a perfectly good radius.

    Outside the stretch there is no fitted value, so the interpolated
    record is used and v ~ R^2 does the work.
    """
    rows = []
    ratios = []
    for measurement in measurements:
        inside = (
            segment_frames is not None
            and plateau_velocity_cm_s is not None
            and plateau_velocity_cm_s > 0
            and segment_frames[0] <= measurement["frame"] <= segment_frames[1]
        )
        if inside:
            speed = float(plateau_velocity_cm_s)
            source = "fitted"
        else:
            speed = velocity_at_frame(points, measurement["frame"])
            source = "clicked"
        if speed is None or speed <= 0:
            speed = None
            source = "none"
            ratio = measurement["diameter_px"]
        else:
            ratio = measurement["diameter_px"] / math.sqrt(speed)
        ratios.append(ratio)
        rows.append({
            "measurement": measurement,
            "velocity_cm_s": speed,
            "velocity_source": source,
        })
    reference = float(np.median(ratios))
    for row, ratio in zip(rows, ratios):
        speed = row["velocity_cm_s"]
        if speed is None:
            predicted_px = reference
        else:
            predicted_px = reference * math.sqrt(speed)
        row["predicted_diameter_px"] = float(predicted_px)
        row["deviation"] = float(
            row["measurement"]["diameter_px"] / predicted_px - 1.0
            if predicted_px > 0 else 0.0
        )
        row["is_outlier"] = bool(
            abs(row["deviation"]) > RADIUS_COHERENCE_TOLERANCE
        )
    return rows


def measure_bubble_radius(
    capture: cv2.VideoCapture,
    total_frames: int,
    video_name: str,
    scale_cm_per_pixel: float,
    output_dir: Path,
    points=None,
    segment_frames=None,
    plateau_velocity_cm_s=None,
) -> tuple[dict, Path]:
    """Measure horizontal bubble diameters in several frames of the plateau."""
    measurements = []
    image_measurements = []
    suggestions = suggest_radius_frames(
        segment_frames, total_frames, RADIUS_FRAMES
    )

    print()
    print("Bubble radius. This is the measurement that decides the result:")
    print("mu is proportional to R squared, so a 10 % error in the radius is")
    print("a 20 % error in the viscosity.")
    if segment_frames is not None:
        print(
            f"  The velocity was fitted on frames {segment_frames[0]} to "
            f"{segment_frames[1]}. The radius has to be measured there too:"
        )
        print(
            "  outside that stretch the bubble was still accelerating, so its"
        )
        print("  size does not belong with the velocity you are going to use.")
    wanted_px = required_diameter_px(RADIUS_FRAMES)
    print(
        f"  For {100 * TARGET_MU_PRECISION:.0f} % in mu from "
        f"{RADIUS_FRAMES} measurements, the bubble needs to be at least "
        f"{wanted_px:.0f} px across at {scale_cm_per_pixel:.6f} cm/px, "
        f"i.e. {wanted_px * scale_cm_per_pixel * 10:.2f} mm."
    )
    print(
        f"  Suggested frames: "
        f"{', '.join(str(frame) for frame in suggestions)}  "
        f"(press Enter to accept the suggestion)."
    )

    for measurement_number in range(1, RADIUS_FRAMES + 1):
        suggested = suggestions[measurement_number - 1]
        while True:
            answer = input(
                f"Frame for radius measurement "
                f"{measurement_number}/{RADIUS_FRAMES} "
                f"[{suggested}]: "
            ).strip()
            if answer == "":
                frame_number = suggested
            else:
                try:
                    frame_number = int(answer)
                except ValueError:
                    print("Enter a valid integer frame number.")
                    continue
            if not 0 <= frame_number < total_frames:
                print(f"Frame number must be between 0 and {total_frames - 1}.")
                continue
            if (
                RADIUS_INSIDE_PLATEAU
                and segment_frames is not None
                and not segment_frames[0] <= frame_number <= segment_frames[1]
            ):
                print(
                    f"  Frame {frame_number} is outside the constant-speed "
                    f"stretch ({segment_frames[0]} to {segment_frames[1]}). "
                    f"Type 'y' to use it anyway, or another frame number."
                )
                if input("  use it anyway? [y/N]: ").strip().lower() != "y":
                    continue
            break

        frame = cv2.cvtColor(read_frame(capture, frame_number), cv2.COLOR_BGR2RGB)
        fig, axes = make_image_figure(
            frame, f"{video_name} - radius, frame {frame_number}"
        )
        axes.imshow(frame)
        axes.set_title(f"{video_name} - Radius measurement, frame {frame_number}")
        axes.set_xlabel("X (pixels)")
        axes.set_ylabel("Y (pixels)")
        fig.tight_layout()
        enable_scroll_zoom(axes)
        print("Click the two opposite horizontal edges of the bubble.")
        print("ZOOM IN HARD with the mouse wheel first. At full frame the")
        print("bubble is a few pixels wide and the click error swamps it.")
        try:
            clicked_points = plt.ginput(2, timeout=0)
            if len(clicked_points) != 2:
                raise ValueError("Radius measurement requires two edge clicks.")
            point_1, point_2 = clicked_points
            axes.plot(
                [point_1[0], point_2[0]],
                [point_1[1], point_2[1]],
                "r+-",
                markersize=8,
            )
            fig.canvas.draw()
            plt.pause(0.5)
        finally:
            plt.close(fig)

        # ginput hands back numpy floats; keep plain Python from here on
        # so that everything downstream stays JSON-writable.
        diameter_px = float(abs(point_2[0] - point_1[0]))
        if diameter_px <= 0:
            raise ValueError("The two bubble-edge points must have different x values.")
        diameter_cm = diameter_px * scale_cm_per_pixel
        radius_m = diameter_cm / 200
        measurements.append(
            {
                "frame": frame_number,
                "diameter_px": diameter_px,
                "diameter_cm": diameter_cm,
                "diameter_mm": diameter_cm * 10,
                "radius_m": radius_m,
                # Keep the two clicks themselves. They make the reading
                # auditable, let the figure be rebuilt without clicking
                # again, and record how far off the horizontal the pair
                # was: a slanted pair measures a chord, not a diameter.
                "edge_1_px": [float(point_1[0]), float(point_1[1])],
                "edge_2_px": [float(point_2[0]), float(point_2[1])],
                "vertical_offset_px": float(abs(point_2[1] - point_1[1])),
            }
        )
        image_measurements.append((frame, point_1, point_2, frame_number))
        vertical_offset = abs(point_2[1] - point_1[1])
        print(
            f"Frame {frame_number}: diameter = {diameter_px:.2f} px, "
            f"{diameter_cm:.4f} cm, {diameter_cm * 10:.4f} mm"
        )
        if vertical_offset > 0.25 * diameter_px:
            # Two points on a circle separated by h vertically and d
            # horizontally lie on a diameter of sqrt(d^2 + h^2), so the
            # horizontal span d understates the true diameter by
            # 1 - d / sqrt(d^2 + h^2).
            true_diameter_px = math.hypot(diameter_px, vertical_offset)
            chord_error = 100 * (1 - diameter_px / true_diameter_px)
            print(
                f"  note: the two clicks are {vertical_offset:.1f} px apart "
                f"vertically, so they span a chord rather than the widest "
                f"part of the bubble. That alone understates the diameter "
                f"by roughly {chord_error:.0f} %."
            )

    # ---- coherence against the velocity record -----------------------
    rows = check_radius_coherence(
        measurements, points, segment_frames, plateau_velocity_cm_s
    )
    outliers = [row for row in rows if row["is_outlier"]]
    print()
    print("Coherence of the radii with the velocity record (v ~ R^2):")
    print(f"  {'frame':>7s} {'v [cm/s]':>10s} {'from':>8s} "
          f"{'d measured':>12s} {'d expected':>12s} {'difference':>12s}")
    for row in rows:
        speed = row["velocity_cm_s"]
        speed_text = f"{speed:10.3f}" if speed is not None else "        --"
        flag = "   <- does not fit" if row["is_outlier"] else ""
        print(
            f"  {row['measurement']['frame']:7d} {speed_text} "
            f"{row['velocity_source']:>8s} "
            f"{row['measurement']['diameter_px']:10.2f} px "
            f"{row['predicted_diameter_px']:10.2f} px "
            f"{100 * row['deviation']:+10.1f} %{flag}"
        )
    if any(row["velocity_source"] == "fitted" for row in rows):
        print(
            "  'fitted' means the constant speed of the plateau was used "
            "rather than the click-to-click velocity, which is noisier and, "
            "at the last point, reaches into whatever happens next."
        )

    kept = rows
    dropped: list[dict] = []
    if outliers and RADIUS_DROP_OUTLIERS:
        remaining = [row for row in rows if not row["is_outlier"]]
        if len(remaining) >= 2:
            kept, dropped = remaining, outliers
            print(
                f"  {len(dropped)} reading(s) further than "
                f"{100 * RADIUS_COHERENCE_TOLERANCE:.0f} % from what the "
                f"velocity predicts were dropped. A bubble cannot change size "
                f"like that: those are mis-clicked edges."
            )
            print(
                "  Say so in the report, and say how many you kept; do not "
                "quietly average a reading you know is wrong."
            )
        else:
            print(
                "  Too many readings disagree to drop any of them. Something "
                "systematic is wrong: re-measure, zoomed in."
            )
    elif outliers:
        print(
            "  Readings flagged above are kept because RADIUS_DROP_OUTLIERS "
            "is off, so the result below is worse than it needs to be."
        )

    used = [row["measurement"] for row in kept]
    radii = np.array([measurement["radius_m"] for measurement in used])
    mean_radius_m = float(np.mean(radii))
    radius_std_m = float(np.std(radii, ddof=1)) if len(radii) > 1 else 0.0
    sem_radius_m = radius_std_m / math.sqrt(len(radii))
    # The diameter comes from two clicks, so sigma_diameter = sqrt(2)*sigma_click
    # and the radius, being half of it, has sigma_click/sqrt(2). Averaging
    # N frames divides that by sqrt(N).
    # (This is the pixel-level uncertainty only: the calibration is kept
    # separate so that it is not counted twice in the viscosity.)
    minimum_reading_uncertainty_m = (
        CLICK_SIGMA_PX / math.sqrt(2.0) * scale_cm_per_pixel / 100
    ) / math.sqrt(len(radii))
    sigma_radius_m = max(sem_radius_m, minimum_reading_uncertainty_m)
    mean_diameter_px = float(np.mean([m["diameter_px"] for m in used]))
    projected_mu_precision = 2 * sigma_radius_m / mean_radius_m
    radius_data = {
        "measurements": measurements,
        "measurements_used": used,
        "coherence": [
            {
                "frame": row["measurement"]["frame"],
                "velocity_cm_s": row["velocity_cm_s"],
                "velocity_source": row["velocity_source"],
                "diameter_px": row["measurement"]["diameter_px"],
                "predicted_diameter_px": row["predicted_diameter_px"],
                "deviation": row["deviation"],
                "is_outlier": row["is_outlier"],
            }
            for row in rows
        ],
        "n_measured": len(measurements),
        "n_used": len(used),
        "n_dropped": len(dropped),
        "R_m": mean_radius_m,
        "R_mm": mean_radius_m * 1000,
        "radius_std_m": radius_std_m,
        "sigma_R_m": sigma_radius_m,
        "sigma_from_scatter_m": sem_radius_m,
        "sigma_from_clicking_m": minimum_reading_uncertainty_m,
        "mean_diameter_px": mean_diameter_px,
        "projected_mu_precision": projected_mu_precision,
        "segment_frames": list(segment_frames) if segment_frames else None,
    }

    # ---- figure, cropped so the bubble is actually visible ------------
    number_of_panels = len(image_measurements)
    columns = min(3, number_of_panels)
    rows_of_panels = math.ceil(number_of_panels / columns)
    fig, axes_array = plt.subplots(
        rows_of_panels, columns,
        figsize=(5 * columns, 4.5 * rows_of_panels),
        squeeze=False,
    )
    flat_axes = [axes for row in axes_array for axes in row]
    dropped_frames = {row["measurement"]["frame"] for row in dropped}
    for axes, (image, point_1, point_2, frame_number) in zip(
        flat_axes, image_measurements
    ):
        diameter = abs(point_2[0] - point_1[0])
        centre_x = 0.5 * (point_1[0] + point_2[0])
        centre_y = 0.5 * (point_1[1] + point_2[1])
        half = max(3.0 * diameter, 60.0)
        left = max(0, int(centre_x - half))
        right = min(image.shape[1], int(centre_x + half))
        top = max(0, int(centre_y - half))
        bottom = min(image.shape[0], int(centre_y + half))
        axes.imshow(
            image[top:bottom, left:right],
            extent=(left, right, bottom, top),
        )
        axes.plot(
            [point_1[0], point_2[0]],
            [point_1[1], point_2[1]],
            "r+-",
            markersize=10,
        )
        label = f"Frame {frame_number}: {diameter * scale_cm_per_pixel * 10:.2f} mm"
        if frame_number in dropped_frames:
            label += "  (dropped)"
        axes.set_title(label, fontsize=10)
        axes.set_xlabel("X (pixels)")
        axes.set_ylabel("Y (pixels)")
    for axes in flat_axes[number_of_panels:]:
        axes.axis("off")
    fig.suptitle(
        f"{video_name} - Bubble radius measurements "
        f"(cropped around each click pair)"
    )
    fig.tight_layout()
    radius_figure = output_dir / f"bubble_radius_{video_name}.png"
    fig.savefig(radius_figure, dpi=200)
    plt.close(fig)

    print()
    print(
        f"Mean radius: {radius_data['R_mm']:.4f} +/- "
        f"{sigma_radius_m * 1000:.4f} mm "
        f"({mean_radius_m:.6f} +/- {sigma_radius_m:.6f} m), "
        f"from {len(used)} of {len(measurements)} readings"
    )
    print(
        f"Radius sample standard deviation: {radius_std_m * 1000:.4f} mm; "
        f"standard error of mean: {sem_radius_m * 1000:.4f} mm; "
        f"floor from clicking: {minimum_reading_uncertainty_m * 1000:.4f} mm"
    )
    print(
        f"This radius alone puts {100 * projected_mu_precision:.1f} % into mu."
    )
    if projected_mu_precision > TARGET_MU_PRECISION:
        # The scatter falls as the square root of the number of readings,
        # so ask first how many more would close the gap. Only when that
        # is impractical is the video itself the thing to change.
        needed_readings = math.ceil(
            len(used) * (projected_mu_precision / TARGET_MU_PRECISION) ** 2
        )
        extra = needed_readings - len(used)
        if extra <= 0:
            print(
                f"  That is level with the "
                f"{100 * TARGET_MU_PRECISION:.0f} % asked for, to the nearest "
                f"tenth of a per cent. Treat it as met."
            )
        elif extra <= 6:
            print(
                f"  That is just above the "
                f"{100 * TARGET_MU_PRECISION:.0f} % asked for. About "
                f"{extra} more reading(s), {needed_readings} in all, would "
                f"close the gap: the scatter falls as the square root of "
                f"their number, and re-clicking is cheaper than re-filming."
            )
        else:
            wanted_scale = scale_cm_per_pixel * (
                TARGET_MU_PRECISION / projected_mu_precision
            )
            print(
                f"  That is above the "
                f"{100 * TARGET_MU_PRECISION:.0f} % asked for, and it would "
                f"take {needed_readings} readings to get there by averaging "
                f"alone. The bubble averaged {mean_diameter_px:.0f} px "
                f"across; it needs about "
                f"{required_diameter_px(len(used)):.0f} px."
            )
            print(
                f"  Film it roughly "
                f"{scale_cm_per_pixel / wanted_scale:.1f} times closer "
                f"(scale {wanted_scale:.6f} cm/px instead of "
                f"{scale_cm_per_pixel:.6f})."
            )
    return radius_data, radius_figure


def flow_regime(reynolds: float) -> str:
    """Name the drag regime a Reynolds number puts you in."""
    if reynolds < REGIME_WARN_RE:
        return "stokes"
    if reynolds <= OSEEN_MAX_RE:
        return "oseen"
    if reynolds < REGIME_REFUSE_RE:
        return "beyond_oseen"
    return "invalid"


def regime_briefing(liquid_name: str, rho_l: float,
                    scale_cm_per_pixel: float | None = None) -> dict:
    """
    Before any clicking: say which bubble sizes this liquid allows.

    Stokes drag assumes creeping flow, Re << 1. Putting the Stokes
    velocity back into Re = rho v (2R) / mu gives a condition on the
    bubble alone, with the velocity eliminated:

        Re = 4 rho^2 g R^3 / (9 mu^2)   <   1
        R  <  ( 9 mu^2 / (4 rho^2 g) )^(1/3)

    For glycerol that limit is several millimetres and nothing needs to
    be done. For water it is a few tens of microns, which no syringe on
    the bench can produce: in water this method cannot give a viscosity
    at all, only a terminal velocity, and the report should say that as
    a result rather than hide it as a failure.
    """
    mu_table = TABULATED_VISCOSITY_PA_S.get(liquid_name)
    print()
    print(f"Flow regime expected for {liquid_name}:")
    if mu_table is None:
        print(
            f"  No tabulated viscosity for '{liquid_name}', so the usable "
            f"bubble size cannot be predicted. Add one to "
            f"TABULATED_VISCOSITY_PA_S."
        )
        return {"liquid": liquid_name, "tabulated_viscosity_Pa_s": None}

    max_radius_m = (9 * mu_table**2 / (4 * rho_l**2 * G)) ** (1 / 3)
    velocity_at_max = 2 * rho_l * G * max_radius_m**2 / (9 * mu_table)
    print(
        f"  Taking mu = {1000 * mu_table:.3g} mPa s from tables at about "
        f"{LIQUID_TEMPERATURE_C:g} C, Re stays below 1 only while"
    )
    print(
        f"  R < {1000 * max_radius_m:.3f} mm (diameter "
        f"{2000 * max_radius_m:.2f} mm), which would rise at "
        f"{100 * velocity_at_max:.2f} cm/s."
    )
    if scale_cm_per_pixel:
        print(
            f"  At this video's scale that diameter is "
            f"{2 * max_radius_m * 100 / scale_cm_per_pixel:.0f} px, and "
            f"{required_diameter_px(RADIUS_FRAMES):.0f} px are needed for "
            f"{100 * TARGET_MU_PRECISION:.0f} % in mu."
        )
    if max_radius_m < 2.0e-4:
        print(
            "  That bubble is far too small to make or to see here, so in "
            "this liquid Stokes drag cannot be reached by any bubble you "
            "can film. Measure the terminal velocity, report it, and use "
            "the Reynolds number to show why the Stokes viscosity does not "
            "apply. That is a result, not a failed measurement."
        )
    elif max_radius_m < 1.5e-3:
        print(
            "  Workable, but only with small bubbles. Inject gently and use "
            "the narrowest needle available; a big bubble here will leave "
            "the Stokes range."
        )
    else:
        print("  Any bubble you can reasonably make will stay inside Stokes flow.")
    return {
        "liquid": liquid_name,
        "tabulated_viscosity_Pa_s": mu_table,
        "max_radius_for_Re1_m": max_radius_m,
        "velocity_at_max_radius_m_s": velocity_at_max,
    }


def compute_viscosity(
    radius_m: float,
    sigma_radius_m: float,
    rho_l: float,
    sigma_rho: float,
    rho_g: float,
    vt_m_s: float,
    sigma_vt_m_s: float,
    relative_scale_uncertainty: float = 0.0,
) -> dict:
    """
    Stokes viscosity, its propagated uncertainty, and the Reynolds number.

        mu = 2 R^2 (rho_l - rho_g) g / (9 v_t)

    with

        sigma_mu/mu = sqrt( (2 sigma_R/R)^2 + (sigma_s/s)^2
                          + (sigma_v/v)^2 + (sigma_drho/drho)^2 )

    The Oseen correction is also returned. Stokes neglects inertia
    entirely, which stops being true as Re approaches 1; Oseen keeps the
    first inertial term,

        F = 6 pi mu R v (1 + 3 Re / 16)

    and because Re itself contains mu, the balance between buoyancy and
    drag can be solved in closed form. Writing mu_S for the Stokes
    result,

        6 pi mu_S R v = 6 pi mu_O R v (1 + 3 rho_l v 2R / (16 mu_O))
        mu_S          = mu_O + (3/8) rho_l v R
        mu_O          = mu_S - (3/8) rho_l v R

    so no iteration is needed. The correction is always downwards: at
    the same speed, a sphere that feels inertial drag as well as viscous
    drag needs less viscosity to explain its slowness.
    """
    density_difference = rho_l - rho_g
    if radius_m <= 0 or vt_m_s <= 0 or density_difference <= 0:
        raise ValueError("Radius, terminal velocity, and density difference must be positive.")

    mu = 2 * radius_m**2 * density_difference * G / (9 * vt_m_s)

    terms = {
        "calibration": float(relative_scale_uncertainty),
        "radius": 2 * sigma_radius_m / radius_m,
        "terminal_velocity": sigma_vt_m_s / vt_m_s,
        "density": sigma_rho / density_difference,
    }
    relative_uncertainty = math.sqrt(sum(value**2 for value in terms.values()))
    sigma_mu = mu * relative_uncertainty

    # Share of the final variance carried by each measurement, which tells
    # you what to improve first.
    total_variance = sum(value**2 for value in terms.values())
    budget = {
        name: (value**2 / total_variance if total_variance > 0 else 0.0)
        for name, value in terms.items()
    }

    reynolds = rho_l * vt_m_s * (2 * radius_m) / mu
    regime = flow_regime(reynolds)

    # ---- Oseen ------------------------------------------------------
    oseen_term = 0.375 * rho_l * vt_m_s * radius_m
    mu_oseen = mu - oseen_term
    oseen_usable = bool(regime in ("stokes", "oseen") and mu_oseen > 0)
    if oseen_usable:
        reynolds_oseen = rho_l * vt_m_s * (2 * radius_m) / mu_oseen
        # Propagated properly: the scale enters the two terms with
        # different powers (mu_S is linear in it, the inertial term is
        # quadratic), so it cannot be folded into one relative number.
        d_mu_d_radius = (
            4 * radius_m * density_difference * G / (9 * vt_m_s)
            - 0.375 * rho_l * vt_m_s
        )
        d_mu_d_velocity = (
            -2 * radius_m**2 * density_difference * G / (9 * vt_m_s**2)
            - 0.375 * rho_l * radius_m
        )
        d_mu_d_density = 2 * radius_m**2 * G / (9 * vt_m_s)
        d_mu_d_scale = mu - 2 * oseen_term
        sigma_mu_oseen = math.sqrt(
            (d_mu_d_radius * sigma_radius_m) ** 2
            + (d_mu_d_velocity * sigma_vt_m_s) ** 2
            + (d_mu_d_density * sigma_rho) ** 2
            + (d_mu_d_scale * relative_scale_uncertainty) ** 2
        )
    else:
        reynolds_oseen = None
        sigma_mu_oseen = None

    return {
        "mu_Pa_s": mu,
        "sigma_mu_Pa_s": sigma_mu,
        "mu_mPa_s": mu * 1000,
        "sigma_mu_mPa_s": sigma_mu * 1000,
        "relative_uncertainty": relative_uncertainty,
        "uncertainty_terms": terms,
        "uncertainty_budget": budget,
        "Reynolds_number": reynolds,
        "flow_regime": regime,
        "oseen_applicable": oseen_usable,
        "oseen_correction_Pa_s": oseen_term,
        "mu_oseen_Pa_s": mu_oseen if oseen_usable else None,
        "sigma_mu_oseen_Pa_s": sigma_mu_oseen,
        "mu_oseen_mPa_s": mu_oseen * 1000 if oseen_usable else None,
        "sigma_mu_oseen_mPa_s": (
            sigma_mu_oseen * 1000 if sigma_mu_oseen is not None else None
        ),
        "Reynolds_number_oseen": reynolds_oseen,
    }


def print_viscosity_verdict(viscosity: dict, liquid_name: str) -> None:
    """Report the viscosity with the regime it was obtained in."""
    reynolds = viscosity["Reynolds_number"]
    regime = viscosity["flow_regime"]
    print()
    print(
        f"Stokes viscosity: {viscosity['mu_Pa_s']:.6f} +/- "
        f"{viscosity['sigma_mu_Pa_s']:.6f} Pa s "
        f"({viscosity['mu_mPa_s']:.3f} +/- "
        f"{viscosity['sigma_mu_mPa_s']:.3f} mPa s)"
    )
    print(f"Reynolds number: {reynolds:.3f}")
    print(
        "  Re here is purely kinematic: substituting the Stokes mu leaves "
        "Re = 9 v^2 / (g R), give or take the gas density, so it tests the "
        "velocity and the radius, not the liquid."
    )

    if regime == "stokes":
        print(
            f"  Re < {REGIME_WARN_RE:g}: creeping flow. The Stokes value "
            f"above is the result."
        )
    elif regime == "oseen":
        print(
            f"  Re is of order 1, so inertia is no longer negligible and "
            f"Stokes alone overestimates mu."
        )
        print(
            f"  Oseen-corrected viscosity: "
            f"{viscosity['mu_oseen_Pa_s']:.6f} +/- "
            f"{viscosity['sigma_mu_oseen_Pa_s']:.6f} Pa s "
            f"({viscosity['mu_oseen_mPa_s']:.3f} +/- "
            f"{viscosity['sigma_mu_oseen_mPa_s']:.3f} mPa s), "
            f"Re = {viscosity['Reynolds_number_oseen']:.3f}"
        )
        print(
            f"  The correction is "
            f"{100 * viscosity['oseen_correction_Pa_s'] / viscosity['mu_Pa_s']:.0f} "
            f"% of the Stokes value. Quote both and say which you adopt."
        )
    elif regime == "beyond_oseen":
        print(
            f"  Re = {reynolds:.1f} is past the range where the Oseen "
            f"correction is trustworthy. Treat this number as an order of "
            f"magnitude only."
        )
    else:
        print(
            f"  Re = {reynolds:.0f} is far outside creeping flow, so this is "
            f"NOT a viscosity of {liquid_name}: the drag on the bubble is "
            f"inertial, not viscous, and inverting Stokes simply returns "
            f"whatever viscosity would be needed to make Stokes true."
        )
        print(
            "  What is still valid here is the terminal velocity and the "
            "bubble size. Report those, report Re, and use this as the "
            "demonstration of where Stokes drag breaks down."
        )

    tabulated = TABULATED_VISCOSITY_PA_S.get(liquid_name)
    if tabulated:
        adopted = (
            viscosity["mu_oseen_Pa_s"]
            if viscosity["oseen_applicable"] and regime == "oseen"
            else viscosity["mu_Pa_s"]
        )
        print(
            f"  For comparison, tables give about {1000 * tabulated:.3g} "
            f"mPa s for {liquid_name} near {LIQUID_TEMPERATURE_C:g} C; you "
            f"have {1000 * adopted:.3g} mPa s, a factor "
            f"{adopted / tabulated:.2f}."
        )


def print_uncertainty_budget(viscosity: dict) -> None:
    """Show which measurement limits the precision of the viscosity."""
    print(
        f"Relative uncertainty of mu: "
        f"{100 * viscosity['relative_uncertainty']:.1f} %"
    )
    print("  contribution of each measurement to the final variance:")
    ordered = sorted(
        viscosity["uncertainty_budget"].items(), key=lambda item: -item[1]
    )
    for name, share in ordered:
        term = viscosity["uncertainty_terms"][name]
        bar = "#" * max(0, round(40 * share))
        print(f"    {name:18s} {100 * term:6.2f} %  -> {100 * share:5.1f} %  {bar}")


def save_viscosity(
    video_name: str, values: dict, output_dir: Path
) -> Path:
    path = output_dir / f"viscosity_{video_name}.json"
    with path.open("w", encoding="utf-8") as viscosity_file:
        json.dump(values, viscosity_file, indent=2, default=json_safe)
    return path


def test_velocity() -> bool:
    """Check the velocity fit and the Stokes viscosity calculation."""
    velocity_points = [
        {"time_rel_s": time, "height_cm": 2 * time}
        for time in np.linspace(0, 2, 5)
    ]
    compute_velocity(velocity_points)
    gradient_passed = np.allclose(
        [point["velocity_cm_s"] for point in velocity_points], 2.0
    )

    random = np.random.default_rng(0)
    times = np.linspace(0, 2, 21)
    heights = 2 * times + random.normal(0, 0.02, len(times))
    noisy_points = [
        {
            "time_rel_s": float(time),
            "height_cm": float(height),
            "velocity_cm_s": 2.0,
        }
        for time, height in zip(times, heights)
    ]
    fit = fit_terminal_velocity(noisy_points, 0.0, 2.0)
    fit_passed = (
        abs(fit["vt_cm_s"] - 2.0) <= 0.04
        and fit["r_squared"] > 0.99
        and math.isclose(fit["vt_m_s"], 0.02, rel_tol=0.02)
    )
    viscosity = compute_viscosity(
        radius_m=0.001,
        sigma_radius_m=0.0,
        rho_l=1000,
        sigma_rho=0.0,
        rho_g=0,
        vt_m_s=0.01,
        sigma_vt_m_s=0.0,
    )
    viscosity_passed = math.isclose(
        viscosity["mu_Pa_s"], 0.218, rel_tol=1e-12
    )

    # A bubble rising at a constant 5 cm/s, sampled with the uneven time
    # steps that a variable-frame-rate phone video really produces
    # (glycerol.MOV alternates 0.4167 s and 0.5167 s between clicks).
    # With the true timestamps every velocity must come out as 5 cm/s.
    uneven_steps = [0.4167, 0.5167] * 5
    real_times = np.concatenate(([0.0], np.cumsum(uneven_steps)))
    true_speed = 5.0
    uneven_points = [
        {"time_rel_s": float(t), "height_cm": float(true_speed * t)}
        for t in real_times
    ]
    compute_velocity(uneven_points)
    uneven_passed = np.allclose(
        [point["velocity_cm_s"] for point in uneven_points], true_speed
    )

    # The same data read with a constant nominal frame rate must visibly
    # fail, which is exactly the error this program avoids.
    nominal_times = np.arange(len(real_times)) * np.mean(uneven_steps)
    nominal_points = [
        {"time_rel_s": float(t), "height_cm": float(h)}
        for t, h in zip(nominal_times,
                        [point["height_cm"] for point in uneven_points])
    ]
    compute_velocity(nominal_points)
    nominal_error = max(
        abs(point["velocity_cm_s"] / true_speed - 1) for point in nominal_points
    )
    bug_is_real = nominal_error > 0.05

    timestamp_points = [
        {"time_s": float(real), "nominal_time_s": float(nominal)}
        for real, nominal in zip(real_times, nominal_times)
    ]
    check_timestamps(timestamp_points, 53.5662)

    # Densities rebuilt from the syringe weighings. The expectations are
    # not magic numbers: they are recomputed here from the weighings and
    # the calibrated volume, so the test checks the wiring rather than
    # repeating an answer that would silently go stale.
    global VOLUME_CALIBRATION
    densities = liquid_densities()
    volume = effective_syringe_volume()
    empty_mean = float(np.mean(EMPTY_SYRINGE_G))
    densities_passed = all(
        math.isclose(
            densities[name]["rho_kg_m3"],
            (float(np.mean(readings)) - empty_mean) / volume["volume_ml"] * 1000,
            rel_tol=1e-9,
        )
        for name, readings in FULL_SYRINGE_G.items()
    )

    # The volume reference must come back as its own tabulated density,
    # exactly. If it does not, the calibration is not self-consistent.
    reference_rho = water_density_g_per_ml(LIQUID_TEMPERATURE_C) * 1000
    reference_passed = (
        volume["method"] == "gravimetric"
        and math.isclose(
            densities[VOLUME_REFERENCE_LIQUID]["rho_kg_m3"],
            reference_rho,
            rel_tol=1e-9,
        )
        and densities[VOLUME_REFERENCE_LIQUID]["is_volume_reference"]
        # and the calibrated volume must exceed the printed mark, which is
        # the whole reason this correction exists
        and volume["volume_ml"] > SYRINGE_VOLUME_ML
    )

    # Water at 20 C is 0.998203 g/mL and at 4 C it is at its maximum.
    water_table_passed = (
        math.isclose(water_density_g_per_ml(20.0), 0.998207, abs_tol=5e-6)
        and math.isclose(water_density_g_per_ml(4.0), 0.9999750, abs_tol=5e-6)
        and water_density_g_per_ml(4.0) > water_density_g_per_ml(0.0)
        and water_density_g_per_ml(4.0) > water_density_g_per_ml(10.0)
    )

    # Switching the calibration off must reproduce the uncorrected
    # numbers, so the two paths can be compared in the report.
    saved_mode = VOLUME_CALIBRATION
    try:
        VOLUME_CALIBRATION = "nominal"
        nominal_densities = liquid_densities()
    finally:
        VOLUME_CALIBRATION = saved_mode
    nominal_passed = all(
        abs(nominal_densities[name]["rho_kg_m3"] - rho) < 0.1
        for name, rho in (("oil", 982.0), ("water", 1052.8),
                          ("glycerol", 1332.0))
    )
    # and the correction must move every liquid by the same factor,
    # which is the signature of a volume error rather than a mass error
    shifts = [
        nominal_densities[name]["rho_kg_m3"] / densities[name]["rho_kg_m3"]
        for name in FULL_SYRINGE_G
    ]
    nominal_passed = nominal_passed and max(shifts) - min(shifts) < 1e-9

    # ---- Oseen -------------------------------------------------------
    # The closed form must satisfy the implicit equation it came from:
    # mu_S = mu_O (1 + 3 Re_O / 16) with Re_O = rho v 2R / mu_O.
    oseen = compute_viscosity(
        radius_m=0.0012, sigma_radius_m=0.00005, rho_l=930, sigma_rho=10,
        rho_g=1.2, vt_m_s=0.044, sigma_vt_m_s=0.0001,
        relative_scale_uncertainty=0.01,
    )
    mu_o = oseen["mu_oseen_Pa_s"]
    reynolds_o = 930 * 0.044 * 2 * 0.0012 / mu_o
    oseen_passed = (
        oseen["oseen_applicable"]
        and math.isclose(
            oseen["mu_Pa_s"], mu_o * (1 + 3 * reynolds_o / 16), rel_tol=1e-12
        )
        and math.isclose(
            oseen["Reynolds_number_oseen"], reynolds_o, rel_tol=1e-12
        )
        and mu_o < oseen["mu_Pa_s"]          # the correction lowers mu
    )
    # Deep in creeping flow the correction must vanish, and far outside
    # it must refuse to answer at all.
    creeping = compute_viscosity(
        radius_m=0.002, sigma_radius_m=0.0, rho_l=1260, sigma_rho=0.0,
        rho_g=1.2, vt_m_s=0.016, sigma_vt_m_s=0.0,
    )
    runaway = compute_viscosity(
        radius_m=0.002, sigma_radius_m=0.0, rho_l=998, sigma_rho=0.0,
        rho_g=1.2, vt_m_s=0.20, sigma_vt_m_s=0.0,
    )
    regime_passed = (
        creeping["flow_regime"] == "stokes"
        and abs(creeping["mu_oseen_Pa_s"] / creeping["mu_Pa_s"] - 1) < 0.05
        and runaway["flow_regime"] == "invalid"
        and runaway["mu_oseen_Pa_s"] is None
        # Once the Stokes mu is substituted, Re stops depending on the
        # viscosity at all: Re = 9 v^2 / (g R) * rho_l / (rho_l - rho_g),
        # which is 9 v^2 / (g R) to a tenth of a per cent for a gas bubble.
        and math.isclose(
            runaway["Reynolds_number"],
            9 * 0.20**2 / (G * 0.002) * 998 / (998 - 1.2),
            rel_tol=1e-9,
        )
        and abs(runaway["Reynolds_number"] / (9 * 0.20**2 / (G * 0.002)) - 1) < 0.002
    )

    # ---- radius coherence -------------------------------------------
    # A bubble of a fixed size rising at a constant speed: every reading
    # agrees, nothing is flagged. Then one edge is mis-clicked 40 % short,
    # exactly the failure seen in the oil run, and it must be caught.
    steady = [
        {"frame": frame, "velocity_cm_s": 4.4, "height_cm": 0.0}
        for frame in (140, 170, 200, 230, 260, 290)
    ]
    clean = [
        {"frame": point["frame"], "diameter_px": 35.0, "radius_m": 0.0}
        for point in steady
    ]
    clean_rows = check_radius_coherence(clean, steady)
    bad = [dict(row) for row in clean]
    bad[0]["diameter_px"] = 21.0
    bad_rows = check_radius_coherence(bad, steady)
    # And on an accelerating stretch, a radius that is really constant
    # must NOT be flagged just because the speed changed: the test
    # compares against v ~ R^2, not against the raw diameter.
    speeding = [
        {"frame": frame, "velocity_cm_s": speed, "height_cm": 0.0}
        for frame, speed in ((10, 3.13), (90, 4.18), (180, 4.38))
    ]
    growing = [
        {"frame": point["frame"],
         "diameter_px": 35.0 * math.sqrt(point["velocity_cm_s"] / 4.18),
         "radius_m": 0.0}
        for point in speeding
    ]
    # The last point of a plateau is the trap: its click-to-click
    # velocity reaches forward into the bubble stopping at the surface
    # and collapses, which would condemn a radius that is perfectly
    # good. With the fitted plateau speed it must survive; with the
    # clicked record it must not, which is what makes the fix necessary.
    surface_points = [
        {"frame": frame, "velocity_cm_s": speed, "height_cm": 0.0}
        for frame, speed in (
            (140, 4.40), (170, 4.38), (200, 4.55), (230, 4.55),
            (260, 4.48), (290, 2.05), (300, 0.28),
        )
    ]
    steady_radii = [
        {"frame": frame, "diameter_px": diameter, "radius_m": 0.0}
        for frame, diameter in (
            (140, 38.34), (170, 35.63), (200, 39.90),
            (230, 39.77), (260, 35.63), (290, 34.28),
        )
    ]
    with_fit = check_radius_coherence(
        steady_radii, surface_points, (140, 290), 4.4765
    )
    without_fit = check_radius_coherence(steady_radii, surface_points)
    surface_passed = (
        not any(row["is_outlier"] for row in with_fit)
        and all(row["velocity_source"] == "fitted" for row in with_fit)
        and without_fit[-1]["is_outlier"]
        # and a frame outside the stretch still falls back to the record
        and check_radius_coherence(
            steady_radii, surface_points, (140, 260), 4.4765
        )[-1]["velocity_source"] == "clicked"
    )

    coherence_passed = (
        surface_passed
        and not any(row["is_outlier"] for row in clean_rows)
        and bad_rows[0]["is_outlier"]
        and not any(row["is_outlier"] for row in bad_rows[1:])
        and not any(
            row["is_outlier"] for row in check_radius_coherence(growing, speeding)
        )
    )

    # ---- everything that is saved must survive json --------------------
    # ginput returns numpy floats, so comparisons made on them return
    # numpy.bool_, which the standard json encoder refuses. Build the
    # saved structures from numpy inputs, exactly as a real run does,
    # and check they still serialise.
    numpy_points = [
        {"frame": frame, "velocity_cm_s": 4.4, "height_cm": 0.0}
        for frame in (140, 170, 200, 230, 260, 290)
    ]
    numpy_measurements = [
        {
            "frame": point["frame"],
            "diameter_px": np.float64(diameter),
            "diameter_cm": np.float64(diameter) * 0.00694,
            "diameter_mm": np.float64(diameter) * 0.0694,
            "radius_m": float(diameter) * 0.00694 / 200,
        }
        for point, diameter in zip(
            numpy_points, (38.5, 41.2, 40.8, 41.5, 40.1, 28.0)
        )
    ]
    numpy_viscosity = compute_viscosity(
        radius_m=np.float64(0.00147),
        sigma_radius_m=np.float64(6.76e-5),
        rho_l=np.float64(930.6),
        sigma_rho=np.float64(11.5),
        rho_g=RHO_GAS,
        vt_m_s=np.float64(0.044175),
        sigma_vt_m_s=np.float64(9.1e-5),
        relative_scale_uncertainty=np.float64(0.0387),
    )
    try:
        json.dumps(
            {
                "viscosity": numpy_viscosity,
                "coherence": check_radius_coherence(
                    numpy_measurements, numpy_points
                ),
            },
            default=json_safe,
        )
        json_passed = True
    except TypeError as error:
        json_passed = False
        print(f"  saving to JSON: {error}  FAILED")
    # json_safe must convert, not swallow: an object it cannot handle
    # has to raise rather than silently become a string.
    try:
        json_safe(object())
        json_passed = False
    except TypeError:
        pass
    json_passed = json_passed and json_safe(np.bool_(True)) is True

    # The pixel budget must be honest about what a video can deliver.
    budget_passed = (
        required_diameter_px(1) > required_diameter_px(6)
        and math.isclose(
            required_diameter_px(4), required_diameter_px(1) / 2, rel_tol=1e-12
        )
    )

    # The calibration must enter the viscosity exactly once. With every
    # other uncertainty switched off, the relative error of mu has to be
    # the relative error of the scale, not twice it and not zero.
    scale_only = compute_viscosity(
        radius_m=0.001, sigma_radius_m=0.0, rho_l=1000, sigma_rho=0.0,
        rho_g=0, vt_m_s=0.01, sigma_vt_m_s=0.0,
        relative_scale_uncertainty=0.03,
    )
    # The radius, being squared, must enter twice.
    radius_only = compute_viscosity(
        radius_m=0.001, sigma_radius_m=0.00003, rho_l=1000, sigma_rho=0.0,
        rho_g=0, vt_m_s=0.01, sigma_vt_m_s=0.0,
    )
    # Independent sources add in quadrature.
    both = compute_viscosity(
        radius_m=0.001, sigma_radius_m=0.00003, rho_l=1000, sigma_rho=0.0,
        rho_g=0, vt_m_s=0.01, sigma_vt_m_s=0.0,
        relative_scale_uncertainty=0.03,
    )
    propagation_passed = (
        math.isclose(scale_only["relative_uncertainty"], 0.03, rel_tol=1e-12)
        and math.isclose(radius_only["relative_uncertainty"], 0.06, rel_tol=1e-12)
        and math.isclose(both["relative_uncertainty"],
                         math.hypot(0.03, 0.06), rel_tol=1e-12)
        and math.isclose(sum(both["uncertainty_budget"].values()), 1.0,
                         rel_tol=1e-12)
        # the calibration must not change the viscosity itself
        and math.isclose(scale_only["mu_Pa_s"], radius_only["mu_Pa_s"],
                         rel_tol=1e-12)
    )

    # Videos often claim more frames than they really have. Check that the
    # real end is found, and cheaply: each probe is a slow seek.
    class _FakeCapture:
        """A video whose frames stop being readable at 'usable'."""

        def __init__(self, usable: int):
            self.usable = usable
            self.position = 0
            self.probes = 0

        def set(self, _property, value):
            self.position = int(value)

        def read(self):
            self.probes += 1
            if 0 <= self.position < self.usable:
                return True, np.zeros((2, 2, 3), dtype=np.uint8)
            return False, None

    frame_count_passed = True
    worst_probes = 0
    for reported, usable in [(476, 469), (476, 476), (2909, 2900),
                             (1000, 1), (476, 475), (100, 50)]:
        fake = _FakeCapture(usable)
        found = correct_frame_count(
            fake, VideoInfo(60.0, reported, 100, 100)
        ).total_frames
        worst_probes = max(worst_probes, fake.probes)
        if found != usable:
            frame_count_passed = False
            print(f"  frame count: reported {reported}, real {usable}, "
                  f"found {found}  FAILED")

    # The plateau finder, on a trajectory whose answer is known: the
    # bubble speeds up, then holds 2.5 cm/s from 2 s to 6 s, then speeds
    # up again near the surface.
    generator = np.random.default_rng(1)
    plateau_t = np.arange(0.0, 8.0001, 1 / 6)
    true_speed = 2.5
    ramp_in = 1.2 * plateau_t + 0.1 * plateau_t**2
    flat = true_speed * (plateau_t - 2) + 1.2 * 2 + 0.4
    ramp_out = flat + 0.35 * np.maximum(plateau_t - 6, 0) ** 2
    truth = np.where(plateau_t < 2, ramp_in,
                     np.where(plateau_t <= 6, flat, ramp_out))
    sigma_height = 3.0 * 0.0068          # 3 px at a typical scale

    plateau_passed = True
    slopes = []
    for _ in range(5):
        noisy = truth + generator.normal(0, sigma_height, len(plateau_t))
        sample = [{"time_rel_s": float(a), "height_cm": float(b)}
                  for a, b in zip(plateau_t, noisy)]
        found = find_plateau(sample, sigma_height)
        if found is None:
            plateau_passed = False
            continue
        slopes.append(found["slope_cm_s"])
        if abs(found["slope_cm_s"] - true_speed) > 0.01 * true_speed:
            plateau_passed = False
        if found["start_s"] > 2.5 or found["end_s"] < 5.5:
            plateau_passed = False     # missed most of the real plateau

    # A trajectory that accelerates the whole way has no plateau, and the
    # finder must not pretend that it does.
    curved = [{"time_rel_s": float(a), "height_cm": float(1.0 * a + 0.3 * a * a)}
              for a in plateau_t]
    curved_found = find_plateau(curved, sigma_height)
    no_false_plateau = (
        curved_found is None
        or curved_found["number_of_points"] < 0.5 * len(curved)
    )
    plateau_passed = plateau_passed and no_false_plateau

    passed = bool(
        gradient_passed
        and plateau_passed
        and fit_passed
        and viscosity_passed
        and uneven_passed
        and bug_is_real
        and densities_passed
        and reference_passed
        and water_table_passed
        and nominal_passed
        and oseen_passed
        and regime_passed
        and coherence_passed
        and json_passed
        and budget_passed
        and propagation_passed
        and frame_count_passed
    )
    print(f"velocity on evenly spaced points: {'ok' if gradient_passed else 'FAILED'}")
    print(f"terminal-velocity fit:            {'ok' if fit_passed else 'FAILED'}")
    print(f"Stokes viscosity:                 {'ok' if viscosity_passed else 'FAILED'}")
    print(f"velocity on uneven real times:    {'ok' if uneven_passed else 'FAILED'}")
    print(
        f"same data with a constant fps is wrong by "
        f"{100 * nominal_error:.1f} % (that is the error being avoided)"
    )
    print(f"densities from the weighings:     {'ok' if densities_passed else 'FAILED'}")
    print(f"gravimetric volume calibration:   {'ok' if reference_passed else 'FAILED'}")
    print(f"tabulated density of water:       {'ok' if water_table_passed else 'FAILED'}")
    print(f"uncalibrated path still matches:  {'ok' if nominal_passed else 'FAILED'}")
    print(f"Oseen correction:                 {'ok' if oseen_passed else 'FAILED'}")
    print(f"flow-regime verdicts:             {'ok' if regime_passed else 'FAILED'}")
    print(f"radius coherence filter:          {'ok' if coherence_passed else 'FAILED'}")
    print(f"results survive being saved:      {'ok' if json_passed else 'FAILED'}")
    print(f"pixel budget for the radius:      {'ok' if budget_passed else 'FAILED'}")
    print(f"uncertainty propagation into mu:  {'ok' if propagation_passed else 'FAILED'}")
    if slopes:
        print(
            f"plateau finder:                   "
            f"{'ok' if plateau_passed else 'FAILED'} "
            f"(recovered {np.mean(slopes):.4f} cm/s, true 2.5000; "
            f"no plateau invented on curved data: "
            f"{'ok' if no_false_plateau else 'FAILED'})"
        )
    print(
        f"real end of a truncated video:    "
        f"{'ok' if frame_count_passed else 'FAILED'} "
        f"(at most {worst_probes} probes)"
    )
    print_density_table()
    print("  sanity check against tables, now that the volume is calibrated:")
    for name, book in (("oil", 920.0), ("glycerol", 1261.0)):
        if name not in densities:
            continue
        measured = densities[name]["rho_kg_m3"]
        sigma = densities[name]["sigma_rho_kg_m3"]
        gap = abs(measured - book) / sigma if sigma else float("inf")
        print(
            f"    {name:9s} {measured:7.1f} kg/m3 against about {book:.0f} "
            f"from tables, {gap:.1f} standard deviations away"
        )
    print(
        f"    {VOLUME_REFERENCE_LIQUID} is the volume reference, so it "
        f"reproduces its tabulated value by construction and is not a check"
    )
    for name in FULL_SYRINGE_G:
        uncorrected = nominal_densities[name]["rho_kg_m3"]
        print(
            f"    without the volume calibration {name} would have read "
            f"{uncorrected:7.1f} kg/m3 "
            f"({100 * (uncorrected / densities[name]['rho_kg_m3'] - 1):+.1f} %)"
        )
    print("PASS" if passed else "FAIL")
    return passed


def save_points_csv(
    points, video_name: str, output_dir: Path | None = None
) -> Path:
    """Save clicked frame coordinates in the selected output folder."""
    output_dir = output_dir or Path(__file__).parent
    output_path = output_dir / f"bubble_positions_{video_name}.csv"
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "frame",
                "time_s",
                "nominal_time_s",
                "time_rel_s",
                "x_pixel",
                "y_pixel",
                "x_cm",
                "height_cm",
                "velocity_cm_s",
            ]
        )
        for point in points:
            writer.writerow(
                [
                    point["frame"],
                    point["time_s"],
                    point["nominal_time_s"],
                    point["time_rel_s"],
                    point["x_pixel"],
                    point["y_pixel"],
                    point["x_cm"],
                    point["height_cm"],
                    point["velocity_cm_s"],
                ]
            )
    return output_path


# ----------------------------------------------------------------------
#  Water: settings that differ from the other two liquids
# ----------------------------------------------------------------------
# In water the bubble crosses the frame in about a second and a half, so
# the frame step used for glycerol and oil would leave ten points: too
# few for the constant-speed finder and too few to see the sideways
# wobble. These values replace the ones above when water is chosen.
WATER_FRAME_STEP = 2
WATER_MIN_PLATEAU_POINTS = 12
WATER_RADIUS_FRAMES = 6

# Temperature of the water. The tabulated viscosity and surface tension
# used for the Reynolds, Eotvos, Weber and Morton numbers depend on it.
WATER_TEMPERATURE_C = 22.0

# A bubble counts as rising straight while its sideways excursion stays
# under this fraction of its own diameter.
PATH_STRAIGHT_TOLERANCE = 0.5

def apply_water_settings() -> None:
    """Swap in the settings water needs. Called only on the water route."""
    global FRAME_STEP, MIN_PLATEAU_POINTS, RADIUS_FRAMES, LIQUID_TEMPERATURE_C
    FRAME_STEP = WATER_FRAME_STEP
    MIN_PLATEAU_POINTS = WATER_MIN_PLATEAU_POINTS
    RADIUS_FRAMES = WATER_RADIUS_FRAMES
    LIQUID_TEMPERATURE_C = WATER_TEMPERATURE_C


# ----------------------------------------------------------------------
#  Tabulated properties of water
# ----------------------------------------------------------------------
def water_viscosity_pa_s(temperature_c: float) -> float:
    """
    Dynamic viscosity of liquid water, Pa s, from the Vogel form of the
    IAPWS correlation. Good to a few tenths of a per cent from 0 to
    100 C, which is far better than anything measured here.

        mu = 2.414e-5 * 10 ^ ( 247.8 / (T - 140) )      T in kelvin
    """
    kelvin = float(temperature_c) + 273.15
    if kelvin <= 140.0:
        raise ValueError("Temperature below the range of this correlation.")
    return 2.414e-5 * 10.0 ** (247.8 / (kelvin - 140.0))


def water_surface_tension_n_m(temperature_c: float) -> float:
    """
    Surface tension of water against its own vapour, N/m, from the
    IAPWS correlation.

        sigma = 0.2358 * tau^1.256 * (1 - 0.625 tau)   tau = 1 - T/Tc
    """
    kelvin = float(temperature_c) + 273.15
    critical = 647.096
    if not 0.0 < kelvin < critical:
        raise ValueError("Temperature outside the range of this correlation.")
    tau = 1.0 - kelvin / critical
    return 0.2358 * tau**1.256 * (1.0 - 0.625 * tau)


# ----------------------------------------------------------------------
#  Drag and the dimensionless groups
# ----------------------------------------------------------------------
def drag_coefficient(
    diameter_m: float,
    sigma_diameter_m: float,
    velocity_m_s: float,
    sigma_velocity_m_s: float,
    rho_l: float,
    rho_g: float,
    relative_scale_uncertainty: float = 0.0,
) -> dict:
    """
    The drag coefficient a bubble at terminal velocity must have.

    At terminal velocity buoyancy balances drag:

        (pi/6) D^3 (rho_l - rho_g) g = C_D (pi/8) D^2 rho_l v^2

        C_D = (4/3) g D (rho_l - rho_g) / (rho_l v^2)

    Two things make this a better quantity to report than a viscosity.
    It needs no assumption about the flow regime, because it IS the
    measurement of the regime; and the density almost cancels, since
    (rho_l - rho_g)/rho_l = 1 - rho_g/rho_l differs from one by about a
    thousandth for a gas bubble. So C_D rests on the diameter and the
    velocity and essentially nothing else.

    The calibration enters once: D is proportional to the scale and v is
    too, so D/v^2 goes as 1/s.
    """
    if diameter_m <= 0 or velocity_m_s <= 0 or rho_l <= rho_g:
        raise ValueError("Diameter, velocity and density difference must be positive.")
    value = (
        4.0 / 3.0 * G * diameter_m * (rho_l - rho_g)
        / (rho_l * velocity_m_s**2)
    )
    terms = {
        "diameter": sigma_diameter_m / diameter_m,
        "terminal_velocity": 2 * sigma_velocity_m_s / velocity_m_s,
        "calibration": float(relative_scale_uncertainty),
    }
    relative = math.sqrt(sum(term**2 for term in terms.values()))
    total = sum(term**2 for term in terms.values())
    return {
        "C_D": value,
        "sigma_C_D": value * relative,
        "relative_uncertainty": relative,
        "uncertainty_terms": terms,
        "uncertainty_budget": {
            name: (term**2 / total if total > 0 else 0.0)
            for name, term in terms.items()
        },
    }


def rigid_sphere_drag_coefficient(reynolds: float) -> float:
    """
    Schiller and Naumann, the standard curve for a rigid sphere:

        C_D = (24/Re) (1 + 0.15 Re^0.687)      Re < about 1000

    At small Re this collapses to the Stokes 24/Re, so the same formula
    covers both ends and shows where creeping flow stops being enough.
    """
    if reynolds <= 0:
        raise ValueError("Reynolds number must be positive.")
    return 24.0 / reynolds * (1.0 + 0.15 * reynolds**0.687)


def dimensionless_groups(
    diameter_m: float,
    velocity_m_s: float,
    rho_l: float,
    rho_g: float,
    viscosity_pa_s: float,
    surface_tension_n_m: float,
) -> dict:
    """
    The four groups that place a bubble on the Grace diagram.

      Reynolds  Re = rho v D / mu          inertia against viscosity
      Eotvos    Eo = g drho D^2 / sigma    buoyancy against surface tension,
                                           so: how deformed the bubble is
      Weber     We = rho v^2 D / sigma     inertia against surface tension
      Morton    Mo = g mu^4 drho / (rho^2 sigma^3)
                                           a property of the liquid alone

    Mo contains no measurement of yours at all, which is useful: it is
    the same for every bubble in this liquid and it is what lets your
    single bubble be compared with the published map.
    """
    density_difference = rho_l - rho_g
    return {
        "Reynolds": rho_l * velocity_m_s * diameter_m / viscosity_pa_s,
        "Eotvos": G * density_difference * diameter_m**2 / surface_tension_n_m,
        "Weber": rho_l * velocity_m_s**2 * diameter_m / surface_tension_n_m,
        "Morton": (
            G * viscosity_pa_s**4 * density_difference
            / (rho_l**2 * surface_tension_n_m**3)
        ),
    }


def shape_regime(eotvos: float, reynolds: float) -> tuple[str, str]:
    """
    Which shape regime the bubble is in, and what follows from it.

    The boundaries are the usual rough ones of the Grace diagram. They
    are not sharp lines and are not meant to be: the point is to say
    whether the bubble can still be treated as a sphere, because that
    is the assumption every drag correlation rests on.
    """
    if eotvos < 0.25 and reynolds < 1.0:
        return (
            "spherical, creeping flow",
            "A sphere in creeping flow. Stokes drag applies and a "
            "viscosity could be measured from it.",
        )
    if eotvos < 0.25:
        return (
            "spherical, inertial",
            "Still essentially spherical, but inertia dominates, so "
            "Stokes no longer applies and a rigid-sphere correlation "
            "is the right comparison.",
        )
    if eotvos < 40.0:
        return (
            "ellipsoidal, wobbling",
            "Flattened into an ellipsoid and no longer following a "
            "straight line. Surface tension cannot hold it spherical "
            "against the pressure of its own motion. Its drag is well "
            "above a rigid sphere of the same volume, and its 'radius' "
            "is only a nominal one: the horizontal width is not the "
            "vertical height.",
        )
    return (
        "spherical cap",
        "A spherical cap. Surface tension is irrelevant at this size "
        "and the drag coefficient tends to a constant near 8/3.",
    )


# ----------------------------------------------------------------------
#  The path
# ----------------------------------------------------------------------
def analyse_path(
    points: list[dict],
    diameter_m: float | None = None,
    sigma_x_cm: float | None = None,
) -> dict:
    """
    Measure the sideways wandering of the bubble.

    A millimetre-sized bubble in water does not rise straight. Past a
    certain size the wake behind it becomes unstable and the bubble
    zigzags or spirals. It is worth measuring rather than ignoring: it
    is the same instability that makes the bubble wobble, and the wobble
    is why its drag is so far above a rigid sphere's.

    What is measured here is the horizontal position against height,
    after removing any overall tilt of the camera, plus how many times
    the bubble crosses its own mean line.

    sigma_x_cm is how well a single horizontal position is known, which
    is the click error turned into centimetres. Without it the question
    "is there an oscillation at all?" cannot be answered: a perfectly
    straight path clicked by hand still wanders by the click error, and
    counting the crossings of that wander would invent a zigzag with a
    wavelength set by nothing but the sampling.

    The tilt is the overall sideways drift. Over a record only a few
    oscillations long it cannot be separated cleanly from a very long
    wander, so treat it as a drift rather than as a camera property.
    """
    usable = [
        point for point in points
        if point.get("x_cm") is not None and point.get("height_cm") is not None
    ]
    if len(usable) < 5:
        return {"measured": False, "reason": "too few points"}
    heights = np.array([point["height_cm"] for point in usable])
    sideways = np.array([point["x_cm"] for point in usable])
    # A camera that is not perfectly plumb puts a straight line into x.
    # That is not the bubble zigzagging, so take it out.
    tilt = np.polyfit(heights, sideways, 1)
    residual = sideways - np.polyval(tilt, heights)
    amplitude_cm = float(np.sqrt(2.0) * residual.std())

    # Counting raw sign changes would count the click noise as well, and
    # on a nearly straight path that is nearly all it would count. A
    # crossing is only believed once the bubble has reached half the
    # amplitude on the far side, so noise around the centre line cannot
    # manufacture oscillations that are not there.
    # Is there anything to count? An oscillation smaller than twice the
    # click error is not distinguishable from the clicking itself.
    significant = sigma_x_cm is None or amplitude_cm > 2.0 * sigma_x_cm
    gate = 0.5 * amplitude_cm
    crossings = 0
    side = 0
    if significant:
        for value in residual:
            if value > gate and side != 1:
                crossings += side == -1
                side = 1
            elif value < -gate and side != -1:
                crossings += side == 1
                side = -1
    crossings = int(crossings)
    # n confirmed crossings bracket n+1 half-oscillations, and a full
    # oscillation is two of them. This is an estimate, not a spectrum.
    rise_span = float(heights.max() - heights.min())
    wavelength_cm = (
        float(2.0 * rise_span / (crossings + 1)) if crossings > 0 else None
    )
    result = {
        "measured": True,
        "significant": bool(significant),
        "sigma_x_cm": sigma_x_cm,
        "n_points": len(usable),
        "tilt_cm_per_cm": float(tilt[0]),
        "excursion_cm": float(residual.max() - residual.min()),
        "amplitude_cm": amplitude_cm,
        "rms_cm": float(residual.std()),
        "crossings": crossings,
        "wavelength_cm": wavelength_cm,
        "rise_cm": rise_span,
    }
    if diameter_m:
        diameter_cm = diameter_m * 100
        result["amplitude_in_diameters"] = amplitude_cm / diameter_cm
        result["is_straight"] = bool(
            not significant
            or amplitude_cm / diameter_cm < PATH_STRAIGHT_TOLERANCE
        )
        if wavelength_cm:
            result["wavelength_in_diameters"] = wavelength_cm / diameter_cm
    return result


def plot_path(points, video_name: str, output_dir: Path, path_data: dict):
    """Horizontal position against height, which is the zigzag itself."""
    heights = [point["height_cm"] for point in points]
    sideways = [point["x_cm"] for point in points]
    figure, axes = plt.subplots(figsize=(6, 8))
    axes.plot(sideways, heights, "o-", markersize=3, linewidth=0.8)
    if path_data.get("measured"):
        tilt = path_data["tilt_cm_per_cm"]
        centre = np.polyval(
            [tilt, np.mean(sideways) - tilt * np.mean(heights)], heights
        )
        axes.plot(centre, heights, "r--", linewidth=1, label="mean line")
        axes.legend()
    axes.set_xlabel("Horizontal position (cm)")
    axes.set_ylabel("Height risen (cm)")
    axes.set_title(f"{video_name} - path of the bubble")
    axes.set_aspect("equal", adjustable="datalim")
    axes.grid(True, alpha=0.3)
    figure.tight_layout()
    path = output_dir / f"bubble_path_{video_name}.png"
    figure.savefig(path, dpi=200)
    return path


# ----------------------------------------------------------------------
#  Reporting
# ----------------------------------------------------------------------
def print_water_report(result: dict) -> None:
    """Everything the water run can honestly say."""
    groups = result["dimensionless"]
    drag = result["drag"]
    regime, meaning = result["regime"]

    print()
    print("=" * 68)
    print("  WATER: drag on a rising bubble")
    print("=" * 68)
    print(
        f"Terminal velocity: {100 * result['velocity_m_s']:.3f} +/- "
        f"{100 * result['sigma_velocity_m_s']:.3f} cm/s"
    )
    print(
        f"Bubble diameter:   {1000 * result['diameter_m']:.3f} +/- "
        f"{1000 * result['sigma_diameter_m']:.3f} mm"
    )
    print(
        f"Water at {result['temperature_c']:g} C (tabulated): "
        f"mu = {1000 * result['viscosity_pa_s']:.4f} mPa s, "
        f"sigma = {1000 * result['surface_tension_n_m']:.2f} mN/m"
    )

    print()
    print("Dimensionless groups")
    print(f"  Reynolds Re = {groups['Reynolds']:10.1f}   inertia / viscosity")
    print(f"  Eotvos   Eo = {groups['Eotvos']:10.3f}   buoyancy / surface tension")
    print(f"  Weber    We = {groups['Weber']:10.3f}   inertia / surface tension")
    print(f"  Morton   Mo = {groups['Morton']:10.3e}   property of the liquid alone")
    print(f"  Regime: {regime}")
    for line in _wrap(meaning, 64):
        print(f"    {line}")

    print()
    print("Drag coefficient")
    print(
        f"  measured            C_D = {drag['C_D']:.3f} +/- "
        f"{drag['sigma_C_D']:.3f}   ({100 * drag['relative_uncertainty']:.1f} %)"
    )
    print(
        f"  rigid sphere at the same Re = "
        f"{result['rigid_sphere_C_D']:.3f}   (Schiller-Naumann)"
    )
    print(
        f"  ratio                     = {result['drag_ratio']:.2f}"
    )
    if result["drag_ratio"] > 1.5:
        print(
            "  The bubble has far more drag than a rigid sphere of the same"
        )
        print(
            "  size. That is the deformation and the wobble: it presents a"
        )
        print(
            "  wider face and sheds an unsteady wake. This is the reason the"
        )
        print(
            "  Stokes inversion fails so badly, and it is the result of this"
        )
        print("  run.")
    print("  contribution of each measurement to the variance of C_D:")
    for name, share in sorted(
        drag["uncertainty_budget"].items(), key=lambda item: -item[1]
    ):
        term = drag["uncertainty_terms"][name]
        print(
            f"    {name:18s} {100 * term:6.2f} %  -> {100 * share:5.1f} %  "
            f"{'#' * max(0, round(40 * share))}"
        )

    print()
    print("What a Stokes viscosity would have claimed")
    stokes = result["stokes_check"]
    print(
        f"  inverting Stokes gives mu = {1000 * stokes['mu_Pa_s']:.1f} mPa s, "
        f"against {1000 * result['viscosity_pa_s']:.3f} from tables: "
        f"a factor {stokes['factor']:.0f} too large."
    )
    print(
        f"  Stokes would have this bubble rising at "
        f"{100 * stokes['stokes_velocity_m_s']:.1f} cm/s; it rises at "
        f"{100 * result['velocity_m_s']:.1f}."
    )
    print(
        f"  For Re < 1 in water the bubble would have to be under "
        f"{1000 * stokes['max_radius_m']:.3f} mm in radius "
        f"({2000 * stokes['max_radius_m']:.2f} mm across), which is not "
        f"something this apparatus can make or resolve."
    )

    path = result["path"]
    print()
    print("Path")
    if not path.get("measured"):
        print(f"  not measured: {path.get('reason')}")
    else:
        print(
            f"  rose {path['rise_cm']:.2f} cm while wandering sideways over "
            f"{path['excursion_cm']:.2f} cm"
        )
        print(
            f"  amplitude about {10 * path['amplitude_cm']:.2f} mm, "
            f"{path['crossings']} crossings of the mean line"
        )
        if not path.get("significant", True):
            print(
                f"  that is within twice the click error "
                f"({10 * (path['sigma_x_cm'] or 0):.2f} mm), so there is no "
                f"measurable zigzag here: the path is straight to the "
                f"precision of your clicking."
            )
        if path.get("wavelength_cm"):
            print(f"  one full oscillation every {path['wavelength_cm']:.2f} cm")
        if "amplitude_in_diameters" in path:
            print(
                f"  that is {path['amplitude_in_diameters']:.2f} bubble "
                f"diameters"
            )
            if not path["is_straight"]:
                print(
                    "  The bubble does not rise straight. The wake behind a"
                )
                print(
                    "  bubble this size is unstable, so it zigzags, and the"
                )
                print(
                    "  vertical velocity you fitted is the mean of a motion"
                )
                print(
                    "  that is not purely vertical. Say so in the report: it"
                )
                print(
                    "  belongs with the high drag coefficient above, not as a"
                )
                print("  separate oddity.")
            else:
                print("  Straight enough to be treated as vertical motion.")
    print("=" * 68)


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        if current and sum(len(w) + 1 for w in current) + len(word) > width:
            lines.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        lines.append(" ".join(current))
    return lines


def analyse_water(
    diameter_m: float,
    sigma_diameter_m: float,
    velocity_m_s: float,
    sigma_velocity_m_s: float,
    rho_l: float,
    relative_scale_uncertainty: float = 0.0,
    temperature_c: float = WATER_TEMPERATURE_C,
) -> dict:
    """Everything the water run computes, in one place so it can be tested."""
    viscosity = water_viscosity_pa_s(temperature_c)
    surface_tension = water_surface_tension_n_m(temperature_c)
    rho_g = RHO_GAS
    groups = dimensionless_groups(
        diameter_m, velocity_m_s, rho_l, rho_g, viscosity, surface_tension
    )
    drag = drag_coefficient(
        diameter_m, sigma_diameter_m, velocity_m_s, sigma_velocity_m_s,
        rho_l, rho_g, relative_scale_uncertainty,
    )
    rigid = rigid_sphere_drag_coefficient(groups["Reynolds"])
    radius_m = diameter_m / 2
    stokes_mu = (
        2 * radius_m**2 * (rho_l - rho_g) * G / (9 * velocity_m_s)
    )
    return {
        "temperature_c": temperature_c,
        "viscosity_pa_s": viscosity,
        "surface_tension_n_m": surface_tension,
        "diameter_m": diameter_m,
        "sigma_diameter_m": sigma_diameter_m,
        "velocity_m_s": velocity_m_s,
        "sigma_velocity_m_s": sigma_velocity_m_s,
        "rho_l": rho_l,
        "dimensionless": groups,
        "drag": drag,
        "rigid_sphere_C_D": rigid,
        "drag_ratio": drag["C_D"] / rigid,
        "regime": shape_regime(groups["Eotvos"], groups["Reynolds"]),
        "stokes_check": {
            "mu_Pa_s": stokes_mu,
            "factor": stokes_mu / viscosity,
            "stokes_velocity_m_s": (
                2 * (rho_l - rho_g) * G * radius_m**2 / (9 * viscosity)
            ),
            "max_radius_m": (
                9 * viscosity**2 / (4 * rho_l**2 * G)
            ) ** (1 / 3),
        },
        "path": {},
    }


# ----------------------------------------------------------------------
#  Self-test
# ----------------------------------------------------------------------
def test_water() -> bool:
    """Check the water physics against values that can be looked up."""
    checks: dict[str, bool] = {}

    # Tabulated properties, against the handbook at 20 C.
    # The Vogel form is within a few tenths of a per cent over the range
    # a laboratory sits in, and drifts to about 2 % at the freezing
    # point. The tolerances below say exactly that, so a future change
    # to the correlation cannot quietly make it worse where it matters.
    checks["viscosity of water"] = (
        math.isclose(water_viscosity_pa_s(20.0), 1.0016e-3, rel_tol=3e-3)
        and math.isclose(water_viscosity_pa_s(25.0), 0.8900e-3, rel_tol=3e-3)
        and math.isclose(water_viscosity_pa_s(40.0), 0.6527e-3, rel_tol=5e-3)
        and math.isclose(water_viscosity_pa_s(0.0), 1.7914e-3, rel_tol=3e-2)
        and water_viscosity_pa_s(40.0) < water_viscosity_pa_s(20.0)
    )
    checks["surface tension of water"] = (
        math.isclose(water_surface_tension_n_m(20.0), 0.07275, rel_tol=5e-3)
        and math.isclose(water_surface_tension_n_m(0.0), 0.07565, rel_tol=5e-3)
        and water_surface_tension_n_m(50.0) < water_surface_tension_n_m(20.0)
    )

    # Schiller-Naumann must fall back to Stokes in creeping flow and
    # must rise above it once inertia matters.
    checks["rigid-sphere drag curve"] = (
        math.isclose(
            rigid_sphere_drag_coefficient(0.001), 24 / 0.001, rel_tol=2e-3
        )
        and rigid_sphere_drag_coefficient(1000) > 24 / 1000
        and rigid_sphere_drag_coefficient(1.0) > rigid_sphere_drag_coefficient(10.0)
    )

    # The drag coefficient must invert the force balance exactly: feed
    # it a bubble whose C_D is chosen in advance and get it back.
    wanted_cd = 0.8
    rho_l, rho_g, diameter = 998.0, 1.2, 0.004
    velocity = math.sqrt(
        4.0 / 3.0 * G * diameter * (rho_l - rho_g) / (rho_l * wanted_cd)
    )
    recovered = drag_coefficient(diameter, 0.0, velocity, 0.0, rho_l, rho_g)
    checks["drag coefficient inverts the balance"] = math.isclose(
        recovered["C_D"], wanted_cd, rel_tol=1e-12
    )

    # The density must almost drop out: a 10 % error in rho_l must move
    # C_D by about a thousandth, because only rho_g/rho_l survives.
    shifted = drag_coefficient(diameter, 0.0, velocity, 0.0, 1.1 * rho_l, rho_g)
    checks["density cancels out of C_D"] = (
        abs(shifted["C_D"] / recovered["C_D"] - 1) < 2e-3
    )

    # Uncertainty: the diameter enters once and the velocity twice.
    only_diameter = drag_coefficient(
        diameter, 0.03 * diameter, velocity, 0.0, rho_l, rho_g
    )
    only_velocity = drag_coefficient(
        diameter, 0.0, velocity, 0.03 * velocity, rho_l, rho_g
    )
    checks["uncertainty of C_D"] = (
        math.isclose(only_diameter["relative_uncertainty"], 0.03, rel_tol=1e-9)
        and math.isclose(only_velocity["relative_uncertainty"], 0.06, rel_tol=1e-9)
    )

    # Morton number of water near room temperature is about 2.5e-11,
    # a number that appears on every published Grace diagram.
    groups = dimensionless_groups(
        0.004, 0.22, 998.0, 1.2,
        water_viscosity_pa_s(20.0), water_surface_tension_n_m(20.0),
    )
    checks["Morton number of water"] = 1e-11 < groups["Morton"] < 5e-11

    # A 4 mm bubble in water must land in the ellipsoidal regime, and a
    # tiny one in creeping flow.
    small = dimensionless_groups(
        4e-5, 8e-4, 998.0, 1.2,
        water_viscosity_pa_s(20.0), water_surface_tension_n_m(20.0),
    )
    checks["shape regimes"] = (
        shape_regime(groups["Eotvos"], groups["Reynolds"])[0]
        == "ellipsoidal, wobbling"
        and shape_regime(small["Eotvos"], small["Reynolds"])[0]
        == "spherical, creeping flow"
    )

    # The path analysis: a pure zigzag of known amplitude and
    # wavelength, laid on a tilted camera, must come back with the tilt
    # removed and the amplitude recovered.
    rise = np.linspace(0.0, 20.0, 120)
    true_amplitude, true_wavelength, tilt = 0.50, 5.0, 0.05
    wander = (
        3.0 + tilt * rise
        + true_amplitude * np.sin(2 * np.pi * rise / true_wavelength)
    )
    synthetic = [
        {"height_cm": float(h), "x_cm": float(x)} for h, x in zip(rise, wander)
    ]
    path = analyse_path(synthetic, diameter_m=0.004)
    # The tilt fit picks up a little of the sine because the record does
    # not hold a whole number of half-oscillations, so it is only good
    # to a few per cent; the amplitude and the wavelength are better.
    checks["path analysis"] = (
        math.isclose(path["tilt_cm_per_cm"], tilt, rel_tol=0.3)
        and math.isclose(path["amplitude_cm"], true_amplitude, rel_tol=0.05)
        and math.isclose(path["wavelength_cm"], true_wavelength, rel_tol=0.05)
        and path["is_straight"] is False
    )

    # Click noise on a straight path must not be read as a zigzag.
    noise = np.random.default_rng(3).normal(0, 0.02, len(rise))
    noisy_straight = [
        {"height_cm": float(h), "x_cm": float(3.0 + tilt * h + n)}
        for h, n in zip(rise, noise)
    ]
    noisy = analyse_path(noisy_straight, diameter_m=0.004, sigma_x_cm=0.02)
    # A real zigzag must still be seen through the same noise.
    loud = [
        {"height_cm": float(h), "x_cm": float(x + n)}
        for (h, x), n in zip(
            ((h, 3.0 + tilt * h + true_amplitude * math.sin(2 * math.pi * h / true_wavelength))
             for h in rise),
            noise,
        )
    ]
    loud_path = analyse_path(loud, diameter_m=0.004, sigma_x_cm=0.02)
    checks["click noise is not a zigzag"] = (
        noisy["significant"] is False
        and noisy["crossings"] == 0
        and noisy["wavelength_cm"] is None
        and noisy["is_straight"] is True
        and loud_path["significant"] is True
        and loud_path["is_straight"] is False
        and math.isclose(loud_path["wavelength_cm"], true_wavelength, rel_tol=0.1)
    )
    straight = [
        {"height_cm": float(h), "x_cm": float(3.0 + tilt * h)} for h in rise
    ]
    checks["a straight path is called straight"] = (
        analyse_path(straight, diameter_m=0.004)["is_straight"] is True
    )

    # End to end on the real measured bubble: 4.09 mm across at
    # 20.2 cm/s. The answers are known from the physics, not from a
    # previous run of this program.
    result = analyse_water(
        diameter_m=4.089e-3, sigma_diameter_m=0.438e-3,
        velocity_m_s=0.20246, sigma_velocity_m_s=0.00167,
        rho_l=997.8, relative_scale_uncertainty=0.0665, temperature_c=22.0,
    )
    checks["the measured bubble"] = (
        800 < result["dimensionless"]["Reynolds"] < 950
        and 1.5 < result["dimensionless"]["Eotvos"] < 3.0
        and 1.0 < result["drag"]["C_D"] < 1.7
        and result["drag_ratio"] > 2.0
        and result["regime"][0] == "ellipsoidal, wobbling"
        and 30 < result["stokes_check"]["factor"] < 70
        and result["stokes_check"]["max_radius_m"] < 1e-4
    )
    # and it must all survive being written out
    try:
        json.dumps(result, default=json_safe)
        checks["results survive being saved"] = True
    except TypeError:
        checks["results survive being saved"] = False

    for name, ok in checks.items():
        print(f"{name + ':':38s}{'ok' if ok else 'FAILED'}")
    passed = all(checks.values())
    print("PASS" if passed else "FAIL")
    return passed


# ----------------------------------------------------------------------
#  Choosing the liquid
# ----------------------------------------------------------------------
LIQUID_CHOICES = {"1": "glycerol", "2": "oil", "3": "water"}


def liquid_from_name(video_name: str | None) -> str | None:
    """The liquid a file name mentions, if it mentions exactly one."""
    if not video_name:
        return None
    stem = Path(video_name).stem.casefold()
    found = [name for name in LIQUID_CHOICES.values() if name in stem]
    return found[0] if len(found) == 1 else None


def choose_liquid(video_name: str | None) -> str:
    """
    Ask which liquid is being analysed.

    The answer decides more than a density: it decides whether a
    viscosity can be measured at all. Water takes a different route
    through the program, so the question is asked before anything else
    happens rather than inferred silently from a file name.
    """
    suggested = liquid_from_name(video_name)
    print()
    print("Which liquid are you analysing?")
    print("  1  glycerol   viscosity from Stokes' law")
    print("  2  oil        viscosity from Stokes' law, with the Oseen correction")
    print("  3  water      drag coefficient; Stokes' law does not apply here")
    if suggested:
        print(f"     (the file name suggests {suggested})")
    while True:
        prompt = f"Choice [1/2/3]{f', Enter for {suggested}' if suggested else ''}: "
        answer = input(prompt).strip().casefold()
        if answer == "" and suggested:
            return suggested
        if answer in LIQUID_CHOICES:
            return LIQUID_CHOICES[answer]
        if answer in LIQUID_CHOICES.values():
            return answer
        print("  Type 1, 2 or 3, or the name of the liquid.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rising bubbles: viscosity in glycerol and oil, "
                    "drag coefficient in water."
    )
    parser.add_argument(
        "video",
        nargs="?",
        default=None,
        help="Video path. Without one, the default for the chosen liquid "
             "is looked for beside this script.",
    )
    parser.add_argument(
        "--liquid",
        choices=sorted(set(LIQUID_CHOICES.values())),
        default=None,
        help="Skip the question and use this liquid.",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run every check and exit.",
    )
    args = parser.parse_args()

    if args.selftest:
        shared_ok = test_velocity()
        print()
        print("Water-specific checks")
        water_ok = test_water()
        return 0 if (shared_ok and water_ok) else 1

    liquid_name = args.liquid or choose_liquid(args.video)
    water_route = liquid_name == "water"
    if water_route:
        apply_water_settings()

    print()
    print(f"Liquid: {liquid_name}  ->  "
          f"{'drag coefficient' if water_route else 'viscosity from Stokes'} route")
    print(
        f"Difference settings: DIFF_THRESHOLD={DIFF_THRESHOLD}, "
        f"MIN_BLOB_PX={MIN_BLOB_PX}, ROI_HALF_SIZE={ROI_HALF_SIZE}"
    )

    try:
        video_path = (
            Path(args.video) if args.video
            else find_video(VIDEO_FOR_LIQUID[liquid_name])
        )
        capture = load_video(video_path)
        try:
            info = get_video_info(capture)
            video_name = video_path.name
            print(f"Video: {video_name}")
            print(f"FPS: {info.fps:g}")
            print(f"Total frames: {info.total_frames}")
            print(f"Resolution: {info.width} x {info.height} pixels")
            print(f"Duration: {info.duration:.6f} seconds")
            info = correct_frame_count(capture, info)

            named = liquid_from_name(video_name)
            if named and named != liquid_name:
                print(
                    f"\nWarning: you chose {liquid_name} but the file name "
                    f"says {named}. Continuing with {liquid_name}; stop now "
                    f"if that is not what you meant."
                )

            # The density and the regime the liquid allows are worked out
            # before any clicking. Finding out that a video cannot give a
            # viscosity is worth knowing before you spend twenty minutes
            # clicking it, not after.
            densities = print_density_table()
            if liquid_name not in densities:
                raise ValueError(
                    f"No weighings are configured for {liquid_name}; add "
                    f"them to FULL_SYRINGE_G."
                )
            calibration = get_calibration(capture, info, video_name)

            if water_route:
                print()
                print(
                    f"Frame step {FRAME_STEP}: about "
                    f"{info.total_frames // FRAME_STEP} points instead of the "
                    f"{info.total_frames // 10} a step of 10 would give."
                )
                print(
                    "In water the bubble crosses the frame in a second and a "
                    "half, so a coarse step leaves too few points for the "
                    "constant-speed finder and hides the sideways wobble."
                )
            regime_note = regime_briefing(
                liquid_name,
                densities[liquid_name]["rho_kg_m3"],
                calibration["scale_cm_per_pixel"],
            )
            if water_route:
                print(
                    "This program does not try anyway. It measures the drag "
                    "coefficient instead, which needs no assumption about the "
                    "regime, and reports which regime the bubble was in."
                )

            points = load_saved_clicks(video_name)
            reused_clicks = points is not None
            if not reused_clicks:
                points = collect_clicks(capture, info, video_name)
            # Write the clicks to disk straight away. Everything that
            # follows can fail; the clicking is the part that costs you
            # real time, so it must never be lost.
            if points and not reused_clicks:
                autosave_dir = results_path(video_name)
                autosave_dir.mkdir(parents=True, exist_ok=True)
                autosave = autosave_dir / f"raw_clicks_{video_name}.csv"
                with autosave.open("w", newline="", encoding="utf-8") as raw_file:
                    raw_writer = csv.writer(raw_file)
                    raw_writer.writerow(
                        ["frame", "time_s", "nominal_time_s", "x_pixel", "y_pixel"]
                    )
                    for point in points:
                        raw_writer.writerow([
                            point["frame"], point["time_s"],
                            point["nominal_time_s"],
                            point["x_pixel"], point["y_pixel"],
                        ])
                print(f"\nClicks saved immediately to {autosave}")
            pixels_to_cm(points, calibration["scale_cm_per_pixel"])
            compute_relative_time(points)
            check_timestamps(points, info.fps)
            compute_velocity(points)
        finally:
            capture.release()

        print(
            "\nframe\ttime_s\ttime_rel_s\tx_pixel\ty_pixel\t"
            "x_cm\theight_cm\tvelocity_cm_s"
        )
        for point in points:
            print(
                f"{point['frame']}\t{point['time_s']:.6f}\t"
                f"{point['time_rel_s']:.6f}\t"
                f"{point['x_pixel']:.2f}\t{point['y_pixel']:.2f}\t"
                f"{point['x_cm']:.4f}\t{point['height_cm']:.4f}\t"
                f"{point['velocity_cm_s']:.4f}"
            )
        output_dir = results_path(video_name)
        output_dir.mkdir(parents=True, exist_ok=True)
        if len(points) < 3:
            csv_path = save_points_csv(points, video_name, output_dir)
            calibration_output = output_dir / f"calibration_{video_name}.json"
            shutil.copy2(calibration_path(video_name), calibration_output)
            print(
                "\nAt least 3 clicked points are required to select a segment "
                "and fit terminal velocity."
            )
            print(f"Saved CSV: {csv_path}")
            print(f"Saved calibration: {calibration_output}")
            return 0

        position_path = plot_position(points, video_name, output_dir)
        velocity_axes, velocity_path = plot_velocity(
            points, video_name, output_dir
        )
        plt.show(block=False)

        start_time, end_time, segment = select_segment(
            points, video_name, calibration
        )
        fit = fit_terminal_velocity(segment, start_time, end_time)
        add_segment_to_velocity_plot(
            velocity_axes, velocity_path, start_time, end_time, fit["vt_cm_s"]
        )
        fit_plot = plot_fit(points, segment, fit, video_name, output_dir)

        print(f"\nTerminal velocity: {fit['vt_cm_s']:.6f} cm/s")
        print(f"Terminal velocity: {fit['vt_m_s']:.6f} m/s")
        print(f"Slope standard error: {fit['slope_standard_error']:.6f} cm/s")
        print(f"Intercept: {fit['intercept_cm']:.6f} cm")
        print(f"R squared: {fit['r_squared']:.6f}")
        print(f"Points used: {fit['number_of_points']}")
        print(
            f"Segment: {fit['segment_start_s']:.6f} to "
            f"{fit['segment_end_s']:.6f} s"
        )
        print(
            "Mean velocity in segment: "
            f"{fit['mean_velocity_cm_s']:.6f} +/- "
            f"{fit['velocity_standard_deviation_cm_s']:.6f} cm/s"
        )

        saved_paths = save_results(
            points, calibration, fit, video_name, info.fps,
            position_path, velocity_path, fit_plot,
        )
        print("\nSaved laboratory results:")
        for label, path in saved_paths.items():
            print(f"{label}: {path}")

        # ---- the radius, needed by both routes ----------------------
        radius_capture = load_video(video_path)
        try:
            radius_data, radius_figure = measure_bubble_radius(
                radius_capture,
                info.total_frames,
                video_name,
                calibration["scale_cm_per_pixel"],
                output_dir,
                points=points,
                segment_frames=(
                    segment[0]["frame"], segment[-1]["frame"]
                ) if segment else None,
                plateau_velocity_cm_s=fit["vt_cm_s"],
            )
        finally:
            radius_capture.release()

        # Same rule as the clicks: these cost you real time at the
        # screen, so they go to disk before anything else can fail.
        radius_record = output_dir / f"bubble_radius_{video_name}.json"
        with radius_record.open("w", encoding="utf-8") as radius_file:
            json.dump(radius_data, radius_file, indent=2, default=json_safe)
        print(f"Radius measurements saved to {radius_record}")

        density_data = densities[liquid_name]
        rho_l = density_data["rho_kg_m3"]
        sigma_rho = density_data["sigma_rho_kg_m3"]
        sigma_vt_m_s = fit["slope_standard_error"] / 100

        # ================= the two routes part here ==================
        if water_route:
            result = analyse_water(
                diameter_m=2 * radius_data["R_m"],
                sigma_diameter_m=2 * radius_data["sigma_R_m"],
                velocity_m_s=fit["vt_m_s"],
                sigma_velocity_m_s=sigma_vt_m_s,
                rho_l=rho_l,
                relative_scale_uncertainty=calibration[
                    "relative_scale_uncertainty"
                ],
                temperature_c=WATER_TEMPERATURE_C,
            )
            result["path"] = analyse_path(
                points,
                diameter_m=2 * radius_data["R_m"],
                sigma_x_cm=CLICK_SIGMA_PX * calibration["scale_cm_per_pixel"],
            )
            path_figure = plot_path(points, video_name, output_dir, result["path"])
            print_water_report(result)

            result["video_name"] = video_name
            result["liquid"] = liquid_name
            result["calibration"] = {
                "scale_cm_per_pixel": calibration["scale_cm_per_pixel"],
                "relative_scale_uncertainty": calibration[
                    "relative_scale_uncertainty"
                ],
            }
            result["density_measurement"] = density_data
            result["radius_measurements"] = radius_data["measurements"]
            result["radius_coherence"] = radius_data["coherence"]
            result["frame_step"] = FRAME_STEP
            result["n_points"] = len(points)
            result["regime_briefing"] = regime_note
            saved = output_dir / f"water_drag_{video_name}.json"
            with saved.open("w", encoding="utf-8") as water_file:
                json.dump(result, water_file, indent=2, default=json_safe)
            print(f"\nSaved: {saved}")
            print(f"Saved: {path_figure}")
            print(f"Saved radius figure: {radius_figure}")
            plt.show()
            return 0

        viscosity = compute_viscosity(
            radius_data["R_m"],
            radius_data["sigma_R_m"],
            rho_l,
            sigma_rho,
            RHO_GAS,
            fit["vt_m_s"],
            sigma_vt_m_s,
            calibration["relative_scale_uncertainty"],
        )
        viscosity_data = {
            "video_name": video_name,
            "liquid": liquid_name,
            "scale_cm_per_pixel": calibration["scale_cm_per_pixel"],
            "sigma_scale_cm_per_pixel": calibration["sigma_scale_cm_per_pixel"],
            "relative_scale_uncertainty": calibration["relative_scale_uncertainty"],
            "density_measurement": density_data,
            "relative_uncertainty_mu": viscosity["relative_uncertainty"],
            "uncertainty_terms": viscosity["uncertainty_terms"],
            "uncertainty_budget": viscosity["uncertainty_budget"],
            "R_m": radius_data["R_m"],
            "R_mm": radius_data["R_mm"],
            "sigma_R_m": radius_data["sigma_R_m"],
            "radius_std_m": radius_data["radius_std_m"],
            "rho_l": rho_l,
            "rho_l_kg_m3": rho_l,
            "sigma_rho": sigma_rho,
            "sigma_rho_kg_m3": sigma_rho,
            "rho_g": RHO_GAS,
            "rho_g_kg_m3": RHO_GAS,
            "vt_m_s": fit["vt_m_s"],
            "sigma_vt_m_s": sigma_vt_m_s,
            "mu_Pa_s": viscosity["mu_Pa_s"],
            "sigma_mu_Pa_s": viscosity["sigma_mu_Pa_s"],
            "mu_mPa_s": viscosity["mu_mPa_s"],
            "sigma_mu_mPa_s": viscosity["sigma_mu_mPa_s"],
            "Re": viscosity["Reynolds_number"],
            "Reynolds_number": viscosity["Reynolds_number"],
            "flow_regime": viscosity["flow_regime"],
            "oseen_applicable": viscosity["oseen_applicable"],
            "mu_oseen_Pa_s": viscosity["mu_oseen_Pa_s"],
            "sigma_mu_oseen_Pa_s": viscosity["sigma_mu_oseen_Pa_s"],
            "Reynolds_number_oseen": viscosity["Reynolds_number_oseen"],
            "regime_briefing": regime_note,
            "radius_measurements": radius_data["measurements"],
            "radius_coherence": radius_data["coherence"],
            "radius_n_measured": radius_data["n_measured"],
            "radius_n_used": radius_data["n_used"],
            "radius_n_dropped": radius_data["n_dropped"],
            "mean_diameter_px": radius_data["mean_diameter_px"],
            "syringe_volume_ml": density_data["volume_ml"],
            "sigma_syringe_volume_ml": density_data["sigma_volume_ml"],
            "syringe_volume_method": density_data["volume_method"],
            "liquid_temperature_C": LIQUID_TEMPERATURE_C,
        }
        viscosity_path = save_viscosity(video_name, viscosity_data, output_dir)
        print_viscosity_verdict(viscosity, liquid_name)
        print()
        print_uncertainty_budget(viscosity)
        print(f"Saved radius figure: {radius_figure}")
        print(f"Saved viscosity data: {viscosity_path}")
        plt.show()
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
