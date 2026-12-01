#!/usr/bin/env python3
"""
LAB II - DIFFUSION: ink spreading in water
==========================================
STEP 1 (section A.1 of the lab guide), STEP 2 (intensity versus time) and
STEP 3 (relative concentration versus time)

STEP 1:
  - Open the diffusion video.
  - Spatial calibration: the user clicks TWO points a known distance apart
    (e.g. the Petri dish diameter or a visible ruler) and types that distance
    in cm.  The program computes
        s = L_cm / d_pixels   [cm/pixel]
  - Select a fixed MEASUREMENT REGION (where the ink diffuses).
  - Select a separate REFERENCE REGION in clean water.
  - Save everything to a .json file and a .png check image, used by the
    following steps (intensity versus time, profiles).

STEP 2:
  - Read setup_<video>.json (FIXED regions from step 1).
  - Read the video sequentially and, every dt seconds, measure the mean
    grayscale intensity in the measurement region (I_m) and in the
    reference region (I_r).
  - Save intensities_<video>.csv and a diagnostic .png figure.

STEP 3:
  - Read intensities_<video>.csv and compute
        C_relative(t) = 1 - I_m(t) / I_r(t)
    (a RELATIVE, dimensionless measure, not an absolute concentration in mol/L).
  - Save relative_concentration_<video>.csv and its .png figure.

STEP 4 (part B, points B.1 to B.5 in one run):
  - B.1 Choose at least three instants (interactively or with --times).
  - B.2 Draw ONE narrow strip across the ink, on the last instant.
  - B.3 Average the strip across its short dimension -> intensity profile I(x).
  - B.4 C_relative(x) = 1 - I(x) / I_reference(t), with the clear-water
        reference measured in the same frame.
  - B.5 Position in cm with the step 1 factor s, and plot one curve per instant.
  - Save profile_times_, profiles_ (.csv, .png), strip_ and profile_frame_ files.

STEP "all": steps 2, 3 and 4 in a row, reusing the step 1 configuration.

OUTPUT FOLDER: every file is written next to this script, in a folder named
after the selected video (output_diffusion_cold, output_diffusion_hot,
output_diffusion_warm, output_diffusion_reference or
output_diffusion_<stem>).  --output-dir overrides it.

NOTE: the .png photos of the ruler are NOT read by the program.  They are only
      for you to look up the real length and type it when asked.

Usage:
    python diffusion.py                    # no JSON -> step 1; JSON exists -> asks
    python diffusion.py --step 1           # force step 1 (select the regions again)
    python diffusion.py --step 2 --dt 1.0  # step 2 with the existing JSON
    python diffusion.py --video path/to/video.mp4 --step 2
    python diffusion.py --step 3           # C_relative(t) from the step 2 CSV
    python diffusion.py --step 3 --subtract-baseline   # also a curve starting at 0
    python diffusion.py --output-dir my_folder --step 2
    python diffusion.py --step 4           # part B: times, strip, profiles
    python diffusion.py --step 4 --times 20 42 173 --smooth 15 --origin-center
    python diffusion.py --step all --times 20 42 173  # steps 2, 3 and 4 in a row
    python diffusion.py --test             # only the synthetic checks

Dependencies: opencv-python, numpy, matplotlib
    pip install opencv-python numpy matplotlib
"""

import argparse
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def _ensure_dependencies():
    """Install opencv-python, numpy and matplotlib automatically if missing, so
    the script can be run with the VS Code 'Run Python File' button."""
    needed = {"cv2": "opencv-python", "numpy": "numpy", "matplotlib": "matplotlib"}
    missing = []
    for module, package in needed.items():
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(package)
    if missing:
        print(f"Installing missing dependencies: {', '.join(missing)} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        importlib.invalidate_caches()


_ensure_dependencies()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")             # figures are only saved, no extra windows
import matplotlib.pyplot as plt  # noqa: E402

# Always work from the script folder (wherever it is launched from)
SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(SCRIPT_DIR)

# --------------------------------------------------------------------------
# General settings
# --------------------------------------------------------------------------
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".MP4", ".MOV")
MAX_DISPLAY_W = 1100          # maximum on-screen window size
MAX_DISPLAY_H = 800

# Frame navigation keys shared by steps 1 and 4 (83/81 = right/left arrows)
NAV_KEYS = {ord('d'): 1, 83: 1, ord('a'): -1, 81: -1,
            ord('w'): 25, ord('s'): -25,
            ord('e'): 250, ord('q'): -250}

# Default video folder (searched next to the script and one level up)
DEFAULT_VIDEO_DIRNAMES = ("VIDEOS_DIFFUSION+REF", "VIDEOS_DIFFUSION_REF")

# Keywords in the video name -> output folder (checked in this order)
OUTPUT_KEYWORDS = (
    (("cold",), "output_diffusion_cold"),
    (("hot",), "output_diffusion_hot"),
    (("warm",), "output_diffusion_warm"),
    (("reference", "ref"), "output_diffusion_reference"),
)


# --------------------------------------------------------------------------
# 0. Output folder named after the selected video
# --------------------------------------------------------------------------
def output_dirname(video_path: Path) -> str:
    """Folder name derived from the video name (first matching keyword wins)."""
    stem = Path(video_path).stem.lower()
    for keywords, name in OUTPUT_KEYWORDS:
        if any(k in stem for k in keywords):
            return name
    return "output_diffusion_" + re.sub(r"[^a-z0-9_]", "_", stem)


def resolve_output_dir(video_path: Path, override=None) -> Path:
    """Output folder: --output-dir if given, otherwise next to the script."""
    if override:
        out = Path(override).expanduser()
        out = out if out.is_absolute() else SCRIPT_DIR / out
    else:
        out = SCRIPT_DIR / output_dirname(video_path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def test_output_dirname():
    """Automatic test of the folder-naming rule."""
    cases = {
        "cold_water.mp4": "output_diffusion_cold",
        "hot_water.mov": "output_diffusion_hot",
        "diffusion_reference.mp4": "output_diffusion_reference",
        "My Test 02.mp4": "output_diffusion_my_test_02",
    }
    ok = True
    for name, expected in cases.items():
        got = output_dirname(Path(name))
        ok &= got == expected
        print(f"  Folder test: {name!r:28} -> {got:30} "
              f"({'OK' if got == expected else 'FAIL, expected ' + expected})")
    if not ok:
        sys.exit("ERROR: the output folder naming rule is wrong.")


# --------------------------------------------------------------------------
# 1. Locate and choose the video
# --------------------------------------------------------------------------
def find_video_folder(script_dir: Path):
    """Look for the video folder next to the script, one or two levels up."""
    candidates = []
    for base in (script_dir, script_dir.parent, script_dir.parent.parent):
        for name in DEFAULT_VIDEO_DIRNAMES:
            candidates.append(base / name)
    for c in candidates:
        if c.is_dir():
            return c
    return None


def list_videos(folder: Path):
    vids = [p for p in sorted(folder.iterdir()) if p.suffix in VIDEO_EXTENSIONS]
    return vids


def choose_video(arg_video, script_dir: Path) -> Path:
    """Return the video path: from the argument, from a menu or typed by hand."""
    if arg_video:
        p = Path(arg_video).expanduser()
        if not p.is_file():
            sys.exit(f"ERROR: video file does not exist: {p}")
        return p

    folder = find_video_folder(script_dir)
    if folder is not None:
        vids = list_videos(folder)
        if vids:
            print(f"\nVideos found in: {folder}")
            for i, v in enumerate(vids, start=1):
                print(f"  [{i}] {v.name}")
            while True:
                ans = input("\nEnter the video number (or paste a path): ").strip()
                if ans.isdigit() and 1 <= int(ans) <= len(vids):
                    return vids[int(ans) - 1]
                p = Path(ans).expanduser()
                if p.is_file():
                    return p
                print("  Invalid choice, try again.")
        else:
            print(f"WARNING: folder {folder} contains no videos.")
    else:
        print("WARNING: folder VIDEOS_DIFFUSION+REF was not found.")

    while True:
        ans = input("Type the full path of the video: ").strip().strip('"').strip("'")
        p = Path(ans).expanduser()
        if p.is_file():
            return p
        print("  That file does not exist, try again.")


# --------------------------------------------------------------------------
# 2. Display helpers (window scaling + text)
# --------------------------------------------------------------------------
def display_scale(frame) -> float:
    """Factor so that the image fits on screen (<= 1.0)."""
    h, w = frame.shape[:2]
    return min(1.0, MAX_DISPLAY_W / w, MAX_DISPLAY_H / h)


def draw_banner(img, lines):
    """Write instructions on a semi-transparent band at the top."""
    overlay = img.copy()
    box_h = 14 + 22 * len(lines)
    cv2.rectangle(overlay, (0, 0), (img.shape[1], box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (10, 24 + 22 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------
# 3. Choose the frame on which the selections are made
# --------------------------------------------------------------------------
def choose_setup_frame(cap, n_frames, fps):
    """Browse the video and return the chosen (index, frame)."""
    idx = 0
    win = "Step 1 - choose frame"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    print("\n--- Choose the working frame ---")
    print("  D / right arrow : +1 frame             A / left arrow : -1")
    print("  W : +25 frames                         S : -25")
    print("  E : +250 frames                        Q : -250")
    print("  ENTER : accept this frame              ESC : quit the program")

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            idx = max(0, idx - 1)
            continue
        scale = display_scale(frame)
        view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame.copy()
        t = idx / fps if fps > 0 else 0.0
        draw_banner(view, [
            f"Frame {idx} / {n_frames - 1}   t = {t:.2f} s",
            "A/D +-1   S/W +-25   Q/E +-250   ENTER accept   ESC quit",
        ])
        cv2.imshow(win, view)
        key = cv2.waitKey(0) & 0xFF

        if key in (13, 10):                       # ENTER
            cv2.destroyWindow(win)
            return idx, frame
        if key == 27:                             # ESC
            cv2.destroyAllWindows()
            sys.exit("Cancelled by the user.")
        step = NAV_KEYS.get(key, 0)
        idx = int(np.clip(idx + step, 0, n_frames - 1))


# --------------------------------------------------------------------------
# 4. Spatial calibration: two clicks + distance typed by hand
# --------------------------------------------------------------------------
def pick_two_points(frame):
    """The user clicks two points. Returns ((x1,y1),(x2,y2)) in real pixels."""
    scale = display_scale(frame)
    base = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame.copy()
    pts = []          # in displayed-image coordinates
    win = "Step 1 - calibration: 2 clicks"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    print("\n--- Spatial calibration ---")
    print("  Click on the TWO ends of a known distance")
    print("  (visible ruler, Petri dish diameter, etc.).")
    print("  R : reset the points    ENTER : accept    ESC : quit")

    while True:
        view = base.copy()
        for p in pts:
            cv2.circle(view, p, 5, (0, 0, 255), -1)
            cv2.circle(view, p, 9, (255, 255, 255), 1)
        if len(pts) == 2:
            cv2.line(view, pts[0], pts[1], (0, 0, 255), 2)
            d_disp = float(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]))
            d_real = d_disp / scale
            draw_banner(view, [
                f"Marked distance: {d_real:.1f} pixels",
                "ENTER accept   R reset   ESC quit",
            ])
        else:
            draw_banner(view, [
                f"Click on the ends of the known distance ({len(pts)}/2)",
                "R reset   ESC quit",
            ])
        cv2.imshow(win, view)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('r'):
            pts.clear()
        elif key == 27:
            cv2.destroyAllWindows()
            sys.exit("Cancelled by the user.")
        elif key in (13, 10) and len(pts) == 2:
            cv2.destroyWindow(win)
            p1 = (pts[0][0] / scale, pts[0][1] / scale)
            p2 = (pts[1][0] / scale, pts[1][1] / scale)
            return p1, p2


def ask_known_length_cm() -> float:
    """Ask for the real distance in centimetres on the keyboard."""
    while True:
        ans = input("Real distance between the two points, in cm: ").strip().replace(",", ".")
        try:
            val = float(ans)
            if val > 0:
                return val
        except ValueError:
            pass
        print("  Enter a positive number, for example 8.5")


def scale_factor(length_cm: float, d_px: float) -> float:
    """Scale factor s = L / d in cm/pixel."""
    return length_cm / d_px


def calibrate(frame):
    """Return the calibration dictionary with s in cm/pixel."""
    p1, p2 = pick_two_points(frame)
    d_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    if d_px < 1.0:
        sys.exit("ERROR: the two points are too close together, repeat the calibration.")
    l_cm = ask_known_length_cm()
    s = scale_factor(l_cm, d_px)
    print(f"\n  d = {d_px:.1f} px   L = {l_cm:.3f} cm")
    print(f"  Scale factor  s = L/d = {s:.6f} cm/pixel")
    print(f"  Check: 100 px correspond to {100 * s:.3f} cm")
    return {
        "point_1_px": [round(p1[0], 2), round(p1[1], 2)],
        "point_2_px": [round(p2[0], 2), round(p2[1], 2)],
        "pixel_distance": round(d_px, 3),
        "known_length_cm": l_cm,
        "scale_cm_per_pixel": s,
    }


# --------------------------------------------------------------------------
# 5. Rectangular region selection (measurement and reference)
# --------------------------------------------------------------------------
def select_rectangle(frame, title, color, extra_rects=(), win_prefix="Step 1"):
    """
    Drag with the mouse to draw a rectangle.
    extra_rects: list of (rect, color, label) already chosen, to display them.
    win_prefix: start of the window title (step 1 by default, step 4 for the strip).
    Returns (x, y, w, h) in pixels of the original image.
    """
    scale = display_scale(frame)
    base = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame.copy()
    for (r, c, lbl) in extra_rects:
        x, y, w, h = [int(round(v * scale)) for v in r]
        cv2.rectangle(base, (x, y), (x + w, y + h), c, 2)
        cv2.putText(base, lbl, (x, max(16, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)

    state = {"start": None, "end": None, "drawing": False, "done": False}
    win = f"{win_prefix} - {title}"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["start"] = (x, y)
            state["end"] = (x, y)
            state["drawing"] = True
            state["done"] = False
        elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
            state["end"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["drawing"]:
            state["end"] = (x, y)
            state["drawing"] = False
            state["done"] = True

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    print(f"\n--- {title} ---")
    print("  Drag with the left mouse button to draw the rectangle.")
    print("  R : redo    ENTER : accept    ESC : quit")

    while True:
        view = base.copy()
        if state["start"] and state["end"]:
            cv2.rectangle(view, state["start"], state["end"], color, 2)
            x0, y0 = state["start"]
            x1, y1 = state["end"]
            w_disp, h_disp = abs(x1 - x0), abs(y1 - y0)
            draw_banner(view, [
                f"{title}: {int(w_disp / scale)} x {int(h_disp / scale)} px",
                "ENTER accept   R redo   ESC quit",
            ])
        else:
            draw_banner(view, [title, "Drag to draw   ESC quit"])
        cv2.imshow(win, view)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('r'):
            state.update({"start": None, "end": None, "drawing": False, "done": False})
        elif key == 27:
            cv2.destroyAllWindows()
            sys.exit("Cancelled by the user.")
        elif key in (13, 10) and state["done"]:
            x0, y0 = state["start"]
            x1, y1 = state["end"]
            x, y = min(x0, x1) / scale, min(y0, y1) / scale
            w, h = abs(x1 - x0) / scale, abs(y1 - y0) / scale
            if w < 5 or h < 5:
                print("  The rectangle is too small, draw it again.")
                state.update({"start": None, "end": None, "done": False})
                continue
            cv2.destroyWindow(win)
            H, W = frame.shape[:2]
            x = int(np.clip(round(x), 0, W - 1))
            y = int(np.clip(round(y), 0, H - 1))
            w = int(min(round(w), W - x))
            h = int(min(round(h), H - y))
            return (x, y, w, h)


def rects_overlap(a, b) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def mean_intensity(frame_bgr, rect) -> float:
    """Mean grayscale intensity inside the rectangle.
    Accepts a colour (BGR) frame or one already converted to gray, so that
    step 2 converts each frame only once and measures both regions."""
    x, y, w, h = rect
    if frame_bgr.ndim == 3:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame_bgr
    return float(gray[y:y + h, x:x + w].mean())


# --------------------------------------------------------------------------
# 6. STEP 1: regions and calibration
# --------------------------------------------------------------------------
def run_step1(video_path: Path, args, out_dir: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"ERROR: OpenCV cannot open the video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = n_frames / fps if fps > 0 else 0.0

    print("\n==========================================================")
    print(" LAB II - DIFFUSION | Step 1: regions and calibration")
    print("==========================================================")
    print(f"  Output folder : {out_dir}")
    print(f"  Video      : {video_path.name}")
    print(f"  Folder     : {video_path.parent}")
    print(f"  Resolution : {width} x {height} px")
    print(f"  fps        : {fps:.3f}")
    print(f"  Frames     : {n_frames}   (duration ~ {duration:.2f} s)")

    if n_frames <= 0:
        sys.exit("ERROR: the video has no readable frames.")

    # 6.1 Working frame
    frame_idx, frame = choose_setup_frame(cap, n_frames, fps)
    t_setup = frame_idx / fps if fps > 0 else 0.0
    print(f"\nChosen frame: {frame_idx}  (t = {t_setup:.2f} s)")

    # 6.2 Spatial calibration (2 clicks + distance typed by hand)
    calibration = None
    if not args.no_calibration:
        calibration = calibrate(frame)
    else:
        print("\nSpatial calibration skipped (--no-calibration).")

    # 6.3 Measurement region and reference region
    meas = select_rectangle(frame, "MEASUREMENT REGION (where the ink diffuses)",
                            (0, 215, 255))
    ref = select_rectangle(frame, "REFERENCE REGION (clean water)",
                           (0, 255, 0),
                           extra_rects=[(meas, (0, 215, 255), "measurement")])

    if rects_overlap(meas, ref):
        print("\n  WARNING: the two regions overlap. The reference must be in clean")
        print("           water, without ink. Run the program again if this is wrong.")

    # 6.4 Quick check on the chosen frame
    i_m = mean_intensity(frame, meas)
    i_r = mean_intensity(frame, ref)
    c_rel = 1.0 - i_m / i_r if i_r > 0 else float("nan")

    print("\n--- Check on the chosen frame ---")
    print(f"  Measurement region (x,y,w,h) = {meas}")
    print(f"  Reference region   (x,y,w,h) = {ref}")
    print(f"  I_m = {i_m:.2f}   I_r = {i_r:.2f}")
    print(f"  C_relative = 1 - I_m/I_r = {c_rel:.4f}")
    print("  (lab guide example: I_m = 80, I_r = 100  ->  C = 0.20)")

    # 6.5 Save configuration and check image
    stem = video_path.stem

    config = {
        "video_path": str(video_path),
        "video_name": video_path.name,
        "fps": fps,
        "n_frames": n_frames,
        "width_px": width,
        "height_px": height,
        "duration_s": duration,
        "setup_frame_index": frame_idx,
        "setup_frame_time_s": t_setup,
        "calibration": calibration,
        "measurement_region": {"x": meas[0], "y": meas[1], "w": meas[2], "h": meas[3]},
        "reference_region": {"x": ref[0], "y": ref[1], "w": ref[2], "h": ref[3]},
        "quick_check": {"I_m": i_m, "I_r": i_r, "C_relative": c_rel},
    }
    json_path = setup_json_path(video_path, out_dir)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    check = frame.copy()
    x, y, w, h = meas
    cv2.rectangle(check, (x, y), (x + w, y + h), (0, 215, 255), 3)
    cv2.putText(check, "measurement", (x, max(24, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 215, 255), 2, cv2.LINE_AA)
    x, y, w, h = ref
    cv2.rectangle(check, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(check, "reference", (x, max(24, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    if calibration:
        p1 = tuple(int(round(v)) for v in calibration["point_1_px"])
        p2 = tuple(int(round(v)) for v in calibration["point_2_px"])
        cv2.line(check, p1, p2, (0, 0, 255), 3)
        cv2.circle(check, p1, 6, (0, 0, 255), -1)
        cv2.circle(check, p2, 6, (0, 0, 255), -1)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        cv2.putText(check, f"{calibration['known_length_cm']} cm", mid,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    png_path = out_dir / f"setup_{stem}.png"
    cv2.imwrite(str(png_path), check)

    print("\n--- Saved files ---")
    print(f"  {json_path}")
    print(f"  {png_path}")

    # 6.6 Show the check image
    scale = display_scale(check)
    view = cv2.resize(check, None, fx=scale, fy=scale) if scale < 1.0 else check.copy()
    draw_banner(view, ["Final check: press any key to close"])
    cv2.imshow("Step 1 - check", view)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cap.release()
    print("\nStep 1 finished.\n")


# --------------------------------------------------------------------------
# 7. STEP 2: intensities I_m(t) and I_r(t) in the fixed regions
# --------------------------------------------------------------------------
def setup_json_path(video_path: Path, out_dir: Path) -> Path:
    """Path of the configuration JSON written by step 1 for this video."""
    return out_dir / f"setup_{video_path.stem}.json"


def self_test():
    """Known numerical case: measurement = 80, reference = 100 -> 80.000 and 100.000."""
    img = np.full((200, 300, 3), 255, dtype=np.uint8)   # white background
    meas, ref = (20, 30, 100, 80), (180, 30, 90, 120)
    img[30:110, 20:120] = 80                            # measurement region (gray 80)
    img[30:150, 180:270] = 100                          # reference region (gray 100)
    i_m, i_r = mean_intensity(img, meas), mean_intensity(img, ref)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)        # same path as step 2
    ok = (f"{i_m:.3f}" == "80.000" and f"{i_r:.3f}" == "100.000"
          and mean_intensity(gray, meas) == i_m and mean_intensity(gray, ref) == i_r)
    print(f"  Synthetic test: I_m = {i_m:.3f} (expected 80.000), "
          f"I_r = {i_r:.3f} (expected 100.000) -> {'OK' if ok else 'FAIL'}")
    if not ok:
        sys.exit("ERROR: mean_intensity does not return the expected values.")


def print_rows(rows):
    print(f"  {'frame':>7} {'t (s)':>10} {'I_m (0-255)':>12} {'I_r (0-255)':>12}")
    for fr, t, im, ir in rows:
        print(f"  {fr:>7d} {t:>10.3f} {im:>12.3f} {ir:>12.3f}")


def quality_checks(data, cfg):
    """Quality warnings and consistency checks at the end of step 2."""
    frames, t, i_m, i_r = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
    print("\n--- Quality checks ---")
    n_warn = 0

    # Change of the reference between start and end
    var_r = abs(i_r[-1] - i_r[0]) / i_r[0] if i_r[0] > 0 else float("inf")
    if var_r > 0.15:
        n_warn += 1
        print(f"  WARNING: I_r changes by {100 * var_r:.1f} % (initial {i_r[0]:.3f}, "
              f"final {i_r[-1]:.3f}). The reference region may be contaminated")
        print("           with ink or the lighting has changed a lot.")

    # Saturation / underexposure
    for name, arr in (("measurement (I_m)", i_m), ("reference (I_r)", i_r)):
        bad = (arr > 250) | (arr < 5)
        if bad.any():
            n_warn += 1
            k = int(np.argmax(bad))
            print(f"  WARNING: {name} region outside [5, 250] in {int(bad.sum())} samples "
                  f"(first at t = {t[k]:.2f} s, value {arr[k]:.3f}): possible "
                  f"{'saturation' if arr[k] > 250 else 'underexposure'}.")

    # I_r <= 0 -> step 3 will divide by it
    if (i_r <= 0).any():
        n_warn += 1
        print(f"  WARNING: I_r <= 0 in {int((i_r <= 0).sum())} samples; step 3 "
              "divides by I_r and will fail on them.")

    # Physical sense: I_m should decrease; I_r roughly constant
    d_m = (i_m[0] - i_m[-1]) / i_m[0] if i_m[0] > 0 else 0.0
    d_r = (i_r[0] - i_r[-1]) / i_r[0] if i_r[0] > 0 else 0.0
    print(f"  Relative drop from start to end: I_m {100 * d_m:+.1f} %   I_r {100 * d_r:+.1f} %")
    if d_m <= 0:
        n_warn += 1
        print("  WARNING: I_m does not decrease with time; is the measurement region "
              "where the ink arrives?")
    elif d_r > 0.5 * d_m:
        n_warn += 1
        print("  WARNING: I_r drops similarly to I_m; the reference region is "
              "probably badly chosen.")
    if n_warn == 0:
        print("  No warnings.")

    # Consistency with the step 1 quick_check
    print("\n--- Consistency with step 1 ---")
    idx0 = cfg["setup_frame_index"]
    qc = cfg["quick_check"]
    hit = np.where(frames == idx0)[0]
    if hit.size:
        k = hit[0]
        print(f"  Frame {idx0}: step 2 I_m = {i_m[k]:.3f}, I_r = {i_r[k]:.3f} | "
              f"step 1 I_m = {qc['I_m']:.3f}, I_r = {qc['I_r']:.3f}")
        print(f"  Differences: dI_m = {i_m[k] - qc['I_m']:+.3f}, "
              f"dI_r = {i_r[k] - qc['I_r']:+.3f}")
    else:
        print(f"  No sample falls on step 1 frame {idx0} (see extra measurement above).")


def run_step2(video_path: Path, dt: float, out_dir: Path):
    json_path = setup_json_path(video_path, out_dir)
    if not json_path.is_file():
        sys.exit(f"ERROR: {json_path} does not exist. Run step 1 first (--step 1).")
    with open(json_path, encoding="utf-8") as f:
        cfg = json.load(f)

    video = Path(cfg["video_path"])
    if not video.is_file():          # in case the project folder has been moved
        video = video_path
    fps = float(cfg["fps"])
    r = cfg["measurement_region"]
    meas = (r["x"], r["y"], r["w"], r["h"])
    r = cfg["reference_region"]
    ref = (r["x"], r["y"], r["w"], r["h"])
    if dt <= 0 or fps <= 0:
        sys.exit("ERROR: dt and fps must be positive.")
    step = max(1, int(round(fps * dt)))      # process 1 out of every 'step' frames
    dt_real = step / fps
    setup_idx = int(cfg["setup_frame_index"])

    print("\n==========================================================")
    print(" LAB II - DIFFUSION | Step 2: intensity versus time")
    print("==========================================================")
    print(f"  Output folder : {out_dir}")
    self_test()
    print(f"  Configuration : {json_path}")
    print(f"  Video         : {video}")
    print(f"  fps           : {fps:.3f}")
    print(f"  Measurement region (x,y,w,h) = {meas}")
    print(f"  Reference region   (x,y,w,h) = {ref}")
    print(f"  Requested dt = {dt:.3f} s -> 1 out of every {step} frames "
          f"(actual dt = {dt_real:.4f} s)")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"ERROR: OpenCV cannot open the video: {video}")

    # SEQUENTIAL reading (no cap.set).  grab() + retrieve() is equivalent to
    # cap.read(), but only decodes into an image the frames that are used:
    # much faster on 4K phone videos.
    rows, extra, idx = [], None, 0
    print("\nReading the video ...")
    while cap.grab():
        if idx % step == 0 or idx == setup_idx:
            ok, frame = cap.retrieve()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            vals = (mean_intensity(gray, meas), mean_intensity(gray, ref))
            if idx % step == 0:
                rows.append((idx, idx / fps, *vals))
                if len(rows) % 10 == 0:
                    print(f"  {len(rows):5d} samples   t = {idx / fps:7.1f} s   "
                          f"I_m = {vals[0]:6.2f}   I_r = {vals[1]:6.2f}")
            if idx == setup_idx:
                extra = vals            # to compare with the step 1 quick_check
        idx += 1
    cap.release()
    n_read = idx

    if not rows:
        sys.exit("ERROR: no frame of the video could be read.")
    data = np.array(rows, dtype=float)

    # Save CSV
    stem = video_path.stem
    csv_path = out_dir / f"intensities_{stem}.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("frame,t_s,I_m,I_r\n")
        for fr, t, im, ir in rows:
            f.write(f"{fr},{t:.4f},{im:.3f},{ir:.3f}\n")

    # Diagnostic figure
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(data[:, 1], data[:, 2], "o-", ms=3, label="I_m (measurement region)")
    ax.plot(data[:, 1], data[:, 3], "s-", ms=3, label="I_r (reference, clean water)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean grayscale intensity (0-255)")
    ax.set_title(f"Intensity in the fixed regions - {video.name} (dt = {dt_real:.3f} s)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    png_path = out_dir / f"intensities_{stem}.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    # Terminal summary
    duration = n_read / fps
    print("\n--- Summary ---")
    print(f"  Frames read      : {n_read}   (JSON: {cfg['n_frames']})")
    print(f"  Samples          : {len(rows)}")
    print(f"  Expected ~ duration/dt + 1 = {duration:.2f}/{dt:.3f} + 1 = "
          f"{duration / dt + 1:.1f}")
    print(f"  Actual sampling interval: {dt_real:.4f} s")
    print("\n  First 5 rows:")
    print_rows(rows[:5])
    print("  Last 5 rows:")
    print_rows(rows[-5:])
    if extra is not None and setup_idx % step != 0:
        qc = cfg["quick_check"]
        print(f"\n  Extra measurement on the step 1 frame ({setup_idx}, not in the CSV):")
        print(f"    step 2 I_m = {extra[0]:.3f}, I_r = {extra[1]:.3f} | "
              f"step 1 I_m = {qc['I_m']:.3f}, I_r = {qc['I_r']:.3f}")

    quality_checks(data, cfg)

    print("\n--- Saved files ---")
    print(f"  {csv_path}")
    print(f"  {png_path}")
    print("\nStep 2 finished.\n")


# --------------------------------------------------------------------------
# 8. STEP 3: relative concentration C_relative(t) = 1 - I_m / I_r
# --------------------------------------------------------------------------
def relative_concentration(i_m, i_r):
    """C_relative = 1 - I_m/I_r.  Returns NaN where I_r <= 0 (no division)."""
    i_m = np.asarray(i_m, dtype=float)
    i_r = np.asarray(i_r, dtype=float)
    c = np.full(i_m.shape, np.nan)
    ok = i_r > 0
    c[ok] = 1.0 - i_m[ok] / i_r[ok]
    return c


def self_test_concentration():
    """Control cases: guide (80, 100) -> 0.20; no ink (I_m = I_r) -> 0."""
    c1 = float(relative_concentration(80.0, 100.0))
    c2 = float(relative_concentration(137.25, 137.25))
    c3 = float(relative_concentration(80.0, 0.0))
    ok = abs(c1 - 0.20) < 1e-12 and c2 == 0.0 and np.isnan(c3)
    print(f"  C_relative test: (80, 100) -> {c1:.4f} (expected 0.2000), "
          f"I_m = I_r -> {c2:.4f} (expected 0), I_r = 0 -> {c3} (no division) "
          f"-> {'OK' if ok else 'FAIL'}")
    if not ok:
        sys.exit("ERROR: the C_relative calculation does not give the expected values.")


def self_test_calibration():
    """Calibration check: 250 pixels corresponding to 5 cm -> s = 0.020 cm/pixel."""
    s = scale_factor(5.0, 250.0)
    ok = abs(s - 0.020) < 1e-12
    print(f"  Calibration test: 5 cm / 250 px -> s = {s:.3f} cm/pixel "
          f"(expected 0.020) -> {'OK' if ok else 'FAIL'}")
    if not ok:
        sys.exit("ERROR: the scale factor calculation is wrong.")


def read_intensities_csv(csv_path: Path, extra=()):
    """Read the step 2 CSV (csv module) and return a dict of numpy arrays.
    'extra' lists additional required columns (e.g. C_relative for step 4)."""
    import csv
    required = ("frame", "t_s", "I_m", "I_r", *extra)
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in required if c not in (reader.fieldnames or [])]
        if missing:
            sys.exit(f"ERROR: CSV {csv_path.name} is missing the columns: {missing}")
        rows = list(reader)
    if not rows:
        sys.exit(f"ERROR: CSV {csv_path.name} has no data rows.")
    data = {c: np.array([float(r[c]) for r in rows]) for c in required}
    data["frame"] = data["frame"].astype(int)
    return data


def show_figure_window(png_path: Path):
    """Show the saved figure in a window (the default backend is Agg)."""
    for backend in ("macosx", "QtAgg", "TkAgg"):
        try:
            plt.switch_backend(backend)
            break
        except Exception:
            continue
    else:
        print(f"  (No GUI backend available; open {png_path} manually.)")
        return
    img = plt.imread(png_path)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w / 150, h / 150))
    fig.add_axes([0, 0, 1, 1]).imshow(img)
    fig.axes[0].axis("off")
    plt.show()


def run_step3(video_path: Path, subtract_baseline: bool, out_dir: Path, show: bool = True):
    stem = video_path.stem
    csv_in = out_dir / f"intensities_{stem}.csv"

    print("\n==========================================================")
    print(" LAB II - DIFFUSION | Step 3: relative concentration C(t)")
    print("==========================================================")
    print(f"  Output folder : {out_dir}")
    print("  C_relative = 1 - I_m / I_r  -> intensity-based RELATIVE measure,")
    print("  dimensionless; it is NOT an absolute concentration in mol/L.")
    self_test_concentration()

    if not csv_in.is_file():
        print(f"\nERROR: {csv_in} does not exist")
        print("       Run step 2 first:  python diffusion.py --step 2")
        sys.exit(1)

    # Name and fps for the title (optional: step 1 JSON)
    video_name, fps = video_path.name, None
    json_path = setup_json_path(video_path, out_dir)
    if json_path.is_file():
        with open(json_path, encoding="utf-8") as f:
            cfg = json.load(f)
        video_name, fps = cfg.get("video_name", video_name), cfg.get("fps")

    d = read_intensities_csv(csv_in)
    n_in = len(d["t_s"])
    c = relative_concentration(d["I_m"], d["I_r"])
    valid = ~np.isnan(c)

    # Invalid rows (I_r <= 0): warn and exclude them
    for k in np.where(~valid)[0]:
        print(f"  WARNING: I_r = {d['I_r'][k]:.3f} <= 0 at t = {d['t_s'][k]:.3f} s "
              f"(frame {d['frame'][k]}); row discarded.")
    frame, t = d["frame"][valid], d["t_s"][valid]
    i_m, i_r, c = d["I_m"][valid], d["I_r"][valid], c[valid]
    if c.size == 0:
        sys.exit("ERROR: no valid row in the step 2 CSV.")

    # Optional baseline correction: subtract C(t=0), C_relative is left untouched
    c_corr = c - c[0] if subtract_baseline else None

    # Save CSV (I_m and I_r copied as they are, not recomputed)
    csv_out = out_dir / f"relative_concentration_{stem}.csv"
    with open(csv_out, "w", encoding="utf-8") as f:
        f.write("frame,t_s,I_m,I_r,C_relative" +
                (",C_relative_corrected" if subtract_baseline else "") + "\n")
        for k in range(c.size):
            line = f"{frame[k]},{t[k]:.4f},{i_m[k]:.4f},{i_r[k]:.4f},{c[k]:.4f}"
            if subtract_baseline:
                line += f",{c_corr[k]:.4f}"
            f.write(line + "\n")

    # Figure
    y = c_corr if subtract_baseline else c
    fig, ax = plt.subplots(figsize=(9, 5.5))
    if subtract_baseline:
        ax.plot(t, c, "-", color="0.7", lw=1, label="C_relative, uncorrected")
    ax.plot(t, y, "o-", ms=3, lw=1.2, color="tab:blue",
            label="C_relative - C(t=0)" if subtract_baseline else "C_relative")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("C_relative = 1 - I_m/I_r (dimensionless)")
    title = f"Relative concentration versus time - {video_name}"
    if fps:
        title += f" ({fps:.2f} fps)"
    if subtract_baseline:
        title += "\nwith baseline subtracted: C(t) - C(t=0)"
    ax.set_title(title)
    fig.text(0.5, 0.01, "intensity-based relative measure, "
             "not an absolute concentration in mol/L",
             ha="center", va="bottom", fontsize=9, style="italic", color="0.3")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    png_out = out_dir / f"relative_concentration_{stem}.png"
    fig.savefig(png_out, dpi=150)
    plt.close(fig)

    # Summary
    k_max = int(np.argmax(c))
    print("\n--- Summary (uncorrected C_relative, dimensionless) ---")
    print(f"  Valid samples: {c.size}   discarded: {n_in - c.size}   "
          f"(rows in input CSV: {n_in})")
    print(f"  C(t=0)  = {c[0]:+.4f}   (t = {t[0]:.3f} s)")
    print(f"  C final = {c[-1]:+.4f}   (t = {t[-1]:.3f} s)")
    print(f"  C max   = {c[k_max]:+.4f}   at t = {t[k_max]:.3f} s")
    if subtract_baseline:
        print(f"  With --subtract-baseline: corrected final C = {c_corr[-1]:+.4f}")
    if c[0] < 0:
        print("  Note: C(t=0) < 0 -> the measurement region is slightly brighter than "
              "the reference at the start.")

    # Physical sense: it should grow (compare the first and last thirds)
    n3 = max(1, c.size // 3)
    c_ini, c_fin = c[:n3].mean(), c[-n3:].mean()
    print(f"  Mean of first third = {c_ini:+.4f}   of last third = {c_fin:+.4f}")
    if c_fin < c_ini:
        print("  WARNING: C_relative DECREASES with time: the sign is inverted or "
              "the regions are swapped.")
    if abs(c[0]) > 0.05:
        print(f"  WARNING: C(t=0) = {c[0]:+.4f} is not close to zero; check whether the "
              "measurement region already had ink or the two regions are lit differently.")

    # Manual check of one row (the middle one)
    k = c.size // 2
    print(f"\n  Control row (frame {frame[k]}): 1 - {i_m[k]:.3f}/{i_r[k]:.3f} "
          f"= {1 - i_m[k] / i_r[k]:.4f}  -> in the CSV: {c[k]:.4f}")

    print("\n--- Saved files ---")
    print(f"  {csv_out}")
    print(f"  {png_out}")
    if show:
        show_figure_window(png_out)
    print("\nStep 3 finished.\n")


# --------------------------------------------------------------------------
# 9. STEP 4 (part B): relative concentration versus position
# --------------------------------------------------------------------------
MIN_PROFILE_TIMES = 3


def times_label(times_s):
    """Short ASCII list of the selected times, for the on-screen banner."""
    return ", ".join(f"{t:.1f}" for t in times_s) if times_s else "none"


def browse_profile_times(cap, n_frames, fps):
    """Interactive selection with the step 1 navigation keys.
    Returns the sorted list of selected frame indices."""
    idx, selected, msg = 0, [], ""
    win = "Step 4 - choose profile times"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    print("\n--- Choose the profile times ---")
    print("  A/D : -/+1 frame   S/W : -/+25   Q/E : -/+250")
    print("  ENTER : add this frame     BACKSPACE : remove the last one")
    print(f"  F : finish (at least {MIN_PROFILE_TIMES} times)     ESC : quit without saving")

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            idx = max(0, idx - 1)
            continue
        scale = display_scale(frame)
        view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame.copy()
        lines = [
            f"Frame {idx} / {n_frames - 1}   t = {idx / fps:.2f} s",
            f"Selected ({len(selected)}): {times_label([i / fps for i in selected])} s",
            "A/D +-1  S/W +-25  Q/E +-250  ENTER add  BKSP undo  F finish  ESC quit",
        ]
        if msg:
            lines.append(msg)
        draw_banner(view, lines)
        cv2.imshow(win, view)
        key = cv2.waitKey(0) & 0xFF
        msg = ""

        if key in (13, 10):                                  # ENTER: add
            if idx in selected:
                msg = f"t = {idx / fps:.2f} s is already selected"
            else:
                selected.append(idx)
            print(f"  {msg or f'Added frame {idx} (t = {idx / fps:.2f} s)'}")
        elif key in (8, 127):                                # BACKSPACE: undo
            if selected:
                i = selected.pop()
                print(f"  Removed frame {i} (t = {i / fps:.2f} s)")
            else:
                msg = "Nothing to remove"
        elif key in (ord('f'), ord('F')):                    # F: finish
            if len(selected) >= MIN_PROFILE_TIMES:
                cv2.destroyWindow(win)
                return sorted(selected)
            msg = f"At least {MIN_PROFILE_TIMES} times are required ({len(selected)} selected)"
        elif key == 27:                                      # ESC: quit
            cv2.destroyAllWindows()
            cap.release()
            sys.exit("Cancelled by the user. Nothing was saved.")
        else:
            idx = int(np.clip(idx + NAV_KEYS.get(key, 0), 0, n_frames - 1))


def times_to_frames(times_s, fps, n_frames):
    """--times: t -> round(t * fps); rejects values outside the video and duplicates."""
    frames = []
    for t in times_s:
        idx = int(round(t * fps))
        if t < 0 or idx > n_frames - 1:
            print(f"  REJECTED: t = {t} s is outside the video "
                  f"(0 to {(n_frames - 1) / fps:.2f} s).")
        elif idx in frames:
            print(f"  REJECTED: t = {t} s gives frame {idx}, which is already selected.")
        else:
            frames.append(idx)
    return sorted(frames)


def read_frames_sequential(video: Path, indices):
    """Read the requested frames sequentially (no seeking, as in step 2)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"ERROR: OpenCV cannot open the video: {video}")
    wanted, frames, idx = set(indices), {}, 0
    while len(frames) < len(wanted) and cap.grab():
        if idx in wanted:
            ok, frame = cap.retrieve()
            if ok:
                frames[idx] = frame
        idx += 1
    cap.release()
    missing = sorted(wanted - frames.keys())
    if missing:
        sys.exit(f"ERROR: frames {missing} could not be read from the video.")
    return frames


def suggest_profile_times(csv_path: Path):
    """Terminal-only suggestion: times at which C_relative reaches ~25/50/90 %
    of its total rise (from C(t=0) to the mean of the last 10 % of samples).
    A level counts as reached only when the curve stays above it from then
    on, so short transient spikes at the start are ignored."""
    if not csv_path.is_file():
        return
    d = read_intensities_csv(csv_path, extra=("C_relative",))
    t, c = d["t_s"], d["C_relative"]
    if c.size < 10:
        return
    c0, c_end = c[0], c[-max(1, c.size // 10):].mean()
    rise = c_end - c0
    print("\n--- Suggestion (from the step 3 CSV; not applied, you may ignore it) ---")
    if rise <= 0:
        print("  C_relative does not rise overall; no suggestion.")
        return
    sugg = []
    for f in (0.25, 0.50, 0.90):
        level = c0 + f * rise
        below = np.where(c < level)[0]
        k = 0 if below.size == 0 else min(below[-1] + 1, c.size - 1)
        sugg.append(t[k])
        print(f"  {int(f * 100):>2d} % of the rise (C ~ {level:.4f}) reached at t ~ {t[k]:.1f} s")
    print(f"  Suggested: --times {' '.join(f'{x:.0f}' for x in sugg)}")


def save_profile_frame(frame, idx, t, path: Path):
    """Save the full-resolution frame with its time written on it (ASCII only)."""
    img = frame.copy()
    fs = max(0.8, img.shape[1] / 900)                 # font size grows with the image
    text = f"t = {t:.2f} s   (frame {idx})"
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    pad = int(10 * fs)
    cv2.rectangle(img, (0, 0), (tw + 2 * pad, th + base + 2 * pad), (0, 0, 0), -1)
    cv2.putText(img, text, (pad, th + pad), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def time_tag(t: float) -> str:
    """Time rounded to one decimal, safe for file and column names: 42.0 -> '42_0'."""
    return f"{t:.1f}".replace(".", "_")


def strip_geometry(rect):
    """Orientation from the shape: wider than tall -> length along x."""
    x, y, w, h = rect
    return ("x", w, h) if w > h else ("y", h, w)      # (axis, length_px, width_px)


def strip_profile(gray, rect):
    """B.3: average the strip across its SHORT dimension -> 1 value per pixel of length."""
    x, y, w, h = rect
    crop = gray[y:y + h, x:x + w].astype(float)
    return crop.mean(axis=0) if w > h else crop.mean(axis=1)


def moving_average(c, n):
    """Moving average of n pixels; the edges are averaged over the available points."""
    if n <= 1:
        return c.copy()
    k = np.ones(int(n))
    return np.convolve(c, k, mode="same") / np.convolve(np.ones_like(c), k, mode="same")


def fwhm(c, s):
    """Full width at half maximum (cm) of the peak, above the profile baseline
    (10th percentile).  Uses a light smoothing so pixel noise does not cut it."""
    cs = moving_average(c, max(5, c.size // 100))
    base, k = np.percentile(cs, 10), int(np.argmax(cs))
    half = base + 0.5 * (cs[k] - base)
    left, right = k, k
    while left > 0 and cs[left - 1] >= half:
        left -= 1
    while right < cs.size - 1 and cs[right + 1] >= half:
        right += 1
    return (right - left + 1) * s


def self_test_profile():
    """Profile checks: I = 80 vs reference 100 -> 0.20, and 1449 px * 0.006829 ~ 9.9 cm."""
    gray = np.full((50, 200), 255, np.uint8)
    gray[20:30, 10:190] = 80                       # horizontal strip of intensity 80
    prof = strip_profile(gray, (10, 20, 180, 10))
    c = relative_concentration(prof, np.full_like(prof, 100.0))
    ok1 = prof.size == 180 and np.all(np.abs(c - 0.20) < 1e-12)
    length_cm = 1449 * 0.006829
    ok2 = abs(length_cm - 9.9) < 0.01
    print(f"  Profile test: I = 80, I_ref = 100 -> C_relative = {c[0]:.4f} at all "
          f"{prof.size} points (expected 0.2000) -> {'OK' if ok1 else 'FAIL'}")
    print(f"  Strip length test: 1449 px * 0.006829 cm/px = {length_cm:.3f} cm "
          f"(expected ~9.9) -> {'OK' if ok2 else 'FAIL'}")
    if not (ok1 and ok2):
        sys.exit("ERROR: the profile calculation does not give the expected values.")


def draw_labelled_rect(img, rect, color, label):
    """Rectangle + label on a full-resolution image (text size grows with the image)."""
    x, y, w, h = rect
    fs = max(0.8, img.shape[1] / 1200)
    th = max(2, int(2 * fs))
    cv2.rectangle(img, (x, y), (x + w, y + h), color, th)
    cv2.putText(img, label, (x, max(int(30 * fs), y - int(10 * fs))),
                cv2.FONT_HERSHEY_SIMPLEX, fs, color, th, cv2.LINE_AA)


def run_step4(video_path: Path, out_dir: Path, times_s=None, smooth=0,
              origin_center=False, show=True):
    json_path = setup_json_path(video_path, out_dir)
    print("\n==========================================================")
    print(" LAB II - DIFFUSION | Step 4 (part B): concentration versus position")
    print("==========================================================")
    print(f"  Output folder : {out_dir}")
    if not json_path.is_file():
        print(f"\nERROR: {json_path} does not exist.")
        print("       Run step 1 first:  python diffusion.py --step 1")
        sys.exit(1)
    with open(json_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if not cfg.get("calibration"):
        print("\nERROR: the step 1 configuration has no spatial calibration (it was run")
        print("       with --no-calibration). Part B needs the factor s in cm/pixel:")
        print("       run step 1 again WITHOUT --no-calibration.")
        sys.exit(1)
    self_test_profile()

    video = Path(cfg["video_path"])
    if not video.is_file():          # in case the project folder has been moved
        video = video_path
    fps, n_frames = float(cfg["fps"]), int(cfg["n_frames"])
    duration = n_frames / fps
    s = float(cfg["calibration"]["scale_cm_per_pixel"])
    r = cfg["reference_region"]
    ref = (r["x"], r["y"], r["w"], r["h"])
    print(f"  Video    : {cfg['video_name']}")
    print(f"  fps      : {fps:.3f}")
    print(f"  Frames   : {n_frames}")
    print(f"  Duration : {duration:.2f} s")
    print(f"  s        : {s:.6f} cm/pixel (from step 1)")

    stem = video_path.stem
    suggest_profile_times(out_dir / f"relative_concentration_{stem}.csv")

    # ---- B.1  Choice of the instants: --times (no window) or interactive
    print("\n--- B.1 Times ---")
    if times_s:
        print(f"  Times given with --times: {times_s} s (no selection window)")
        frames_sel = times_to_frames(times_s, fps, n_frames)
        source = "--times"
    else:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            sys.exit(f"ERROR: OpenCV cannot open the video: {video}")
        frames_sel = browse_profile_times(cap, n_frames, fps)
        cap.release()
        source = "interactive"
    if len(frames_sel) < MIN_PROFILE_TIMES:
        sys.exit(f"ERROR: at least {MIN_PROFILE_TIMES} different valid times are "
                 f"required ({len(frames_sel)} given). Nothing was saved.")
    instants = [{"frame": i, "t_s": i / fps} for i in frames_sel]

    # Automatic check of the time axis before writing anything
    bad = [p for p in instants
           if p["frame"] != int(round(p["t_s"] * fps)) or not 0 <= p["t_s"] <= duration]
    if bad:
        for p in bad:
            print(f"  MISMATCH: frame {p['frame']}, t = {p['t_s']:.4f} s, "
                  f"round(t*fps) = {round(p['t_s'] * fps)}, duration = {duration:.2f} s")
        sys.exit("ERROR: time-axis check failed. Nothing was saved.")
    print(f"  Time-axis check: frame = round(t*fps) and 0 <= t <= {duration:.2f} s "
          f"for all {len(instants)} instants -> OK")

    # ONE sequential pass (grab/retrieve, no cap.set) decoding only these frames;
    # they are kept in memory for the strip selection (B.2) and the profiles (B.3)
    print("  Reading the selected frames (one sequential pass) ...")
    frames = read_frames_sequential(video, frames_sel)

    # ---- B.2  Strip, selected once on the LAST instant and reused for all
    print("\n--- B.2 Strip ---")
    last = frames[frames_sel[-1]]
    strip = select_rectangle(last, "STRIP across the ink (drag a narrow rectangle)",
                             (255, 0, 255), extra_rects=[(ref, (0, 255, 0), "reference")],
                             win_prefix="Step 4")
    axis, length_px, width_px = strip_geometry(strip)
    print(f"  Strip (x,y,w,h) = {strip}, length along {axis}")
    print(f"  Length = {length_px} px = {length_px * s:.3f} cm   "
          f"Width = {width_px} px = {width_px * s:.3f} cm")
    if length_px < 4 * width_px:
        print("  WARNING: the strip is not clearly elongated (length < 4 x width); "
              "the averaging is then not over a narrow strip.")
    check = last.copy()
    draw_labelled_rect(check, strip, (255, 0, 255), "strip")
    draw_labelled_rect(check, ref, (0, 255, 0), "reference")
    strip_png = out_dir / f"strip_{stem}.png"
    cv2.imwrite(str(strip_png), check)

    # ---- B.3 + B.4  Strip profile and reference in the SAME frame -> C_relative(x)
    print("\n--- B.3/B.4 Profiles: C_relative(x) = 1 - I(x) / I_reference(t) ---")
    profiles = []                   # (instant, I_ref, C_relative unsmoothed)
    for p in instants:
        gray = cv2.cvtColor(frames[p["frame"]], cv2.COLOR_BGR2GRAY)
        i_ref = mean_intensity(gray, ref)
        if i_ref <= 0:
            print(f"  WARNING: I_reference = {i_ref:.3f} <= 0 at t = {p['t_s']:.2f} s; "
                  "time skipped.")
            continue
        prof = strip_profile(gray, strip)
        c = relative_concentration(prof, np.full_like(prof, i_ref))
        p["I_reference"] = i_ref
        profiles.append((p, i_ref, c))
        print(f"  t = {p['t_s']:8.2f} s   I_reference = {i_ref:.3f}")
    if not profiles:
        sys.exit("ERROR: no valid profile (all reference intensities <= 0).")

    # Profile length: one point per pixel of the strip length, same for all times
    n_pts = {c.size for _, _, c in profiles}
    ok_len = n_pts == {length_px}
    print(f"  Profile length check: {sorted(n_pts)} points, strip length {length_px} px "
          f"-> {'OK' if ok_len else 'MISMATCH'}")
    if not ok_len:
        sys.exit("ERROR: the profiles do not have one point per strip pixel.")

    # ---- B.5  Positions in cm and figure
    shown = [moving_average(c, smooth) for _, _, c in profiles]   # plotted values
    k0 = int(np.argmax(shown[0])) if origin_center else 0
    pos_cm = (np.arange(length_px) - k0) * s
    origin_txt = (f"origin at the C_relative maximum of t = {profiles[0][0]['t_s']:.1f} s "
                  "(ink drop centre)" if origin_center else "origin at the start of the strip")
    span = length_px * s
    # Length covered by the axis: first to last pixel, plus one pixel
    axis_len = pos_cm[-1] - pos_cm[0] + s
    print("\n--- B.5 Positions ---")
    print(f"  position_cm = (pixel_index - {k0}) * s;  {origin_txt}")
    print(f"  Axis from {pos_cm[0]:.3f} to {pos_cm[-1]:.3f} cm -> covers {axis_len:.3f} cm; "
          f"strip length {length_px} px * {s:.6f} cm/px = {span:.3f} cm "
          f"-> {'OK' if abs(axis_len - span) < 1e-9 else 'MISMATCH'}")

    # CSV (always unsmoothed values)
    csv_path = out_dir / f"profiles_{stem}.csv"
    cols = [f"C_relative_t{time_tag(p['t_s'])}" for p, _, _ in profiles]
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("position_cm," + ",".join(cols) + "\n")
        for j in range(length_px):
            f.write(f"{pos_cm[j]:.4f}," + ",".join(f"{c[j]:.4f}" for _, _, c in profiles) + "\n")

    # Figure
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for (p, _, _), y in zip(profiles, shown):
        ax.plot(pos_cm, y, lw=1.3, label=f"t = {p['t_s']:.1f} s")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlabel("position along the strip (cm)")
    ax.set_ylabel("C_relative = 1 - I(x)/I_reference (dimensionless)")
    title = f"Relative concentration profiles - {cfg['video_name']}"
    title += f"\n{origin_txt}"
    if smooth > 1:
        title += f"; moving average of {smooth} px"
    ax.set_title(title, fontsize=11)
    fig.text(0.5, 0.01, "intensity-based relative measure, "
             "not an absolute concentration in mol/L",
             ha="center", va="bottom", fontsize=9, style="italic", color="0.3")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    prof_png = out_dir / f"profiles_{stem}.png"
    fig.savefig(prof_png, dpi=150)
    plt.close(fig)

    # One PNG per instant, with the time written on it
    written = [csv_path, prof_png, strip_png]
    for p in instants:
        png = out_dir / f"profile_frame_{stem}_t{time_tag(p['t_s'])}.png"
        save_profile_frame(frames[p["frame"]], p["frame"], p["t_s"], png)
        p["png"] = png.name
        written.append(png)

    # JSON with everything needed to reproduce the profiles
    out_json = out_dir / f"profile_times_{stem}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"video_name": cfg["video_name"], "fps": fps, "n_frames": n_frames,
                   "duration_s": duration, "selection": source, "instants": instants,
                   "strip": {"x": strip[0], "y": strip[1], "w": strip[2], "h": strip[3],
                             "orientation": f"length along {axis}",
                             "length_px": length_px, "width_px": width_px,
                             "length_cm": span},
                   "scale_cm_per_pixel": s, "origin": origin_txt,
                   "origin_pixel_index": k0, "smooth_px": smooth}, f, indent=2)
    written.insert(0, out_json)

    # Summary
    widths = [fwhm(y, s) for y in shown]
    print("\n--- Summary ---")
    print(f"  Strip length: {span:.3f} cm ({length_px} points per profile)")
    print(f"  {'frame':>7} {'t (s)':>9} {'I_ref':>9} {'points':>7} {'C max':>8} "
          f"{'at (cm)':>9} {'FWHM (cm)':>10}")
    for (p, i_ref, c), y, wd in zip(profiles, shown, widths):
        k = int(np.argmax(y))
        print(f"  {p['frame']:>7d} {p['t_s']:>9.2f} {i_ref:>9.3f} {c.size:>7d} "
              f"{y[k]:>8.4f} {pos_cm[k]:>9.3f} {wd:>10.3f}")
    if smooth > 1:
        print(f"  (C max, position and FWHM from the profiles smoothed over {smooth} px)")

    # Physical sense: the peak should widen (and get lower) with time
    if not all(b > a for a, b in zip(widths, widths[1:])):
        print("  WARNING: the width at half maximum does not increase with time. The strip "
              "may not cross the ink distribution, or the times are too close together.")
    elif shown[-1].max() >= shown[0].max():
        print("  Note: the width increases with time, but the latest peak is not lower "
              "than the earliest one.")
    else:
        print("  Physical check: the peak gets wider and lower with time -> OK")

    print("\n--- Saved files ---")
    for w in written:
        print(f"  {w}")
    print("\nCheck the figure: the curves should be clearly different from one another.")
    if show:
        show_figure_window(prof_png)
    print("\nStep 4 finished.\n")


# --------------------------------------------------------------------------
# 10. Main program: choose the step
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Lab II Diffusion - Steps 1, 2 and 3")
    ap.add_argument("--video", help="video path (if not given, a menu is shown)")
    ap.add_argument("--step", choices=("1", "2", "3", "4", "all"),
                    help="1 = regions and calibration, 2 = intensities I_m(t), I_r(t), "
                         "3 = relative concentration C(t), "
                         "4 = concentration profiles versus position (part B), "
                         "all = steps 2, 3 and 4 in a row")
    ap.add_argument("--times", type=float, nargs="+", metavar="T",
                    help="step 4: profile times in seconds, e.g. --times 20 42 173 "
                         "(skips the time selection window)")
    ap.add_argument("--smooth", type=int, default=0, metavar="N",
                    help="step 4: moving average of N pixels along the profiles in the "
                         "figure (default 0 = off; the CSV is never smoothed)")
    ap.add_argument("--origin-center", action="store_true",
                    help="step 4: put the position origin at the C_relative maximum of "
                         "the earliest instant (ink drop centre)")
    ap.add_argument("--dt", type=float, default=1.0,
                    help="step 2 sampling interval in seconds (default 1.0)")
    ap.add_argument("--output-dir",
                    help="output folder (default: output_diffusion_<name> next to the "
                         "script, derived from the video name)")
    ap.add_argument("--no-calibration", action="store_true",
                    help="skip the spatial calibration (not needed for C(t))")
    ap.add_argument("--subtract-baseline", action="store_true",
                    help="step 3: add C_relative_corrected = C(t) - C(t=0)")
    ap.add_argument("--no-show", action="store_true",
                    help="step 3: save the figure without opening the window")
    ap.add_argument("--test", action="store_true",
                    help="only run the synthetic tests")
    args = ap.parse_args()

    if args.test:
        self_test()
        self_test_concentration()
        self_test_calibration()
        self_test_profile()
        test_output_dirname()
        return

    video_path = choose_video(args.video, SCRIPT_DIR)
    out_dir = resolve_output_dir(video_path, args.output_dir)
    json_path = setup_json_path(video_path, out_dir)

    step = args.step if args.step in (None, "all") else int(args.step)
    if step is None:
        if not json_path.is_file():
            step = 1
        else:
            print(f"\nThe step 1 configuration already exists: {json_path}")
            while True:
                ans = input("  [R] reuse it and run step 2   "
                            "[N] select the regions again (step 1): ").strip().lower()
                if ans in ("r", ""):
                    step = 2
                    break
                if ans == "n":
                    step = 1
                    break
                print("  Please answer R or N.")

    if step == 1:
        run_step1(video_path, args, out_dir)
    if step in (2, "all"):
        run_step2(video_path, args.dt, out_dir)
    if step in (3, "all"):
        # in "all" the step 3 window is not shown, so the chain is not interrupted
        run_step3(video_path, args.subtract_baseline, out_dir,
                  show=not args.no_show and step == 3)
    if step in (4, "all"):
        run_step4(video_path, out_dir, args.times, args.smooth,
                  args.origin_center, show=not args.no_show)


if __name__ == "__main__":
    main()
