# Low-Bandwidth Traffic Flow Analyzer

This is a **terminal-based traffic counter** built with OpenCV. It is designed for low-bandwidth or offline scenarios where you cannot stream or upload full video, but still want to monitor traffic or pedestrian movement.

Instead of showing a GUI, it:
- Tracks moving objects across frames using simple centroid tracking.
- Counts how many objects cross a virtual line in the frame.
"""
Human-Aware Traffic Counter (v2.1)
==================================

Terminal-based traffic counter that works in **low-bandwidth or offline**
scenarios. It uses OpenCV to detect moving objects, tracks them with a
centroid tracker, and classifies them as **human** or **unknown** using a
two-stage detector:

1. Background subtraction + shape heuristics (aspect ratio, height, area)
2. Optional HOG pedestrian detector for extra confirmation on real video

The script never opens a GUI window. Instead, it periodically clears the
terminal and prints Markdown-style summary tables with:

- Total crossings across a virtual line
- Up vs down counts
- Human vs unknown/vehicle breakdown
- Average speeds (pixels/second)
- Primary direction of flow

---

## Files in this repo

- `traffic_counter_v2.py`  – main human-aware traffic counter script.
- `run.sh`                 – convenience script to run the counter on
  `synthetic_traffic.mp4` with sensible defaults.
- `synthetic_traffic.mp4`  – example video file (replace with your own
  if desired).
- `traffic_counter_report.docx` – example report generated from the
  counter output.

---

## Requirements

- Python 3.8 or newer
- Packages (install with pip):

```bash
pip install opencv-python numpy tabulate
```

If you are using a virtual environment (recommended), activate it before
installing the packages and running the scripts.

---

## Quickstart: run via `run.sh`

The easiest way to try the traffic counter is through the shell script:

```bash
git clone <this-repo-url>
cd Computer_Visio-Object-Tracking-   # or the folder name you chose

# (Optional but recommended) activate your virtualenv here
# source ../tf/bin/activate

bash run.sh
```

By default `run.sh` executes:

```bash
python ./traffic_counter_v2.py \
  --source synthetic_traffic.mp4 \
  --report-interval 3
```

This uses `synthetic_traffic.mp4` in the repository root as the input
video and prints a refreshed console summary every 3 seconds.

To use your own video, either:

- Edit `run.sh` and change the value passed to `--source`, or
- Run `traffic_counter_v2.py` manually as shown below.

---

## Manual usage examples

From the repository root:

```bash
# 1) Use the default webcam (source index 0)
python traffic_counter_v2.py

# 2) Use a specific video file
python traffic_counter_v2.py --source path/to/video.mp4

# 3) Log the entire session as JSON for later analysis
python traffic_counter_v2.py \
  --source path/to/video.mp4 \
  --log-json session_log.json
```

If `--source` looks like an integer (e.g. "0"), it is treated as a
camera index. Otherwise it is treated as a video file path.

---

## Command-line options

`traffic_counter_v2.py` exposes several flags:

- `--source` (default: "0")
  - Video source index or path.
  - Examples:
    - `--source 0` – default webcam.
    - `--source synthetic_traffic.mp4` – example video in this repo.

- `--min-area` (int, default: 250)
  - Minimum contour area in pixels to treat a motion blob as an object.

- `--line-position` (float, default: 0.5)
  - Relative vertical position of the virtual counting line.
  - `0.0` = top of the frame, `1.0` = bottom.

- `--report-interval` (float, default: 10.0)
  - How often (in seconds) to clear the terminal and print a summary.

- `--max-disappeared` (int, default: 30)
  - How many frames an object can vanish before its track is dropped.

- `--max-distance` (float, default: 65.0)
  - Maximum allowed centroid jump (in pixels) between frames when
    matching tracks.

- `--hog-scale` (float, default: 1.02)
  - Scale factor for the HOG detector image pyramid.

- `--hog-threshold` (float, default: 0.2)
  - Minimum HOG confidence score required to classify a blob as human.

- `--human-ratio-min` (float, default: 1.2)
  - Minimum height/width ratio for the shape-based human heuristic.

- `--human-min-height` (int, default: 40)
  - Minimum blob height (in pixels) for the shape-based human heuristic.

- `--human-max-area` (int, default: 25000)
  - Maximum blob area (in pixels²) for the shape-based human heuristic.

- `--log-json` (string, default: "")
  - If provided, writes a JSON log of the session to this path when the
    script finishes.

- `--max-frames` (int, default: 0)
  - Stop after processing this many frames (0 = run until the stream
    ends or you interrupt with Ctrl+C).

---

## Output and interpretation

Every `report-interval` seconds (and once at the end), the script
clears the terminal and prints three tables:

1. **General** – runtime, frames processed, FPS, total crossings,
   up/down counts, and the primary direction of motion.
2. **Object Breakdown** – counts of humans vs unknown/vehicles, and
   per-direction splits such as `up_human`, `down_unknown`, etc.
3. **Speed Analysis** – average speed in pixels/second overall, for
   humans only, and for unknown objects.

These metrics are suitable for building text-only dashboards or feeding
into reports (for example, the sample `traffic_counter_report.docx` in
this repository).

"""
