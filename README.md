# Low-Bandwidth Traffic Flow Analyzer

This is a **terminal-based traffic counter** built with OpenCV. It is designed for low-bandwidth or offline scenarios where you cannot stream or upload full video, but still want to monitor traffic or pedestrian movement.

Instead of showing a GUI, it:
- Tracks moving objects across frames using simple centroid tracking.
- Counts how many objects cross a virtual line in the frame.
- Estimates their average speed in pixels/second.
- Infers the **primary direction of flow** (e.g. North → South).
- Prints periodic **summary tables** to the terminal using the `tabulate` library.

No windows are opened and no video is displayed.

## Files

- `low_bandwidth_traffic_counter.py` – main script that runs the terminal-based counter.
- `../generate_synthetic_traffic_video.py` – helper script (at the project root) to create a synthetic test video `synthetic_traffic.mp4` if you do not want to use a real camera.

## Dependencies

Install into your existing virtual environment (e.g. the `tf` environment in this project):

```bash
pip install opencv-python numpy tabulate
```

## Usage

From the project root (so paths are correct):

```bash
cd /home/aditya/mlproj
source tf/bin/activate  # if not already active
```

### 1. Using a webcam (if available)

```bash
python low_bandwidth_traffic_counter/low_bandwidth_traffic_counter.py
```

This is equivalent to:

```bash
python low_bandwidth_traffic_counter/low_bandwidth_traffic_counter.py --source 0
```

where `0` is the default camera index.

### 2. Using the synthetic test video (no webcam required)

First, generate the test video:

```bash
python generate_synthetic_traffic_video.py
```

This creates `synthetic_traffic.mp4` in the project root.

Then run the counter on that video:

```bash
python low_bandwidth_traffic_counter/low_bandwidth_traffic_counter.py \
  --source synthetic_traffic.mp4 \
  --report-interval 3
```

Every few seconds, the script clears the terminal and prints a summary table.

## Command-Line Options

`low_bandwidth_traffic_counter.py` supports several arguments:

- `--source` (string, default `"0"`)
  - Video source index or path.
  - Examples:
    - `--source 0` – default webcam.
    - `--source synthetic_traffic.mp4` – use the synthetic video.

- `--min-area` (int, default `500`)
  - Minimum contour area in pixels to consider a moving region as an object.
  - Increase to ignore small noise; decrease to detect smaller objects.

- `--line-position` (float, default `0.5`)
  - Relative vertical position of the virtual counting line.
  - `0.0` = top of frame, `1.0` = bottom of frame.
  - Example: `--line-position 0.3` places the line at 30% of the frame height from the top.

- `--report-interval` (float, default `10.0` seconds)
  - How often to print a summary table to the terminal.

## Output

Every report prints a markdown-style table to the terminal with metrics like:

- Runtime in seconds since the script started.
- Total number of line crossings.
- Count of objects moving up (South → North) and down (North → South).
- Estimated average speed in pixels/second for counted objects.
- Primary direction of movement (North → South, South → North, or Balanced).

This makes it suitable as a **low-bandwidth traffic or pedestrian flow analyzer** that emits only text/CSV-friendly statistics instead of video.
