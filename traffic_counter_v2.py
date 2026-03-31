"""
Enhanced Traffic Counter with Human Detection — v2.1
=====================================================
Two-stage human detection:
  1. MOG2 background subtraction  → motion blobs
  2. Shape heuristic (aspect ratio + area) + HOG pedestrian classifier
     → labels each blob as "human" or "unknown"

Key improvements over baseline:
  • Human vs vehicle/unknown breakdown in counts & speeds
  • Shape-based classifier (ratio >= 1.2, height >= 40px) works on any video
  • HOG pedestrian detector as secondary confirmation (real video)
  • 13 CLI flags including HOG tuning, max-frames, JSON session log
  • Per-frame FPS tracking and live console table

Usage:
  python traffic_counter_v2.py                          # webcam
  python traffic_counter_v2.py --source video.mp4
  python traffic_counter_v2.py --source video.mp4 --log-json out.json
"""

import argparse
import math
import time
import json
from collections import OrderedDict, deque
from datetime import datetime

import cv2
import numpy as np
from tabulate import tabulate


# ---------------------------------------------------------------------------
# Centroid Tracker
# ---------------------------------------------------------------------------

class CentroidTracker:
    def __init__(self, max_disappeared: int = 30, max_distance: float = 65.0):
        self.next_object_id = 1
        self.objects:      OrderedDict[int, tuple[int, int]] = OrderedDict()
        self.disappeared:  OrderedDict[int, int]             = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance    = max_distance

        self.trajectories:  dict[int, deque] = {}
        self.counted:       dict[int, bool]  = {}
        self.object_types:  dict[int, str]   = {}   # "human" | "unknown"
        self.first_seen:    dict[int, float] = {}
        self.bbox:          dict[int, tuple] = {}

    def register(self, centroid, timestamp, obj_type="unknown", rect=None):
        oid = self.next_object_id
        self.next_object_id += 1
        self.objects[oid]      = centroid
        self.disappeared[oid]  = 0
        traj = deque(maxlen=64)
        traj.append((timestamp, centroid))
        self.trajectories[oid] = traj
        self.counted[oid]      = False
        self.object_types[oid] = obj_type
        self.first_seen[oid]   = timestamp
        if rect:
            self.bbox[oid] = rect
        return oid

    def deregister(self, oid):
        for store in (self.objects, self.disappeared, self.trajectories,
                      self.counted, self.object_types, self.first_seen, self.bbox):
            store.pop(oid, None)

    def update(self, rects, timestamp):
        """rects: list of (x1, y1, x2, y2, obj_type)"""
        if not rects:
            for oid in list(self.disappeared):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return self.objects, self.trajectories

        input_centroids, input_types, input_rects = [], [], []
        for (x1, y1, x2, y2, t) in rects:
            input_centroids.append((int((x1 + x2) / 2), int((y1 + y2) / 2)))
            input_types.append(t)
            input_rects.append((x1, y1, x2, y2))

        if not self.objects:
            for i, c in enumerate(input_centroids):
                self.register(c, timestamp, input_types[i], input_rects[i])
            return self.objects, self.trajectories

        oids    = list(self.objects.keys())
        obj_pts = np.array(list(self.objects.values()), dtype="float32")
        inp_pts = np.array(input_centroids,             dtype="float32")
        D       = np.linalg.norm(obj_pts[:, None, :] - inp_pts[None, :, :], axis=2)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]
        used_r, used_c = set(), set()

        for r, c in zip(rows, cols):
            if r in used_r or c in used_c:
                continue
            if D[r, c] > self.max_distance:
                continue
            oid = oids[r]
            centroid = tuple(input_centroids[c])
            self.objects[oid]      = centroid
            self.disappeared[oid]  = 0
            self.trajectories.setdefault(oid, deque(maxlen=64)).append(
                (timestamp, centroid))
            # Promote "unknown" -> "human" if new detection says human
            if self.object_types.get(oid, "unknown") == "unknown" or input_types[c] == "human":
                self.object_types[oid] = input_types[c]
            self.bbox[oid] = input_rects[c]
            used_r.add(r); used_c.add(c)

        unused_r = set(range(D.shape[0])) - used_r
        unused_c = set(range(D.shape[1])) - used_c

        if D.shape[0] >= D.shape[1]:
            for r in unused_r:
                oid = oids[r]
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
        else:
            for c in unused_c:
                self.register(tuple(input_centroids[c]), timestamp,
                               input_types[c], input_rects[c])

        return self.objects, self.trajectories


# ---------------------------------------------------------------------------
# Human-Aware Detector
# ---------------------------------------------------------------------------

class HumanAwareDetector:
    """
    Detects moving objects and labels them human/unknown.

    Classification logic (applied to each motion blob):
      Step 1 — Shape heuristic:
        height/width ratio >= human_ratio_min  (humans are taller than wide)
        height >= human_min_height px
        area   <= human_max_area px²
        -> If all satisfied: label = "human"

      Step 2 — HOG pedestrian detector (on cropped region):
        If Step 1 failed but HOG fires with weight > hog_threshold: label = "human"

      Otherwise: label = "unknown" (vehicle, animal, noise, etc.)

    The shape heuristic is the primary classifier. It works on any resolution
    and does not need texture gradients (unlike pure HOG), making it robust
    for synthetic scenes, low-light, and compressed/low-fps sources.
    HOG acts as a secondary booster for real-world footage.
    """

    def __init__(self,
                 min_area:        int   = 250,
                 hog_scale:       float = 1.02,
                 hog_win_stride:  tuple = (4, 4),
                 hog_padding:     tuple = (8, 8),
                 hog_threshold:   float = 0.2,
                 human_ratio_min: float = 1.2,
                 human_min_h:     int   = 40,
                 human_max_area:  int   = 25000):

        self.min_area        = min_area
        self.hog_scale       = hog_scale
        self.hog_win_stride  = hog_win_stride
        self.hog_padding     = hog_padding
        self.hog_threshold   = hog_threshold
        self.human_ratio_min = human_ratio_min
        self.human_min_h     = human_min_h
        self.human_max_area  = human_max_area

        self._bg  = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=True)
        self._k   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    # -- Shape check ----------------------------------------------------------
    def _shape_human(self, x1, y1, x2, y2) -> bool:
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            return False
        ratio = bh / bw
        area  = bw * bh
        return (ratio >= self.human_ratio_min
                and bh  >= self.human_min_h
                and area <= self.human_max_area)

    # -- HOG check ------------------------------------------------------------
    def _hog_human(self, frame: np.ndarray, x1, y1, x2, y2) -> bool:
        H, W = frame.shape[:2]
        pad  = 12
        roi  = frame[max(0, y1 - pad):min(H, y2 + pad),
                     max(0, x1 - pad):min(W, x2 + pad)]
        if roi.shape[0] < 64 or roi.shape[1] < 32:
            return False
        roi_r   = cv2.resize(roi, (64, 128))
        rects_h, weights_h = self._hog.detectMultiScale(
            roi_r,
            winStride=self.hog_win_stride,
            padding=self.hog_padding,
            scale=self.hog_scale,
        )
        return len(rects_h) > 0 and float(weights_h[0]) > self.hog_threshold

    # -- Main detect ----------------------------------------------------------
    def detect(self, frame: np.ndarray) -> list:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fg   = self._bg.apply(gray)
        _, fg = cv2.threshold(fg, 244, 255, cv2.THRESH_BINARY)
        fg    = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  self._k, iterations=2)
        fg    = cv2.dilate(fg, self._k, iterations=2)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        results = []
        for c in contours:
            if cv2.contourArea(c) < self.min_area:
                continue
            x, y, w, h   = cv2.boundingRect(c)
            x1, y1, x2, y2 = x, y, x + w, y + h

            if self._shape_human(x1, y1, x2, y2):
                obj_type = "human"
            elif self._hog_human(frame, x1, y1, x2, y2):
                obj_type = "human"
            else:
                obj_type = "unknown"

            results.append((x1, y1, x2, y2, obj_type))
        return results


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------

def update_counts(tracker: CentroidTracker, line_y: int, counts: dict) -> None:
    for oid, trajectory in tracker.trajectories.items():
        if len(trajectory) < 2 or tracker.counted.get(oid):
            continue
        (_, (_, prev_y)) = trajectory[-2]
        (_, (_, curr_y)) = trajectory[-1]
        obj_type = tracker.object_types.get(oid, "unknown")

        if   prev_y < line_y <= curr_y:  direction = "down"
        elif prev_y > line_y >= curr_y:  direction = "up"
        else:                            continue

        counts["total"]   += 1
        counts[direction] += 1
        counts["by_type"][obj_type] = \
            counts["by_type"].get(obj_type, 0) + 1
        counts["by_direction_type"][f"{direction}_{obj_type}"] = \
            counts["by_direction_type"].get(f"{direction}_{obj_type}", 0) + 1
        tracker.counted[oid] = True


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------

def compute_speeds(tracker: CentroidTracker) -> dict:
    buckets: dict[str, list] = {"overall": [], "human": [], "unknown": []}
    for oid, trajectory in tracker.trajectories.items():
        if not tracker.counted.get(oid) or len(trajectory) < 2:
            continue
        tl = list(trajectory)
        t0, _  = tl[0]
        t1, _  = tl[-1]
        dt = t1 - t0
        if dt <= 0:
            continue
        dist = sum(
            math.hypot(cx - px, cy - py)
            for (_, (px, py)), (_, (cx, cy)) in zip(tl, tl[1:])
        )
        spd = dist / dt
        buckets["overall"].append(spd)
        buckets[tracker.object_types.get(oid, "unknown")].append(spd)

    return {k: (sum(v) / len(v) if v else 0.0) for k, v in buckets.items()}


def primary_direction(counts: dict) -> str:
    u, d = counts.get("up", 0), counts.get("down", 0)
    if u == 0 and d == 0: return "N/A"
    if u > d:  return "South -> North"
    if d > u:  return "North -> South"
    return "Balanced"


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_summary(counts, tracker, start_time, frame_stats, header="Traffic Summary"):
    runtime = time.time() - start_time
    speeds  = compute_speeds(tracker)
    bt  = counts.get("by_type", {})
    bdt = counts.get("by_direction_type", {})

    print("\033c", end="")
    print(f"\n{'='*56}\n  {header}\n  {datetime.now():%Y-%m-%d %H:%M:%S}\n{'='*56}")

    general = [
        ["Runtime (s)",             f"{runtime:.1f}"],
        ["Frames processed",        frame_stats.get("processed", 0)],
        ["Avg FPS",                 f"{frame_stats.get('fps', 0):.1f}"],
        ["Total crossings",         counts["total"]],
        ["Up  (South -> North)",    counts["up"]],
        ["Down (North -> South)",   counts["down"]],
        ["Primary direction",       primary_direction(counts)],
    ]
    print("\n[General]\n"
          + tabulate(general, headers=["Metric", "Value"], tablefmt="github"))

    types = [
        ["Humans detected",    bt.get("human",   0)],
        ["Unknown / vehicles", bt.get("unknown", 0)],
        ["Human  up",          bdt.get("up_human",    0)],
        ["Human  down",        bdt.get("down_human",  0)],
        ["Unknown up",         bdt.get("up_unknown",  0)],
        ["Unknown down",       bdt.get("down_unknown",0)],
    ]
    print("\n[Object Breakdown]\n"
          + tabulate(types, headers=["Metric", "Value"], tablefmt="github"))

    spd_data = [
        ["Avg speed overall   (px/s)", f"{speeds['overall']:.2f}"],
        ["Avg speed — human   (px/s)", f"{speeds['human']:.2f}"],
        ["Avg speed — unknown (px/s)", f"{speeds['unknown']:.2f}"],
    ]
    print("\n[Speed Analysis]\n"
          + tabulate(spd_data, headers=["Metric", "Value"], tablefmt="github"))


def export_json_log(counts, tracker, start_time, frame_stats, args_dict, output_path):
    runtime = time.time() - start_time
    speeds  = compute_speeds(tracker)
    log = {
        "session": {
            "start_time": datetime.fromtimestamp(start_time).isoformat(),
            "end_time":   datetime.now().isoformat(),
            "runtime_s":  round(runtime, 2),
        },
        "parameters":  args_dict,
        "frame_stats": frame_stats,
        "counts": {
            "total":             counts["total"],
            "up":                counts["up"],
            "down":              counts["down"],
            "by_type":           counts["by_type"],
            "by_direction_type": counts["by_direction_type"],
        },
        "speeds_px_per_sec": {k: round(v, 2) for k, v in speeds.items()},
        "primary_direction": primary_direction(counts),
    }
    with open(output_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"\n[LOG] JSON log saved -> {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Traffic counter with HOG + shape-heuristic human detection.")
    p.add_argument("--source",           default="0",    help="Video source (index or path).")
    p.add_argument("--min-area",         type=int,   default=250,   help="Min contour area (px²).")
    p.add_argument("--line-position",    type=float, default=0.5,   help="Counting line Y (0-1).")
    p.add_argument("--report-interval",  type=float, default=10.0,  help="Seconds between reports.")
    p.add_argument("--max-disappeared",  type=int,   default=30,    help="Frames before track dropped.")
    p.add_argument("--max-distance",     type=float, default=65.0,  help="Max centroid jump (px).")
    p.add_argument("--hog-scale",        type=float, default=1.02,  help="HOG pyramid scale.")
    p.add_argument("--hog-threshold",    type=float, default=0.2,   help="HOG confidence threshold.")
    p.add_argument("--human-ratio-min",  type=float, default=1.2,   help="Min h/w ratio for human.")
    p.add_argument("--human-min-height", type=int,   default=40,    help="Min blob height (px) for human.")
    p.add_argument("--human-max-area",   type=int,   default=25000, help="Max blob area (px²) for human.")
    p.add_argument("--log-json",         default="",    help="Path to JSON session log.")
    p.add_argument("--max-frames",       type=int,   default=0,     help="Stop after N frames (0=unlimited).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {source}")

    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Cannot read first frame.")

    height, width = frame.shape[:2]
    line_y        = int(height * args.line_position)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    video_fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    detector = HumanAwareDetector(
        min_area=args.min_area,
        hog_scale=args.hog_scale,
        hog_threshold=args.hog_threshold,
        human_ratio_min=args.human_ratio_min,
        human_min_h=args.human_min_height,
        human_max_area=args.human_max_area,
    )
    tracker = CentroidTracker(
        max_disappeared=args.max_disappeared,
        max_distance=args.max_distance,
    )
    counts      = {"up": 0, "down": 0, "total": 0,
                   "by_type": {}, "by_direction_type": {}}
    frame_stats = {"processed": 0, "fps": 0.0}

    start_time  = time.time()
    last_report = start_time
    t_loop      = time.time()

    print(f"[INFO] Resolution  : {width}x{height}")
    print(f"[INFO] Counting Y  : {line_y}  ({args.line_position*100:.0f}% from top)")
    print(f"[INFO] Video FPS   : {video_fps:.1f}")
    if total_frames > 0:
        print(f"[INFO] Total frames: {total_frames}")
    print("[INFO] Press Ctrl+C to stop.\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of stream.")
                break

            ts = time.time()
            frame_stats["processed"] += 1

            if args.max_frames > 0 and frame_stats["processed"] >= args.max_frames:
                print(f"[INFO] max-frames ({args.max_frames}) reached.")
                break

            rects = detector.detect(frame)
            tracker.update(rects, ts)
            update_counts(tracker, line_y, counts)
            frame_stats["fps"] = frame_stats["processed"] / max(ts - t_loop, 1e-6)

            if ts - last_report >= args.report_interval:
                print_summary(counts, tracker, start_time, frame_stats,
                               "Traffic Summary (periodic)")
                last_report = ts

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted.")
    finally:
        cap.release()
        print_summary(counts, tracker, start_time, frame_stats,
                       "Traffic Summary (FINAL)")
        if args.log_json:
            export_json_log(counts, tracker, start_time, frame_stats,
                             vars(args), args.log_json)


if __name__ == "__main__":
    main()
