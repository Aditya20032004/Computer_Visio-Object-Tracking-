import argparse
import math
import time
from collections import OrderedDict, deque

import cv2
import numpy as np
from tabulate import tabulate


class CentroidTracker:
    def __init__(self, max_disappeared: int = 30, max_distance: float = 50.0):
        self.next_object_id = 1
        self.objects: "OrderedDict[int, tuple[int, int]]" = OrderedDict()
        self.disappeared: "OrderedDict[int, int]" = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

        # For each object ID, keep a short trajectory of (timestamp, (x, y))
        self.trajectories: dict[int, deque[tuple[float, tuple[int, int]]]] = {}
        # Track whether this object has already been counted crossing the line
        self.counted: dict[int, bool] = {}

    def register(self, centroid: tuple[int, int], timestamp: float) -> int:
        object_id = self.next_object_id
        self.next_object_id += 1

        self.objects[object_id] = centroid
        self.disappeared[object_id] = 0

        traj = deque(maxlen=64)
        traj.append((timestamp, centroid))
        self.trajectories[object_id] = traj
        self.counted[object_id] = False
        return object_id

    def deregister(self, object_id: int) -> None:
        if object_id in self.objects:
            del self.objects[object_id]
        if object_id in self.disappeared:
            del self.disappeared[object_id]
        self.trajectories.pop(object_id, None)
        self.counted.pop(object_id, None)

    def update(self, rects: list[tuple[int, int, int, int]], timestamp: float):
        # If no detections, mark all existing objects as disappeared
        if len(rects) == 0:
            to_deregister = []
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    to_deregister.append(object_id)
            for object_id in to_deregister:
                self.deregister(object_id)
            return self.objects, self.trajectories

        # Compute centroids for detected bounding boxes
        input_centroids: list[tuple[int, int]] = []
        for (start_x, start_y, end_x, end_y) in rects:
            c_x = int((start_x + end_x) / 2.0)
            c_y = int((start_y + end_y) / 2.0)
            input_centroids.append((c_x, c_y))

        # If no tracked objects, register all detections
        if len(self.objects) == 0:
            for centroid in input_centroids:
                self.register(centroid, timestamp)
            return self.objects, self.trajectories

        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        # Distance matrix between existing object centroids and new input centroids
        object_points = np.array(object_centroids, dtype="float32")
        input_points = np.array(input_centroids, dtype="float32")
        # Shape: (num_objects, num_inputs)
        diff = object_points[:, None, :] - input_points[None, :, :]
        distances = np.linalg.norm(diff, axis=2)

        # For each object (row), get the index of the closest input centroid
        rows = distances.min(axis=1).argsort()
        cols = distances.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        # Associate object IDs with input centroids
        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue

            if distances[row, col] > self.max_distance:
                continue

            object_id = object_ids[row]
            centroid = tuple(input_centroids[col])

            self.objects[object_id] = centroid
            self.disappeared[object_id] = 0
            if object_id not in self.trajectories:
                self.trajectories[object_id] = deque(maxlen=64)
            self.trajectories[object_id].append((timestamp, centroid))

            used_rows.add(row)
            used_cols.add(col)

        # Objects that didn't get matched might have disappeared
        unused_rows = set(range(distances.shape[0])) - used_rows
        unused_cols = set(range(distances.shape[1])) - used_cols

        # More existing objects than new detections -> some disappeared
        if distances.shape[0] >= distances.shape[1]:
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
        else:
            # New detections that do not match existing objects -> register new
            for col in unused_cols:
                centroid = tuple(input_centroids[col])
                self.register(centroid, timestamp)

        return self.objects, self.trajectories


def detect_moving_objects(frame: np.ndarray,
                          background_subtractor,
                          min_area: int) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    fg_mask = background_subtractor.apply(gray)

    # Remove shadows and noise
    _, fg_mask = cv2.threshold(fg_mask, 244, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rects: list[tuple[int, int, int, int]] = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        rects.append((x, y, x + w, y + h))

    return rects


def update_counts(tracker: CentroidTracker,
                  line_y: int,
                  counts: dict[str, int]) -> None:
    # Count objects that cross the horizontal virtual line at y = line_y
    for object_id, trajectory in tracker.trajectories.items():
        if len(trajectory) < 2:
            continue

        if tracker.counted.get(object_id):
            continue

        (_, (prev_x, prev_y)) = trajectory[-2]
        (_, (curr_x, curr_y)) = trajectory[-1]

        # Moving from top (north) to bottom (south)
        if prev_y < line_y <= curr_y:
            counts["down"] += 1
            counts["total"] += 1
            tracker.counted[object_id] = True
        # Moving from bottom (south) to top (north)
        elif prev_y > line_y >= curr_y:
            counts["up"] += 1
            counts["total"] += 1
            tracker.counted[object_id] = True


def compute_average_speed_for_counted(tracker: CentroidTracker) -> float:
    speeds: list[float] = []

    for object_id, trajectory in tracker.trajectories.items():
        if not tracker.counted.get(object_id):
            continue
        if len(trajectory) < 2:
            continue

        traj_list = list(trajectory)
        t0, (x0, y0) = traj_list[0]
        t1, (x1, y1) = traj_list[-1]
        dt = t1 - t0
        if dt <= 0:
            continue

        total_distance = 0.0
        prev_x, prev_y = x0, y0
        for ts, (cx, cy) in traj_list[1:]:
            dist = math.hypot(cx - prev_x, cy - prev_y)
            total_distance += dist
            prev_x, prev_y = cx, cy

        speed = total_distance / dt  # pixels per second
        speeds.append(speed)

    if not speeds:
        return 0.0

    return float(sum(speeds) / len(speeds))


def primary_direction(counts: dict[str, int]) -> str:
    up = counts.get("up", 0)
    down = counts.get("down", 0)

    if up == 0 and down == 0:
        return "N/A"
    if up > down:
        return "South -> North"
    if down > up:
        return "North -> South"
    return "Balanced"


def print_summary(counts: dict[str, int],
                  tracker: CentroidTracker,
                  start_time: float,
                  header: str = "Traffic summary") -> None:
    runtime = time.time() - start_time
    avg_speed = compute_average_speed_for_counted(tracker)

    table_data = [
        ["Runtime (s)", f"{runtime:.1f}"],
        ["Total crossings", counts["total"]],
        ["Up (South -> North)", counts["up"]],
        ["Down (North -> South)", counts["down"]],
        ["Avg speed (px/s)", f"{avg_speed:.2f}"],
        ["Primary direction", primary_direction(counts)],
    ]

    # Clear terminal for a cleaner view (optional)
    print("\033c", end="")
    print(header)
    print(tabulate(table_data, headers=["Metric", "Value"], tablefmt="github"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Terminal-based traffic counter using OpenCV. "
            "Tracks moving objects and prints a summary table every N seconds. "
            "No GUI is used (no windows are opened)."
        )
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video source index or path. Use '0' for default webcam.",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=500,
        help="Minimum contour area (in pixels) to be considered a valid moving object.",
    )
    parser.add_argument(
        "--line-position",
        type=float,
        default=0.5,
        help="Relative vertical position of the counting line (0.0 = top, 1.0 = bottom).",
    )
    parser.add_argument(
        "--report-interval",
        type=float,
        default=10.0,
        help="Seconds between summary table prints.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Determine video source (webcam index or file path)
    source: int | str
    if args.source.isdigit():
        source = int(args.source)
    else:
        source = args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    # Read one frame to determine frame size and counting line position
    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Failed to read initial frame from video source.")

    height, width = frame.shape[:2]
    line_y = int(height * float(args.line_position))

    # Rewind stream to start if possible
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    background_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=500,
        varThreshold=50,
        detectShadows=True,
    )

    tracker = CentroidTracker(max_disappeared=30, max_distance=50.0)
    counts = {"up": 0, "down": 0, "total": 0}

    start_time = time.time()
    last_report_time = start_time

    print("Starting terminal-based traffic counter.")
    print("Press Ctrl+C to stop.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of stream or failed to grab frame.")
                break

            timestamp = time.time()

            rects = detect_moving_objects(
                frame,
                background_subtractor=background_subtractor,
                min_area=args.min_area,
            )

            tracker.update(rects, timestamp)
            update_counts(tracker, line_y=line_y, counts=counts)

            # Periodically print summary table
            if timestamp - last_report_time >= float(args.report_interval):
                print_summary(
                    counts=counts,
                    tracker=tracker,
                    start_time=start_time,
                    header="Traffic summary (periodic report)",
                )
                last_report_time = timestamp

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        cap.release()
        # Final summary at end of session
        print_summary(
            counts=counts,
            tracker=tracker,
            start_time=start_time,
            header="Traffic summary (final report)",
        )


if __name__ == "__main__":
    main()
