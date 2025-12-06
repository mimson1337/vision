"""
Vehicle detection + tracking + optical-flow-based speed estimation
Foundations for project: detects vehicles with YOLOv8, tracks (simple centroid tracker placeholder),
computes optical flow inside each detection bbox and estimates relative speed (pixels/frame or meters/second
if a pixel-to-meter scale and frame rate are provided).

Usage:
    python vehicle_speed_optical_flow.py --video input.mp4 --output out.mp4 --model yolov8n.pt

Notes:
- This is a lightweight, well-documented starting point. Replace the simple tracker with DeepSORT
  later (instructions in comments).
- If you want absolute speeds (m/s or km/h), provide --ppm (pixels per meter) OR provide a homography
  transform (not implemented here) and the physical measurement for calibration.

Dependencies:
    pip install opencv-python numpy pandas ultralytics

If you plan to use DeepSORT, install a DeepSORT implementation and adapt the Tracker class to wrap it.
"""

import argparse
import time
from collections import deque
from dataclasses import dataclass
from typing import Tuple, Dict, List

import cv2
import numpy as np
import pandas as pd

# Try to import ultralytics YOLO. If not installed, user must install it.
try:
    from ultralytics import YOLO
except Exception as e:
    YOLO = None


@dataclass
class DetectedObject:
    id: int
    cls: str
    bbox: Tuple[int, int, int, int]  # x1,y1,x2,y2
    centroid: Tuple[int, int]
    last_seen_frame: int
    flow_magnitude: float = 0.0
    flow_angle: float = 0.0
    rel_speed_px_per_frame: float = 0.0


class SimpleCentroidTracker:
    """A very simple centroid-based tracker to assign persistent IDs.
    Good enough for prototypes and unit testing; swap with DeepSORT for production-quality tracking.
    """

    def __init__(self, max_lost=30):
        self.next_object_id = 0
        self.objects: Dict[int, Tuple[int, int]] = {}  # id -> centroid
        self.lost: Dict[int, int] = {}  # id -> consecutive frames lost
        self.max_lost = max_lost

    def register(self, centroid):
        oid = self.next_object_id
        self.objects[oid] = centroid
        self.lost[oid] = 0
        self.next_object_id += 1
        return oid

    def deregister(self, oid):
        del self.objects[oid]
        del self.lost[oid]

    def update(self, detections):
        # detections: list of (x1,y1,x2,y2)
        # Case 1: no detections → only mark existing as lost
        if len(detections) == 0:
            for oid in list(self.lost.keys()):
                self.lost[oid] += 1
                if self.lost[oid] > self.max_lost:
                    self.deregister(oid)
            return dict(self.objects)

        # Compute input centroids
        input_centroids = []
        for (x1, y1, x2, y2) in detections:
            cX = int((x1 + x2) / 2.0)
            cY = int((y1 + y2) / 2.0)
            input_centroids.append((cX, cY))

        # Case 2: tracker empty → register all
        if len(self.objects) == 0:
            for c in input_centroids:
                self.register(c)
            return dict(self.objects)

        # Case 3: normal matching
        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        # Convert to numpy safely
        objC = np.array(object_centroids)
        inpC = np.array(input_centroids)

        # Safety check — if shapes are wrong
        if objC.ndim != 2 or objC.shape[0] == 0:
            for c in input_centroids:
                self.register(c)
            return dict(self.objects)

        if inpC.ndim != 2 or inpC.shape[0] == 0:
            for oid in list(self.lost.keys()):
                self.lost[oid] += 1
                if self.lost[oid] > self.max_lost:
                    self.deregister(oid)
            return dict(self.objects)

        # Distance matrix
        D = np.linalg.norm(objC[:, None, :] - inpC[None, :, :], axis=2)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        assigned_rows = set()
        assigned_cols = set()

        for row, col in zip(rows, cols):
            if row in assigned_rows or col in assigned_cols:
                continue
            oid = object_ids[row]
            self.objects[oid] = tuple(input_centroids[col])
            self.lost[oid] = 0
            assigned_rows.add(row)
            assigned_cols.add(col)

        # register new
        for i, c in enumerate(input_centroids):
            if i not in assigned_cols:
                self.register(c)

        # mark lost old
        for i, oid in enumerate(object_ids):
            if i not in assigned_rows:
                self.lost[oid] += 1
                if self.lost[oid] > self.max_lost:
                    self.deregister(oid)

        return dict(self.objects)


class OpticalFlowAnalyzer:
    def __init__(self, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2):
        # Parameters for Farneback (default tuned values)
        self.pyr_scale = pyr_scale
        self.levels = levels
        self.winsize = winsize
        self.iterations = iterations
        self.poly_n = poly_n
        self.poly_sigma = poly_sigma

    def calc_flow(self, prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                                            self.pyr_scale, self.levels, self.winsize,
                                            self.iterations, self.poly_n, self.poly_sigma, 0)
        return flow

    def analyze_bbox(self, flow: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        h, w = flow.shape[:2]
        # Clip bbox to frame
        x1c = max(0, x1)
        y1c = max(0, y1)
        x2c = min(w - 1, x2)
        y2c = min(h - 1, y2)
        if x2c <= x1c or y2c <= y1c:
            return 0.0, 0.0

        crop = flow[y1c:y2c, x1c:x2c]
        # compute mean vector
        mean_vec = crop.reshape(-1, 2).mean(axis=0)
        mag = np.linalg.norm(mean_vec)
        angle = (np.arctan2(mean_vec[1], mean_vec[0]) * 180 / np.pi) % 360
        return float(mag), float(angle)


class YOLODetector:
    def __init__(self, model_path: str, device: str = 'cpu', classes_keep: List[str] = None):
        if YOLO is None:
            raise ImportError('ultralytics YOLO not available. Install with `pip install ultralytics`.')
        self.model = YOLO(model_path)
        self.device = device
        self.classes_keep = classes_keep

    def detect(self, frame: np.ndarray):
        # ultralytics returns list of results
        results = self.model(frame, imgsz=640, device=self.device)[0]
        detections = []
        for box, score, cls in zip(results.boxes.xyxy, results.boxes.conf, results.boxes.cls):
            x1, y1, x2, y2 = map(int, box.cpu().numpy())
            score = float(score.cpu().numpy())
            cls_id = int(cls.cpu().numpy())
            cls_name = self.model.names.get(cls_id, str(cls_id))
            if self.classes_keep and cls_name not in self.classes_keep:
                continue
            detections.append({'bbox': (x1, y1, x2, y2), 'score': score, 'class': cls_name})
        return detections


def draw_flow_arrows(img: np.ndarray, flow: np.ndarray, step=16):
    h, w = img.shape[:2]
    y, x = np.mgrid[step/2:h:step, step/2:w:step].astype(int)
    fx, fy = flow[y, x].T

    # create a copy for drawing
    vis = img.copy()
    for (x0, y0, dx, dy) in zip(x.flatten(), y.flatten(), fx.flatten(), fy.flatten()):
        cv2.arrowedLine(vis, (x0, y0), (int(x0 + dx), int(y0 + dy)), color=(0, 255, 0), thickness=1, tipLength=0.3)
    return vis


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, required=True, help='Path to input video')
    parser.add_argument('--output', type=str, default='out.mp4', help='Path to output video')
    parser.add_argument('--model', type=str, default='yolov8n.pt', help='Path to YOLO model')
    parser.add_argument('--device', type=str, default='cpu', help='cpu or cuda')
    parser.add_argument('--fps', type=float, default=None, help='If known, override input video FPS')
    parser.add_argument('--ppm', type=float, default=None, help='Pixels per meter (for absolute speed). Optional')
    parser.add_argument('--class', dest='target_class', type=str, default='car', help='Target class to compute flow for')
    parser.add_argument('--save_csv', dest='save_csv', action='store_true', help='Save per-object speeds to CSV')
    return parser.parse_args()


def main():
    args = parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print('Cannot open video', args.video)
        return

    fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    detector = YOLODetector(args.model, device=args.device, classes_keep=None)
    tracker = SimpleCentroidTracker(max_lost=50)
    flow_analyzer = OpticalFlowAnalyzer()

    prev_gray = None
    frame_idx = 0

    # bookkeeping: id -> DetectedObject
    objects: Dict[int, DetectedObject] = {}

        # ----- VEHICLE COUNTER -----
    VALID_CLASSES = {
        "bicycle": "bicycle",
        "motorcycle": "motorcycle",
        "car": "car",
        "van": "transporter (van)",
        "transporter": "transporter (van)",
        "bus": "bus",
        "truck": "truck",
    }

    vehicle_counts = {
        "bicycle": 0,
        "motorcycle": 0,
        "car": 0,
        "transporter (van)": 0,
        "bus": 0,
        "truck": 0,
        "unknown": 0
    }


    csv_rows = []

    start_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_disp = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        detections = detector.detect(frame)
        bboxes = [d['bbox'] for d in detections]
        classes = [d['class'] for d in detections]

        id_to_centroid = tracker.update(bboxes)

        # reconcile detections -> ids by nearest centroid
        id_assignments = {}
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            cX = int((x1 + x2) / 2.0)
            cY = int((y1 + y2) / 2.0)
            # find nearest id
            closest_id = None
            min_dist = float('inf')
            for oid, cent in id_to_centroid.items():
                d = (cent[0] - cX) ** 2 + (cent[1] - cY) ** 2
                if d < min_dist:
                    min_dist = d
                    closest_id = oid
            if closest_id is not None:
                id_assignments[closest_id] = {'bbox': bbox, 'class': classes[i]}

        if prev_gray is not None:
            flow = flow_analyzer.calc_flow(prev_gray, gray)
        else:
            flow = np.zeros((height, width, 2), dtype=np.float32)

        # update objects info and draw
        for oid, data in id_assignments.items():
            bbox = data['bbox']
            cls_name = data['class']
            cls_lower = cls_name.lower()

            if cls_lower in VALID_CLASSES:
                count_class = VALID_CLASSES[cls_lower]
            else:
                count_class = "unknown"

            # count vehicle only once (first time it's seen)
            if oid not in objects:
                vehicle_counts[count_class] += 1

            # Only compute flow for target_class (or compute for all and store class)
            mag, angle = flow_analyzer.analyze_bbox(flow, bbox)
            # convert mag (pixels per frame) -> pixels per second
            rel_speed_px_s = mag * fps
            rel_speed_px_frame = mag
            # convert to m/s if ppm provided
            speed_m_s = None
            if args.ppm:
                meters_per_pixel = 1.0 / args.ppm
                speed_m_s = rel_speed_px_s * meters_per_pixel

            # update objects dict
            if oid not in objects:
                cX = int((bbox[0] + bbox[2]) / 2.0)
                cY = int((bbox[1] + bbox[3]) / 2.0)
                objects[oid] = DetectedObject(id=oid, cls=cls_name, bbox=bbox, centroid=(cX, cY), last_seen_frame=frame_idx)

            obj = objects[oid]
            obj.bbox = bbox
            obj.last_seen_frame = frame_idx
            obj.flow_magnitude = mag
            obj.flow_angle = angle
            obj.rel_speed_px_per_frame = rel_speed_px_frame

            # draw bbox, id, class
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame_disp, (x1, y1), (x2, y2), (0, 180, 255), 2)
            label = f"ID {oid} {cls_name}"
            cv2.putText(frame_disp, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # draw speed text
            if speed_m_s is not None:
                txt = f"{speed_m_s:.2f} m/s"
            else:
                txt = f"{rel_speed_px_s:.1f} px/s"
            cv2.putText(frame_disp, txt, (x1, y2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            # if this is the target class, draw averaged flow arrows inside bbox
            if cls_name == args.target_class:
                # draw flow arrows on a subsampled grid for clarity
                crop = frame.copy()
                x1c = max(0, x1)
                y1c = max(0, y1)
                x2c = min(width - 1, x2)
                y2c = min(height - 1, y2)
                sub_flow = flow[y1c:y2c, x1c:x2c]
                if sub_flow.size != 0:
                    # draw arrows on frame_disp with offset
                    step = max(8, int(min(x2c - x1c, y2c - y1c) / 10))
                    # draw arrows onto the main image with offset
                    hsub, wsub = sub_flow.shape[:2]
                    ys, xs = np.mgrid[step//2:hsub:step, step//2:wsub:step].astype(int)
                    for (yy, xx) in zip(ys.flatten(), xs.flatten()):
                        dx, dy = sub_flow[yy, xx]
                        pt1 = (x1c + xx, y1c + yy)
                        pt2 = (int(pt1[0] + dx), int(pt1[1] + dy))
                        cv2.arrowedLine(frame_disp, pt1, pt2, (0, 255, 0), 1, tipLength=0.3)

            # log CSV row
            csv_rows.append({'frame': frame_idx, 'id': oid, 'class': cls_name,
                             'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                             'flow_px_frame': mag, 'flow_angle_deg': angle,
                             'rel_px_s': rel_speed_px_s,
                             'speed_m_s': speed_m_s})

        # Draw global dense flow optionally for debugging (commented by default)
        # frame_flow_vis = draw_flow_arrows(frame, flow, step=24)

        out.write(frame_disp)
                # ----- DRAW VEHICLE COUNTS -----
        counter_x = 20
        counter_y = height - 170
        cv2.putText(frame_disp, "Counted vehicles:", (counter_x, counter_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        offset = 25
        for i, (cls_name, val) in enumerate(vehicle_counts.items()):
            line = f"{cls_name}: {val}"
            cv2.putText(frame_disp, line, 
                        (counter_x, counter_y + (i+1)*offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220,220,220), 1)


        # display in a window
        cv2.imshow('Vehicle flow', frame_disp)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        prev_gray = gray
        frame_idx += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    if args.save_csv:
        df = pd.DataFrame(csv_rows)
        csv_name = args.output.rsplit('.', 1)[0] + '_speeds.csv'
        df.to_csv(csv_name, index=False)
                # Save vehicle count summary
        dfc = pd.DataFrame(
            [{"class": k, "count": v} for k, v in vehicle_counts.items()]
        )
        csv_name2 = args.output.rsplit('.', 1)[0] + '_counts.csv'
        dfc.to_csv(csv_name2, index=False)
        print("Saved vehicle counts to", csv_name2)
        print('Saved CSV to', csv_name)

    elapsed = time.time() - start_time
    print(f'Processed {frame_idx} frames in {elapsed:.1f}s ({frame_idx/elapsed:.1f} FPS)')


if __name__ == '__main__':
    main()
