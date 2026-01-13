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
    first_class: str = None  # Store first detected class for stability
    crossed_line: bool = False  # Track if already crossed counting line
    last_centroid_y: int = None  # Track previous Y position for line crossing detection


class YOLOv8Tracker:
    """Wrapper around YOLOv8's built-in tracking (no external dependencies)."""
    
    def __init__(self, model_path: str, device: str = 'cpu', max_lost: int = 30):
        if YOLO is None:
            raise ImportError('ultralytics YOLO not available.')
        self.model = YOLO(model_path)
        self.device = device
        self.max_lost = max_lost
    
    def update(self, detections_with_scores, frame):
        """
        Update with YOLOv8 built-in tracking.
        
        Args:
            detections_with_scores: list of (bbox, score) tuples
            frame: raw frame
        
        Returns:
            dict: {id: centroid}
        """
        # Run YOLOv8 with persistence (tracking)
        results = self.model.track(frame, device=self.device, persist=True, verbose=False)
        
        if results is None or len(results) == 0:
            return {}
        
        result = results[0]
        id_to_centroid = {}
        
        if result.boxes.id is not None:
            for box, track_id in zip(result.boxes.xyxy, result.boxes.id):
                x1, y1, x2, y2 = map(int, box.cpu().numpy())
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                track_id = int(track_id.cpu().numpy())
                id_to_centroid[track_id] = (cx, cy)
        
        return id_to_centroid


class DeepSORTTracker:
    """Wrapper around DeepSORT for better multi-object tracking."""
    
    def __init__(self, max_lost=30):
        if DeepSort is None:
            raise ImportError('deep-sort-realtime not available. Install with `pip install deep-sort-realtime`.')
        
        self.deepsort = DeepSort(
            model_type="mobilenet",
            max_age=max_lost,
            nms_max_overlap=0.5,
            max_iou_distance=0.7
        )
        self.next_object_id = 0
    
    def update(self, detections_with_scores, frame):
        """
        Update tracker with detections.
        
        Args:
            detections_with_scores: list of (bbox, score) tuples where bbox is (x1,y1,x2,y2)
            frame: raw frame for DeepSORT feature extraction
        
        Returns:
            dict: {id: centroid}
        """
        # Format for DeepSORT: list of ([x1,y1,w,h], score)
        detections = []
        for (x1, y1, x2, y2), score in detections_with_scores:
            w = x2 - x1
            h = y2 - y1
            detections.append(([x1, y1, w, h], score, None))  # None for class info
        
        # Update DeepSORT
        tracks = self.deepsort.update_tracks(detections, frame=frame)
        
        # Convert to centroid format
        id_to_centroid = {}
        for track in tracks:
            if not track.is_confirmed():
                continue
            x1, y1, x2, y2 = track.bbox
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            id_to_centroid[track.track_id] = (cx, cy)
        
        return id_to_centroid


class YOLOv8Tracker:
    """Wrapper around YOLOv8's built-in tracking (no external dependencies)."""
    
    def __init__(self, model_path: str, device: str = 'cpu', max_lost: int = 30):
        if YOLO is None:
            raise ImportError('ultralytics YOLO not available.')
        self.model = YOLO(model_path)
        self.device = device
        self.max_lost = max_lost
    
    def update(self, detections_with_scores, frame):
        """
        Update with YOLOv8 built-in tracking.
        
        Args:
            detections_with_scores: list of (bbox, score) tuples
            frame: raw frame
        
        Returns:
            dict: {id: centroid}
        """
        # Run YOLOv8 with persistence (tracking)
        results = self.model.track(frame, device=self.device, persist=True, verbose=False)
        
        if results is None or len(results) == 0:
            return {}
        
        result = results[0]
        id_to_centroid = {}
        
        if result.boxes.id is not None:
            for box, track_id in zip(result.boxes.xyxy, result.boxes.id):
                x1, y1, x2, y2 = map(int, box.cpu().numpy())
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                track_id = int(track_id.cpu().numpy())
                id_to_centroid[track_id] = (cx, cy)
        
        return id_to_centroid


class DeepSORTTracker:
    """Wrapper around DeepSORT for better multi-object tracking."""
    
    def __init__(self, max_lost=30):
        if DeepSort is None:
            raise ImportError('deep-sort-realtime not available. Install with `pip install deep-sort-realtime`.')
        
        self.deepsort = DeepSort(
            model_type="mobilenet",
            max_age=max_lost,
            nms_max_overlap=0.5,
            max_iou_distance=0.7
        )
        self.next_object_id = 0
    
    def update(self, detections_with_scores, frame):
        """
        Update tracker with detections.
        
        Args:
            detections_with_scores: list of (bbox, score) tuples where bbox is (x1,y1,x2,y2)
            frame: raw frame for DeepSORT feature extraction
        
        Returns:
            dict: {id: centroid}
        """
        # Format for DeepSORT: list of ([x1,y1,w,h], score)
        detections = []
        for (x1, y1, x2, y2), score in detections_with_scores:
            w = x2 - x1
            h = y2 - y1
            detections.append(([x1, y1, w, h], score, None))  # None for class info
        
        # Update DeepSORT
        tracks = self.deepsort.update_tracks(detections, frame=frame)
        
        # Convert to centroid format
        id_to_centroid = {}
        for track in tracks:
            if not track.is_confirmed():
                continue
            x1, y1, x2, y2 = track.bbox
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            id_to_centroid[track.track_id] = (cx, cy)
        
        return id_to_centroid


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
    def __init__(self, model_path: str, device: str = 'cpu', classes_keep: List[str] = None, conf_threshold: float = 0.4):
        if YOLO is None:
            raise ImportError('ultralytics YOLO not available. Install with `pip install ultralytics`.')
        self.model = YOLO(model_path)
        self.device = device
        self.classes_keep = classes_keep
        self.conf_threshold = conf_threshold

    def detect(self, frame: np.ndarray, imgsz: int = 416):
        # ultralytics returns list of results
        results = self.model(frame, imgsz=imgsz, device=self.device, verbose=False)[0]
        detections = []
        for box, score, cls in zip(results.boxes.xyxy, results.boxes.conf, results.boxes.cls):
            score = float(score.cpu().numpy())
            
            # Filter by confidence threshold
            if score < self.conf_threshold:
                continue
            
            x1, y1, x2, y2 = map(int, box.cpu().numpy())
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
    parser = argparse.ArgumentParser(description='Vehicle detection, tracking and speed estimation using YOLOv8 and optical flow')
    parser.add_argument('--video', type=str, required=True, help='Path to input video')
    parser.add_argument('--output', type=str, default='out.mp4', help='Path to output video')
    parser.add_argument('--model', type=str, default='yolov8n.pt', help='Path to YOLO model (use yolov8n for CPU)')
    parser.add_argument('--device', type=str, default='cpu', help='cpu or cuda (use cpu for better compatibility)')
    parser.add_argument('--imgsz', type=int, default=416, help='Inference image size (lower for CPU: 320-416)')
    parser.add_argument('--conf', type=float, default=0.4, help='Confidence threshold for detections (0.0-1.0)')
    parser.add_argument('--min-area', type=int, default=100, help='Minimum bbox area to process (pixels)')
    parser.add_argument('--fps', type=float, default=None, help='If known, override input video FPS')
    parser.add_argument('--ppm', type=float, default=None, help='Pixels per meter (for absolute speed). Optional')
    parser.add_argument('--class', dest='target_class', type=str, default='car', help='Target class to compute flow for')
    parser.add_argument('--save_csv', dest='save_csv', action='store_true', help='Save per-object speeds to CSV')
    parser.add_argument('--skip-frames', type=int, default=1, help='Process every N-th frame (speedup)')
    parser.add_argument('--max-lost', type=int, default=60, help='Max frames to track lost object (increase for stationary objects)')
    parser.add_argument('--show', action='store_true', help='Show live preview (may slow down processing)')
    parser.add_argument('--start-frame', type=int, default=0, help='Start processing from frame N (0-indexed)')
    parser.add_argument('--max-frames', type=int, default=None, help='Process maximum N frames (useful for testing)')
    parser.add_argument('--counting-line', type=int, default=None, help='Y-coordinate for virtual counting line (count vehicles once when crossing)')
    parser.add_argument('--speed-smoothing', type=int, default=5, help='Number of frames for speed smoothing (moving average)')
    return parser.parse_args()


def main():
    args = parse_args()

    # Validate input
    if not args.video:
        print('ERROR: Video path is required')
        return
    
    try:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f'ERROR: Cannot open video "{args.video}". Check if file exists.')
            return

        fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f'Video: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames')
        print(f'Device: {args.device}, imgsz: {args.imgsz}, conf: {args.conf}')
        print(f'Tracker: {args.tracker}')
        if args.max_frames:
            print(f'Will process max {args.max_frames} frames (starting from frame {args.start_frame})')

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        if not out.isOpened():
            print(f'ERROR: Cannot create output video "{args.output}"')
            return

        detector = YOLODetector(args.model, device=args.device, classes_keep=None, conf_threshold=args.conf)
        tracker = SimpleCentroidTracker(max_lost=args.max_lost)
        flow_analyzer = OpticalFlowAnalyzer()

        prev_gray = None
        frame_idx = 0
        processed_frames = 0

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
        
        # Filter detections to only vehicle classes
        VEHICLE_KEYWORDS = ["bicycle", "motorcycle", "car", "van", "transporter", "bus", "truck"]

        vehicle_counts = {
            "bicycle": 0,
            "motorcycle": 0,
            "car": 0,
            "transporter (van)": 0,
            "bus": 0,
            "truck": 0,
            "unknown": 0
        }
        
        # Track speeds for target class only
        target_class_speeds = []

        # Speed smoothing storage: id -> deque of speeds
        speed_history: Dict[int, deque] = {}
        
        # Count vehicles that crossed the line
        vehicles_crossed_line = 0

        # Statistics
        csv_rows = []
        objects: Dict[int, DetectedObject] = {}

        start_time = time.time()
        frames_processed = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip to start frame
            if frame_idx < args.start_frame:
                frame_idx += 1
                continue
            
            # Stop after max_frames
            if args.max_frames and frames_processed >= args.max_frames:
                break
            
            # Skip frames if requested
            if frame_idx % args.skip_frames != 0:
                frame_idx += 1
                continue
            
            frames_processed += 1
            frame_disp = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            detections = detector.detect(frame, imgsz=args.imgsz)
            
            # Filter detections by minimum area AND vehicle class
            filtered_detections = []
            for d in detections:
                x1, y1, x2, y2 = d['bbox']
                area = (x2 - x1) * (y2 - y1)
                cls_name_lower = d['class'].lower()
                
                # Only keep vehicle classes
                is_vehicle = any(keyword in cls_name_lower for keyword in VEHICLE_KEYWORDS)
                
                if area >= args.min_area and is_vehicle:
                    filtered_detections.append(d)
            
            bboxes = [d['bbox'] for d in filtered_detections]
            classes = [d['class'] for d in filtered_detections]

            # Update tracker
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

                # Create object if first time seeing this ID
                if oid not in objects:
                    cX = int((bbox[0] + bbox[2]) / 2.0)
                    cY = int((bbox[1] + bbox[3]) / 2.0)
                    objects[oid] = DetectedObject(id=oid, cls=cls_name, bbox=bbox, centroid=(cX, cY), last_seen_frame=frame_idx, first_class=cls_name)
                    speed_history[oid] = deque(maxlen=args.speed_smoothing)
                    vehicle_counts[count_class] += 1

                # Use first assigned class for stability (not current detection)
                obj = objects[oid]
                stable_cls = obj.first_class if obj.first_class else cls_name
                stable_count_class = VALID_CLASSES.get(stable_cls.lower(), "unknown")
                
                # Update bbox and frame
                obj.bbox = bbox
                obj.last_seen_frame = frame_idx
                obj.cls = stable_cls  # Use stable class for display

                # compute flow
                mag, angle = flow_analyzer.analyze_bbox(flow, bbox)
                rel_speed_px_s = mag * fps
                rel_speed_px_frame = mag
                speed_m_s = None
                speed_km_h = None
                if args.ppm:
                    meters_per_pixel = 1.0 / args.ppm
                    speed_m_s = rel_speed_px_s * meters_per_pixel
                    speed_km_h = speed_m_s * 3.6  # Convert m/s to km/h
                    speed_history[oid].append(speed_km_h)
                    # Smoothed speed
                    smoothed_speed_km_h = np.mean(list(speed_history[oid])) if speed_history[oid] else speed_km_h
                    # Track speeds for target class
                    if stable_cls == args.target_class:
                        target_class_speeds.append(smoothed_speed_km_h)
                else:
                    speed_history[oid].append(rel_speed_px_s)
                    smoothed_speed_km_h = np.mean(list(speed_history[oid])) if speed_history[oid] else rel_speed_px_s
                    # Track speeds for target class (in px/s)
                    if stable_cls == args.target_class:
                        target_class_speeds.append(smoothed_speed_km_h)

                obj.flow_magnitude = mag
                obj.flow_angle = angle
                obj.rel_speed_px_per_frame = rel_speed_px_frame

                # Check counting line crossing (top-to-bottom detection)
                if args.counting_line is not None:
                    centroid_y = int((bbox[1] + bbox[3]) / 2.0)
                    
                    # Detect crossing: was above line, now below line
                    if obj.last_centroid_y is not None:
                        was_above = obj.last_centroid_y < args.counting_line
                        is_below = centroid_y >= args.counting_line
                        
                        if was_above and is_below and not obj.crossed_line:
                            obj.crossed_line = True
                            vehicles_crossed_line += 1
                    
                    obj.last_centroid_y = centroid_y

                # draw bbox, id, class
                x1, y1, x2, y2 = bbox
                cv2.rectangle(frame_disp, (x1, y1), (x2, y2), (0, 180, 255), 2)
                label = f"ID {oid} {stable_cls}"
                cv2.putText(frame_disp, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                # draw speed text (smoothed)
                if speed_km_h is not None:
                    txt = f"{smoothed_speed_km_h:.1f} km/h"
                elif speed_m_s is not None:
                    txt = f"{smoothed_speed_km_h:.2f} m/s"
                else:
                    txt = f"{smoothed_speed_km_h:.1f} px/s"
                cv2.putText(frame_disp, txt, (x1, y2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                # if this is the target class, draw averaged flow arrows inside bbox
                if stable_cls == args.target_class:
                    crop = frame.copy()
                    x1c = max(0, x1)
                    y1c = max(0, y1)
                    x2c = min(width - 1, x2)
                    y2c = min(height - 1, y2)
                    sub_flow = flow[y1c:y2c, x1c:x2c]
                    if sub_flow.size != 0:
                        step = max(8, int(min(x2c - x1c, y2c - y1c) / 10))
                        hsub, wsub = sub_flow.shape[:2]
                        ys, xs = np.mgrid[step//2:hsub:step, step//2:wsub:step].astype(int)
                        for (yy, xx) in zip(ys.flatten(), xs.flatten()):
                            dx, dy = sub_flow[yy, xx]
                            pt1 = (x1c + xx, y1c + yy)
                            pt2 = (int(pt1[0] + dx), int(pt1[1] + dy))
                            cv2.arrowedLine(frame_disp, pt1, pt2, (0, 255, 0), 1, tipLength=0.3)

                # log CSV row
                csv_rows.append({'frame': frame_idx, 'id': oid, 'class': stable_cls,
                                 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                                 'flow_px_frame': mag, 'flow_angle_deg': angle,
                                 'rel_px_s': rel_speed_px_s,
                                 'speed_m_s': speed_m_s,
                                 'speed_km_h': speed_km_h,
                                 'smoothed_speed': smoothed_speed_km_h})

            out.write(frame_disp)
            
            # Draw counting line if specified
            if args.counting_line is not None:
                cv2.line(frame_disp, (0, args.counting_line), (width, args.counting_line), (0, 0, 255), 2)
                cv2.putText(frame_disp, "Counting Line", (10, args.counting_line - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # ----- DRAW VEHICLE COUNTS -----
            counter_x = 20
            counter_y = height - 200
            cv2.putText(frame_disp, f"Counted vehicles (total: {sum(vehicle_counts.values())})", 
                        (counter_x, counter_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            offset = 25
            for i, (cls_name, val) in enumerate(vehicle_counts.items()):
                line = f"{cls_name}: {val}"
                cv2.putText(frame_disp, line, 
                            (counter_x, counter_y + (i+1)*offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

            # display in window if requested
            if args.show:
                cv2.imshow('Vehicle detection & tracking', frame_disp)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                # Print progress
                if args.max_frames:
                    progress = int(100 * frames_processed / args.max_frames)
                    print(f'Progress: {progress}% ({frames_processed}/{args.max_frames} frames)', end='\r')
                else:
                    progress = int(100 * frames_processed / (total_frames / args.skip_frames))
                    print(f'Progress: {progress}% ({frames_processed}/{int(total_frames/args.skip_frames)} frames)', end='\r')

            prev_gray = gray
            frame_idx += 1

        cap.release()
        out.release()
        cv2.destroyAllWindows()

        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)

        # Print vehicle counts
        print("\nVehicle Counts:")
        for cls_name, count in vehicle_counts.items():
            if count > 0:
                print(f"  {cls_name}: {count}")

        # Count vehicles that crossed the line
        if args.counting_line is not None:
            print(f"\nVehicles crossed counting line (top-to-bottom): {vehicles_crossed_line}")

        # Print speed statistics for target class
        print(f"\nSpeed Statistics for '{args.target_class}':")
        if target_class_speeds:
            avg_speed = np.mean(target_class_speeds)
            max_speed = np.max(target_class_speeds)
            min_speed = np.min(target_class_speeds)
            median_speed = np.median(target_class_speeds)
            if args.ppm:
                unit = "km/h"
            else:
                unit = "px/s"
            print(f"  Average: {avg_speed:.2f} {unit}")
            print(f"  Median:  {median_speed:.2f} {unit}")
            print(f"  Max:     {max_speed:.2f} {unit}")
            print(f"  Min:     {min_speed:.2f} {unit}")
            print(f"  Measurements: {len(target_class_speeds)} frames")
        else:
            print(f"  No {args.target_class} vehicles detected")

        # Save CSV files
        if args.save_csv:
            df = pd.DataFrame(csv_rows)
            csv_name = args.output.rsplit('.', 1)[0] + '_speeds.csv'
            df.to_csv(csv_name, index=False)
            print(f"\nSaved speeds to {csv_name}")
            
            dfc = pd.DataFrame(
                [{"class": k, "count": v} for k, v in vehicle_counts.items()]
            )
            csv_name2 = args.output.rsplit('.', 1)[0] + '_counts.csv'
            dfc.to_csv(csv_name2, index=False)
            print(f"Saved counts to {csv_name2}")

        elapsed = time.time() - start_time
        print(f"\nProcessed {frames_processed} frames in {elapsed:.1f}s ({frames_processed/elapsed:.1f} FPS)")
        print(f"Output saved to {args.output}")

    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
