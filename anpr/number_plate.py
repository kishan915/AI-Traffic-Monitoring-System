import os
import re
import time
import math
import logging
import warnings
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["PADDLE_PDX_DISABLE_PROGRESS_BAR"] = "True"
import cv2
import torch
import numpy as np
from datetime import datetime
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics import utils as ultralytics_utils
from paddleocr import PaddleOCR
warnings.filterwarnings("ignore")
ultralytics_utils.LOGGER.setLevel(logging.ERROR)

# CONFIGURATION
VEHICLE_MODEL = "yolo11n.pt"
PLATE_MODEL = "best.pt"
VIDEO_PATH = "Me 13.MOV"

# fast / balanced / accuracy
MODE = "balanced"

# GPU CONFIGURATION
CUDA = torch.cuda.is_available()
DEVICE = 0 if CUDA else "cpu"

# Recommended False for RTX 2050 4GB.
# Both YOLO models will still use GPU.
USE_GPU_OCR = False
HALF = CUDA
if CUDA:
    torch.backends.cudnn.benchmark = False
cv2.setNumThreads(2)

# Compatibility with different Ultralytics versions
if "quantize" in getattr(ultralytics_utils, "DEFAULT_CFG_DICT", {}):
    PRECISION_ARGS = {"quantize": 16 if CUDA else 32}
else:
    PRECISION_ARGS = {"half": HALF}

PRESETS = {
    "fast": {
        "vehicle_size": 512,
        "plate_size": 416,
        "plate_interval": 4,
        "verification_frames": 2
    },
    "balanced": {
        "vehicle_size": 640,
        "plate_size": 640 if CUDA else 480,
        "plate_interval": 2 if CUDA else 3,
        "verification_frames": 2
    },
    "accuracy": {
        "vehicle_size": 960,
        "plate_size": 768 if CUDA else 640,
        "plate_interval": 1 if CUDA else 2,
        "verification_frames": 3
    }
}
CONFIG = PRESETS[MODE]
VEHICLE_IMAGE_SIZE = CONFIG["vehicle_size"]
PLATE_IMAGE_SIZE = CONFIG["plate_size"]
PLATE_INTERVAL = CONFIG["plate_interval"]
VERIFICATION_FRAMES = CONFIG["verification_frames"]
VEHICLE_CONFIDENCE = 0.15
PLATE_CONFIDENCE = 0.12
MIN_OCR_CONFIDENCE = 0.70
HIGH_OCR_CONFIDENCE = 0.96
OCR_INTERVAL = 3
RECHECK_INTERVAL = 40
MAX_RECHECK_ATTEMPTS = 5
STOP_RECHECK_CONFIDENCE = 1.0
MAX_PENDING_OCR = 8
OCR_HISTORY_SIZE = 7

# Optimized for RTX 2050 4GB
PLATE_BATCH_SIZE = 4 if CUDA else 2

# Support smaller two-wheeler plates
MIN_PLATE_WIDTH = 12
MIN_PLATE_HEIGHT = 6

# ASSOCIATION CONFIGURATION
GLOBAL_NMS_THRESHOLD = 0.40
MIN_ASSOCIATION_SCORE = 0.58
STRONG_ASSOCIATION_SCORE = 0.72
AMBIGUITY_MARGIN = 0.08
MIN_PLATE_CONTAINMENT = 0.80
TWO_WHEELER_CONTAINMENT = 0.72
TEMPORAL_DISTANCE = 0.25
TRACK_EXPIRY = 180
OWNER_RELEASE_FRAMES = 30
MAX_CROP_AGE = 40
MAX_WIDTH = 1280
MAX_HEIGHT = 720
PLAYBACK_SPEED = 1.0
SHOW_UNCONFIRMED = False

# COCO:
# 2 = Car
# 3 = Motorcycle
# 5 = Bus
# 7 = Truck
VEHICLE_CLASSES = [2, 3, 5, 7]
TRACKER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_bytetrack.yaml")
STATE_CODES = set("""
AN AP AR AS BR CG CH DD DL DN GA GJ
HP HR JH JK KA KL LA LD MH ML MN MP
MZ NL OD OR PB PY RJ SK TN TR TS TG
UK UP UA WB
""".split())
CHARACTER_CORRECTIONS = {
    "O": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
    "G": "6",
    "0": "OQ",
    "1": "IL",
    "2": "Z",
    "5": "S",
    "8": "B",
    "6": "G"
}

# GEOMETRY FUNCTIONS
def box_area(box):
    x1, y1, x2, y2 = box
    return (max(0, x2 - x1) * max(0, y2 - y1))

def intersection_area(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    return (max(0, x2 - x1) * max(0, y2 - y1))

def calculate_iou(box1, box2):
    intersection = intersection_area(box1, box2)
    union = (box_area(box1) + box_area(box2) - intersection)
    return intersection / max(union, 1)

def plate_containment(plate_box, vehicle_box):
    return (intersection_area(plate_box, vehicle_box) / max(box_area(plate_box), 1))

def box_center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

def normalized_plate_position(plate_box, vehicle_box):
    px, py = box_center(plate_box)
    x1, y1, x2, y2 = vehicle_box
    width = max(x2 - x1, 1)
    height = max(y2 - y1, 1)
    return np.array([(px - x1) / width, (py - y1) / height], dtype=np.float32)

# INTERNAL VEHICLE TRACK STATE
@dataclass
class VehicleTrack:
    bbox: tuple
    class_id: int
    last_seen: int
    plate: str = ""
    generation: int = 0
    association_position: object = None
    association_count: int = 0
    association_frame: int = -100
    association_score: float = 0.0
    best_crop: object = None
    last_ocr: int = -100
    last_crop_frame: int = -1
    recheck_attempts: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=OCR_HISTORY_SIZE))
    plate_bbox: object = None
    plate_bbox_frame: int = -1

# ANPR CLASS
class IntelligentANPR:

    def __init__(self):
        print("\n" + "=" * 60)
        print("INTELLIGENT TRAFFIC SURVEILLANCE")
        print("ANPR PRO - OPTIMIZED HYBRID SYSTEM")
        print("=" * 60)
        print("Loading vehicle model...")
        self.vehicle_model = YOLO(VEHICLE_MODEL)
        print("Loading number plate model...")
        self.plate_model = YOLO(PLATE_MODEL)
        self.ocr = None
        self.ocr_device = "cpu"
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = {}

        # Temporary ByteTrack information.
        # Never displayed as a public ID.
        self.tracks = {}

        # Permanent registration-based identity.
        self.vehicle_registry = {}
        self.next_vehicle_id = 1
        self.active_tracks = set()
        self.current_frame = 0
        self.duplicate_plates_removed = 0
        self.ambiguous_matches = 0
        self.identity_conflicts = 0
        self.ocr_attempts = 0
        self.ocr_failures = 0
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

        if CUDA:
            print("GPU:", torch.cuda.get_device_name(0))
            print("YOLO Device: GPU")
            print("Precision: FP16")
        else:
            print("WARNING: CUDA unavailable.")
            print("YOLO Device: CPU")
            print("Precision: FP32")

        print("Mode:", MODE.upper())
        print("Plate Batch Size:", PLATE_BATCH_SIZE)
        print("=" * 60)

    # INITIALIZE PADDLEOCR
    def initialize_ocr(self, force_cpu=False):
        if self.ocr is not None:
            return
        options = {
            "text_detection_model_name":
                "PP-OCRv5_mobile_det",
            "text_recognition_model_name":
                "en_PP-OCRv5_mobile_rec",
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "enable_mkldnn": False,
            "cpu_threads": 4,
            "text_det_limit_side_len": 640,
            "text_det_limit_type": "max"
        }

        if USE_GPU_OCR and not force_cpu:
            try:
                import paddle

                if paddle.is_compiled_with_cuda():
                    self.ocr = PaddleOCR(**options, device="gpu:0")
                    self.ocr_device = "gpu:0"
                    print("PaddleOCR Device: GPU")
                    return
            except Exception as error:
                print("GPU OCR Error:", error)
                print("Switching OCR to CPU.")

        self.ocr = PaddleOCR(**options, device="cpu")
        self.ocr_device = "cpu"
        print("PaddleOCR Device: CPU")

    # CLEAN NUMBER PLATE
    def clean_text(self, text):
        return re.sub(r"[^A-Z0-9]", "", str(text).upper())

    # INDIAN NUMBER PLATE VALIDATION
    def is_valid_plate(self, text):
        text = self.clean_text(text)

        # Bharat Series
        if re.fullmatch(r"\d{2}BH\d{4}[A-Z]{2}", text):
            return True

        # Standard Indian registration
        if not re.fullmatch(r"[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}", text):
            return False
        if text[:2] not in STATE_CODES:
            return False
        return text[-4:] != "0000"

    # CHARACTER CORRECTION
    def correct_plate(self, text):
        text = self.clean_text(text)
        if self.is_valid_plate(text):
            return text
        if not 7 <= len(text) <= 11:
            return ""
        candidates = set()

        # Correct only one ambiguous character.
        # Avoid inventing entire registrations.
        for index, character in enumerate(text):
            alternatives = CHARACTER_CORRECTIONS.get(character, "")

            for replacement in alternatives:
                candidate = (text[:index] + replacement + text[index + 1:])
                if self.is_valid_plate(candidate):
                    candidates.add(candidate)

        if len(candidates) == 1:
            return next(iter(candidates))
        return ""

    # GREEN EV PLATE DETECTION
    def is_green_plate(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([35, 45, 30]), np.array([95, 255, 255]))
        green_ratio = (cv2.countNonZero(mask) / max(mask.size, 1))
        return green_ratio > 0.20

    # CROSS-ANGLE PERSPECTIVE CORRECTION
    def correct_perspective(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blurred, 40, 140)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
        image_area = gray.size

        for contour in contours:
            area = cv2.contourArea(contour)
            if not (image_area * 0.35 <= area <= image_area * 0.98):
                continue
            polygon = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
            if len(polygon) != 4:
                continue
            if not cv2.isContourConvex(polygon):
                continue
            points = polygon.reshape(4, 2).astype(np.float32)
            center = points.mean(axis=0)
            angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
            points = points[np.argsort(angles)]
            points = np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)
            tl, tr, br, bl = points
            width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
            height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
            if width < 15 or height < 6:
                continue
            if not 0.45 <= width / height <= 10:
                continue
            destination = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
            matrix = cv2.getPerspectiveTransform(points, destination)
            return cv2.warpPerspective(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
        return image

    # UPSCALE SMALL NUMBER PLATES
    def upscale_plate(self, image):
        h, w = image.shape[:2]
        scale = min(4.0, max(1.0, 400 / max(w, 1), 100 / max(h, 1)), 640 / max(w, h, 1))

        if abs(scale - 1.0) > 0.05:
            image = cv2.resize(
                image,
                None,
                fx=scale,
                fy=scale,
                interpolation=(
                    cv2.INTER_CUBIC
                    if scale > 1
                    else cv2.INTER_AREA
                )
            )
        return cv2.copyMakeBorder(image, 6, 6, 6, 6, cv2.BORDER_REPLICATE)

    # NORMAL PLATE ENHANCEMENT
    def enhance_plate(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = self.clahe.apply(gray)
        blurred = cv2.GaussianBlur(gray, (0, 0), 0.8)
        sharpened = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
        return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)

    # GREEN EV PLATE ENHANCEMENT
    def enhance_green_plate(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        enhanced = self.clahe.apply(saturation)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    # OCR TEXT EXTRACTION
    def extract_text(self, image):
        self.initialize_ocr()

        try:
            results = self.ocr.predict(image)
        except Exception:
            if self.ocr_device != "cpu":
                print("GPU OCR failed. Using CPU.")
                self.ocr = None
                self.initialize_ocr(force_cpu=True)
                results = self.ocr.predict(image)
            else:
                raise

        if not results:
            return "", 0.0
        result = results[0]
        texts = result.get("rec_texts", [])
        scores = result.get("rec_scores", [])
        polygons = result.get("rec_polys", [])
        lines = []

        for i, (text, score) in enumerate(zip(texts, scores)):
            text = self.clean_text(text)
            score = float(score)
            if not math.isfinite(score):
                continue
            if score < 0.50:
                continue
            if not text or text == "IND":
                continue
            x, y, h = 0, i * 20, 10

            if i < len(polygons):
                polygon = np.asarray(polygons[i]).reshape(-1, 2)
                x = float(polygon[:, 0].min())
                y = float(polygon[:, 1].mean())
                h = max(1.0, float(np.ptp(polygon[:, 1])))

            lines.append((x, y, h, text, score))
        if not lines:
            return "", 0.0

        # Arrange OCR fragments for two-line plates.
        row_height = max(5, np.median([line[2] for line in lines]) * 0.7)
        rows = []

        for line in sorted(lines, key=lambda item: item[1]):
            if (not rows or abs(line[1] - rows[-1][0][1]) > row_height):
                rows.append([line])
            else:
                rows[-1].append(line)

        ordered = [item for row in rows for item in sorted(row, key=lambda value: value[0])]
        candidates = []

        for start in range(len(ordered)):
            for end in range(start + 1, min(start + 4, len(ordered)) + 1):
                group = ordered[start:end]
                raw = "".join(item[3] for item in group)
                confidence = min(item[4] for item in group)
                corrected = self.correct_plate(raw)
                if not corrected:
                    continue

                # Character-corrected readings
                # receive a confidence penalty.
                if corrected != raw:
                    confidence *= 0.90
                if confidence < MIN_OCR_CONFIDENCE:
                    continue
                candidates.append((corrected, confidence))

        if not candidates:
            return "", 0.0
        return max(candidates, key=lambda item: item[1])

    # READ NUMBER PLATE
    def read_plate(self, crop):
        try:
            if crop.size == 0:
                return "", 0.0
            original = self.upscale_plate(crop)

            # Always try original plate colors first.
            best_text, best_score = (self.extract_text(original))

            # Avoid unnecessary preprocessing
            # when recognition is already strong.
            if best_text and best_score >= 0.94:
                return best_text, best_score
            corrected = self.correct_perspective(crop)
            corrected = self.upscale_plate(corrected)

            if self.is_green_plate(crop):
                enhanced = self.enhance_green_plate(corrected)
            else:
                enhanced = self.enhance_plate(corrected)

            text, score = self.extract_text(enhanced)
            if score > best_score:
                best_text = text
                best_score = score

            # Extra fallback only in accuracy mode.
            if (MODE == "accuracy" and best_score < 0.85):
                text, score = self.extract_text(corrected)
                if score > best_score:
                    best_text = text
                    best_score = score

            return best_text, best_score
        except Exception as error:
            print("OCR Error:", error)
            return "", 0.0

    # CROP QUALITY
    def crop_quality(self, crop, confidence):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_32F).var()
        size_score = min(gray.size / 4000, 1.0)
        sharpness_score = min(sharpness / 300, 1.0)
        return (0.40 * confidence + 0.30 * size_score + 0.30 * sharpness_score)

    # GLOBAL NUMBER PLATE NMS
    def global_plate_nms(self, candidates):
        selected = []
        candidates = sorted(candidates, key=lambda item: item["confidence"], reverse=True)

        for candidate in candidates:
            duplicate = False

            for existing in selected:
                iou = calculate_iou(candidate["bbox"], existing["bbox"])
                overlap = (
                    intersection_area(
                        candidate["bbox"],
                        existing["bbox"]
                    )
                    / max(
                        min(
                            box_area(
                                candidate["bbox"]
                            ),
                            box_area(
                                existing["bbox"]
                            )
                        ),
                        1
                    )
                )

                if (iou >= GLOBAL_NMS_THRESHOLD or overlap >= 0.80):
                    duplicate = True
                    self.duplicate_plates_removed += 1
                    break

            if not duplicate:
                selected.append(candidate)
        return selected

    # VEHICLE-TYPE-SPECIFIC ASSOCIATION
    def association_score(self, vehicle, plate):
        vehicle_box = vehicle["bbox"]
        plate_box = plate["bbox"]
        track_id = vehicle["id"]
        is_two_wheeler = (vehicle["class_id"] == 3)
        containment = plate_containment(plate_box, vehicle_box)
        min_containment = (TWO_WHEELER_CONTAINMENT if is_two_wheeler else MIN_PLATE_CONTAINMENT)
        if containment < min_containment:
            return 0.0
        position = normalized_plate_position(plate_box, vehicle_box)
        rx, ry = position
        if not 0.0 <= rx <= 1.0:
            return 0.0
        if not 0.0 <= ry <= 1.0:
            return 0.0

        # Different position expectations
        # for motorcycles and cars.
        if is_two_wheeler:
            target_y = 0.55
            vertical_score = max(0.0, 1.0 - abs(ry - 0.55) / 0.75)
            horizontal_score = max(0.0, 1.0 - abs(rx - 0.50) / 0.70)
        else:
            target_y = 0.65
            vertical_score = max(0.0, 1.0 - abs(ry - 0.78) / 0.65)
            horizontal_score = max(0.0, 1.0 - abs(rx - 0.50) / 0.60)

        relative_score = (vertical_score * 0.60 + horizontal_score * 0.40)
        distance = np.linalg.norm(position - np.array([0.5, target_y]))
        center_score = max(0.0, 1.0 - distance)
        temporal_score = 0.50
        state = self.tracks[track_id]

        if (
            state.association_position is not None
            and self.current_frame
            - state.association_frame
            <= PLATE_INTERVAL * 3
        ):
            movement = np.linalg.norm(position - state.association_position)
            temporal_score = max(0.0, 1.0 - movement / 0.40)

        score = (
            containment * 0.35
            + relative_score * 0.20
            + center_score * 0.15
            + temporal_score * 0.20
            + plate["confidence"] * 0.10
        )
        return float(score)

    # HUNGARIAN ONE-TO-ONE MATCHING
    def match_vehicles_and_plates(self, vehicles, plates):
        matches = []
        blocked = set()
        if not vehicles or not plates:
            return matches, blocked
        rows = len(vehicles)
        columns = len(plates)
        scores = np.zeros((rows, columns), dtype=np.float64)
        for i, vehicle in enumerate(vehicles):
            for j, plate in enumerate(plates):
                scores[i, j] = (self.association_score(vehicle, plate))
        valid = np.zeros_like(scores, dtype=bool)

        for j in range(columns):
            ranked = np.argsort(scores[:, j])[::-1]
            best = ranked[0]
            best_score = scores[best, j]
            if best_score < MIN_ASSOCIATION_SCORE:
                continue

            if len(ranked) > 1:
                second = ranked[1]
                second_score = scores[second, j]

                if (second_score > 0 and best_score - second_score < AMBIGUITY_MARGIN):
                    self.ambiguous_matches += 1
                    blocked.add(vehicles[best]["id"])
                    blocked.add(vehicles[second]["id"])
                    continue

            # Only the most plausible vehicle
            # can claim this physical plate.
            valid[best, j] = True

        # Dummy columns allow a vehicle
        # to remain unmatched instead of guessing.
        cost = np.full((rows, columns + rows), 1000.0)
        cost[:, :columns] = np.where(valid, -scores, 1000.0)
        cost[:, columns:] = 0.0
        row_indices, column_indices = (linear_sum_assignment(cost))

        for row, column in zip(row_indices, column_indices):
            if column >= columns:
                continue
            if not valid[row, column]:
                continue
            matches.append((vehicles[row], plates[column], float(scores[row, column])))
        return matches, blocked

    # RESET OUTDATED ASSOCIATION
    def reset_association(self, track_id):
        state = self.tracks.get(track_id)
        if state is None:
            return
        state.generation += 1
        state.association_position = None
        state.association_count = 0
        state.association_frame = -100
        state.association_score = 0.0
        state.best_crop = None
        state.history.clear()
        state.plate_bbox = None
        state.plate_bbox_frame = -1

    # MULTI-FRAME ASSOCIATION VERIFICATION
    def verify_association(self, vehicle, plate, score, frame_number):
        track_id = vehicle["id"]
        state = self.tracks[track_id]
        position = normalized_plate_position(plate["bbox"], vehicle["bbox"])
        previous = state.association_position
        count = 1

        if previous is not None:
            distance = np.linalg.norm(position - previous)
            gap = (frame_number - state.association_frame)

            if (distance <= TEMPORAL_DISTANCE and 0 < gap <= PLATE_INTERVAL * 3):
                count = (state.association_count + 1)
            else:
                self.reset_association(track_id)

        state.association_position = position
        state.association_count = count
        state.association_frame = frame_number
        state.association_score = score
        state.plate_bbox = plate["bbox"]
        state.plate_bbox_frame = frame_number
        return count >= VERIFICATION_FRAMES

    # EXCLUSIVE ID OWNERSHIP
    def release_identity(self, track_id):
        state = self.tracks.get(track_id)
        if state is None:
            return

        if state.plate:
            record = self.vehicle_registry.get(state.plate)
            if (record and record["owner"] == track_id):
                record["owner"] = None

        state.plate = ""
        state.recheck_attempts = 0
        self.reset_association(track_id)

    # CHECK EXISTING PLATE OWNER
    def can_claim_plate(self, track_id, plate):
        record = self.vehicle_registry.get(plate)
        if record is None:
            return True
        owner = record["owner"]
        if owner is None or owner == track_id:
            return True

        # Never assign an occupied ID
        # to another simultaneously active vehicle.
        if owner in self.active_tracks:
            return False
        previous = self.tracks.get(owner)

        if previous is not None:
            absent_frames = (self.current_frame - previous.last_seen)
            if absent_frames < OWNER_RELEASE_FRAMES:
                return False
            self.release_identity(owner)
        else:
            record["owner"] = None
        return True

    # PERMANENT VEHICLE ID
    def register_vehicle(self, track_id, plate, confidence):
        state = self.tracks.get(track_id)
        if state is None:
            return False
        if state.plate and state.plate != plate:
            return False

        if not self.can_claim_plate(track_id, plate):
            self.identity_conflicts += 1
            self.reset_association(track_id)
            return False

        record = self.vehicle_registry.get(plate)
        is_new = record is None

        if is_new:
            record = {"vehicle_id": self.next_vehicle_id, "best_confidence": confidence, "owner": track_id}
            self.vehicle_registry[plate] = record
            self.next_vehicle_id += 1

        improved = (not is_new and confidence > record["best_confidence"])
        if improved:
            record["best_confidence"] = confidence
        record["owner"] = track_id
        state.plate = plate

        # Only show new vehicles or higher
        # confidence readings.
        if is_new or improved:
            timestamp = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
            status = ("NEW" if is_new else "IMPROVED")
            print(
                f"[{timestamp}] | "
                f"Vehicle ID: "
                f"{record['vehicle_id']:03d} | "
                f"Plate: {plate} | "
                f"Confidence: {confidence:.2%} | "
                f"Status: {status} | "
                f"Total Vehicles: "
                f"{len(self.vehicle_registry)}",
                flush=True
            )
        return True

    # ADAPTIVE OCR VERIFICATION
    def update_plate(self, track_id, text, score, source_frame, verified_frames, association_score):
        state = self.tracks.get(track_id)
        if state is None:
            return
        text = self.clean_text(text)
        if (not text or not self.is_valid_plate(text) or not MIN_OCR_CONFIDENCE <= score <= 1.0):
            self.ocr_failures += 1
            return

        # Previously confirmed identity.
        # Do not change it from a conflicting reading.
        if state.plate:
            if text == state.plate:
                self.register_vehicle(track_id, text, score)
            return

        if not self.can_claim_plate(track_id, text):
            self.identity_conflicts += 1
            self.reset_association(track_id)
            return

        # Every vote must come from a different frame.
        if any(item[2] == source_frame for item in state.history):
            return
        state.history.append((text, score, source_frame))
        votes = Counter(item[0] for item in state.history)
        best_text = max(
            votes,
            key=lambda plate: (
                votes[plate],
                max(
                    item[1]
                    for item in state.history
                    if item[0] == plate
                )
            )
        )
        best_score = max(item[1] for item in state.history if item[0] == best_text)
        multiple_votes = (votes[best_text] >= 2 and votes[best_text] > len(state.history) / 2)

        # High-confidence shortcut only requires
        # strong spatial consistency across frames.
        strong_association = (
            max(
                verified_frames,
                state.association_count
            ) >= 3
            and association_score
            >= STRONG_ASSOCIATION_SCORE
        )
        high_confidence = (
            text == best_text
            and votes[best_text] == len(state.history)
            and score >= HIGH_OCR_CONFIDENCE
        )
        if not (multiple_votes or (high_confidence and strong_association)):
            return
        if self.register_vehicle(track_id, best_text, best_score):
            state.best_crop = None
            state.history.clear()

    # CONTROL OCR REPETITION
    def should_recheck(self, track_id, frame_number):
        state = self.tracks[track_id]
        if not state.plate:
            return True
        record = self.vehicle_registry[state.plate]
        if (record["best_confidence"] >= STOP_RECHECK_CONFIDENCE):
            return False
        if (state.recheck_attempts >= MAX_RECHECK_ATTEMPTS):
            return False
        return (frame_number - state.last_ocr >= RECHECK_INTERVAL)

    # SAVE BEST VERIFIED PLATE CROP
    def save_best_crop(self, track_id, crop, confidence, frame_number):
        state = self.tracks[track_id]
        if frame_number <= state.last_crop_frame:
            return
        quality = self.crop_quality(crop, confidence)
        previous = state.best_crop

        if (previous is None or quality > previous["quality"] or frame_number - previous["frame"] > MAX_CROP_AGE):
            state.best_crop = {
                "quality": quality,
                "crop": crop.copy(),
                "frame": frame_number,
                "generation": state.generation,
                "verified_frames":
                    state.association_count,
                "association_score":
                    state.association_score
            }

    # COLLECT BACKGROUND OCR RESULTS
    def collect_results(self):
        for track_id, job in list(self.pending.items()):
            future = job["future"]
            if not future.done():
                continue
            self.pending.pop(track_id, None)
            if future.cancelled():
                continue
            state = self.tracks.get(track_id)
            if state is None:
                continue

            # Ignore results belonging to
            # an outdated vehicle-plate match.
            if job["generation"] != state.generation:
                continue

            try:
                text, score = future.result()
                self.update_plate(
                    track_id,
                    text,
                    score,
                    job["frame"],
                    job["verified_frames"],
                    job["association_score"]
                )
            except Exception as error:
                print("OCR Worker Error:", error)

    # SCHEDULE OCR
    def schedule_ocr(self, frame_number, drain=False):
        candidates = []

        for track_id, state in self.tracks.items():
            if state.best_crop is None:
                continue
            if track_id in self.pending:
                continue
            if not self.should_recheck(track_id, frame_number):
                continue
            data = state.best_crop

            if not drain:
                if (frame_number - data["frame"] > MAX_CROP_AGE):
                    state.best_crop = None
                    continue
                interval = (RECHECK_INTERVAL if state.plate else OCR_INTERVAL)
                if (frame_number - state.last_ocr < interval):
                    continue

            if (data["generation"] != state.generation or data["frame"] <= state.last_crop_frame):
                state.best_crop = None
                continue
            candidates.append((track_id, state, data))

        # Prioritize unconfirmed vehicles,
        # higher-quality crops and older waiting jobs.
        candidates.sort(key=lambda item: (bool(item[1].plate), item[1].last_ocr, -item[2]["quality"]))

        for track_id, state, data in candidates:
            if len(self.pending) >= MAX_PENDING_OCR:
                break
            if state.plate:
                state.recheck_attempts += 1
            state.last_ocr = frame_number
            state.last_crop_frame = data["frame"]
            future = self.executor.submit(self.read_plate, data["crop"])
            self.pending[track_id] = {
                "future": future,
                "frame": data["frame"],
                "generation":
                    data["generation"],
                "verified_frames":
                    data["verified_frames"],
                "association_score":
                    data["association_score"]
            }
            state.best_crop = None
            self.ocr_attempts += 1

    # YOLO VEHICLE DETECTION
    def detect_vehicles(self, frame, frame_number):
        result = self.vehicle_model.track(
            frame,
            persist=True,
            tracker=TRACKER_PATH,
            classes=VEHICLE_CLASSES,
            imgsz=VEHICLE_IMAGE_SIZE,
            conf=VEHICLE_CONFIDENCE,
            device=DEVICE,
            verbose=False,
            **PRECISION_ARGS
        )[0]
        vehicles = []
        if result.boxes is None:
            return vehicles
        boxes = result.boxes.cpu()
        h, w = frame.shape[:2]
        seen = set()

        for box in boxes:
            if box.id is None:
                continue
            track_id = int(box.id.item())
            if track_id in seen:
                continue
            class_id = int(box.cls.item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            # Smaller minimum vehicle size
            # for motorcycles and scooters.
            minimum_width = (22 if class_id == 3 else 35)
            minimum_height = (20 if class_id == 3 else 30)
            if x2 - x1 < minimum_width:
                continue
            if y2 - y1 < minimum_height:
                continue
            bbox = (x1, y1, x2, y2)

            if track_id not in self.tracks:
                self.tracks[track_id] = VehicleTrack(bbox=bbox, class_id=class_id, last_seen=frame_number)
            else:
                state = self.tracks[track_id]
                state.bbox = bbox
                state.class_id = class_id
                state.last_seen = frame_number

            seen.add(track_id)
            vehicles.append({
                "id": track_id,
                "bbox": bbox,
                "class_id": class_id,
                "confidence":
                    float(box.conf.item())
            })
        return vehicles

    # NUMBER PLATE DETECTION
    def detect_plates(self, frame, vehicles, frame_number):
        crops = []
        metadata = []
        h, w = frame.shape[:2]

        for vehicle in vehicles:
            track_id = vehicle["id"]
            if not self.should_recheck(track_id, frame_number):
                continue
            x1, y1, x2, y2 = vehicle["bbox"]

            # Extra padding helps front-facing
            # and cross-angle motorcycle plates.
            padding = (0.06 if vehicle["class_id"] == 3 else 0.03)
            pad_x = int((x2 - x1) * padding)
            pad_y = int((y2 - y1) * padding)
            vx1 = max(0, x1 - pad_x)
            vy1 = max(0, y1 - pad_y)
            vx2 = min(w, x2 + pad_x)
            vy2 = min(h, y2 + pad_y)
            crop = frame[vy1:vy2, vx1:vx2]
            if crop.size == 0:
                continue
            crops.append(crop)
            metadata.append((vx1, vy1, crop.shape[1], crop.shape[0]))

        if not crops:
            return
        global_candidates = []

        # Small batches optimized for 4GB VRAM.
        for start in range(0, len(crops), PLATE_BATCH_SIZE):
            batch = crops[start:start + PLATE_BATCH_SIZE]
            batch_metadata = metadata[start:start + PLATE_BATCH_SIZE]
            results = self.plate_model.predict(
                batch,
                imgsz=PLATE_IMAGE_SIZE,
                conf=PLATE_CONFIDENCE,
                iou=0.45,
                max_det=3,
                device=DEVICE,
                verbose=False,
                **PRECISION_ARGS
            )

            for result, data in zip(results, batch_metadata):
                vx1, vy1, cw, ch = data
                if result.boxes is None:
                    continue
                boxes = result.boxes.cpu()

                for box in boxes:
                    class_id = int(box.cls.item())
                    class_name = str(result.names[class_id]).lower()
                    if (len(result.names) > 1 and "plate" not in class_name):
                        continue
                    px1, py1, px2, py2 = map(int, box.xyxy[0].tolist())
                    px1 = max(0, px1)
                    py1 = max(0, py1)
                    px2 = min(cw, px2)
                    py2 = min(ch, py2)
                    pw = px2 - px1
                    ph = py2 - py1
                    if (pw < MIN_PLATE_WIDTH or ph < MIN_PLATE_HEIGHT):
                        continue
                    ratio = pw / max(ph, 1)
                    if not 0.45 <= ratio <= 10.0:
                        continue
                    if pw * ph > cw * ch * 0.45:
                        continue

                    # Convert to full-frame coordinates.
                    global_box = (vx1 + px1, vy1 + py1, vx1 + px2, vy1 + py2)
                    global_candidates.append({"bbox": global_box, "confidence": float(box.conf.item())})

        # Remove repeated physical plate detections.
        unique_plates = self.global_plate_nms(global_candidates)

        # Compare against ALL visible vehicles,
        # not just the vehicle crop that found a plate.
        matches, blocked = (self.match_vehicles_and_plates(vehicles, unique_plates))
        matched_ids = {vehicle["id"] for vehicle, _, _ in matches}

        # Invalidate ambiguous unconfirmed assignments.
        for track_id in blocked - matched_ids:
            state = self.tracks[track_id]
            if state.association_position is not None:
                self.reset_association(track_id)

        for vehicle, plate, score in matches:
            track_id = vehicle["id"]
            verified = self.verify_association(vehicle, plate, score, frame_number)
            if not verified:
                continue
            if not self.should_recheck(track_id, frame_number):
                continue
            px1, py1, px2, py2 = plate["bbox"]
            pw = px2 - px1
            ph = py2 - py1
            padding_x = max(2, int(pw * 0.08))
            padding_y = max(2, int(ph * 0.12))
            cx1 = max(0, px1 - padding_x)
            cy1 = max(0, py1 - padding_y)
            cx2 = min(w, px2 + padding_x)
            cy2 = min(h, py2 + padding_y)

            # Crop ORIGINAL video frame
            # instead of reduced display frame.
            plate_crop = frame[cy1:cy2, cx1:cx2]
            if plate_crop.size == 0:
                continue
            self.save_best_crop(track_id, plate_crop, plate["confidence"], frame_number)

    # CLEAN OLD TRACKING INFORMATION
    def cleanup(self, frame_number):
        for track_id, state in list(self.tracks.items()):
            if track_id in self.pending:
                continue
            if (frame_number - state.last_seen < TRACK_EXPIRY):
                continue
            self.release_identity(track_id)
            self.tracks.pop(track_id, None)

        # Permanent vehicle registry is never deleted
        # during processing of the current video.
    # DRAW BOUNDING BOX AND LABEL
    def draw_label(self, frame, bbox, label, color):
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.50
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
        if tw + 8 > w:
            font_scale *= (max(w - 10, 1) / max(tw, 1))
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
        label_x = max(0, min(x1, w - tw - 8))
        label_y = max(th + baseline + 8, y1)
        label_y = min(label_y, h - 1)
        cv2.rectangle(
            frame,
            (
                label_x,
                max(
                    0,
                    label_y - th - baseline - 8
                )
            ),
            (
                min(w - 1, label_x + tw + 8),
                label_y
            ),
            color,
            -1
        )
        cv2.putText(
            frame,
            label,
            (
                label_x + 4,
                label_y - baseline - 3
            ),
            font,
            font_scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

    # DRAW FINAL RECOGNITION RESULTS
    def draw_results(self, frame, vehicles, frame_number, scale_x, scale_y, show_unconfirmed):
        displayed_ids = set()

        for vehicle in vehicles:
            track_id = vehicle["id"]
            state = self.tracks[track_id]
            x1, y1, x2, y2 = vehicle["bbox"]
            bbox = (int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y))
            record = self.vehicle_registry.get(state.plate)

            if (record is not None and record["owner"] == track_id and record["vehicle_id"] not in displayed_ids):
                vehicle_id = record["vehicle_id"]
                displayed_ids.add(vehicle_id)
                self.draw_label(
                    frame,
                    bbox,
                    f"ID:{vehicle_id:03d} | "
                    f"{state.plate} | "
                    f"{record['best_confidence']:.1%}",
                    (0, 255, 0)
                )
            elif show_unconfirmed:
                if track_id in self.pending:
                    label = "Reading plate..."
                    color = (0, 165, 255)
                elif state.best_crop is not None:
                    label = "Waiting for OCR..."
                    color = (0, 165, 255)
                elif (frame_number - state.association_frame <= PLATE_INTERVAL * 3):
                    label = "Verifying plate..."
                    color = (0, 220, 255)
                else:
                    label = "Searching for plate..."
                    color = (255, 200, 0)

                self.draw_label(frame, bbox, label, color)
            # Diagnostic plate box appears only
            # when U is pressed and toggled on.
            if not show_unconfirmed:
                continue
            if state.plate_bbox is None:
                continue

            # Never draw outdated plate coordinates.
            if state.plate_bbox_frame != frame_number:
                continue
            px1, py1, px2, py2 = (state.plate_bbox)
            plate_box = (int(px1 * scale_x), int(py1 * scale_y), int(px2 * scale_x), int(py2 * scale_y))
            self.draw_label(
                frame,
                plate_box,
                (
                    "Reading..."
                    if track_id in self.pending
                    else "Plate detected"
                ),
                (0, 165, 255)
            )
        return frame

    # PROCESS FRAME
    def process_frame(self, frame, frame_number):
        self.current_frame = frame_number
        vehicles = self.detect_vehicles(frame, frame_number)
        self.active_tracks = {vehicle["id"] for vehicle in vehicles}
        if ((frame_number - 1) % PLATE_INTERVAL == 0):
            self.detect_plates(frame, vehicles, frame_number)
        self.collect_results()
        self.schedule_ocr(frame_number)
        self.cleanup(frame_number)
        return vehicles

    # CLOSE AND FINISH OCR
    def close(self, completed=False):
        if completed:

            # Finish existing OCR jobs instead of
            # losing valid readings at video end.
            while True:
                self.collect_results()
                self.schedule_ocr(self.current_frame, drain=True)
                if not self.pending:
                    break
                job = next(iter(self.pending.values()))

                try:
                    job["future"].result()
                except Exception:
                    pass

        self.executor.shutdown(wait=True, cancel_futures=not completed)
        self.collect_results()

# CREATE CUSTOM BYTETRACK CONFIGURATION
def create_tracker_config():
    tracker_config = """
tracker_type: bytetrack
track_high_thresh: 0.25
track_low_thresh: 0.10
new_track_thresh: 0.25
track_buffer: 90
match_thresh: 0.80
fuse_score: True
""".strip()

    # Rewrite this configuration so the latest
    # tracker settings are actually applied.
    with open(TRACKER_PATH, "w", encoding="utf-8") as file:
        file.write(tracker_config)

# MAIN PROGRAM
def main():
    create_tracker_config()
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Error: Cannot open video.")
        cap.release()
        return

    detector = None
    completed = False

    try:
        detector = IntelligentANPR()

        # Load OCR before video playback,
        # avoiding initial background queue delays.
        detector.executor.submit(detector.initialize_ocr).result()
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        if (not math.isfinite(original_fps) or original_fps <= 0):
            original_fps = 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_number = 0
        frame_times = deque(maxlen=30)
        show_unconfirmed = SHOW_UNCONFIRMED
        window_name = ("Intelligent Traffic Surveillance" " - ANPR Recognition")
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        print("\nControls:")
        print("Q - Quit")
        print("P - Pause / Resume")
        print("U - Show / Hide OCR diagnostics\n")

        while True:
            start = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                completed = True
                break
            frame_number += 1
            vehicles = detector.process_frame(frame, frame_number)
            h, w = frame.shape[:2]
            scale = min(MAX_WIDTH / w, MAX_HEIGHT / h, 1.0)
            display_width = max(1, int(w * scale))
            display_height = max(1, int(h * scale))

            if scale < 1:
                display = cv2.resize(frame, (display_width, display_height), interpolation=cv2.INTER_AREA)
            else:
                display = frame.copy()

            if frame_number == 1:
                cv2.resizeWindow(window_name, display_width, display_height)
            display = detector.draw_results(
                display,
                vehicles,
                frame_number,
                display_width / w,
                display_height / h,
                show_unconfirmed
            )
            frame_times.append(max(time.perf_counter() - start, 0.001))
            average_fps = (len(frame_times) / sum(frame_times))
            current_identified_ids = set()

            for vehicle in vehicles:
                track_id = vehicle["id"]
                state = detector.tracks[track_id]
                record = detector.vehicle_registry.get(state.plate)
                if (record is not None and record["owner"] == track_id):
                    current_identified_ids.add(record["vehicle_id"])

            information = [
                f"FPS: {average_fps:.1f}",
                f"Frame: {frame_number}/{total_frames}",
                f"Current Vehicles: {len(vehicles)}",
                f"Current Identified: "
                f"{len(current_identified_ids)}",
                f"Unique Vehicles: "
                f"{len(detector.vehicle_registry)}",
                f"OCR Queue: "
                f"{len(detector.pending)}",
                f"Duplicate Plates Removed: "
                f"{detector.duplicate_plates_removed}",
                f"Ambiguous Matches: "
                f"{detector.ambiguous_matches}",
                f"ID Conflicts Blocked: "
                f"{detector.identity_conflicts}",
                f"YOLO: {'GPU' if CUDA else 'CPU'}",
                f"OCR: {detector.ocr_device.upper()}",
                f"Precision: {'FP16' if HALF else 'FP32'}",
                f"Mode: {MODE.upper()}"
            ]

            for i, text in enumerate(information):
                position = (12, 24 + i * 22)
                cv2.putText(display, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(display, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 1, cv2.LINE_AA)

            cv2.imshow(window_name, display)
            elapsed = (time.perf_counter() - start)
            target_time = (1 / (original_fps * PLAYBACK_SPEED))
            delay = max(1, int((target_time - elapsed) * 1000))
            key = cv2.waitKey(delay) & 0xFF

            # Q - Quit
            if key == ord("q"):
                break

            # U - Toggle OCR diagnostics
            if key == ord("u"):
                show_unconfirmed = (not show_unconfirmed)

            # P - Pause / Resume
            if key == ord("p"):
                stop = False

                while True:
                    detector.collect_results()
                    pause_key = (cv2.waitKey(30) & 0xFF)
                    if pause_key == ord("p"):
                        break
                    if (pause_key == ord("q") or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1):
                        stop = True
                        break

                if stop:
                    break

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

        if detector is not None:
            if completed:
                print("\nFinishing remaining OCR jobs...")
            detector.close(completed=completed)
            print("\n" + "=" * 60)
            print("FINAL ANPR REPORT")
            print("=" * 60)
            print("Unique Identified Vehicles:", len(detector.vehicle_registry))
            print("Duplicate Plates Removed:", detector.duplicate_plates_removed)
            print("Ambiguous Matches:", detector.ambiguous_matches)
            print("Identity Conflicts Blocked:", detector.identity_conflicts)
            print("OCR Attempts:", detector.ocr_attempts)
            print("Invalid / Failed OCR Readings:", detector.ocr_failures)
            print("\nRecognized Number Plates:\n")
            for plate, record in sorted(detector.vehicle_registry.items(), key=lambda item: item[1]["vehicle_id"]):
                print(f"ID:{record['vehicle_id']:03d} | " f"{plate} | " f"{record['best_confidence']:.2%}")
            print("=" * 60)
if __name__ == "__main__":
    main()
