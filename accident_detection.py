import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque
import math
import threading

from sms_alert import send_accident_alert

#CONFIGURATION

VIDEO_PATH = "video_4.mp4"
MODEL_PATH = "yolo11n.pt"
CONFIDENCE = 0.35

VEHICLE_CLASSES = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

# ============================================================
# MOTION SETTINGS
# ============================================================

HISTORY_LEN = 40
BASELINE_FRAMES = 8
POST_IMPACT_FRAMES = 3

# Ignore tiny YOLO/ByteTrack jitter
MOTION_THRESHOLD = 1.5

# A vehicle must have genuine motion before an impact
MIN_MOVING_FRAMES = 4
BASELINE_MOTION = 2.5

# Motion below this is treated as stopped
STOPPED_MOTION = 1.8

# ============================================================
# COLLISION SETTINGS
# ============================================================

# Distance between vehicles is normalized by vehicle size
MAX_NORM_DISTANCE = 0.90

# Tiny overlap is enough to create a collision candidate
MIN_IOU = 0.005

# Vehicles getting closer by this many pixels/frame
# counts as approaching
MIN_CLOSING_SPEED = 0.5

# ============================================================
# IMPACT SETTINGS
# ============================================================

# After a candidate, watch this many frames
IMPACT_WINDOW = 20

# Current/post-impact motion must fall below this fraction
# of the pre-impact motion
DROP_RATIO = 0.55

# Or the absolute motion reduction must be this large
ABSOLUTE_DROP = 2.0

# Number of impact confirmations required
CONFIRM_FRAMES = 2

# ============================================================
# EVENT SETTINGS
# ============================================================

# Red alert shown for about one second
ALERT_SECONDS = 1.0

# Prevent immediate duplicate event
PAIR_COOLDOWN_SECONDS = 1.5

# Time after an event before pair can be re-armed
REARM_SECONDS = 1.0

# Keep pair state bounded
PAIR_MEMORY_FRAMES = 150


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def distance(a, b):
    return math.hypot(
        a[0] - b[0],
        a[1] - b[1]
    )


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    width = max(0, x2 - x1)
    height = max(0, y2 - y1)

    intersection = width * height

    area1 = (
        max(0, box1[2] - box1[0])
        * max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0])
        * max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def normalized_distance(box1, box2, center1, center2):
    d = distance(center1, center2)

    size1 = math.hypot(
        max(1, box1[2] - box1[0]),
        max(1, box1[3] - box1[1])
    )

    size2 = math.hypot(
        max(1, box2[2] - box2[0]),
        max(1, box2[3] - box2[1])
    )

    average_size = (size1 + size2) / 2.0

    return d / max(1.0, average_size)


def baseline_motion(history):
    if len(history) < BASELINE_FRAMES:
        return 0.0

    values = list(history)[-BASELINE_FRAMES:]

    return float(np.median(values))


def recent_average(history):
    if len(history) < POST_IMPACT_FRAMES:
        return 0.0

    values = list(history)[-POST_IMPACT_FRAMES:]

    return float(np.mean(values))


def was_moving(history):
    if len(history) < BASELINE_FRAMES:
        return False

    values = list(history)[-BASELINE_FRAMES:]

    moving_count = sum(
        value >= MOTION_THRESHOLD
        for value in values
    )

    median_value = float(np.median(values))

    return (
        moving_count >= MIN_MOVING_FRAMES
        and median_value >= BASELINE_MOTION
    )


# ============================================================
# START
# ============================================================

print("=" * 60)
print("YOLO11n TRAFFIC ACCIDENT DETECTION")
print("=" * 60)

print("\nLoading YOLO11n...")

model = YOLO(MODEL_PATH)

print("YOLO11n loaded successfully.")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise SystemExit("ERROR: Could not open video.")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30.0

print(f"Video opened successfully.")
print(f"FPS: {fps:.1f}")


# ============================================================
# TRACK HISTORY
# ============================================================

position_history = defaultdict(
    lambda: deque(maxlen=HISTORY_LEN)
)

motion_history = defaultdict(
    lambda: deque(maxlen=HISTORY_LEN)
)


# ============================================================
# PAIR STATE
# ============================================================

pair_states = defaultdict(
    lambda: {
        "candidate": False,
        "candidate_frame": -1,

        # Motion before possible impact
        "base1": 0.0,
        "base2": 0.0,

        # Confirmation
        "confirm": 0,

        # Last confirmed accident
        "last_event": -999999,

        # Prevent duplicate trigger
        "armed": True,
        "rearm_frame": 0,

        # Separation tracking
        "separate_frames": 0,
    }
)


# ============================================================
# EVENT VARIABLES
# ============================================================

accident_count = 0

alert_active = False
alert_start_frame = -1

active_pair = None

frame_number = 0


# ============================================================
# SMS ALERT
# ============================================================

def send_sms_in_background(accident_number, vehicle_pair):
    """Send SMS without stopping the video-processing loop."""

    thread = threading.Thread(
        target=send_accident_alert,
        args=(accident_number, vehicle_pair),
        daemon=True
    )

    thread.start()


# ============================================================
# TRIGGER ACCIDENT
# ============================================================

def trigger_accident(pair):
    global accident_count
    global alert_active
    global alert_start_frame
    global active_pair

    accident_count += 1

    # Send SMS for this newly confirmed accident.
    # It runs in a background thread so video processing continues.
    send_sms_in_background(
        accident_count,
        pair
    )

    alert_active = True
    alert_start_frame = frame_number
    active_pair = pair

    pair_states[pair]["last_event"] = frame_number
    pair_states[pair]["armed"] = False
    pair_states[pair]["rearm_frame"] = (
        frame_number + int(REARM_SECONDS * fps)
    )

    print()
    print("=" * 60)
    print(f"ACCIDENT #{accident_count} DETECTED")
    print(f"Vehicle Pair : {pair}")
    print(f"Frame        : {frame_number}")
    print("=" * 60)


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = cap.read()

    if not success:
        break

    frame_number += 1

    # --------------------------------------------------------
    # YOLO11n + ByteTrack
    # --------------------------------------------------------

    result = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=CONFIDENCE,
        classes=list(VEHICLE_CLASSES.keys()),
        verbose=False
    )[0]

    vehicles = {}

    # --------------------------------------------------------
    # READ TRACKS
    # --------------------------------------------------------

    if (
        result.boxes is not None
        and result.boxes.id is not None
    ):

        track_ids = (
            result.boxes.id
            .int()
            .cpu()
            .tolist()
        )

        boxes = (
            result.boxes.xyxy
            .cpu()
            .numpy()
        )

        class_ids = (
            result.boxes.cls
            .int()
            .cpu()
            .tolist()
        )

        for track_id, box, class_id in zip(
            track_ids,
            boxes,
            class_ids
        ):

            track_id = int(track_id)

            x1, y1, x2, y2 = map(
                int,
                box
            )

            center = (
                (x1 + x2) / 2.0,
                (y1 + y2) / 2.0
            )

            # ------------------------------------------------
            # MOTION
            # ------------------------------------------------

            history = position_history[track_id]

            previous_center = (
                history[-1]
                if len(history) > 0
                else None
            )

            motion = 0.0

            if previous_center is not None:
                motion = distance(
                    center,
                    previous_center
                )

            # Remove tiny tracker jitter
            if motion < MOTION_THRESHOLD:
                motion = 0.0

            history.append(center)

            motion_history[track_id].append(
                motion
            )

            vehicles[track_id] = {
                "box": (x1, y1, x2, y2),
                "center": center,
                "motion": motion,
                "name": VEHICLE_CLASSES.get(
                    class_id,
                    "Vehicle"
                ),
            }

    # ========================================================
    # ANALYZE EVERY VEHICLE PAIR
    # ========================================================

    ids = list(vehicles.keys())

    for i in range(len(ids)):

        for j in range(i + 1, len(ids)):

            id1 = ids[i]
            id2 = ids[j]

            v1 = vehicles[id1]
            v2 = vehicles[id2]

            pair = tuple(sorted((id1, id2)))

            state = pair_states[pair]

            # ------------------------------------------------
            # COOLDOWN
            # ------------------------------------------------

            cooldown_frames = int(
                PAIR_COOLDOWN_SECONDS * fps
            )

            if (
                frame_number
                - state["last_event"]
                < cooldown_frames
            ):
                continue

            # ------------------------------------------------
            # RE-ARM
            # ------------------------------------------------

            if (
                not state["armed"]
                and frame_number >= state["rearm_frame"]
            ):

                norm_dist = normalized_distance(
                    v1["box"],
                    v2["box"],
                    v1["center"],
                    v2["center"]
                )

                # Pair can be reused when vehicles have
                # separated or normal movement has returned.
                separated = (
                    norm_dist
                    > MAX_NORM_DISTANCE * 1.25
                )

                moving_again = (
                    baseline_motion(
                        motion_history[id1]
                    ) >= BASELINE_MOTION
                    or
                    baseline_motion(
                        motion_history[id2]
                    ) >= BASELINE_MOTION
                )

                if separated or moving_again:
                    state["armed"] = True
                    state["candidate"] = False
                    state["confirm"] = 0

            if not state["armed"]:
                continue

            # ------------------------------------------------
            # GEOMETRY
            # ------------------------------------------------

            overlap = calculate_iou(
                v1["box"],
                v2["box"]
            )

            norm_dist = normalized_distance(
                v1["box"],
                v2["box"],
                v1["center"],
                v2["center"]
            )

            # ------------------------------------------------
            # CLOSING SPEED
            # ------------------------------------------------

            closing_speed = 0.0

            if (
                len(position_history[id1]) >= 2
                and
                len(position_history[id2]) >= 2
            ):

                old_distance = distance(
                    position_history[id1][-2],
                    position_history[id2][-2]
                )

                new_distance = distance(
                    position_history[id1][-1],
                    position_history[id2][-1]
                )

                closing_speed = (
                    old_distance - new_distance
                )

            # ------------------------------------------------
            # MOVEMENT
            # ------------------------------------------------

            moving1 = was_moving(
                motion_history[id1]
            )

            moving2 = was_moving(
                motion_history[id2]
            )

            base1 = baseline_motion(
                motion_history[id1]
            )

            base2 = baseline_motion(
                motion_history[id2]
            )

            # ------------------------------------------------
            # CONTACT / PROXIMITY
            # ------------------------------------------------

            close = (
                overlap >= MIN_IOU
                or
                norm_dist <= MAX_NORM_DISTANCE
            )

            approaching = (
                closing_speed
                >= MIN_CLOSING_SPEED
            )

            # =================================================
            # STAGE 1: POSSIBLE IMPACT
            # =================================================

            if not state["candidate"]:

                # Static-static can never create a candidate.
                if not (moving1 or moving2):
                    continue

                # Normal collision:
                # at least one vehicle moving,
                # vehicles are close,
                # and either approaching OR overlapping.
                possible_collision = (
                    (moving1 or moving2)
                    and
                    close
                    and
                    (
                        approaching
                        or
                        overlap >= MIN_IOU
                    )
                )

                if possible_collision:

                    state["candidate"] = True
                    state["candidate_frame"] = frame_number

                    state["base1"] = base1
                    state["base2"] = base2

                    state["confirm"] = 0

            # =================================================
            # STAGE 2: IMPACT CONFIRMATION
            # =================================================

            if state["candidate"]:

                age = (
                    frame_number
                    - state["candidate_frame"]
                )

                # Use the original pre-impact motion,
                # not the motion from the current frame.
                pre1 = state["base1"]
                pre2 = state["base2"]

                post1 = recent_average(
                    motion_history[id1]
                )

                post2 = recent_average(
                    motion_history[id2]
                )

                # --------------------------------------------
                # Vehicle 1 motion drop
                # --------------------------------------------

                drop1 = (
                    pre1 >= BASELINE_MOTION
                    and
                    (
                        post1
                        <=
                        pre1 * DROP_RATIO
                        or
                        pre1 - post1
                        >= ABSOLUTE_DROP
                        or
                        post1
                        <= STOPPED_MOTION
                    )
                )

                # --------------------------------------------
                # Vehicle 2 motion drop
                # --------------------------------------------

                drop2 = (
                    pre2 >= BASELINE_MOTION
                    and
                    (
                        post2
                        <=
                        pre2 * DROP_RATIO
                        or
                        pre2 - post2
                        >= ABSOLUTE_DROP
                        or
                        post2
                        <= STOPPED_MOTION
                    )
                )

                # --------------------------------------------
                # IMPACT
                # --------------------------------------------

                impact_detected = (
                    drop1
                    or
                    drop2
                )

                if impact_detected:
                    state["confirm"] += 1
                else:
                    state["confirm"] = max(
                        0,
                        state["confirm"] - 1
                    )

                # --------------------------------------------
                # CONFIRMED ACCIDENT
                # --------------------------------------------

                if (
                    state["confirm"]
                    >= CONFIRM_FRAMES
                ):

                    trigger_accident(
                        pair
                    )

                    state["candidate"] = False
                    state["confirm"] = 0
                    state["separate_frames"] = 0

                # --------------------------------------------
                # CANDIDATE EXPIRED
                # --------------------------------------------

                elif age > IMPACT_WINDOW:

                    state["candidate"] = False
                    state["confirm"] = 0

            # =================================================
            # SEPARATION
            # =================================================

            if (
                norm_dist
                >
                MAX_NORM_DISTANCE * 1.30
                and
                overlap < 0.001
            ):

                state["separate_frames"] += 1

            else:

                state["separate_frames"] = 0

            if (
                state["separate_frames"]
                >= int(0.5 * fps)
            ):

                state["armed"] = True
                state["candidate"] = False
                state["confirm"] = 0

    # ========================================================
    # REMOVE OLD PAIR STATES
    # ========================================================

    old_pairs = []

    for pair, state in pair_states.items():

        last_activity = max(
            state["last_event"],
            state["candidate_frame"]
        )

        if (
            frame_number - last_activity
            > PAIR_MEMORY_FRAMES
        ):

            old_pairs.append(pair)

    for pair in old_pairs:
        del pair_states[pair]

    # ========================================================
    # ALERT TIMER
    # ========================================================

    if alert_active:

        if (
            frame_number
            - alert_start_frame
            >= int(ALERT_SECONDS * fps)
        ):

            alert_active = False
            active_pair = None

    # ========================================================
    # DRAW VEHICLES
    # ========================================================

    for track_id, vehicle in vehicles.items():

        x1, y1, x2, y2 = vehicle["box"]

        accident_vehicle = (
            alert_active
            and
            active_pair is not None
            and
            track_id in active_pair
        )

        if accident_vehicle:
            color = (0, 0, 255)
        else:
            color = (0, 255, 0)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cx, cy = map(
            int,
            vehicle["center"]
        )

        cv2.circle(
            frame,
            (cx, cy),
            4,
            (0, 0, 255)
            if accident_vehicle
            else (255, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            (
                f"ID {track_id} | "
                f"{vehicle['name']}"
            ),
            (
                x1,
                max(20, y1 - 8)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 255, 255),
            1,
            cv2.LINE_AA
        )

    # ========================================================
    # STATUS
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (300, 58),
        (0, 0, 0),
        -1
    )

    if alert_active:

        cv2.putText(
            frame,
            "ACCIDENT DETECTED",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )

    else:

        cv2.putText(
            frame,
            "Monitoring Traffic",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    # ========================================================
    # ACCIDENT COUNTER
    # ========================================================

    cv2.putText(
        frame,
        f"Accidents: {accident_count}",
        (700, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    # ========================================================
    # FOOTER
    # ========================================================

    cv2.putText(
        frame,
        "YOLO11n + ByteTrack",
        (
            20,
            frame.shape[0] - 45
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        "Press Q to exit",
        (
            20,
            frame.shape[0] - 20
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(
        "Intelligent Traffic Surveillance - Accident Detection",
        frame
    )

    key = cv2.waitKey(
        max(1, int(1000 / fps))
    ) & 0xFF

    if key == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()

print()
print("=" * 60)
print("ACCIDENT DETECTION FINISHED")
print(
    f"TOTAL ACCIDENTS DETECTED: "
    f"{accident_count}"
)
print("=" * 60)
