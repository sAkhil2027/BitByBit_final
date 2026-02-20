import cv2
import numpy as np
import gradio as gr
from collections import defaultdict, deque
from ultralytics import YOLO
import torch
import json

# ==============================
# MODELS
# ==============================
PERSON_MODEL = "yolov8n.pt"
GENDER_MODEL = "man_women.pt"
MASK_MODEL = "mask.pt"
WEAPON_MODEL = "weapon_detector.pt"

CONF_PERSON = 0.4
CONF_GENDER = 0.5
CONF_MASK = 0.4
CONF_WEAPON = 0.7

DIST_THRESHOLD = 80
ACC_THRESHOLD = 10
FIGHT_SCORE_THRESHOLD = 6
WINDOW_SIZE = 15

device = "cpu"
torch.set_num_threads(1)

# ==============================
# LOAD MODELS
# ==============================
person_model = YOLO(PERSON_MODEL)
gender_model = YOLO(GENDER_MODEL)
mask_model = YOLO(MASK_MODEL)
weapon_model = YOLO(WEAPON_MODEL)

# ==============================
# TRACK STORAGE
# ==============================
track_history = defaultdict(lambda: deque(maxlen=WINDOW_SIZE))
velocity_history = defaultdict(lambda: deque(maxlen=WINDOW_SIZE))


def center(box):
    return ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)


# ====================================================
# MAIN PROCESSING FUNCTION
# ====================================================
def process_image(image):

    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    fight_score = 0
    weapon_count = 0
    suspicious_mask = 0
    men_count = 0
    women_count = 0

    # PERSON TRACKING
    results = person_model.track(frame, persist=True, classes=[0], conf=CONF_PERSON)

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()

        for box, tid in zip(boxes, ids):
            box = box.astype(int)
            x1, y1, x2, y2 = box
            roi = frame[y1:y2, x1:x2]

            c = center(box)
            track_history[tid].append(c)

            # Velocity-based fight detection
            if len(track_history[tid]) >= 2:
                v = np.linalg.norm(
                    np.array(track_history[tid][-1]) -
                    np.array(track_history[tid][-2])
                )
                velocity_history[tid].append(v)
                if v > ACC_THRESHOLD:
                    fight_score += 1

            # Gender Detection
            gender_res = gender_model.predict(roi, conf=CONF_GENDER, verbose=False)
            if gender_res[0].boxes is not None and len(gender_res[0].boxes) > 0:
                cls = int(gender_res[0].boxes[0].cls[0].item())
                if cls == 0:
                    men_count += 1
                elif cls == 1:
                    women_count += 1

            # Mask Detection
            mask_res = mask_model.predict(roi, conf=CONF_MASK, verbose=False)
            if mask_res[0].boxes is not None and len(mask_res[0].boxes) > 0:
                cls = int(mask_res[0].boxes[0].cls[0].item())
                if cls != 0:
                    suspicious_mask += 1

        # Proximity-based fight detection
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                dist = np.linalg.norm(
                    np.array(center(boxes[i])) -
                    np.array(center(boxes[j]))
                )
                if dist < DIST_THRESHOLD:
                    fight_score += 1

    # WEAPON DETECTION
    weapon_res = weapon_model.predict(frame, conf=CONF_WEAPON, verbose=False)
    if weapon_res[0].boxes is not None:
        for _ in weapon_res[0].boxes:
            weapon_count += 1

    # ==============================
    # JSON OUTPUT
    # ==============================
    result = {
        "men_count": int(men_count),
        "women_count": int(women_count),
        "no_mask_count": int(suspicious_mask),
        "weapon_count": int(weapon_count),
        "fight_score": int(fight_score),
        "fight_detected": bool(fight_score > FIGHT_SCORE_THRESHOLD)
    }

    return json.dumps(result, indent=4)


# ==============================
# GRADIO UI
# ==============================
demo = gr.Interface(
    fn=process_image,
    inputs=gr.Image(type="numpy", label="Upload Image"),
    outputs=gr.Textbox(label="JSON Output"),
    title="Unified Surveillance System API",
    description="Upload an image to receive structured JSON output"
)

demo.launch()