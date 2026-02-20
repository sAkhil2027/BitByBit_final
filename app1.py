import cv2
import numpy as np
import gradio as gr
from collections import defaultdict, deque
from ultralytics import YOLO
import torch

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
# LOAD MODELS (Same as yours)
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
    return ((box[0]+box[2])//2, (box[1]+box[3])//2)


# ====================================================
# MAIN PROCESSING FUNCTION (Instead of Webcam Loop)
# ====================================================
def process_image(image):

    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    fight_score = 0
    weapon_count = 0
    suspicious_mask = 0
    men_count = 0
    women_count = 0

    # =====================================
    # 1️⃣ PERSON TRACKING
    # =====================================
    results = person_model.track(frame, persist=True, classes=[0], conf=CONF_PERSON)

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()

        for box, tid in zip(boxes, ids):
            box = box.astype(int)
            x1,y1,x2,y2 = box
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
            gender_label = ""
            if gender_res[0].boxes is not None and len(gender_res[0].boxes) > 0:
                best = gender_res[0].boxes[0]
                cls = int(best.cls[0].item())
                if cls == 0:
                    gender_label = "Man"
                    men_count += 1
                elif cls == 1:
                    gender_label = "Woman"
                    women_count += 1

            # Mask Detection
            mask_res = mask_model.predict(roi, conf=CONF_MASK, verbose=False)
            mask_label = ""
            if mask_res[0].boxes is not None and len(mask_res[0].boxes) > 0:
                best = mask_res[0].boxes[0]
                cls = int(best.cls[0].item())
                if cls == 0:
                    mask_label = "Mask"
                else:
                    mask_label = "NoMask"
                    suspicious_mask += 1

            label = f"{gender_label} | {mask_label}"
            cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(frame,label,(x1,y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

        # Proximity-based fight detection
        for i in range(len(boxes)):
            for j in range(i+1,len(boxes)):
                dist = np.linalg.norm(
                    np.array(center(boxes[i])) -
                    np.array(center(boxes[j]))
                )
                if dist < DIST_THRESHOLD:
                    fight_score += 1

    # =====================================
    # 2️⃣ WEAPON DETECTION
    # =====================================
    weapon_res = weapon_model.predict(frame, conf=CONF_WEAPON, verbose=False)
    if weapon_res[0].boxes is not None:
        for b in weapon_res[0].boxes:
            x1,y1,x2,y2 = map(int,b.xyxy[0].tolist())
            weapon_count += 1
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),3)
            cv2.putText(frame,"WEAPON",(x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)

    # =====================================
    # GLOBAL ALERTS
    # =====================================
    if fight_score > FIGHT_SCORE_THRESHOLD:
        cv2.putText(frame,"FIGHT DETECTED!",
                    (50,60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,(0,0,255),3)

    if weapon_count > 0:
        cv2.putText(frame,"🚨 WEAPON ALERT",
                    (50,100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,(0,0,255),3)

    if suspicious_mask > 0:
        cv2.putText(frame,f"⚠ {suspicious_mask} No Mask",
                    (50,140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,(0,165,255),2)

    cv2.putText(frame,f"Men:{men_count} Women:{women_count}",
                (50,180),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,(0,255,0),2)

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    summary = f"""
    👨 Men: {men_count}
    👩 Women: {women_count}
    ⚠ No Mask: {suspicious_mask}
    🚨 Weapons: {weapon_count}
    🔥 Fight Score: {fight_score}
    """

    return frame, summary


# ==============================
# GRADIO UI
# ==============================
demo = gr.Interface(
    # fn=process_image,
    # inputs=gr.Image(type="numpy"),
    # outputs=[gr.Image(type="numpy"), gr.Textbox()],
    # title="Unified Surveillance System (Cloud Version)",
    # description="Person Tracking + Fight Detection + Gender + Mask + Weapon Detection"
    fn=process_image,
    inputs=gr.Image(
        sources=["upload", "webcam"],
        type="numpy",
        label="Upload Image or Use Webcam"
    ),
    outputs=[
        gr.Image(type="numpy"),
        gr.Textbox(label="Detection Summary")
    ],
    title="Unified Surveillance System (Live)",
    description="Upload image or use webcam for detection"
)

demo.launch()