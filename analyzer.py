import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture("video.mp4")

def estimate_damage(device_roi):

    gray = cv2.cvtColor(device_roi, cv2.COLOR_BGR2GRAY)

    # Crack Detection (Edge Density)
    edges = cv2.Canny(gray, 100, 200)
    edge_pixels = np.sum(edges > 0)
    total_pixels = device_roi.shape[0] * device_roi.shape[1]
    edge_ratio = edge_pixels / total_pixels

    crack_score = min(edge_ratio * 300, 40)

    # Burn/Dark Region Detection
    dark_pixels = np.sum(gray < 40)
    dark_ratio = dark_pixels / total_pixels

    burn_score = min(dark_ratio * 200, 40)

    damage_percentage = crack_score + burn_score
    damage_percentage = min(damage_percentage, 90)

    return int(damage_percentage)


def classify(score):
    if score >= 75:
        return "Reusable", (0,255,0)
    elif score >= 40:
        return "Repairable", (0,255,255)
    else:
        return "Scrap", (0,0,255)


def draw_score_meter(frame, score):

    height, width, _ = frame.shape
    bar_height = 200
    bar_width = 30

    x = width - 70
    y = height - 250

    cv2.rectangle(frame, (x, y), (x+bar_width, y+bar_height), (50,50,50), -1)

    filled = int((score/100) * bar_height)

    if score >= 75:
        color = (0,255,0)
    elif score >= 40:
        color = (0,255,255)
    else:
        color = (0,0,255)

    cv2.rectangle(frame,(x, y+bar_height-filled),(x+bar_width, y+bar_height),color, -1)

    cv2.putText(frame, f"{score}%",
                (x-10, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255,255,255), 2)


while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    for result in results:
        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            if class_name in ["laptop", "cell phone"]:

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                device_roi = frame[y1:y2, x1:x2]

                damage = estimate_damage(device_roi)

                score = 100 - damage
                decision, color = classify(score)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                text = f"{class_name} | Damage: {damage}% | Score: {score}% | {decision}"

                cv2.putText(frame, text,
                            (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, color, 2)

                draw_score_meter(frame, score)

    cv2.imshow("Smart E-Waste Analyzer", frame)

    if cv2.waitKey(25) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()