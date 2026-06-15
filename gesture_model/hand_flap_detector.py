#for hand flapping

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import csv
import os
from datetime import datetime

# ---------------- CONFIG ----------------
VIDEO_SOURCE = "../ASD_flapping.mp4"   # or 0 for webcam
SESSION_FILE = "hand_flap_sessions.csv"
CHILD_ID = "child_02"
KNOWN_LABEL = "Unknown"

WINDOW_SIZE = 20          # frames
FLAP_THRESHOLD = 0.015    # vertical movement sensitivity
MIN_FLAPS = 8             # minimum oscillations to count
# ---------------------------------------

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(VIDEO_SOURCE)
cv2.namedWindow("Hand Flapping Detector", cv2.WINDOW_NORMAL)

LEFT_WRIST = mp_pose.PoseLandmark.LEFT_WRIST
RIGHT_WRIST = mp_pose.PoseLandmark.RIGHT_WRIST

left_y_history = deque(maxlen=WINDOW_SIZE)
right_y_history = deque(maxlen=WINDOW_SIZE)

flap_events = 0
total_frames = 0

def count_flaps(y_values):
    if len(y_values) < 5:
        return 0

    diffs = np.diff(y_values)
    sign_changes = np.diff(np.sign(diffs))
    oscillations = np.sum(sign_changes != 0)
    return oscillations // 2

# ---------------- VIDEO LOOP ----------------
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    total_frames += 1
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if not results.pose_landmarks:
        continue

    lm = results.pose_landmarks.landmark

    left_y = lm[LEFT_WRIST].y
    right_y = lm[RIGHT_WRIST].y

    left_y_history.append(left_y)
    right_y_history.append(right_y)

    left_flaps = count_flaps(left_y_history)
    right_flaps = count_flaps(right_y_history)

    if left_flaps >= MIN_FLAPS or right_flaps >= MIN_FLAPS:
        flap_events += 1
        status = "HAND FLAPPING DETECTED"
        color = (0, 0, 255)
    else:
        status = "Normal Hand Movement"
        color = (0, 255, 0)

    cv2.putText(
        frame,
        status,
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2
    )

    cv2.imshow("Hand Flapping Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ---------------- SCORING ----------------
flap_ratio = flap_events / total_frames if total_frames else 0

if flap_ratio > 0.25:
    flap_score = 20
    risk = "HIGH"
elif flap_ratio > 0.1:
    flap_score = 50
    risk = "MODERATE"
else:
    flap_score = 85
    risk = "LOW"

timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ---------------- SAVE CSV ----------------
file_exists = os.path.isfile(SESSION_FILE)

with open(SESSION_FILE, "a", newline="") as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow([
            "Timestamp",
            "Child_ID",
            "Known_Label",
            "Hand_Flap_Score",
            "Flap_Ratio",
            "Risk_Level",
            "Total_Frames"
        ])

    writer.writerow([
        timestamp,
        CHILD_ID,
        KNOWN_LABEL,
        flap_score,
        round(flap_ratio, 3),
        risk,
        total_frames
    ])

# ---------------- SUMMARY ----------------
print("\n===== HAND FLAPPING SUMMARY =====")
print("Flap Ratio:", round(flap_ratio, 3))
print("Hand Flap Score:", flap_score, "/100")
print("Motor Risk:", risk)
print("Session saved to", SESSION_FILE)
