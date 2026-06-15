# 1st steep for detection 

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import csv
import os
from datetime import datetime

# ---------------- CONFIG ----------------
VIDEO_SOURCE = "ASD_true.mp4"   # 0 for webcam
SESSION_FILE = "session_data.csv"
SMOOTH_WINDOW = 30
CHILD_ID = "child_02"           # unique per child
KNOWN_LABEL = "Unknown"         # ASD / Typical / Unknown
# ---------------------------------------

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(VIDEO_SOURCE)

# Landmark indices
NOSE = 1
LEFT_EYE = 33
RIGHT_EYE = 263
CHIN = 152
LEFT_MOUTH = 61
RIGHT_MOUTH = 291
TOP_LIP = 13
BOTTOM_LIP = 14

def dist(a, b):
    return np.linalg.norm(np.array([a.x, a.y]) - np.array([b.x, b.y]))

engagement_buffer = deque(maxlen=SMOOTH_WINDOW)
all_scores = []
disengaged_frames = 0
total_frames = 0

# ---------------- VIDEO LOOP ----------------
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    total_frames += 1
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    face_detected = False
    engagement = 10  # default low

    if results.multi_face_landmarks:
        face_detected = True
        lm = results.multi_face_landmarks[0].landmark

        nose = lm[NOSE]
        eye_center_x = (lm[LEFT_EYE].x + lm[RIGHT_EYE].x) / 2

        attention = 1.0
        if abs(nose.x - eye_center_x) > 0.02:
            attention = 0.5
        if lm[CHIN].y - nose.y < 0.08:
            attention = 0.2

        mouth_open = dist(lm[TOP_LIP], lm[BOTTOM_LIP])
        mouth_width = dist(lm[LEFT_MOUTH], lm[RIGHT_MOUTH])

        expression = 0.6
        if mouth_open > 0.04:
            expression = 0.8
        elif mouth_width > 0.08:
            expression = 0.9

        engagement = int((attention * 0.6 + expression * 0.4) * 100)

    engagement_buffer.append(engagement)
    smooth_score = int(sum(engagement_buffer) / len(engagement_buffer))
    all_scores.append(smooth_score)

    # Disengagement logic
    if (not face_detected) or (smooth_score < 30):
        disengaged_frames += 1

    cv2.putText(frame, f"Engagement: {smooth_score}%",
                (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Engagement Session Recorder", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ---------------- SESSION SUMMARY ----------------
avg_score = int(np.mean(all_scores)) if all_scores else 0
min_score = int(np.min(all_scores)) if all_scores else 0
max_score = int(np.max(all_scores)) if all_scores else 0
disengage_pct = round((disengaged_frames / total_frames) * 100, 2)

# ---------------- ASD RISK LOGIC ----------------
if avg_score >= 65 and disengage_pct < 20:
    risk_level = "LOW"
elif avg_score >= 40 and disengage_pct < 40:
    risk_level = "MODERATE"
else:
    risk_level = "HIGH"

# ---------------- LLM BEHAVIORAL SCORE (0–100) ----------------
llm_behavioral_score = int(
    0.7 * avg_score +
    0.3 * (100 - disengage_pct)
)

timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ---------------- PRINT SUMMARY ----------------
print("\n===== SESSION SUMMARY =====")
print("Average Engagement:", avg_score)
print("Min Engagement:", min_score)
print("Max Engagement:", max_score)
print("Disengaged %:", disengage_pct)
print("ASD Attention Risk:", risk_level)
print("LLM Behavioral Score:", llm_behavioral_score, "/100")
print("Total Frames:", total_frames)

# ---------------- SAVE TO CSV ----------------
file_exists = os.path.isfile(SESSION_FILE)

with open(SESSION_FILE, "a", newline="") as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow([
            "Timestamp",
            "Child_ID",
            "Known_Label",
            "Average_Engagement",
            "Min_Engagement",
            "Max_Engagement",
            "Disengaged_Percent",
            "LLM_Behavioral_Score",
            "ASD_Risk_Level",
            "Total_Frames"
        ])

    writer.writerow([
        timestamp,
        CHILD_ID,
        KNOWN_LABEL,
        avg_score,
        min_score,
        max_score,
        disengage_pct,
        llm_behavioral_score,
        risk_level,
        total_frames
    ])

print("\nSession saved to", SESSION_FILE)
