import cv2
import mediapipe as mp
import numpy as np
import csv
import os
from collections import deque
from datetime import datetime

# ---------------- CONFIG ----------------
VIDEO_SOURCE = "../ASD_true_2.mp4"   # or ASD_true.mp4
SESSION_FILE = "gesture_session_data.csv"
CHILD_ID = "child_02"
KNOWN_LABEL = "Unknown"

SMOOTH_WINDOW = 20
OSCILLATION_WINDOW = 40
OSC_THRESHOLD = 0.008     # detects repetitive oscillation
FRAME_SIZE = (960, 720)
# ---------------------------------------

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(VIDEO_SOURCE)

LEFT_WRIST = mp_pose.PoseLandmark.LEFT_WRIST
RIGHT_WRIST = mp_pose.PoseLandmark.RIGHT_WRIST
LEFT_SHOULDER = mp_pose.PoseLandmark.LEFT_SHOULDER
RIGHT_SHOULDER = mp_pose.PoseLandmark.RIGHT_SHOULDER
NOSE = mp_pose.PoseLandmark.NOSE

prev_left = None
prev_right = None

motion_buffer = deque(maxlen=SMOOTH_WINDOW)
oscillation_buffer = deque(maxlen=OSCILLATION_WINDOW)

gesture_energy = []
repetitive_events = 0
posture_variance = []
total_frames = 0

def dist(a, b):
    return np.linalg.norm(np.array([a.x, a.y]) - np.array([b.x, b.y]))

# ---------------- VIDEO LOOP ----------------
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.resize(frame, FRAME_SIZE)
    total_frames += 1

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if not results.pose_landmarks:
        continue

    lm = results.pose_landmarks.landmark
    lw, rw = lm[LEFT_WRIST], lm[RIGHT_WRIST]
    ls, rs = lm[LEFT_SHOULDER], lm[RIGHT_SHOULDER]
    nose = lm[NOSE]

    # ---------------- MOTION ----------------
    motion = 0
    if prev_left and prev_right:
        dl = dist(lw, prev_left)
        dr = dist(rw, prev_right)
        motion = (dl + dr) / 2

    motion_buffer.append(motion)
    smooth_motion = np.mean(motion_buffer)
    gesture_energy.append(smooth_motion)

    # ---------------- REPETITION (oscillation-based) ----------------
    oscillation_buffer.append(smooth_motion)
    if len(oscillation_buffer) == OSCILLATION_WINDOW:
        variance = np.var(oscillation_buffer)
        if variance < OSC_THRESHOLD and smooth_motion > 0.01:
            repetitive_events += 1

    prev_left = lw
    prev_right = rw

    # ---------------- POSTURE ----------------
    shoulder_diff = abs(ls.y - rs.y)
    head_offset = abs(nose.x - (ls.x + rs.x) / 2)
    posture_variance.append(shoulder_diff + head_offset)

    # ---------------- VISUALS ----------------
    mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    cv2.putText(frame, "Gesture & Motor Analysis",
                (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Gesture Motion Analyzer", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ---------------- METRICS ----------------
avg_motion = np.mean(gesture_energy) if gesture_energy else 0
posture_score = max(0, 1 - np.mean(posture_variance)) if posture_variance else 0
repetition_ratio = repetitive_events / total_frames if total_frames else 0

# ---------------- FINAL SCORE ----------------
gesture_score = (
    max(0, (1 - avg_motion * 8)) * 35 +        # calm rewarded
    posture_score * 35 +                       # stable posture
    max(0, (1 - repetition_ratio * 4)) * 30    # repetition penalized
)

gesture_score = int(np.clip(gesture_score, 0, 100))

if gesture_score >= 65:
    motor_risk = "LOW"
elif gesture_score >= 40:
    motor_risk = "MODERATE"
else:
    motor_risk = "HIGH"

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
            "Gesture_Score",
            "Repetition_Ratio",
            "Motor_Risk_Level",
            "Total_Frames"
        ])

    writer.writerow([
        timestamp,
        CHILD_ID,
        KNOWN_LABEL,
        gesture_score,
        round(repetition_ratio, 3),
        motor_risk,
        total_frames
    ])

# ---------------- SUMMARY ----------------
print("\n===== GESTURE & MOTOR SESSION SUMMARY =====")
print("Gesture Score:", gesture_score, "/100")
print("Repetition Ratio:", round(repetition_ratio, 3))
print("Motor Risk Level:", motor_risk)
print("Total Frames:", total_frames)
print("Session saved to", SESSION_FILE)
