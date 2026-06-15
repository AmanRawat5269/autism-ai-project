import cv2
import mediapipe as mp
import numpy as np
import csv
import os
from datetime import datetime
from collections import deque

# ---------------- CONFIG ----------------
VIDEO_SOURCE = "../ASD_true.mp4"   # 0 for webcam
SESSION_FILE = "gesture_session_data.csv"
CHILD_ID = "child_02"
KNOWN_LABEL = "Unknown"

SMOOTH_WINDOW = 15
REPETITIVE_THRESHOLD = 0.012   # small repeated motion
MIN_ACTIVITY_THRESHOLD = 0.005 # very low movement (calm child)
# ---------------------------------------

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(VIDEO_SOURCE)

# Prevent zoom
cv2.namedWindow("Gesture & Motor Analysis", cv2.WINDOW_NORMAL)

# Pose landmarks
LEFT_WRIST = mp_pose.PoseLandmark.LEFT_WRIST
RIGHT_WRIST = mp_pose.PoseLandmark.RIGHT_WRIST
LEFT_SHOULDER = mp_pose.PoseLandmark.LEFT_SHOULDER
RIGHT_SHOULDER = mp_pose.PoseLandmark.RIGHT_SHOULDER
NOSE = mp_pose.PoseLandmark.NOSE

prev_left, prev_right = None, None
motion_buffer = deque(maxlen=SMOOTH_WINDOW)

gesture_energy = []
repetitive_frames = 0
posture_variance = []
total_frames = 0

def dist(a, b):
    return np.linalg.norm(np.array([a.x, a.y]) - np.array([b.x, b.y]))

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

    lw, rw = lm[LEFT_WRIST], lm[RIGHT_WRIST]
    ls, rs = lm[LEFT_SHOULDER], lm[RIGHT_SHOULDER]
    nose = lm[NOSE]

    # ---------- MOTION ----------
    motion = 0
    if prev_left and prev_right:
        motion = (dist(lw, prev_left) + dist(rw, prev_right)) / 2

    motion_buffer.append(motion)
    smooth_motion = np.mean(motion_buffer)
    gesture_energy.append(smooth_motion)

    if smooth_motion < REPETITIVE_THRESHOLD:
        repetitive_frames += 1

    prev_left, prev_right = lw, rw

    # ---------- POSTURE ----------
    shoulder_diff = abs(ls.y - rs.y)
    head_offset = abs(nose.x - (ls.x + rs.x) / 2)
    posture_variance.append(shoulder_diff + head_offset)

    # ---------- VISUAL ----------
    mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.putText(
        frame,
        "Gesture & Motor Analysis",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2
    )

    cv2.imshow("Gesture & Motor Analysis", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ---------------- METRICS ----------------
avg_motion = np.mean(gesture_energy) if gesture_energy else 0
posture_score = max(0, 1 - np.mean(posture_variance)) if posture_variance else 0
repetition_ratio = repetitive_frames / total_frames if total_frames else 0

# ---------------- SMART SCORING ----------------
gesture_score = 0

# Healthy activity range
if avg_motion > MIN_ACTIVITY_THRESHOLD:
    gesture_score += min(avg_motion * 350, 40)
else:
    gesture_score += 25  # calm child ≠ bad

gesture_score += posture_score * 30
gesture_score += max(0, (1 - repetition_ratio) * 30)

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
