import cv2
import mediapipe as mp
import numpy as np
from collections import deque

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture("20260112_134302.mp4")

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

# Smooth engagement over last N frames
ENGAGEMENT_BUFFER = deque(maxlen=30)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    # Default: face not detected
    engagement = 10
    status = "Disengaged (Face Lost)"

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark

        # -------- ATTENTION SCORE --------
        nose = lm[NOSE]
        eye_center_x = (lm[LEFT_EYE].x + lm[RIGHT_EYE].x) / 2

        attention_score = 1.0  # fully attentive

        if nose.x < eye_center_x - 0.02 or nose.x > eye_center_x + 0.02:
            attention_score = 0.5

        if lm[CHIN].y - nose.y < 0.08:
            attention_score = 0.2

        # -------- EXPRESSION SCORE --------
        mouth_open = dist(lm[TOP_LIP], lm[BOTTOM_LIP])
        mouth_width = dist(lm[LEFT_MOUTH], lm[RIGHT_MOUTH])

        expression_score = 0.6  # neutral baseline

        if mouth_open > 0.04:
            expression_score = 0.8
        elif mouth_width > 0.08:
            expression_score = 0.9

        # -------- FINAL ENGAGEMENT --------
        engagement = int((attention_score * 0.6 + expression_score * 0.4) * 100)
        status = f"Engagement: {engagement}%"

        ENGAGEMENT_BUFFER.append(engagement)

    else:
        # Face lost → disengagement
        ENGAGEMENT_BUFFER.append(10)

    # -------- SMOOTHED SCORE --------
    if ENGAGEMENT_BUFFER:
        smooth_score = int(sum(ENGAGEMENT_BUFFER) / len(ENGAGEMENT_BUFFER))
    else:
        smooth_score = 0

    # -------- DISPLAY --------
    cv2.putText(frame, status, (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.putText(frame, f"Smoothed: {smooth_score}%",
                (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    cv2.imshow("Engagement Score", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
