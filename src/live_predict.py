import os
import cv2
import numpy as np
import urllib.request
import mediapipe as mp
from tensorflow.keras.models import load_model
from collections import deque

# =========================================================
# CONFIG
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sign_language_model.keras")

actions = np.array(["yes", "stop", "peace", "up", "ok"])
sequence_length = 30
threshold = 0.80

model = load_model(MODEL_PATH)

# =========================================================
# NEW MEDIAPIPE TASKS API SETUP
# =========================================================
BaseOptions = mp.tasks.BaseOptions
HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# The Tasks API requires downloading a standalone model file
MP_MODEL_PATH = os.path.join(BASE_DIR, "models", "holistic_landmarker.task")

if not os.path.exists(MP_MODEL_PATH):
    print("Downloading MediaPipe Holistic model (Required for new API)...")
    url = "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task"
    urllib.request.urlretrieve(url, MP_MODEL_PATH)
    print("Download complete!")

options = HolisticLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MP_MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    min_face_detection_confidence=0.5,
    min_pose_detection_confidence=0.5,
    min_hand_landmarks_confidence=0.5
)

# =========================================================
# CUSTOM DRAWING UTILS (Bypassing deleted mp.solutions)
# =========================================================
def draw_hand_connections(image, landmarks):
    if not landmarks: return
    connections = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), 
                   (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), 
                   (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
    h, w, _ = image.shape
    for conn in connections:
        x1, y1 = int(landmarks[conn[0]].x * w), int(landmarks[conn[0]].y * h)
        x2, y2 = int(landmarks[conn[1]].x * w), int(landmarks[conn[1]].y * h)
        cv2.line(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for lm in landmarks:
        cv2.circle(image, (int(lm.x * w), int(lm.y * h)), 4, (0, 0, 255), -1)

# =========================================================
# EXTRACT KEYPOINTS (Updated for Tasks API)
# =========================================================
def extract_keypoints(results):
    left_hand = np.array([
        [lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks
    ]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)

    right_hand = np.array([
        [lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks
    ]).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)

    pose_indices = [11, 12, 13, 14, 15, 16]
    if results.pose_landmarks:
        pose = np.array([
            [results.pose_landmarks[i].x, results.pose_landmarks[i].y, results.pose_landmarks[i].z] 
            for i in pose_indices
        ]).flatten()
    else:
        pose = np.zeros(len(pose_indices) * 3)

    return np.concatenate([pose, left_hand, right_hand])

# =========================================================
# NORMALIZATION
# =========================================================
def normalize_sequence(sequence):
    normalized = np.array(sequence, dtype=np.float32).copy()
    for frame_idx in range(len(normalized)):
        frame = normalized[frame_idx]
        for hand_offset in [18, 81]:
            wrist = frame[hand_offset:hand_offset + 3].copy()
            if np.all(wrist == 0): continue
            for lm in range(21):
                start = hand_offset + lm * 3
                frame[start:start + 3] -= wrist
            middle_mcp = frame[hand_offset + 9 * 3:hand_offset + 9 * 3 + 3]
            scale = np.linalg.norm(middle_mcp)
            if scale > 1e-6:
                for lm in range(21):
                    start = hand_offset + lm * 3
                    frame[start:start + 3] /= scale
        normalized[frame_idx] = frame
    return normalized

# =========================================================
# PREDICTION VARIABLES
# =========================================================
sequence = []
prediction_history = deque(maxlen=5)
current_output = ""
cooldown_frames = 0
COOLDOWN = 20

# =========================================================
# START CAMERA
# =========================================================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# =========================================================
# HOLISTIC LANDMARKER LOOP
# =========================================================
with HolisticLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image object (Required for new API)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        results = landmarker.detect(mp_image)

        image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        # Draw custom hand connections
        if results.left_hand_landmarks:
            draw_hand_connections(image, results.left_hand_landmarks)
        if results.right_hand_landmarks:
            draw_hand_connections(image, results.right_hand_landmarks)

        hand_detected = (results.left_hand_landmarks or results.right_hand_landmarks)

        if not hand_detected:
            sequence.clear()
            prediction_history.clear()
        else:
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-sequence_length:]

        if cooldown_frames > 0:
            cooldown_frames -= 1

        if len(sequence) == sequence_length:
            seq_normalized = normalize_sequence(sequence)
            input_data = np.expand_dims(seq_normalized, axis=0)

            res = model.predict(input_data, verbose=0)[0]
            predicted_index = np.argmax(res)
            confidence = res[predicted_index]
            predicted_action = actions[predicted_index]

            if confidence > threshold:
                prediction_history.append(predicted_action)
                if len(prediction_history) == 5:
                    most_common = max(set(prediction_history), key=prediction_history.count)
                    if prediction_history.count(most_common) >= 4 and cooldown_frames == 0:
                        current_output = most_common
                        cooldown_frames = COOLDOWN
            else:
                prediction_history.clear()

            # UI Elements
            bar_width = int(confidence * 300)
            cv2.rectangle(image, (20, 110), (20 + bar_width, 140), (0, 255, 0), -1)
            cv2.rectangle(image, (20, 110), (320, 140), (255, 255, 255), 2)
            cv2.putText(image, f"Prediction: {predicted_action}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(image, f"Confidence: {confidence:.2f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        status_color = (0, 255, 0) if hand_detected else (0, 0, 255)
        status_text = "Hand Detected" if hand_detected else "No Hand"
        cv2.putText(image, status_text, (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2, cv2.LINE_AA)

        buffer_pct = int((len(sequence) / sequence_length) * 200)
        cv2.rectangle(image, (20, 210), (20 + buffer_pct, 230), (200, 200, 0), -1)
        cv2.rectangle(image, (20, 210), (220, 230), (255, 255, 255), 1)
        cv2.putText(image, "Sequence Buffer", (230, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.rectangle(image, (0, 410), (900, 480), (0, 0, 0), -1)
        cv2.putText(image, f"Output: {current_output}", (20, 455), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3, cv2.LINE_AA)

        cv2.imshow("Live Sign Language Prediction", image)

        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()