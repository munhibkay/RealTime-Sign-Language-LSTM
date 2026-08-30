import os
import cv2
import numpy as np
import mediapipe as mp

# =========================================================
# CONFIG
# =========================================================

DATA_PATH = os.path.join("data", "raw")

actions = np.array([
    "yes",
    "stop",
    "peace",
    "up",
    "ok"
])

target_sequences = 30
sequence_length = 30

# =========================================================
# MEDIAPIPE SETUP
# =========================================================

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# =========================================================
# EXTRACT KEYPOINTS
# =========================================================

def extract_keypoints(results):

    # -------------------------
    # LEFT HAND
    # -------------------------
    left_hand = np.array(
        [[res.x, res.y, res.z]
         for res in results.left_hand_landmarks.landmark]
    ).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)

    # -------------------------
    # RIGHT HAND
    # -------------------------
    right_hand = np.array(
        [[res.x, res.y, res.z]
         for res in results.right_hand_landmarks.landmark]
    ).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)

    # -------------------------
    # POSE LANDMARKS
    # Only upper-body landmarks
    # for sign-language motion
    # -------------------------

    pose_indices = [11, 12, 13, 14, 15, 16]

    if results.pose_landmarks:
        pose = np.array([
            [
                results.pose_landmarks.landmark[i].x,
                results.pose_landmarks.landmark[i].y,
                results.pose_landmarks.landmark[i].z
            ]
            for i in pose_indices
        ]).flatten()
    else:
        pose = np.zeros(len(pose_indices) * 3)

    # TOTAL FEATURES:
    # Pose      = 18
    # Left hand = 63
    # Right     = 63
    # ----------------
    # Total     = 144

    return np.concatenate([pose, left_hand, right_hand])

# =========================================================
# FIND NEXT AVAILABLE SEQUENCE
# =========================================================

def get_start_sequence(action_path):

    os.makedirs(action_path, exist_ok=True)

    for seq in range(target_sequences):

        seq_path = os.path.join(action_path, str(seq))

        if not os.path.exists(seq_path):
            return seq

        frames = [
            f for f in os.listdir(seq_path)
            if f.endswith(".npy")
        ]

        if len(frames) < sequence_length:
            return seq

    return target_sequences

# =========================================================
# START CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# =========================================================
# HOLISTIC MODEL
# =========================================================

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    for action in actions:

        action_path = os.path.join(DATA_PATH, action)

        start_sequence = get_start_sequence(action_path)

        if start_sequence >= target_sequences:
            print(f"Skipping '{action}' because it already has {target_sequences} complete sequences.")
            continue

        print(f"\nRecording '{action}' from sequence {start_sequence} to {target_sequences - 1}")

        # =================================================
        # RECORD EACH SEQUENCE
        # =================================================

        for sequence in range(start_sequence, target_sequences):

            sequence_path = os.path.join(action_path, str(sequence))
            os.makedirs(sequence_path, exist_ok=True)

            # ---------------------------------------------
            # DELETE OLD/INCOMPLETE FRAMES
            # ---------------------------------------------

            for old_file in os.listdir(sequence_path):
                if old_file.endswith(".npy"):
                    os.remove(os.path.join(sequence_path, old_file))

            # =================================================
            # COUNTDOWN
            # =================================================

            for countdown in range(3, 0, -1):

                ret, frame = cap.read()

                if not ret:
                    print("Error: Could not read frame.")
                    break

                display = frame.copy()

                cv2.rectangle(display, (0, 0), (900, 120), (0, 0, 0), -1)

                cv2.putText(
                    display,
                    f"GET READY: {action}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    display,
                    f"Sequence: {sequence}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    display,
                    f"Starting in {countdown}",
                    (450, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3,
                    cv2.LINE_AA
                )

                cv2.imshow("Data Collection", display)

                key = cv2.waitKey(1000) & 0xFF

                if key == ord("q"):
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()

            # =================================================
            # COLLECT FRAMES
            # =================================================

            for frame_num in range(sequence_length):

                ret, frame = cap.read()

                if not ret:
                    print("Error: Could not read frame.")
                    break

                # ---------------------------------------------
                # PROCESS IMAGE
                # ---------------------------------------------

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                results = holistic.process(image)

                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                # =================================================
                # DRAW LEFT HAND
                # =================================================

                if results.left_hand_landmarks:

                    mp_drawing.draw_landmarks(
                        image,
                        results.left_hand_landmarks,
                        mp_holistic.HAND_CONNECTIONS
                    )

                # =================================================
                # DRAW RIGHT HAND
                # =================================================

                if results.right_hand_landmarks:

                    mp_drawing.draw_landmarks(
                        image,
                        results.right_hand_landmarks,
                        mp_holistic.HAND_CONNECTIONS
                    )

                # =================================================
                # DRAW POSE
                # =================================================

                if results.pose_landmarks:

                    mp_drawing.draw_landmarks(
                        image,
                        results.pose_landmarks,
                        mp_holistic.POSE_CONNECTIONS
                    )

                # =================================================
                # DISPLAY INFO
                # =================================================

                cv2.rectangle(image, (0, 0), (900, 120), (0, 0, 0), -1)

                cv2.putText(
                    image,
                    f"Collecting: {action}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    image,
                    f"Sequence: {sequence}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    image,
                    f"Frame: {frame_num + 1}/{sequence_length}",
                    (300, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                # =================================================
                # SAVE KEYPOINTS
                # =================================================

                keypoints = extract_keypoints(results)

                npy_path = os.path.join(
                    sequence_path,
                    f"{frame_num}.npy"
                )

                np.save(npy_path, keypoints)

                # =================================================
                # SHOW WINDOW
                # =================================================

                cv2.imshow("Data Collection", image)

                key = cv2.waitKey(100) & 0xFF

                if key == ord("q"):
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()

# =========================================================
# CLEANUP
# =========================================================

cap.release()
cv2.destroyAllWindows()