import os
import numpy as np

DATA_PATH = os.path.join("data", "raw")

actions = [
    "yes",
    "stop",
    "peace",
    "up",
    "ok"
]

sequence_length = 30

# NEW FEATURE LENGTH
feature_length = 144

all_good = True

print("\n========== DATASET CHECK ==========\n")

for action in actions:

    action_path = os.path.join(DATA_PATH, action)

    print(f"Checking: {action}")

    if not os.path.exists(action_path):
        print(f"Missing folder: {action_path}")
        all_good = False
        continue

    sequences = sorted([
        seq for seq in os.listdir(action_path)
        if os.path.isdir(os.path.join(action_path, seq))
    ])

    print(f"Sequences found: {len(sequences)}")

    for seq in sequences:

        seq_path = os.path.join(action_path, seq)

        frames = sorted([
            f for f in os.listdir(seq_path)
            if f.endswith(".npy")
        ])

        # CHECK FRAME COUNT
        if len(frames) != sequence_length:

            print(
                f"Problem: {action}/{seq} "
                f"has {len(frames)} frames"
            )

            all_good = False

        # CHECK FEATURE SHAPE
        for frame in frames:

            frame_path = os.path.join(seq_path, frame)

            arr = np.load(frame_path)

            if arr.shape != (feature_length,):

                print(
                    f"Bad shape: "
                    f"{action}/{seq}/{frame} -> {arr.shape}"
                )

                all_good = False

            # CHECK FOR NaNs
            if np.isnan(arr).any():

                print(
                    f"NaN values found in: "
                    f"{action}/{seq}/{frame}"
                )

                all_good = False

    print()

print("===================================")

if all_good:
    print("\nDataset looks GOOD.")
else:
    print("\nDataset has problems.")