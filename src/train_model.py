import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import (
    TensorBoard,
    EarlyStopping,
    ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam

import matplotlib.pyplot as plt
import seaborn as sns

# =========================================================
# CREATE REQUIRED FOLDERS
# =========================================================

os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# =========================================================
# CONFIG
# =========================================================

DATA_PATH = os.path.join("data", "raw")

MODEL_PATH = os.path.join(
    "models",
    "sign_language_model.keras"
)

LOG_DIR = os.path.join("logs")

REPORTS_DIR = os.path.join("reports")

actions = np.array([
    "yes",
    "stop",
    "peace",
    "up",
    "ok"
])

sequence_length = 30

feature_length = 144

# =========================================================
# NORMALIZATION
# =========================================================

def normalize_sequence(sequence):

    normalized = sequence.copy().astype(np.float32)

    for frame_idx in range(len(normalized)):

        frame = normalized[frame_idx]

        # LEFT HAND STARTS AT 18
        # RIGHT HAND STARTS AT 81

        for hand_offset in [18, 81]:

            wrist = frame[
                hand_offset:
                hand_offset + 3
            ].copy()

            # Skip missing hands
            if np.all(wrist == 0):
                continue

            # ---------------------------------------------
            # Re-center around wrist
            # ---------------------------------------------

            for lm in range(21):

                start = hand_offset + lm * 3

                frame[start:start + 3] -= wrist

            # ---------------------------------------------
            # Scale normalization
            # ---------------------------------------------

            middle_mcp = frame[
                hand_offset + 9 * 3:
                hand_offset + 9 * 3 + 3
            ]

            scale = np.linalg.norm(middle_mcp)

            if scale > 1e-6:

                for lm in range(21):

                    start = hand_offset + lm * 3

                    frame[start:start + 3] /= scale

        normalized[frame_idx] = frame

    return normalized

# =========================================================
# AUGMENTATION
# =========================================================

def augment_sequence(sequence):

    aug = sequence.copy()

    # ---------------------------------------------
    # Temporal jitter
    # ---------------------------------------------

    if np.random.rand() < 0.5:

        drop_idx = np.random.randint(
            1,
            len(aug) - 1
        )

        aug = np.delete(
            aug,
            drop_idx,
            axis=0
        )

        aug = np.insert(
            aug,
            drop_idx,
            aug[drop_idx],
            axis=0
        )

    # ---------------------------------------------
    # Small noise
    # ---------------------------------------------

    noise = np.random.normal(
        0,
        0.01,
        aug.shape
    )

    aug += noise

    return aug

# =========================================================
# LOAD DATA
# =========================================================

label_map = {
    label: num
    for num, label in enumerate(actions)
}

sequences = []
labels = []

print("\n========== LOADING DATASET ==========\n")

for action in actions:

    action_path = os.path.join(
        DATA_PATH,
        action
    )

    sequence_folders = sorted([
        s for s in os.listdir(action_path)
        if os.path.isdir(os.path.join(action_path, s))
    ], key=lambda x: int(x))

    for sequence in sequence_folders:

        window = []

        valid = True

        for frame_num in range(sequence_length):

            npy_path = os.path.join(
                action_path,
                sequence,
                f"{frame_num}.npy"
            )

            if not os.path.exists(npy_path):

                valid = False
                break

            window.append(np.load(npy_path))

        if valid and len(window) == sequence_length:

            sequences.append(window)

            labels.append(label_map[action])

    print(f"{action}: {len(sequence_folders)} sequences loaded")

X_raw = np.array(
    sequences,
    dtype=np.float32
)

y_raw = np.array(labels)

print(f"\nRaw X shape: {X_raw.shape}")
print(f"Raw y shape: {y_raw.shape}")

# =========================================================
# NORMALIZE DATA
# =========================================================

print("\n========== NORMALIZING ==========\n")

X_norm = np.array([
    normalize_sequence(seq)
    for seq in X_raw
])

# =========================================================
# AUGMENT DATA
# =========================================================

print("========== AUGMENTING ==========\n")

AUGMENT_FACTOR = 1

X_aug_list = [X_norm]
y_aug_list = [y_raw]

for _ in range(AUGMENT_FACTOR):

    augmented = np.array([
        augment_sequence(seq)
        for seq in X_norm
    ])

    X_aug_list.append(augmented)

    y_aug_list.append(y_raw)

X_all = np.concatenate(X_aug_list, axis=0)

y_all = np.concatenate(y_aug_list, axis=0)

print(f"Final X shape: {X_all.shape}")
print(f"Final y shape: {y_all.shape}")

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_all,
    y_all,
    test_size=0.2,
    random_state=42,
    stratify=y_all
)

y_train_cat = to_categorical(
    y_train,
    num_classes=len(actions)
)

y_test_cat = to_categorical(
    y_test,
    num_classes=len(actions)
)

print(f"\nTrain samples: {X_train.shape[0]}")
print(f"Test samples : {X_test.shape[0]}")

# =========================================================
# BUILD MODEL
# =========================================================

print("\n========== BUILDING MODEL ==========\n")

model = Sequential([

    LSTM(
        64,
        return_sequences=True,
        input_shape=(sequence_length, feature_length)
    ),

    Dropout(0.2),

    LSTM(64),

    Dropout(0.2),

    Dense(64, activation="relu"),

    Dense(
        len(actions),
        activation="softmax"
    )
])

model.compile(

    optimizer=Adam(
        learning_rate=0.001
    ),

    loss="categorical_crossentropy",

    metrics=["categorical_accuracy"]
)

model.summary()

# =========================================================
# CALLBACKS
# =========================================================

callbacks = [

    TensorBoard(log_dir=LOG_DIR),

    EarlyStopping(
        monitor="val_categorical_accuracy",
        patience=20,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_categorical_accuracy",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )
]

# =========================================================
# TRAIN MODEL
# =========================================================

print("\n========== TRAINING ==========\n")

history = model.fit(

    X_train,
    y_train_cat,

    epochs=100,

    batch_size=16,

    validation_data=(
        X_test,
        y_test_cat
    ),

    callbacks=callbacks,

    verbose=1
)

# =========================================================
# EVALUATION
# =========================================================

print("\n========== EVALUATION ==========\n")

loss, accuracy = model.evaluate(
    X_test,
    y_test_cat,
    verbose=0
)

print(f"Test Loss     : {loss:.4f}")
print(f"Test Accuracy : {accuracy:.4f}")


# =========================================================
# SAVE MODEL EARLY
# =========================================================

print("\nSaving model...")

model.save(MODEL_PATH)

print("\nModel successfully saved at:")
print(MODEL_PATH)
# =========================================================
# PREDICTIONS
# =========================================================

y_pred = np.argmax(
    model.predict(X_test),
    axis=1
)

y_true = y_test

print("\nClassification Report:\n")

print(classification_report(
    y_true,
    y_pred,
    target_names=actions
))

# =========================================================
# CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=actions,
    yticklabels=actions
)

plt.title("Confusion Matrix")

plt.ylabel("True Label")
plt.xlabel("Predicted Label")

plt.tight_layout()

cm_path = os.path.join(
    REPORTS_DIR,
    "confusion_matrix.png"
)

plt.savefig(cm_path)

print(f"\nConfusion matrix saved → {cm_path}")

plt.close()

# =========================================================
# TRAINING CURVES
# =========================================================

fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

# Accuracy
ax1.plot(
    history.history["categorical_accuracy"],
    label="Train"
)

ax1.plot(
    history.history["val_categorical_accuracy"],
    label="Validation"
)

ax1.set_title("Accuracy")
ax1.set_xlabel("Epoch")
ax1.legend()

# Loss
ax2.plot(
    history.history["loss"],
    label="Train"
)

ax2.plot(
    history.history["val_loss"],
    label="Validation"
)

ax2.set_title("Loss")
ax2.set_xlabel("Epoch")
ax2.legend()

plt.tight_layout()

curves_path = os.path.join(
    REPORTS_DIR,
    "training_curves.png"
)

plt.savefig(curves_path)

print(f"Training curves saved → {curves_path}")

plt.close()

# =========================================================
# SAVE MODEL
# =========================================================

print("\nSaving model...")

model.save(MODEL_PATH)

print("\nModel successfully saved at:")
print(MODEL_PATH)

print("\n========== TRAINING COMPLETE ==========")