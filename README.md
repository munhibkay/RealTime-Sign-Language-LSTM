# AI Sign Language Detector

Real-Time AI-Based Sign Language Recognition System using MediaPipe Holistic and LSTM Deep Learning.

---

## 📌 Project Overview

AI Sign Language Detector is a real-time gesture recognition system that detects and classifies sign language gestures using computer vision and deep learning techniques.

The system uses:

- MediaPipe Holistic for landmark extraction
- LSTM neural networks for sequence learning
- OpenCV for webcam processing
- TensorFlow/Keras for deep learning

The project recognizes sign gestures in real time through a standard webcam without requiring specialized hardware.

---

## 🚀 Features

- Real-time webcam-based sign recognition
- MediaPipe hand and pose landmark extraction
- LSTM sequence-based gesture classification
- Temporal smoothing for stable predictions
- Confidence threshold filtering
- Lightweight and fast real-time inference
- Simple and clean user interface

---

## 🧠 Signs Supported

The current system recognizes the following signs:

- Yes
- Stop
- Peace
- Up
- OK

---

## 🏗️ Technologies Used

| Technology         | Purpose              |
| ------------------ | -------------------- |
| Python             | Core programming     |
| OpenCV             | Webcam processing    |
| MediaPipe Holistic | Landmark extraction  |
| TensorFlow / Keras | Deep learning        |
| LSTM               | Sequence learning    |
| NumPy              | Numerical processing |

---

## 📂 Project Structure

```bash
sign-language-project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── sign_language_model.keras
│
├── reports/
│   └── confusion_matrix.png
│
├── src/
│   ├── collect_data.py
│   ├── train_model.py
│   ├── live_predict.py
│   ├── check_data.py
│   └── test_camera.py
│
├── requirements.txt
└── README.md
```

---

## ⚙️ How It Works

1. Webcam captures real-time frames
2. MediaPipe extracts hand and pose landmarks
3. Landmarks are converted into numerical feature vectors
4. 30-frame sequences are created
5. LSTM analyzes temporal motion patterns
6. Predicted sign is displayed in real time

---

## 📊 Model Details

### Input Shape

```python
(30, 144)
```

- 30 frames per sequence
- 144 features per frame

### Feature Breakdown

- Pose landmarks → 18 features
- Left hand landmarks → 63 features
- Right hand landmarks → 63 features

Total:

```python
18 + 63 + 63 = 144
```

---

## 🧠 Model Architecture

```text
Input
→ LSTM
→ Dropout
→ LSTM
→ Dense
→ Softmax Output
```

LSTM was used because sign language depends on temporal motion patterns across multiple frames.

---

## 📈 Results

- Validation Accuracy: ~97–100%
- Real-time prediction achieved
- Stable recognition with temporal smoothing
- Strong class separation in confusion matrix

---

## ⚠️ Challenges Faced

- Similar gesture confusion
- Prediction flickering
- Lighting sensitivity
- Small dataset limitations

### Solutions Implemented

- Landmark normalization
- Temporal smoothing
- Confidence threshold filtering
- Data augmentation
- Buffer stabilization

---

## 🔮 Future Improvements

- Larger sign vocabulary
- Sentence-level recognition
- Mobile application deployment
- Voice output integration
- Transformer-based architectures

---

## 📚 Research Inspiration

This project was inspired by the research paper:

**“MediaPipe-LSTM Enhanced Framework for Real-Time Dynamic Sign Language Recognition in Inclusive Communication Systems”**

Research Link:
https://www.researchgate.net/publication/393918618_MediaPipe-LSTM-Enhanced_Framework_for_Real-Time_Dynamic_Sign_Language_Recognition_in_Inclusive_Communication_Systems

---

## ▶️ Running the Project

### Install Requirements

```bash
pip install -r requirements.txt
```

### Train the Model

```bash
python src/train_model.py
```

### Run Real-Time Prediction

```bash
python src/live_predict.py
```

---

## 👨‍💻 Contributors
* **Muhammad Munhib Kashif** - API Modernization, Environment Setup, & Testing
* **Muhammad Abdullah** - Core LSTM Architecture & Initial Data Collection
---
