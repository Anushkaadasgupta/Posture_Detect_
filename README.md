# 🧍 Posture Recognition using OpenCV & MediaPipe

A **real-time posture detection system** that uses computer vision and machine learning to classify sitting posture as **Good** or **Bad** using only a webcam.

---

## 📌 Overview

Poor posture during long hours of computer use can lead to serious health issues such as neck strain, back pain, and spinal disorders. This project provides a **non-intrusive, low-cost solution** to monitor posture in real time without requiring any additional hardware.

The system uses:

* 📷 Webcam input
* 🧠 Machine Learning (Random Forest)
* 🦴 Pose estimation (MediaPipe)

It continuously analyzes posture and can trigger alerts when bad posture is sustained.

---

## 🚀 Key Features

* ✅ Real-time posture detection using webcam
* ✅ No external hardware required
* ✅ Uses **5 biomechanical features** for classification
* ✅ High accuracy (~97–100%)
* ✅ Confidence-based prediction filtering
* ✅ Temporal smoothing (reduces flickering predictions)
* ✅ Scalable and lightweight (runs on CPU)

---

## 🧠 How It Works

### 1. Pose Detection

* Uses **MediaPipe Pose** to extract 33 body landmarks from each frame

### 2. Feature Engineering

From landmarks, 5 important features are computed:

* Neck angle
* Torso angle
* Shoulder offset
* Ear-to-shoulder vertical ratio
* Hip-to-shoulder vertical ratio

These features are:
✔ Scale-invariant
✔ Robust to camera distance

---

### 3. Machine Learning Model

* Model: **Random Forest Classifier**
* Trained on labeled posture dataset (~541 samples)
* Handles:

  * Noise
  * Small datasets
  * Feature-based classification efficiently

---

### 4. Real-Time Prediction Pipeline

1. Capture frame from webcam
2. Extract landmarks
3. Compute features
4. Scale features
5. Predict posture
6. Apply:

   * Confidence threshold
   * Majority voting (stability)
7. Trigger alert if bad posture persists

---

## 📊 Performance

* 🎯 Test Accuracy: **100%**
* 📈 Cross-validation: **~99.5% ± 0.5%**
* ❌ Zero misclassification on test set

The most important features:

* Neck angle
* Torso angle

---

## 🛠️ Tech Stack

* Python
* OpenCV
* MediaPipe
* Scikit-learn
* NumPy
* Pandas

---

## 📂 Project Structure

```id="p0q1w2"
AD_Posture_Detect/
│
├── app.py                  # Real-time posture detection
├── train_model.py         # Model training
├── extract_from_images.py # Feature extraction
├── clean_csv.py           # Data preprocessing
├── dataset_check.py       # Dataset validation
├── diagnose.py            # Testing/debugging
│
├── data/                  # Dataset (good/bad posture)
├── model/                 # Saved model files
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```id="i1"
git clone https://github.com/Anushkaadasgupta/Posture_Detect_.git
cd Posture_Detect_
```

```id="i2"
python -m venv venv
venv\Scripts\activate
```

```id="i3"
pip install -r requirements.txt
```

---

## ▶️ Usage

### Train Model

```id="u1"
python train_model.py
```

### Run Real-Time Detection

```id="u2"
python app.py
```

---

## ⚠️ Limitations

* Works for **single user only**
* Requires **upper body visibility**
* Focused only on **sitting posture**
* Sensitive to poor lighting or occlusion

---

## 🔮 Future Improvements

* Multi-class posture detection (slouch, forward head, etc.)
* Mobile deployment (TensorFlow Lite / ONNX)
* Audio/visual alert system
* Use both left and right body landmarks
* Larger and more diverse dataset
* Deep learning comparison (CNN models)

---

## 🎯 Conclusion

This project demonstrates that **accurate posture detection can be achieved without deep learning**, using well-designed geometric features and a Random Forest model.

It is:

* Lightweight
* Cost-effective
* Practical for everyday use

---

## 👩‍💻 Author

**Anushka Dasgupta**

---

## ⭐ References

* MediaPipe Pose (Google)
* Random Forest – Leo Breiman
* Scikit-learn Documentation
* OpenCV Library

---
