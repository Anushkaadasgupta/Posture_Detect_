import cv2
import math as m
import mediapipe as mp
import joblib
import numpy as np

# ── Load model + scaler + encoder ────────────────────────────────────────────
model   = joblib.load("posture_rf_model.pkl")
scaler  = joblib.load("posture_rf_model_scaler.pkl")
encoder = joblib.load("posture_rf_model_encoder.pkl")

print("Label classes:", encoder.classes_)
print("Press Q to quit\n")

mp_pose    = mp.solutions.pose
pose       = mp_pose.Pose()
cap        = cv2.VideoCapture(0, cv2.CAP_DSHOW)
font       = cv2.FONT_HERSHEY_SIMPLEX

def findDistance(x1, y1, x2, y2):
    return m.sqrt((x2-x1)**2 + (y2-y1)**2)

def findAngle(x1, y1, x2, y2):
    theta = m.acos((y2-y1) / (m.sqrt((x2-x1)**2 + (y2-y1)**2) + 1e-6))
    return int(theta * 180 / m.pi)

def compute_features(lm):
    l_shldr = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
    r_shldr = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    l_ear   = lm[mp_pose.PoseLandmark.LEFT_EAR]
    l_hip   = lm[mp_pose.PoseLandmark.LEFT_HIP]

    shoulder_offset = findDistance(l_shldr.x, l_shldr.y, r_shldr.x, r_shldr.y)
    neck_angle      = findAngle(l_shldr.x, l_shldr.y, l_ear.x, l_ear.y)
    torso_angle     = findAngle(l_hip.x, l_hip.y, l_shldr.x, l_shldr.y)
    ear_shoulder_y  = l_ear.y - l_shldr.y
    hip_shoulder_y  = l_hip.y - l_shldr.y

    return [neck_angle, torso_angle, shoulder_offset, ear_shoulder_y, hip_shoulder_y]

frame_count = 0

while True:
    success, image = cap.read()
    if not success:
        break

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results   = pose.process(image_rgb)

    if results.pose_landmarks:
        lm       = results.pose_landmarks.landmark
        features = compute_features(lm)

        # Scale
        scaled   = scaler.transform([features])[0]

        # Raw prediction (integer)
        pred_int = int(model.predict([scaled])[0])

        # Probabilities for each class
        proba    = model.predict_proba([scaled])[0]

        # Decode label
        pred_label = encoder.inverse_transform([pred_int])[0]

        # Print every 15 frames so terminal is readable
        frame_count += 1
        if frame_count % 15 == 0:
            print(f"Raw features : neck={features[0]:>4}  torso={features[1]:>4}  offset={features[2]:.3f}  ear_y={features[3]:.3f}  hip_y={features[4]:.3f}")
            print(f"Scaled       : {[round(x,2) for x in scaled]}")
            print(f"Pred integer : {pred_int}")
            print(f"Pred label   : {pred_label}")
            for cls, prob in zip(encoder.classes_, proba):
                bar = "█" * int(prob * 20)
                print(f"  {cls:<6} prob: {prob:.2f}  {bar}")
            print("-" * 60)

        # Show on screen
        color = (0, 255, 0) if pred_label == "good" else (0, 0, 255)
        cv2.putText(image, f"Pred: {pred_label}  (raw={pred_int})", (20, 40),  font, 0.8, color, 2)
        cv2.putText(image, f"neck={features[0]}  torso={features[1]}",  (20, 75),  font, 0.6, color, 2)
        cv2.putText(image, f"bad%={proba[0]:.2f}  good%={proba[1]:.2f}", (20, 105), font, 0.6, color, 2)

        mp.solutions.drawing_utils.draw_landmarks(
            image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.imshow("Diagnostic", image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()