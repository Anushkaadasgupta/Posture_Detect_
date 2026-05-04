import cv2
import time
import math as m
import mediapipe as mp
import argparse
import os
import joblib
import numpy as np

# =========================
# MediaPipe initialization
# =========================
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# =========================
# Helper functions
# =========================
def findDistance(x1, y1, x2, y2):
    return m.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

def findAngle(x1, y1, x2, y2):
    theta = m.acos((y2 - y1) / (m.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) + 1e-6))
    return int(theta * 180 / m.pi)

def sendWarning():
    print("WARNING: BAD POSTURE DETECTED FOR TOO LONG!")

def compute_features(lm):
    l_shldr = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
    r_shldr = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    l_ear   = lm[mp_pose.PoseLandmark.LEFT_EAR]
    l_hip   = lm[mp_pose.PoseLandmark.LEFT_HIP]

    l_shldr_x, l_shldr_y = l_shldr.x, l_shldr.y
    r_shldr_x, r_shldr_y = r_shldr.x, r_shldr.y
    l_ear_x,   l_ear_y   = l_ear.x,   l_ear.y
    l_hip_x,   l_hip_y   = l_hip.x,   l_hip.y

    shoulder_offset = findDistance(l_shldr_x, l_shldr_y, r_shldr_x, r_shldr_y)
    neck_angle      = findAngle(l_shldr_x, l_shldr_y, l_ear_x, l_ear_y)
    torso_angle     = findAngle(l_hip_x, l_hip_y, l_shldr_x, l_shldr_y)
    ear_shoulder_y  = l_ear_y - l_shldr_y
    hip_shoulder_y  = l_hip_y - l_shldr_y

    # ["neck_angle", "torso_angle", "shoulder_offset", "ear_shoulder_y", "hip_shoulder_y"]
    return [neck_angle, torso_angle, shoulder_offset, ear_shoulder_y, hip_shoulder_y]

# =========================
# Argument parser
# =========================
def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video",                type=int, default=0)
    parser.add_argument("--offset-threshold",     type=int, default=100)
    parser.add_argument("--neck-angle-threshold", type=int, default=25)
    parser.add_argument("--torso-angle-threshold",type=int, default=10)
    parser.add_argument("--time-threshold",       type=int, default=180)
    parser.add_argument("--model",   type=str, default="posture_rf_model.pkl")
    parser.add_argument("--scaler",  type=str, default="posture_rf_model_scaler.pkl")
    parser.add_argument("--encoder", type=str, default="posture_rf_model_encoder.pkl")
    parser.add_argument("--use-heuristic", action="store_true")
    return parser.parse_args()

# =========================
# Main logic
# =========================
def main(video, offset_threshold, neck_angle_threshold, torso_angle_threshold,
         time_threshold, model_path, scaler_path, encoder_path, use_heuristic):

    good_frames = 0
    bad_frames  = 0

    cap = cv2.VideoCapture(video, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("ERROR: Camera not accessible")
        return

    pose  = mp_pose.Pose()
    font  = cv2.FONT_HERSHEY_SIMPLEX
    model   = None
    scaler  = None
    encoder = None

    # ── Load model + scaler + encoder ────────────────────────────────────────
    if not use_heuristic:
        missing = [p for p in [model_path, scaler_path, encoder_path]
                   if not os.path.exists(p)]
        if missing:
            print(f"Missing files: {missing}. Falling back to heuristic mode.")
            use_heuristic = True
        else:
            model   = joblib.load(model_path)
            scaler  = joblib.load(scaler_path)   # ← FIX 1: load scaler
            encoder = joblib.load(encoder_path)  # ← FIX 2: load encoder
            print(f"Loaded model   : {model_path}")
            print(f"Loaded scaler  : {scaler_path}")
            print(f"Loaded encoder : {encoder_path}")
            print(f"Label classes  : {encoder.classes_}")  # shows 'good'/'bad'

    while True:
        success, image = cap.read()
        if not success:
            break

        h, w = image.shape[:2]
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results   = pose.process(image_rgb)

        if results.pose_landmarks:
            lm       = results.pose_landmarks.landmark
            features = compute_features(lm)
            neck_angle, torso_angle = features[0], features[1]

            if model is not None:
                #scale features before predicting
                features_array  = np.array(features).reshape(1, -1)
                features_scaled = scaler.transform(features_array)
                pred_encoded    = model.predict(features_scaled)[0]

                #decode via encoder (handles int 0/1 labels)
                label   = encoder.inverse_transform([pred_encoded])[0]
                posture = "GOOD POSTURE" if label == "good" else "BAD POSTURE"

            else:
                # Heuristic fallback
                if neck_angle < neck_angle_threshold and torso_angle < torso_angle_threshold:
                    posture = "GOOD POSTURE"
                else:
                    posture = "BAD POSTURE"

            if posture == "GOOD POSTURE":
                good_frames += 1
                bad_frames   = 0
                color = (0, 255, 0)
            else:
                bad_frames  += 1
                good_frames  = 0
                color = (0, 0, 255)

            cv2.putText(image, posture,              (30,  40), font, 1,   color, 2)
            cv2.putText(image, f"Neck:  {neck_angle}",  (30,  80), font, 0.7, color, 2)
            cv2.putText(image, f"Torso: {torso_angle}", (30, 110), font, 0.7, color, 2)

            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            if bad_frames > time_threshold:
                sendWarning()

        cv2.imshow("Posture Detection", image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# =========================
# Entry point
# =========================
if __name__ == "__main__":
    args = parse_arguments()
    main(
        args.video,
        args.offset_threshold,
        args.neck_angle_threshold,
        args.torso_angle_threshold,
        args.time_threshold,
        args.model,
        args.scaler,
        args.encoder,
        args.use_heuristic,
    )