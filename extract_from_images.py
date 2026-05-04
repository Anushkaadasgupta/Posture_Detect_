#IMPORT ALL LIBRARIES
import cv2
import os
import csv
import math as m
import mediapipe as mp

#LOAD DATASET
DATASET_PATH = r"C:\Users\KIIT0001\.cache\kagglehub\datasets\sahasradityathyadi\posture-recognition\versions\1\data"
OUTPUT_CSV   = "posture_data.csv"
IMAGE_EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_MAP    = {"good": "good", "bad": "bad"}

#LOAD MEDIAPIPE POSE
mp_pose = mp.solutions.pose

#DISTANCE FUNCTION
def findDistance(x1, y1, x2, y2):
    return m.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

#ANGLE FUNCTION
def findAngle(x1, y1, x2, y2):
    theta = m.acos((y2 - y1) / (m.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) + 1e-6))
    return int(theta * 180 / m.pi)

#FEATURE EXTRACTION FUNCTION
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

#MAIN FUNCTION
def main():
    rows = [] 
    skipped_no_pose = 0

    pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

    for label_folder, label in LABEL_MAP.items():
        label_path = os.path.join(DATASET_PATH, label_folder)
        if not os.path.exists(label_path):
            print(f"WARNING: folder not found — {label_path}")
            continue

        folder_extracted = 0
        folder_skipped   = 0

        for root, dirs, files in os.walk(label_path):
            image_files = [f for f in files if os.path.splitext(f)[1].lower() in IMAGE_EXTS]

            for img_file in image_files:
                img_path  = os.path.join(root, img_file)
                image     = cv2.imread(img_path)

                if image is None:
                    folder_skipped += 1
                    continue

                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results   = pose.process(image_rgb)

                if not results.pose_landmarks:
                    skipped_no_pose += 1
                    folder_skipped  += 1
                    continue

                features = compute_features(results.pose_landmarks.landmark)
                rows.append(features + [label])
                folder_extracted += 1

            if image_files:
                rel = os.path.relpath(root, DATASET_PATH)
                print(f"  {rel:<35} | extracted: {folder_extracted}")

        print(f"[{label_folder}] done — {folder_extracted} extracted, {folder_skipped} skipped\n")

    pose.close()

    if not rows:
        print("ERROR: No data extracted. Check DATASET_PATH.")
        return

    header = ["neck_angle", "torso_angle", "shoulder_offset",
              "ear_shoulder_y", "hip_shoulder_y", "label"]

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    counts = {}
    for row in rows:
        counts[row[-1]] = counts.get(row[-1], 0) + 1

    print("=" * 50)
    print(f"CSV saved  : {OUTPUT_CSV}")
    print(f"Total rows : {len(rows)}")
    for lbl, n in sorted(counts.items()):
        print(f"  '{lbl}'  : {n} samples")
    print(f"Skipped (no pose): {skipped_no_pose}")
    print("=" * 50)
    print("\nNext step: python train_model.py")

if __name__ == "__main__":
    main()