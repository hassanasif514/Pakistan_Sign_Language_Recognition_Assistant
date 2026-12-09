"""Quick live check of a trained model on the webcam (throwaway, not the app).

Shows the top 3 letters and their confidence for the detected hand.
No smoothing, no logging: that's what app.py (Task 5) is for.

Run from anywhere:  python tools/live_check.py [--model models/mlp.joblib] [--any-hand] [--camera 0]
Keys: q = quit
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # camera_pipeline uses paths relative to the repo root
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import joblib  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mediapipe.tasks import python  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

import camera_pipeline as cp  # noqa: E402
import config  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/mlp.joblib")
    parser.add_argument("--any-hand", action="store_true", help="accept Left as well as Right")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    model = joblib.load(args.model)
    print(f"loaded {args.model}: {len(model.classes_)} letters")

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=cp.MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=cp.MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=cp.MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=cp.MIN_TRACKING_CONFIDENCE,
    )
    hands = ("Right", "Left") if args.any_hand else ("Right",)

    with vision.HandLandmarker.create_from_options(options) as detector:
        camera = cv2.VideoCapture(args.camera)
        if not camera.isOpened():
            sys.exit("could not open webcam (try --camera 1)")
        print("camera started. press q to quit.")

        last_timestamp, last_time = 0, time.time()
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            last_timestamp = max(int(time.monotonic() * 1000), last_timestamp + 1)
            result = detector.detect_for_video(image, last_timestamp)

            lines, color = [f"no {'/'.join(hands).lower()} hand detected"], (0, 0, 255)
            for i, handedness in enumerate(result.handedness):
                if not handedness or handedness[0].category_name not in hands:
                    continue
                landmarks = result.hand_landmarks[i]
                cp.draw_hand(frame, landmarks)
                features = cp.extract_features(landmarks, width, height)
                if features is None:
                    lines = ["invalid landmarks"]
                    break
                proba = model.predict_proba(pd.DataFrame(features, columns=cp.feature_columns))[0]
                top = np.argsort(proba)[::-1][:3]
                lines = [f"{handedness[0].category_name} hand"] + [
                    f"{config.ROMAN.get(model.classes_[k], '?'):>10}  {proba[k]:.2f}" for k in top]
                color = (0, 255, 0)
                break

            now = time.time()
            fps, last_time = 1 / max(now - last_time, 1e-6), now
            lines.append(f"{fps:.0f} fps")
            for row, text in enumerate(lines):
                scale = 1.0 if row == 1 else 0.7
                cv2.putText(frame, text, (20, 40 + 35 * row), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)

            cv2.imshow("live check (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
