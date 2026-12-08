
import cv2
import time
import numpy as np
import pandas as pd

from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# paths
MODEL_PATH = "hand_landmarker.task"
FEATURES_FILE = "processed_dataset/features.csv"

# confidence thresholds
MIN_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# load the exact feature order used during training
feature_columns = [
    col for col in pd.read_csv(FEATURES_FILE, nrows=0).columns
    if col != "label"
]

# same joint combinations used during training
finger_joints = {
    "thumb": [(0, 1, 2), (1, 2, 3), (2, 3, 4)],
    "index": [(0, 5, 6), (5, 6, 7), (6, 7, 8)],
    "middle": [(0, 9, 10), (9, 10, 11), (10, 11, 12)],
    "ring": [(0, 13, 14), (13, 14, 15), (14, 15, 16)],
    "pinky": [(0, 17, 18), (17, 18, 19), (18, 19, 20)]
}

# hand skeleton connections
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def normalize_landmarks(points):
    # move wrist to origin
    points = points - points[0]

    # scale using wrist-to-middle-mcp distance
    scale = np.linalg.norm(points[9])

    if scale < 1e-6:
        return None

    return points / scale


def calculate_angle(a, b, c):
    # calculate angle at landmark b
    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator < 1e-6:
        return None

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def extract_features(landmarks, image_width, image_height):
    # convert normalized landmarks to pixel coordinates
    points = np.array([
        [landmark.x * image_width, landmark.y * image_height]
        for landmark in landmarks
    ], dtype=np.float64)

    if points.shape != (21, 2):
        return None

    if not np.isfinite(points).all():
        return None

    # apply the same normalization used during training
    points = normalize_landmarks(points)

    if points is None:
        return None

    feature_values = {}

    # extract 42 normalized coordinate features
    for i in range(21):
        feature_values[f"point_{i}_x"] = points[i][0]
        feature_values[f"point_{i}_y"] = points[i][1]

    # calculate the 15 joint angles
    for finger, joints in finger_joints.items():
        for i, (a, b, c) in enumerate(joints, start=1):
            angle = calculate_angle(
                points[a],
                points[b],
                points[c]
            )

            if angle is None:
                return None

            feature_values[f"{finger}_angle_{i}"] = angle

    # verify that the feature names match the training dataset
    if set(feature_values.keys()) != set(feature_columns):
        raise ValueError("feature names do not match features.csv")

    # arrange features in the exact training column order
    feature_vector = np.array(
        [feature_values[col] for col in feature_columns],
        dtype=np.float32
    ).reshape(1, -1)

    return feature_vector


def draw_hand(frame, landmarks):
    height, width = frame.shape[:2]

    # draw landmark connections
    for start, end in connections:
        x1 = int(landmarks[start].x * width)
        y1 = int(landmarks[start].y * height)

        x2 = int(landmarks[end].x * width)
        y2 = int(landmarks[end].y * height)

        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # draw landmarks
    for landmark in landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)

        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


def main():
    # configure mediapipe
    base_options = python.BaseOptions(
        model_asset_path=MODEL_PATH
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE
    )

    # start hand detector
    with vision.HandLandmarker.create_from_options(options) as detector:

        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            print("could not open webcam")
            return

        print("camera started. press q to quit.")

        frame_count = 0
        last_timestamp = 0

        while True:
            success, frame = camera.read()

            if not success:
                break

            height, width = frame.shape[:2]

            # convert frame to rgb
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # use increasing timestamps for video processing
            timestamp = max(
                int(time.monotonic() * 1000),
                last_timestamp + 1
            )

            last_timestamp = timestamp

            result = detector.detect_for_video(
                mp_image,
                timestamp
            )

            feature_vector = None
            status = "no right hand detected"

            # inspect detected hands
            for i, handedness in enumerate(result.handedness):

                if not handedness:
                    continue

                hand_type = handedness[0].category_name

                # use only the right hand
                if hand_type != "Right":
                    continue

                landmarks = result.hand_landmarks[i]

                draw_hand(frame, landmarks)

                feature_vector = extract_features(
                    landmarks,
                    width,
                    height
                )

                if feature_vector is not None:
                    status = "valid hand detected"
                else:
                    status = "invalid landmarks"

                break

            # display detection status
            color = (
                (0, 255, 0)
                if feature_vector is not None
                else (0, 0, 255)
            )

            cv2.putText(
                frame,
                status,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            # feature vector is ready for model input
            if feature_vector is not None:
                frame_count += 1

                if frame_count == 1:
                    print("feature vector shape:", feature_vector.shape)
                    print("number of features:", len(feature_columns))

                # example:
                # prediction = model.predict(feature_vector)

            cv2.imshow("PSL alphabet recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
