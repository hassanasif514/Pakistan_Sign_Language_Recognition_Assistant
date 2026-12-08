import csv
import json
import math
from collections import Counter
from pathlib import Path


# change these paths if your dataset is stored somewhere else
DATASET_DIR = Path("datasets/alphabets_dataset")
OUTPUT_FILE = Path("features.csv")

# the original project used a confidence sum greater than 10.2.
# for 21 landmarks, this is an average confidence greater than about 0.486.
MIN_AVERAGE_CONFIDENCE = 0.5

# openpose hand landmark order:
# 0 = wrist
# 1-4 = thumb
# 5-8 = index finger
# 9-12 = middle finger
# 13-16 = ring finger
# 17-20 = pinky


def get_hand_keypoints(json_path):
    """read the best detected right hand from an openpose json file."""
    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    people = data.get("people", [])
    candidates = []

    for person in people:
        values = person.get("hand_right_keypoints_2d", [])

        if len(values) != 63:
            continue

        try:
            values = [float(value) for value in values]
        except (TypeError, ValueError):
            continue

        if not all(math.isfinite(value) for value in values):
            continue

        points = []
        confidences = []

        for i in range(0, 63, 3):
            x, y, confidence = values[i:i + 3]
            points.append((x, y))
            confidences.append(confidence)

        # a zero confidence means that openpose did not detect that landmark
        if any(confidence <= 0 for confidence in confidences):
            continue

        average_confidence = sum(confidences) / len(confidences)
        candidates.append((average_confidence, points))

    if not candidates:
        raise ValueError("no complete right-hand landmarks")

    # if more than one person is detected, use the hand with the highest
    # average landmark confidence
    candidates.sort(key=lambda item: item[0], reverse=True)
    average_confidence, points = candidates[0]

    if average_confidence < MIN_AVERAGE_CONFIDENCE:
        raise ValueError("average confidence is too low")

    return points


def normalize_keypoints(points):
    """move the wrist to the origin and scale the hand to a common size."""
    wrist_x, wrist_y = points[0]
    middle_mcp_x, middle_mcp_y = points[9]

    # use the distance from the wrist to the middle finger base as the scale
    scale = math.hypot(
        middle_mcp_x - wrist_x,
        middle_mcp_y - wrist_y
    )

    if scale == 0:
        raise ValueError("cannot normalize hand with zero scale")

    normalized = []

    for x, y in points:
        normalized.append((
            (x - wrist_x) / scale,
            (y - wrist_y) / scale
        ))

    return normalized


def calculate_angle(point_a, point_b, point_c):
    """calculate the angle at point_b in degrees."""
    ax, ay = point_a
    bx, by = point_b
    cx, cy = point_c

    vector_1 = (ax - bx, ay - by)
    vector_2 = (cx - bx, cy - by)

    length_1 = math.hypot(*vector_1)
    length_2 = math.hypot(*vector_2)

    if length_1 == 0 or length_2 == 0:
        raise ValueError("overlapping landmarks prevent angle calculation")

    dot_product = (
        vector_1[0] * vector_2[0]
        + vector_1[1] * vector_2[1]
    )

    cosine = dot_product / (length_1 * length_2)

    # protect acos from tiny floating-point errors
    cosine = max(-1.0, min(1.0, cosine))

    return math.degrees(math.acos(cosine))


def calculate_finger_angles(points):
    """calculate three joint angles for each finger."""
    # each tuple contains the points used to calculate one joint angle
    finger_angles = {
        "thumb": ((0, 1, 2), (1, 2, 3), (2, 3, 4)),
        "index": ((0, 5, 6), (5, 6, 7), (6, 7, 8)),
        "middle": ((0, 9, 10), (9, 10, 11), (10, 11, 12)),
        "ring": ((0, 13, 14), (13, 14, 15), (14, 15, 16)),
        "pinky": ((0, 17, 18), (17, 18, 19), (18, 19, 20)),
    }

    angles = {}

    for finger, triples in finger_angles.items():
        for angle_number, (a, b, c) in enumerate(triples, start=1):
            angle = calculate_angle(
                points[a],
                points[b],
                points[c]
            )
            angles[f"{finger}_angle_{angle_number}"] = angle

    return angles


def create_feature_row(json_path, label):
    """process one json file and return its features and label."""
    points = get_hand_keypoints(json_path)
    normalized_points = normalize_keypoints(points)
    angles = calculate_finger_angles(normalized_points)

    row = {"label": label}

    # add the normalized x and y coordinates of all 21 landmarks
    for index, (x, y) in enumerate(normalized_points):
        row[f"point_{index}_x"] = x
        row[f"point_{index}_y"] = y

    row.update(angles)
    return row


def main():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"dataset folder not found: {DATASET_DIR}"
        )

    json_files = sorted(DATASET_DIR.rglob("*.json"))

    if not json_files:
        raise FileNotFoundError(
            f"no json files found inside: {DATASET_DIR}"
        )

    rows = []
    skipped = Counter()

    for json_path in json_files:
        relative_path = json_path.relative_to(DATASET_DIR)

        # the first folder under alphabets_dataset is the alphabet label
        if len(relative_path.parts) < 2:
            skipped["file is not inside an alphabet folder"] += 1
            continue

        label = relative_path.parts[0]

        try:
            row = create_feature_row(json_path, label)
            rows.append(row)
        except (OSError, json.JSONDecodeError, ValueError) as error:
            skipped[str(error)] += 1

    if not rows:
        raise RuntimeError(
            "no usable samples were found; check the json files and "
            "the confidence threshold"
        )

    # keep the same column order for every row
    fieldnames = list(rows[0].keys())

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"total json files: {len(json_files)}")
    print(f"usable samples: {len(rows)}")
    print(f"skipped samples: {sum(skipped.values())}")
    print(f"saved dataset to: {OUTPUT_FILE}")

    if skipped:
        print("\nskipped sample reasons:")
        for reason, count in skipped.most_common():
            print(f"{reason}: {count}")


if __name__ == "__main__":
    main()
