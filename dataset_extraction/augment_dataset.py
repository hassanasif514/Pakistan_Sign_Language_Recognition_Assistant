
import csv
import math
import random
from pathlib import Path


INPUT_FILE = Path("features.csv")
OUTPUT_FILE = Path("augmented_features.csv")

AUGMENTATIONS_PER_SAMPLE = 2
MAX_ROTATION = 5
NOISE_STD = 0.005

# fixed seed so the augmentation can be reproduced
random.seed(42)


# openpose hand landmark order
# 0 = wrist
# 1-4 = thumb
# 5-8 = index finger
# 9-12 = middle finger
# 13-16 = ring finger
# 17-20 = pinky

FINGER_ANGLES = {
    "thumb": ((0, 1, 2), (1, 2, 3), (2, 3, 4)),
    "index": ((0, 5, 6), (5, 6, 7), (6, 7, 8)),
    "middle": ((0, 9, 10), (9, 10, 11), (10, 11, 12)),
    "ring": ((0, 13, 14), (13, 14, 15), (14, 15, 16)),
    "pinky": ((0, 17, 18), (17, 18, 19), (18, 19, 20)),
}


def get_landmarks(row):
    """read the 21 normalized landmarks from a csv row."""
    points = []

    for i in range(21):
        x = float(row[f"point_{i}_x"])
        y = float(row[f"point_{i}_y"])
        points.append((x, y))

    return points


def rotate_points(points, angle):
    """rotate all landmarks around the wrist."""
    radians = math.radians(angle)

    cosine = math.cos(radians)
    sine = math.sin(radians)

    rotated = []

    for x, y in points:
        new_x = x * cosine - y * sine
        new_y = x * sine + y * cosine
        rotated.append((new_x, new_y))

    return rotated


def add_noise(points):
    """add small random noise while keeping the wrist at the origin."""
    noisy_points = [points[0]]

    for x, y in points[1:]:
        new_x = x + random.gauss(0, NOISE_STD)
        new_y = y + random.gauss(0, NOISE_STD)
        noisy_points.append((new_x, new_y))

    return noisy_points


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
    cosine = max(-1.0, min(1.0, cosine))

    return math.degrees(math.acos(cosine))


def calculate_finger_angles(points):
    """calculate three joint angles for each finger."""
    angles = {}

    for finger, triples in FINGER_ANGLES.items():
        for number, (a, b, c) in enumerate(triples, start=1):
            angle = calculate_angle(
                points[a],
                points[b],
                points[c]
            )

            angles[f"{finger}_angle_{number}"] = angle

    return angles


def create_augmented_row(original_row, source_id):
    """create one augmented version of an original sample."""
    points = get_landmarks(original_row)

    # apply a small random rotation
    rotation = random.uniform(-MAX_ROTATION, MAX_ROTATION)
    points = rotate_points(points, rotation)

    # add small landmark detection noise
    points = add_noise(points)

    # create a new row with the same label
    new_row = {"label": original_row["label"]}

    for i, (x, y) in enumerate(points):
        new_row[f"point_{i}_x"] = x
        new_row[f"point_{i}_y"] = y

    # calculate angles again using the augmented coordinates
    angles = calculate_finger_angles(points)
    new_row.update(angles)

    # identify the original sample that produced this row
    new_row["source_id"] = source_id

    return new_row


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"input file not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        original_rows = list(reader)

    if not original_rows:
        raise RuntimeError("features.csv is empty")

    output_rows = []
    failed_augmentations = 0

    for index, original_row in enumerate(original_rows):
        source_id = index

        # keep the original sample
        original_output = dict(original_row)
        original_output["source_id"] = source_id
        output_rows.append(original_output)

        # generate augmented versions
        for _ in range(AUGMENTATIONS_PER_SAMPLE):
            augmented_row = None

            # retry if noise causes overlapping landmarks
            for attempt in range(10):
                try:
                    augmented_row = create_augmented_row(
                        original_row,
                        source_id
                    )
                    break
                except ValueError:
                    continue

            if augmented_row is not None:
                output_rows.append(augmented_row)
            else:
                failed_augmentations += 1

    # keep the same column order for every row
    fieldnames = list(output_rows[0].keys())

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"original samples: {len(original_rows)}")
    print(f"augmented samples: {len(output_rows) - len(original_rows)}")
    print(f"failed augmentations: {failed_augmentations}")
    print(f"total samples: {len(output_rows)}")
    print(f"saved dataset to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
