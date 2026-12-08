
import csv
import math
import random
import matplotlib.pyplot as plt
from pathlib import Path


INPUT_FILE = Path("../features.csv")
SAMPLE_INDEX = 50

MAX_ROTATION = 5
NOISE_STD = 0.005

random.seed(42)

# connections between openpose hand landmarks
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]


def get_landmarks(row):
    """read the 21 normalized landmarks."""
    points = []

    for i in range(21):
        x = float(row[f"point_{i}_x"])
        y = float(row[f"point_{i}_y"])
        points.append((x, y))

    return points


def rotate_points(points, angle):
    """rotate landmarks around the wrist."""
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
    """add small random noise while keeping the wrist fixed."""
    noisy_points = [points[0]]

    for x, y in points[1:]:
        new_x = x + random.gauss(0, NOISE_STD)
        new_y = y + random.gauss(0, NOISE_STD)
        noisy_points.append((new_x, new_y))

    return noisy_points


def augment(points):
    """apply the same rotation and noise used in augmentation."""
    angle = random.uniform(-MAX_ROTATION, MAX_ROTATION)

    rotated = rotate_points(points, angle)
    augmented = add_noise(rotated)

    return augmented, angle


def plot_hand(ax, points, title):
    """draw the hand landmarks and connections."""
    for start, end in CONNECTIONS:
        ax.plot(
            [points[start][0], points[end][0]],
            [points[start][1], points[end][1]]
        )

    x = [point[0] for point in points]
    y = [point[1] for point in points]

    ax.scatter(x, y)

    for i, (px, py) in enumerate(points):
        ax.text(px, py, str(i), fontsize=8)

    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True)
    ax.set_xlabel("normalized x")
    ax.set_ylabel("normalized y")


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError("features.csv not found")

    with INPUT_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))

    if SAMPLE_INDEX >= len(rows):
        raise IndexError("sample index is out of range")

    original_row = rows[SAMPLE_INDEX]
    original_points = get_landmarks(original_row)

    augmented_1, angle_1 = augment(original_points)
    augmented_2, angle_2 = augment(original_points)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    plot_hand(
        axes[0],
        original_points,
        f"Original | Label: {original_row['label']}"
    )

    plot_hand(
        axes[1],
        augmented_1,
        f"Augmented 1 | Rotation: {angle_1:.2f} degrees"
    )

    plot_hand(
        axes[2],
        augmented_2,
        f"Augmented 2 | Rotation: {angle_2:.2f} degrees"
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
