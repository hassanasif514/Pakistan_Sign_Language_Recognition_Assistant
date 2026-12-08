
import math
import pandas as pd
import matplotlib.pyplot as plt

CSV_FILE = "../features.csv"

# set an alphabet to visualize, or leave as None
LABEL_TO_SHOW = "ب"
NUM_SAMPLES = 5

# connections between openpose hand landmarks
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]


def get_landmarks(sample):
    points = []

    for i in range(21):
        x = float(sample[f"point_{i}_x"])
        y = float(sample[f"point_{i}_y"])
        points.append((x, y))

    return points


def plot_hand(ax, points, label, number):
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

    ax.set_title(f"Sample {number} | Label: {label}")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True)
    ax.set_xlabel("normalized x")
    ax.set_ylabel("normalized y")


def main():
    data = pd.read_csv(CSV_FILE)

    label = LABEL_TO_SHOW
    if label is None:
        label = data.iloc[0]["label"]

    samples = data[data["label"] == label].head(NUM_SAMPLES)

    if samples.empty:
        print("no samples found for this label")
        return

    count = len(samples)
    columns = min(3, count)
    rows = math.ceil(count / columns)

    fig, axes = plt.subplots(
        rows, columns,
        figsize=(5 * columns, 5 * rows),
        squeeze=False
    )

    for i, (_, sample) in enumerate(samples.iterrows()):
        points = get_landmarks(sample)

        plot_hand(
            axes[i // columns][i % columns],
            points,
            label,
            i + 1
        )

    for i in range(count, rows * columns):
        axes[i // columns][i % columns].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
