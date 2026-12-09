"""Make processed_dataset/video_ids.csv: which recorded video each row of
features.csv came from.

Why: frames from one video are almost identical, so a test set that shares
videos with the training set gives ~99% for every model. Holding out whole
videos gives an honest score that can be used for tuning.

How: prepare_dataset.py walks raw_datasets/ in sorted order and writes one
row per usable JSON file. This script repeats that walk with Asad's own
functions (imported, not copied or changed), so row i here is row i of
features.csv. The folder under each letter is the video.

Run from the repo root:  python tools/make_video_ids.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw_datasets" / "alphabets_dataset"
FEATURES_FILE = ROOT / "processed_dataset" / "features.csv"
OUTPUT_FILE = ROOT / "processed_dataset" / "video_ids.csv"
HIDDEN = "‬"  # invisible text-direction mark found in most labels

sys.path.insert(0, str(ROOT / "dataset_extraction"))
import prepare_dataset  # noqa: E402  (Asad's script, used read-only)


def main():
    rows = []
    for json_path in sorted(RAW_DIR.rglob("*.json")):
        parts = json_path.relative_to(RAW_DIR).parts
        if len(parts) < 3:  # needs letter/video/file.json
            continue
        try:
            prepare_dataset.create_feature_row(json_path, parts[0])
        except (OSError, ValueError):  # same skips as prepare_dataset.main()
            continue  # (json.JSONDecodeError is a ValueError)
        label = parts[0].replace(HIDDEN, "").strip()
        rows.append((label, f"{label}/{parts[1]}"))

    # check the order matches features.csv exactly
    with FEATURES_FILE.open(encoding="utf-8-sig") as file:
        labels = [r["label"].replace(HIDDEN, "").strip() for r in csv.DictReader(file)]
    if len(labels) != len(rows) or any(a != b for a, (b, _) in zip(labels, rows)):
        raise SystemExit(
            f"row order does not match features.csv ({len(rows)} vs {len(labels)} rows). "
            "Was features.csv rebuilt with different settings?"
        )

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "label", "video_id"])
        for i, (label, video) in enumerate(rows):
            writer.writerow([i, label, video])

    videos = {v for _, v in rows}
    print(f"wrote {OUTPUT_FILE.relative_to(ROOT)}: {len(rows)} rows, {len(videos)} videos")


if __name__ == "__main__":
    main()
