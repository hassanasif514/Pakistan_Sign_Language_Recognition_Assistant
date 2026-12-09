
import re
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_DIR = Path(r"../UAlpha40")  # change this to your dataset folder

MODEL_PATH = Path("../hand_landmarker.task")

OUTPUT_CSV = Path("../processed_dataset/ualpha/new_augmented_features.csv")
MAPPING_CSV = Path("../processed_dataset/ualpha/class_id_mapping.csv")

DEBUG_DIR = Path("debug_landmarks")

MAX_WIDTH = 1280

SHOW_PREVIEWS = True
NUMBER_OF_PREVIEWS = 5

# MediaPipe's handedness labels assume mirrored/selfie input.
# Set True only if the dataset images are already horizontally mirrored.
IMAGE_IS_MIRRORED = False

# Reflect left-hand landmark x-coordinates to canonicalize them
# into the same orientation as right-hand samples.
FLIP_LEFT_HAND_FEATURES = True

# MediaPipe detection settings
MIN_DETECTION_CONFIDENCE = 0.5
MIN_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
MAX_NUM_HANDS = 2


# ============================================================
# 2. CLASS INFORMATION
# ============================================================

# Folder name, English label, Urdu label
STATIC_CLASSES = [
    ("Alif", "Alif", "ا"),
    ("Bay", "Bay", "ب"),
    ("Pay", "Pay", "پ"),
    ("Tay", "Tay", "ت"),
    ("Taay", "Taay", "ٹ"),
    ("Say", "Say", "ث"),
    ("Chay", "Chay", "چ"),
    ("1-Hay", "1-Hay", "ح"),
    ("Khay", "Khay", "خ"),
    ("Dal", "Dal", "د"),
    ("Daal", "Daal", "ڈ"),
    ("Zaal", "Zaal", "ذ"),
    ("Ray", "Ray", "ر"),
    ("Zay", "Zay", "ز"),
    ("Zaey", "Zaey", "ژ"),
    ("Seen", "Seen", "س"),
    ("Sheen", "Sheen", "ش"),
    ("Suad", "Suad", "ص"),
    ("Zuad", "Zuad", "ض"),
    ("Tuey", "Tuey", "ط"),
    ("Zuey", "Zuey", "ظ"),
    ("Ain", "Ain", "ع"),
    ("Ghain", "Ghain", "غ"),
    ("Fay", "Fay", "ف"),
    ("Kaf", "Kaf", "ق"),
    ("Kiaf", "Kiaf", "ک"),
    ("Gaaf", "Gaaf", "گ"),
    ("Lam", "Lam", "ل"),
    ("Meem", "Meem", "م"),
    ("Nuun", "Nuun", "ن"),
    ("Nuungh", "Nuungh", "ں"),
    ("Wao", "Wao", "و"),
    ("Dochahay", "Dochahay", "ھ"),
    ("Hamza", "Hamza", "ء"),
    ("Cyeh", "Cyeh", "ى"),
    ("Byeh", "Byeh", "ے"),
]

# These are dynamic classes and are intentionally excluded.
DYNAMIC_CLASSES = {
    "alifmad",
    "jeem",
    "aray",
    "2hay",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ============================================================
# 3. LANDMARK AND ANGLE DEFINITIONS
# ============================================================

# MediaPipe hand landmark connections for visualization
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# Each tuple represents three landmarks:
# angle is calculated at the middle landmark.
ANGLE_TRIPLETS = {
    "thumb": [
        (0, 1, 2),
        (1, 2, 3),
        (2, 3, 4),
    ],
    "index": [
        (0, 5, 6),
        (5, 6, 7),
        (6, 7, 8),
    ],
    "middle": [
        (0, 9, 10),
        (9, 10, 11),
        (10, 11, 12),
    ],
    "ring": [
        (0, 13, 14),
        (13, 14, 15),
        (14, 15, 16),
    ],
    "pinky": [
        (0, 17, 18),
        (17, 18, 19),
        (18, 19, 20),
    ],
}


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def normalize_name(name):
    """
    Normalize folder and class names for comparison.
    Removes spaces, hyphens, underscores, and other symbols.
    """
    return re.sub(r"[^a-z0-9]", "", name.lower())


def resize_image(image, max_width=MAX_WIDTH):
    """
    Resize image only if its width exceeds max_width.
    Preserve the original aspect ratio.
    """
    height, width = image.shape[:2]

    if width <= max_width:
        return image

    scale = max_width / width

    new_width = int(width * scale)
    new_height = int(height * scale)

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )


def parse_filename(path):
    """
    Expected filenames:

        s<ID>-<class_id><english_name>.jpg

        s<ID>-<class_id><english_name>-Generated-<number>.jpg

    The s<ID> value is the signer ID.
    """

    stem = path.stem

    is_original = not bool(
        re.search(r"-Generated-\d+$", stem, flags=re.IGNORECASE)
    )

    # Remove augmentation suffix before parsing the filename.
    original_stem = re.sub(
        r"-Generated-\d+$",
        "",
        stem,
        flags=re.IGNORECASE
    )

    match = re.match(
        r"^s(?P<signer_id>\d+)-(?P<class_id>\d+)(?P<label>.+)$",
        original_stem,
        flags=re.IGNORECASE
    )

    if not match:
        return None

    signer_id = int(match.group("signer_id"))
    original_class_id = int(match.group("class_id"))
    filename_label = match.group("label")

    return {
        "group_id": signer_id,
        "original_class_id": original_class_id,
        "filename_label": filename_label,
        "is_original": is_original,
    }


def calculate_angle(a, b, c):
    """
    Calculate the angle ABC in degrees.

    The angle is measured at point B.
    """
    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator < 1e-8:
        return None

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


def extract_angles(points):
    """
    Extract 15 angles: three angles for each of five fingers.
    """
    angles = {}

    for finger, triplets in ANGLE_TRIPLETS.items():
        for index, (a, b, c) in enumerate(triplets, start=1):
            angle = calculate_angle(
                points[a],
                points[b],
                points[c]
            )

            if angle is None:
                return None

            angles[f"{finger}_angle_{index}"] = angle

    return angles


def normalize_landmarks(landmarks, image_width, image_height, handedness):
    """
    Convert MediaPipe normalized landmarks into pixel coordinates.

    Then:
    1. Center landmarks around the wrist.
    2. Normalize using wrist-to-middle-MCP distance.
    3. Optionally reflect left-hand x-coordinates.

    Returns 21 normalized (x, y) points.
    """

    points = np.array(
        [
            [
                landmark.x * image_width,
                landmark.y * image_height
            ]
            for landmark in landmarks
        ],
        dtype=np.float32
    )

    # Center around wrist (landmark 0).
    wrist = points[0].copy()
    points = points - wrist

    # Scale using distance from wrist to middle finger MCP (landmark 9).
    reference_distance = np.linalg.norm(points[9])

    if reference_distance < 1e-8:
        return None

    points = points / reference_distance

    # Reflect left-hand x-coordinates to canonicalize orientation.
    # Handedness itself is NOT changed.
    if FLIP_LEFT_HAND_FEATURES and handedness == "Left":
        points[:, 0] *= -1

    return points


def get_hand_area(landmarks):
    """
    Calculate the normalized bounding-box area of a detected hand.
    Used to select the largest hand if an image contains multiple hands.
    """
    xs = [point.x for point in landmarks]
    ys = [point.y for point in landmarks]

    width = max(xs) - min(xs)
    height = max(ys) - min(ys)

    return width * height


def get_corrected_handedness(result, hand_index):
    """
    Read MediaPipe's handedness label.

    MediaPipe assumes mirrored/selfie input. If the input is not mirrored,
    swap Left and Right to obtain the actual hand label.
    """

    try:
        category = result.handedness[hand_index][0]
        label = category.category_name
    except (IndexError, AttributeError, TypeError):
        return "Unknown"

    if label not in ("Left", "Right"):
        return "Unknown"

    if not IMAGE_IS_MIRRORED:
        if label == "Left":
            label = "Right"
        else:
            label = "Left"

    return label


def get_feature_columns():
    """
    Return the exact feature column order.
    """

    coordinate_columns = []

    for point_index in range(21):
        coordinate_columns.extend([
            f"point_{point_index}_x",
            f"point_{point_index}_y",
        ])

    angle_columns = []

    for finger in ANGLE_TRIPLETS:
        for angle_index in range(1, 4):
            angle_columns.append(
                f"{finger}_angle_{angle_index}"
            )

    return coordinate_columns + angle_columns


def draw_landmarks(image, landmarks):
    """
    Draw numbered landmarks and hand skeleton connections.
    """

    height, width = image.shape[:2]

    pixel_points = []

    for landmark in landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        pixel_points.append((x, y))

    # Draw skeleton connections.
    for start, end in HAND_CONNECTIONS:
        cv2.line(
            image,
            pixel_points[start],
            pixel_points[end],
            (0, 255, 0),
            2
        )

    # Draw numbered landmarks.
    for index, (x, y) in enumerate(pixel_points):
        cv2.circle(
            image,
            (x, y),
            5,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            image,
            str(index),
            (x + 5, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 0),
            1,
            cv2.LINE_AA
        )

    return image


# ============================================================
# 5. DISCOVER DATASET IMAGES AND ASSIGN CLASS IDS
# ============================================================

def discover_dataset():
    """
    Find images inside the 36 static alphabet folders.

    Assign new consecutive class IDs based on sorted original
    class IDs extracted from the filenames.

    Returns:
        image_entries
        class_information
    """

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}"
        )

    class_lookup = {
        normalize_name(folder_name): {
            "folder_name": folder_name,
            "english_label": english_label,
            "urdu_label": urdu_label,
        }
        for folder_name, english_label, urdu_label in STATIC_CLASSES
    }

    image_entries = []
    original_ids_by_folder = {}
    processed_folder_names = set()

    for folder in sorted(DATASET_DIR.iterdir()):

        if not folder.is_dir():
            continue

        folder_key = normalize_name(folder.name)

        # Skip the four dynamic classes.
        if folder_key in DYNAMIC_CLASSES:
            print(f"Skipping dynamic class: {folder.name}")
            continue

        if folder_key not in class_lookup:
            print(f"Warning: Unrecognized folder, skipping: {folder.name}")
            continue

        class_info = class_lookup[folder_key]

        processed_folder_names.add(folder_key)

        image_paths = sorted(
            path
            for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not image_paths:
            print(f"Warning: No images found in {folder.name}")
            continue

        for image_path in image_paths:

            parsed = parse_filename(image_path)

            if parsed is None:
                print(f"Skipping invalid filename: {image_path.name}")
                continue

            original_ids_by_folder.setdefault(folder_key, set()).add(
                parsed["original_class_id"]
            )

            image_entries.append({
                "path": image_path,
                "folder_key": folder_key,
                "parsed": parsed,
                "class_info": class_info,
            })

    # Verify all expected static folders were found.
    expected_folder_names = set(class_lookup.keys())

    missing_folders = expected_folder_names - processed_folder_names

    if missing_folders:
        missing = sorted(missing_folders)

        raise ValueError(
            "Some expected static class folders were not found:\n"
            + "\n".join(missing)
        )

    # Every folder must have exactly one original class ID.
    for folder_key, original_ids in original_ids_by_folder.items():
        if len(original_ids) != 1:
            raise ValueError(
                f"Folder {folder_key} has inconsistent class IDs: "
                f"{sorted(original_ids)}"
            )

    if len(original_ids_by_folder) != len(STATIC_CLASSES):
        raise ValueError(
            "Could not identify a valid original class ID "
            "for every static class folder."
        )

    # Ensure different folders do not share the same original class ID.
    original_ids = [
        next(iter(ids))
        for ids in original_ids_by_folder.values()
    ]

    if len(original_ids) != len(set(original_ids)):
        raise ValueError(
            "Duplicate original class IDs were found across folders."
        )

    # Sort original IDs and assign new IDs from 0 to 35.
    sorted_original_ids = sorted(original_ids)

    original_to_new_id = {
        original_id: new_id
        for new_id, original_id in enumerate(sorted_original_ids)
    }

    # Create the class mapping CSV data.
    class_information = []

    for folder_key, original_id_set in original_ids_by_folder.items():

        original_id = next(iter(original_id_set))
        new_class_id = original_to_new_id[original_id]

        class_info = class_lookup[folder_key]

        class_information.append({
            "class_id": new_class_id,
            "english_label": class_info["english_label"],
            "urdu_label": class_info["urdu_label"],
        })

    class_information.sort(key=lambda item: item["class_id"])

    # Attach the new class ID to every image.
    for entry in image_entries:
        original_id = entry["parsed"]["original_class_id"]
        entry["class_id"] = original_to_new_id[original_id]

    if len(class_information) != 36:
        raise ValueError(
            f"Expected 36 static classes, found {len(class_information)}."
        )

    print("\nClass ID mapping:")
    for item in class_information:
        print(
            f"{item['class_id']:2d} | "
            f"{item['english_label']:12s} | "
            f"{item['urdu_label']}"
        )

    print(f"\nTotal image files discovered: {len(image_entries)}")

    return image_entries, class_information


# ============================================================
# 6. PROCESS DATASET
# ============================================================

def process_dataset():

    global SHOW_PREVIEWS

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    image_entries, class_information = discover_dataset()

    # Save the separate class mapping CSV.
    mapping_df = pd.DataFrame(class_information)

    mapping_df.to_csv(
        MAPPING_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nSaved class mapping: {MAPPING_CSV}")

    # Initialize MediaPipe HandLandmarker.
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found: {MODEL_PATH}\n"
            "Download hand_landmarker.task and place it beside this script."
        )

    base_options = python.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=MAX_NUM_HANDS,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )

    rows = []

    successful_count = 0
    failed_count = 0
    multi_hand_count = 0
    preview_count = 0

    # Use a local variable so changing preview state is safe.
    show_previews = SHOW_PREVIEWS

    with vision.HandLandmarker.create_from_options(options) as landmarker:

        for entry_index, entry in enumerate(image_entries, start=1):

            image_path = entry["path"]
            parsed = entry["parsed"]

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Could not read image: {image_path}")
                failed_count += 1
                continue

            image = resize_image(image)

            height, width = image.shape[:2]

            # MediaPipe expects RGB images.
            rgb_image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_image
            )

            result = landmarker.detect(mp_image)

            if not result.hand_landmarks:
                failed_count += 1
                print(
                    f"[{entry_index}/{len(image_entries)}] "
                    f"No hand detected: {image_path.name}"
                )
                continue

            if len(result.hand_landmarks) > 1:
                multi_hand_count += 1

            # Select the largest detected hand.
            # This gives a deterministic choice when multiple hands exist.
            selected_index = max(
                range(len(result.hand_landmarks)),
                key=lambda index: get_hand_area(
                    result.hand_landmarks[index]
                )
            )

            landmarks = result.hand_landmarks[selected_index]

            handedness = get_corrected_handedness(
                result,
                selected_index
            )

            points = normalize_landmarks(
                landmarks,
                width,
                height,
                handedness
            )

            if points is None:
                failed_count += 1
                print(
                    f"Invalid reference distance: {image_path.name}"
                )
                continue

            angles = extract_angles(points)

            if angles is None:
                failed_count += 1
                print(
                    f"Could not calculate angles: {image_path.name}"
                )
                continue

            # Flatten the 21 (x, y) points into 42 values.
            coordinate_features = {}

            for point_index, (x, y) in enumerate(points):
                coordinate_features[
                    f"point_{point_index}_x"
                ] = float(x)

                coordinate_features[
                    f"point_{point_index}_y"
                ] = float(y)

            # Construct one complete CSV row.
            row = {
                "group_id": parsed["group_id"],
                "is_original": parsed["is_original"],
                "class_id": entry["class_id"],
                "english_label": entry["class_info"]["english_label"],
                "handedness": handedness,
            }

            row.update(coordinate_features)
            row.update(angles)

            rows.append(row)

            successful_count += 1

            print(
                f"[{entry_index}/{len(image_entries)}] "
                f"Processed: {image_path.name} | "
                f"Signer: {parsed['group_id']} | "
                f"Hand: {handedness}"
            )

            # ------------------------------------------------
            # Visualize the first five successfully processed
            # images with numbered landmarks.
            # ------------------------------------------------

            if show_previews and preview_count < NUMBER_OF_PREVIEWS:

                preview = draw_landmarks(
                    image.copy(),
                    landmarks
                )

                preview_filename = (
                    f"preview_{preview_count + 1}_"
                    f"{image_path.stem}.jpg"
                )

                preview_path = DEBUG_DIR / preview_filename

                cv2.imwrite(
                    str(preview_path),
                    preview
                )

                print(f"Saved preview: {preview_path}")

                cv2.imshow(
                    "MediaPipe Hand Landmarks",
                    preview
                )

                key = cv2.waitKey(0) & 0xFF

                cv2.destroyAllWindows()

                preview_count += 1

                if key == ord("q"):
                    show_previews = False
                    print("Preview display disabled. Processing continues.")

    cv2.destroyAllWindows()

    # ========================================================
    # 7. CREATE FINAL FEATURE CSV
    # ========================================================

    if not rows:
        raise RuntimeError(
            "No images were successfully processed. "
            "Check the dataset and MediaPipe detection."
        )

    metadata_columns = [
        "group_id",
        "is_original",
        "class_id",
        "english_label",
        "handedness",
    ]

    feature_columns = get_feature_columns()

    expected_columns = metadata_columns + feature_columns

    df = pd.DataFrame(
        rows,
        columns=expected_columns
    )

    # Keep metadata types consistent.
    df["group_id"] = df["group_id"].astype(int)
    df["class_id"] = df["class_id"].astype(int)
    df["is_original"] = df["is_original"].astype(bool)

    # Save the feature dataset.
    df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # ========================================================
    # 8. SUMMARY
    # ========================================================

    print("\n" + "=" * 55)
    print("PROCESSING COMPLETE")
    print("=" * 55)

    print(f"Total images discovered: {len(image_entries)}")
    print(f"Successfully processed: {successful_count}")
    print(f"Failed/skipped images: {failed_count}")
    print(f"Images containing multiple hands: {multi_hand_count}")

    print(f"\nFeature CSV: {OUTPUT_CSV}")
    print(f"Mapping CSV: {MAPPING_CSV}")
    print(f"Debug previews: {DEBUG_DIR}")

    print(f"\nTotal feature CSV rows: {len(df)}")
    print(f"Total feature CSV columns: {len(df.columns)}")

    print("\nHandedness distribution:")
    print(df["handedness"].value_counts(dropna=False))

    print("\nOriginal vs augmented distribution:")
    print(df["is_original"].value_counts())

    print("\nClass distribution:")
    print(df["class_id"].value_counts().sort_index())

    print("\nUnique signers:")
    print(df["group_id"].nunique())

    print("\nCSV columns:")
    print(df.columns.tolist())

    print("\nExpected columns: 62")
    print(f"Actual columns: {len(df.columns)}")

    if len(df.columns) != 62:
        raise RuntimeError(
            "Unexpected number of CSV columns. Expected 62."
        )

    print("\nDone!")


# ============================================================
# 9. RUN
# ============================================================

if __name__ == "__main__":
    process_dataset()
