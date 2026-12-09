"""Shared settings for training and the live app.

SIGNS = None means "every letter in the dataset" (all 37). To train on a
subset later, list the letters here or pass --signs to train_mlp.py.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FEATURES_CSV = ROOT / "processed_dataset" / "features.csv"
AUGMENTED_CSV = ROOT / "processed_dataset" / "augmented_features.csv"
VIDEO_IDS_CSV = ROOT / "processed_dataset" / "video_ids.csv"  # tools/make_video_ids.py
UALPHA_CSV = ROOT / "processed_dataset" / "ualpha" / "new_augmented_features.csv"
UALPHA_MAPPING_CSV = ROOT / "processed_dataset" / "ualpha" / "class_id_mapping.csv"

# UAlpha40 writes choti yay as U+0649 (Arabic alef maksura); our data uses U+06CC
UALPHA_LABEL_FIX = {"\u0649": "\u06cc"}

# ualpha_extraction.py swaps MediaPipe's Left/Right label and mirrors x for
# "Left", so its rows are mirrored compared with camera_pipeline.py (raw
# "Right", no flip). Flipping x on every UAlpha row puts it back in the
# live app's orientation.
UALPHA_FLIP_X = True

MODELS_DIR = ROOT / "models"
SIGNER_MODELS_DIR = ROOT / "signer_models"  # Hassan's KNN/SVM/RF (model_training/)
RESULTS_DIR = ROOT / "results"

SEED = 42

# invisible U+202C character that ends most labels in the CSVs
HIDDEN_LABEL_CHAR = "‬"

SIGNS = None  # all letters (37 from the video dataset + ں and ھ from UAlpha40)

# Roman names, for display when Urdu text can't be drawn and for plots
ROMAN = {
    "ء": "hamza", "ا": "alif", "ب": "bay", "پ": "pay", "ت": "tay",
    "ٹ": "ttay", "ث": "say", "ج": "jeem", "چ": "chay", "ح": "bari hay",
    "خ": "khay", "د": "daal", "ڈ": "ddaal", "ذ": "zaal", "ر": "ray",
    "ڑ": "rray", "ز": "zay", "ژ": "zhay", "س": "seen", "ش": "sheen",
    "ص": "suad", "ض": "zuad", "ط": "toay", "ظ": "zoay", "ع": "ain",
    "غ": "ghain", "ف": "fay", "ق": "qaaf", "ک": "kaaf", "گ": "gaaf",
    "ل": "laam", "م": "meem", "ن": "noon", "و": "wao", "ہ": "choti hay",
    "ی": "choti yay", "ے": "bari yay", "ں": "noon ghunna", "ھ": "do chashmi hay",
}
