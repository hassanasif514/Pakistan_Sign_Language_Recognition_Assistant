"""Score every model the live app can load on Hassan's held-out UAlpha signers.

Rows of processed_dataset/signer_splits/test.csv are put in camera orientation
(x negated), turned back into 21 landmarks and run through
camera_pipeline.extract_features() and the app's own LiveModel, so label
mapping and mirroring are exactly what the live app does. Hassan's models
should land near his test_comparison.csv (psl_model ~0.93); far lower means
something is wired wrong.

Run from the repo root:  python tools/check_models.py
"""
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", message="Trying to unpickle estimator")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import app  # noqa: E402
import camera_pipeline as cp  # noqa: E402
import config  # noqa: E402


def main():
    test = pd.read_csv(config.ROOT / "processed_dataset" / "signer_splits" / "test.csv")
    mapping = pd.read_csv(config.SIGNER_MODELS_DIR / "class_id_mapping.csv", encoding="utf-8-sig")
    urdu = dict(zip(mapping["class_id"], mapping["urdu_label"]))
    truth = np.array([app.clean(config.UALPHA_LABEL_FIX.get(urdu[c], urdu[c])) for c in test["class_id"]])

    camera = test[cp.feature_columns].to_numpy() * app.X_SIGN
    features = []
    for row in camera:
        landmarks = [SimpleNamespace(x=row[2 * i], y=row[2 * i + 1]) for i in range(21)]
        features.append(cp.extract_features(landmarks, 1, 1))
    assert all(f is not None for f in features), "extract_features rejected a test row"

    print(f"{len(test)} rows from {test['group_id'].nunique()} held-out UAlpha signers\n")
    for path in app.find_models():
        model = app.LiveModel(path)
        pred = np.array([model.classes[np.argmax(model.predict(f)[1])] for f in features])
        note = "  (trained on these signers too, not comparable)" if path.parent == config.MODELS_DIR else ""
        print(f"{path.parent.name}/{path.stem:34s} {np.mean(pred == truth):.3f}{note}")


if __name__ == "__main__":
    main()
