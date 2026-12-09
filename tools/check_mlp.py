"""Check that a saved model (any in models/) works with the live camera features.

Feeds dataset rows through camera_pipeline.extract_features() (the same
function the live app uses) and checks the model gives the same answers as
on the CSV. Catches wrong column order, a missing scaler or a version
mismatch before the demo.

Run from the repo root:  python tools/check_mlp.py [models/mlp.joblib]
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

import config  # noqa: E402
from camera_pipeline import extract_features, feature_columns  # noqa: E402


def main():
    model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else config.MODELS_DIR / "mlp.joblib"
    model = joblib.load(model_path)
    card_path = model_path.with_suffix(".json")
    if card_path.exists():
        card = json.loads(card_path.read_text(encoding="utf-8"))
        if card["sklearn_version"] != sklearn.__version__:
            print(f"WARNING: model saved with scikit-learn {card['sklearn_version']}, "
                  f"this laptop has {sklearn.__version__}. Run: pip install -r requirements.txt")
        assert card["feature_columns"] == list(feature_columns), "feature order differs from camera_pipeline"
    names = getattr(model, "feature_names_in_", None)
    assert names is None or list(names) == list(feature_columns), "model columns differ from camera_pipeline"
    as_frame = names is not None

    data = pd.read_csv(config.FEATURES_CSV, encoding="utf-8-sig")
    classes = {str(c).replace(config.HIDDEN_LABEL_CHAR, "").strip() for c in model.classes_}
    data = data[data["label"].str.replace(config.HIDDEN_LABEL_CHAR, "", regex=False).str.strip().isin(classes)]
    rows = data.sample(min(200, len(data)), random_state=config.SEED)

    same = 0
    for _, row in rows.iterrows():
        # fake MediaPipe landmarks (image size 1x1) from the stored coordinates
        landmarks = [SimpleNamespace(x=row[f"point_{i}_x"], y=row[f"point_{i}_y"]) for i in range(21)]
        live = extract_features(landmarks, 1, 1)
        live_x = pd.DataFrame(live, columns=feature_columns) if as_frame else live
        csv_x = row[feature_columns].to_frame().T.astype(float)
        live_pred = model.predict(live_x)[0]
        csv_pred = model.predict(csv_x if as_frame else csv_x.to_numpy())[0]
        same += live_pred == csv_pred
    print(f"{model_path}: {len(model.classes_)} letters, "
          f"camera features give the same answer on {same}/{len(rows)} rows")
    if same < len(rows):
        sys.exit("MISMATCH: the app's features don't match the training features")
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(live_x)[0]
            print(f"example: predict_proba works, top letter {model.classes_[np.argmax(proba)]} ({proba.max():.2f})")
        except AttributeError:
            print("no predict_proba (e.g. SVC without probability=True): the app will show rough confidences")
    print("OK")


if __name__ == "__main__":
    main()
