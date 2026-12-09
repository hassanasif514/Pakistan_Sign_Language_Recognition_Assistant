"""Train the MLP sign classifier (Task 4).

Input:  Asad's 57 landmark features
          processed_dataset/augmented_features.csv  (OpenPose, 37 letters, 1-6 videos each)
          processed_dataset/ualpha/new_augmented_features.csv  (UAlpha40 photos through
          MediaPipe, 36 letters, 84 signers; used if present, skip with --no-ualpha)
Output: models/mlp.joblib       scaler + MLP trained on ALL rows, for the live app
        models/mlp_eval.joblib  same settings, trained on the training split only,
                                for fair comparison with Hassan's models
        models/mlp.json         model card: letters, feature order, settings, scores
        results/mlp_*.csv/png   grid, per-letter scores, confusion matrix

Usage (from the repo root):
    python train_mlp.py                 # default settings, evaluate, save
    python train_mlp.py --tune          # grid search first
    python train_mlp.py --signs ا ب ت   # train on a subset of letters
    python train_mlp.py --lovo          # also run leave-one-video-out (slow)
    python train_mlp.py --split-file s.csv   # use Hassan's split (source_id,split)

Scores printed, because they answer different questions:
  1. source_id split: frames of one video (or photos of one signer) can be in
     train and test, so this is close to 100% for every model. Use it to
     compare with Hassan's models.
  2. unseen signers (with UAlpha40): 5 folds, each testing UAlpha40 signers the
     model never saw. The honest offline score, closest to the live demo, and
     the one used for tuning.
  3. leave-one-video-out (OpenPose videos): each video tested by a model that
     never saw it. Needs processed_dataset/video_ids.csv. Runs by default only
     without UAlpha40 (it's slow with it); add --lovo to force it.
"""
import argparse
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config

# Best setting from --tune on 9 Dec (OpenPose data only, leave-one-video-out:
# accuracy 0.813, macro F1 0.803). Re-tuned with UAlpha40, see results/mlp_grid.csv.
DEFAULT_CFG = {"hidden_layer_sizes": (256, 128), "alpha": 1e-2, "balance": True}

GRID = [
    {"hidden_layer_sizes": h, "alpha": a, "balance": b}
    for h in [(128, 64), (256, 128)]  # (512, 256) was worse and 2-4x slower
    for a in [1e-3, 1e-2, 1e-1]
    for b in [False, True]
]

UALPHA_ID_OFFSET = 1_000_000  # keeps UAlpha40 source_ids apart from OpenPose ones
META = ["label", "source_id", "group", "dataset", "is_original"]


# ---------------------------------------------------------------------------
# Data
# STAND-IN LOADER. Label cleaning and the split are Asad's and Hassan's parts.
# When Hassan's shared loader/split lands, use --split-file (or swap
# load_data/split_by_source for his functions) and delete what's duplicated.
# ---------------------------------------------------------------------------
def clean_labels(labels):
    return labels.str.replace(config.HIDDEN_LABEL_CHAR, "", regex=False).str.strip()


def load_openpose(feature_cols, features):
    data = pd.read_csv(config.AUGMENTED_CSV, encoding="utf-8-sig")
    data["label"] = clean_labels(data["label"])
    # augment_dataset.py writes each original row first, then its copies
    data["is_original"] = ~data.duplicated("source_id")
    originals = data[data["is_original"]].sort_values("source_id")
    if not np.allclose(originals[feature_cols].to_numpy(), features[feature_cols].to_numpy(), atol=1e-6):
        raise SystemExit("augmented_features.csv does not match features.csv; rebuild one of them")

    data["group"] = None
    if config.VIDEO_IDS_CSV.exists():
        videos = pd.read_csv(config.VIDEO_IDS_CSV, encoding="utf-8")
        if (len(videos) != len(features)
                or (clean_labels(features["label"]) != videos["label"]).any()):
            raise SystemExit("video_ids.csv is out of date; run: python tools/make_video_ids.py")
        data["group"] = data["source_id"].map(videos.set_index("row")["video_id"])
    data["dataset"] = "openpose"
    return data[feature_cols + META]


def load_ualpha(feature_cols):
    data = pd.read_csv(config.UALPHA_CSV, encoding="utf-8-sig")
    mapping = pd.read_csv(config.UALPHA_MAPPING_CSV, encoding="utf-8-sig")
    letters = mapping.set_index("class_id")["urdu_label"].map(lambda s: config.UALPHA_LABEL_FIX.get(s, s))
    data["label"] = data["class_id"].map(letters)
    if data["label"].isna().any():
        raise SystemExit("UAlpha40 class_id missing from class_id_mapping.csv")
    # the Gaaf folder repeats ~1,100 images; drop exact repeats
    data = data.drop_duplicates(subset=feature_cols + ["label"]).copy()
    if config.UALPHA_FLIP_X:
        x_cols = [c for c in feature_cols if c.endswith("_x")]
        data[x_cols] = -data[x_cols]  # angles don't change under a mirror
    data["source_id"] = UALPHA_ID_OFFSET + data["group_id"]
    data["group"] = "ualpha/signer_" + data["group_id"].astype(str)
    data["dataset"] = "ualpha"
    data["is_original"] = data["is_original"].astype(bool)
    return data[feature_cols + META]


def load_data(signs=None, use_ualpha=True):
    """All rows with label, source_id, group (video or signer), dataset and is_original."""
    features = pd.read_csv(config.FEATURES_CSV, encoding="utf-8-sig")
    feature_cols = [c for c in features.columns if c != "label"]
    parts = [load_openpose(feature_cols, features)]
    if use_ualpha and config.UALPHA_CSV.exists():
        parts.append(load_ualpha(feature_cols))
    data = pd.concat(parts, ignore_index=True)

    if signs:
        missing = sorted(set(signs) - set(data["label"]))
        if missing:
            raise SystemExit(f"letters not in the dataset: {missing}")
        data = data[data["label"].isin(signs)]
    return data.reset_index(drop=True), feature_cols


def split_by_source(data, split_file=None):
    """Train/test split that keeps an original and its augmented copies together
    (UAlpha40: all photos of a signer). Test rows are originals only. Stratified
    so every letter is in the test set."""
    if split_file:
        split = pd.read_csv(split_file)
        test_ids = set(split.loc[split["split"] == "test", "source_id"])
    else:
        originals = data[data["is_original"]]
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED)
        _, test_idx = next(splitter.split(originals, originals["label"], originals["source_id"]))
        test_ids = set(originals["source_id"].iloc[test_idx])
    in_test = data["source_id"].isin(test_ids)
    return data[~in_test], data[in_test & data["is_original"]]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def make_pipeline(cfg):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=tuple(cfg["hidden_layer_sizes"]),
            alpha=cfg["alpha"],
            max_iter=1000,
            random_state=config.SEED,
        )),
    ])


def oversample(train):
    """Repeat rows of small letters so every letter has as many rows as the
    biggest one. MLPClassifier has no class_weight option."""
    rng = np.random.default_rng(config.SEED)
    target = train["label"].value_counts().max()
    parts = [train]
    for _, group in train.groupby("label"):
        extra = target - len(group)
        if extra > 0:
            parts.append(group.iloc[rng.integers(0, len(group), extra)])
    return pd.concat(parts)


def fit(cfg, train, feature_cols):
    if cfg["balance"]:
        train = oversample(train)
    return make_pipeline(cfg).fit(train[feature_cols], train["label"])


# ---------------------------------------------------------------------------
# Honest evaluation: hold out whole groups (videos or signers)
# ---------------------------------------------------------------------------
def video_folds(data):
    """One fold per OpenPose video, for letters with 2+ videos."""
    op = data[(data["dataset"] == "openpose") & data["is_original"]]
    per_letter = op.groupby("label")["group"].nunique()
    testable = per_letter[per_letter >= 2].index
    return [{v} for v in sorted(op.loc[op["label"].isin(testable), "group"].unique())]


def signer_folds(data, n_splits=5):
    """UAlpha40 signers in 5 groups; each fold tests signers the model never saw."""
    ua = data[(data["dataset"] == "ualpha") & data["is_original"]]
    splitter = GroupKFold(n_splits=n_splits)
    return [set(ua["group"].iloc[test]) for _, test in splitter.split(ua, ua["label"], ua["group"])]


def holdout_eval(cfg, data, feature_cols, folds, n_jobs=-1):
    def run(groups):
        held = data["group"].isin(groups)
        test = data[held & data["is_original"]]
        model = fit(cfg, data[~held], feature_cols)
        proba = model.predict_proba(test[feature_cols])
        return test["label"].to_numpy(), model.classes_[proba.argmax(1)], proba.max(1)

    parts = Parallel(n_jobs=n_jobs)(delayed(run)(g) for g in folds)
    y_true, y_pred, conf = (np.concatenate(p) for p in zip(*parts))
    letters = sorted(set(y_true))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=letters, average="macro", zero_division=0),
        "letters": letters, "folds": len(folds),
        "y_true": y_true, "y_pred": y_pred, "conf": conf,
    }


def suggest_threshold(y_true, y_pred, conf, target=0.9):
    """Lowest confidence cut-off where accepted predictions are >= target correct."""
    rows = []
    for t in np.round(np.arange(0.30, 0.96, 0.05), 2):
        keep = conf >= t
        if keep.any():
            rows.append((float(t), float((y_true[keep] == y_pred[keep]).mean()), float(keep.mean())))
    good = [r for r in rows if r[1] >= target]
    best = good[0] if good else max(rows, key=lambda r: r[1])
    return {"threshold": best[0], "accuracy_when_shown": round(best[1], 3),
            "share_shown": round(best[2], 3), "target": target}


def roman(label):
    return config.ROMAN.get(label, label)


def save_confusion(y_true, y_pred, row_labels, path, title):
    """Rows: the letters tested. Columns: those plus any letter they were
    mistaken for, so no mistake is hidden."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col_labels = list(row_labels) + sorted(set(y_pred) - set(row_labels))
    cm = confusion_matrix(y_true, y_pred, labels=col_labels)[: len(row_labels)].astype(float)
    cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(max(6, 0.35 * len(col_labels)) + 2, max(5, 0.35 * len(row_labels))))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(col_labels)), [roman(label) for label in col_labels], rotation=90, fontsize=8)
    ax.set_yticks(range(len(row_labels)), [roman(label) for label in row_labels], fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of true letter")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def describe(cfg):
    return f"hidden={tuple(cfg['hidden_layer_sizes'])} alpha={cfg['alpha']:g} balance={cfg['balance']}"


def recall_by_letter(result):
    held = pd.Series(result["y_true"] == result["y_pred"], index=result["y_true"])
    return held.groupby(level=0).mean().round(3)


def confusions_by_letter(result):
    held = pd.DataFrame({"true": result["y_true"], "pred": result["y_pred"]})
    wrong = held[held["true"] != held["pred"]]
    return wrong.groupby("true")["pred"].agg(
        lambda s: ", ".join(f"{p} ({n})" for p, n in s.value_counts().head(2).items()))


def scores(result):
    if not result:
        return None
    return {"accuracy": round(float(result["accuracy"]), 4), "macro_f1": round(float(result["macro_f1"]), 4),
            "letters_tested": len(result["letters"]), "folds": result["folds"]}


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--signs", nargs="+", default=config.SIGNS, help="letters to train on (default: all)")
    parser.add_argument("--no-ualpha", action="store_true", help="train on the OpenPose video data only")
    parser.add_argument("--tune", action="store_true", help="grid search on held-out signers/videos first")
    parser.add_argument("--lovo", action="store_true", help="also run leave-one-video-out (slow with UAlpha40)")
    parser.add_argument("--split-file", help="CSV with source_id,split (train/test), e.g. Hassan's split")
    parser.add_argument("--jobs", type=int, default=-1, help="CPU cores for evaluation (-1 = all)")
    args = parser.parse_args()

    config.MODELS_DIR.mkdir(exist_ok=True)
    config.RESULTS_DIR.mkdir(exist_ok=True)

    data, feature_cols = load_data(args.signs, use_ualpha=not args.no_ualpha)
    originals = data[data["is_original"]]
    labels = sorted(originals["label"].unique())
    has_ualpha = (data["dataset"] == "ualpha").any()
    has_videos = data.loc[data["dataset"] == "openpose", "group"].notna().all()
    print(f"{len(originals)} original rows, {len(data)} with augmented copies, "
          f"{len(labels)} letters, {len(feature_cols)} features")
    print("rows per dataset:", data["dataset"].value_counts().to_dict())
    if not has_videos:
        print("no video_ids.csv: skipping leave-one-video-out (run tools/make_video_ids.py)")
        data.loc[data["dataset"] == "openpose", "group"] = "openpose/unknown"

    # the honest score used for tuning: unseen signers if we have them, else held-out videos
    if has_ualpha:
        main_name, main_folds = "unseen signers (UAlpha40, 5 folds)", signer_folds(data)
    elif has_videos:
        main_name, main_folds = "leave-one-video-out", video_folds(data)
    else:
        main_name, main_folds = None, None

    # 1. choose settings
    cfg, main_result, grid_rows = dict(DEFAULT_CFG), None, []
    if args.tune:
        if not main_folds:
            raise SystemExit("--tune needs UAlpha40 or video_ids.csv")
        print(f"\ntuning {len(GRID)} settings on {main_name}...")
        results = []
        for i, candidate in enumerate(GRID, 1):
            start = time.time()
            result = holdout_eval(candidate, data, feature_cols, main_folds, args.jobs)
            results.append(result)
            grid_rows.append({**candidate, "hidden_layer_sizes": str(candidate["hidden_layer_sizes"]),
                              "accuracy": round(result["accuracy"], 4), "macro_f1": round(result["macro_f1"], 4),
                              "size": sum(candidate["hidden_layer_sizes"]), "evaluated_on": main_name})
            print(f"  [{i:2}/{len(GRID)}] {describe(candidate):45} acc {result['accuracy']:.3f} "
                  f"macro F1 {result['macro_f1']:.3f}  ({time.time() - start:.0f}s)")
        best = min(range(len(GRID)), key=lambda i: (-grid_rows[i]["macro_f1"], grid_rows[i]["size"]))
        cfg, main_result = GRID[best], results[best]
        pd.DataFrame(grid_rows).sort_values("macro_f1", ascending=False) \
            .to_csv(config.RESULTS_DIR / "mlp_grid.csv", index=False)
        print(f"best: {describe(cfg)}")
    print(f"\nsettings: {describe(cfg)}")

    # 2. source_id split (comparable with Hassan's models)
    train, test = split_by_source(data, args.split_file)
    eval_model = fit(cfg, train, feature_cols)
    pred = eval_model.predict(test[feature_cols])
    split_scores = {"accuracy": accuracy_score(test["label"], pred),
                    "macro_f1": f1_score(test["label"], pred, average="macro", zero_division=0)}
    print(f"\n[1] source_id split ({'from ' + args.split_file if args.split_file else 'stand-in, seed 42'}): "
          f"{len(train)} train rows, {len(test)} test rows")
    print(f"    accuracy {split_scores['accuracy']:.3f}, macro F1 {split_scores['macro_f1']:.3f}")
    split_recall = pd.Series(pred == test["label"].to_numpy(), index=test["label"]).groupby(level=0).mean()
    report = classification_report(test["label"], pred, zero_division=0)

    # 3. honest scores
    if main_folds and main_result is None:
        print(f"\nrunning {main_name}...")
        main_result = holdout_eval(cfg, data, feature_cols, main_folds, args.jobs)
    if main_result:
        print(f"[2] {main_name}: {len(main_result['letters'])} letters, "
              f"accuracy {main_result['accuracy']:.3f}, macro F1 {main_result['macro_f1']:.3f}")
    lovo = main_result if (main_folds and not has_ualpha) else None
    if has_ualpha and has_videos and args.lovo:
        print("\nrunning leave-one-video-out (OpenPose videos, UAlpha40 always in training)...")
        lovo = holdout_eval(cfg, data, feature_cols, video_folds(data), args.jobs)
    if lovo and lovo is not main_result:
        print(f"[3] leave-one-video-out: {len(lovo['letters'])} letters, "
              f"accuracy {lovo['accuracy']:.3f}, macro F1 {lovo['macro_f1']:.3f}")
    threshold = None
    if main_result:
        threshold = suggest_threshold(main_result["y_true"], main_result["y_pred"], main_result["conf"])
        print(f"    suggested app threshold {threshold['threshold']}: shown {threshold['share_shown']:.0%} "
              f"of the time, {threshold['accuracy_when_shown']:.0%} correct when shown")

    # 4. per-letter table and confusion matrix
    counts = originals.pivot_table(index="label", columns="dataset", values="source_id", aggfunc="size", fill_value=0)
    table = counts.rename(columns=lambda d: f"rows_{d}")
    groups = originals.groupby(["label", "dataset"])["group"].nunique().unstack(fill_value=0)
    if has_videos:
        table["openpose_videos"] = groups.get("openpose", 0)
    if has_ualpha:
        table["ualpha_signers"] = groups.get("ualpha", 0)
    table.insert(0, "roman", [roman(label) for label in table.index])
    table["split_recall"] = split_recall.reindex(table.index).round(3)
    for name, result in [("main", main_result), ("lovo", lovo if lovo is not main_result else None)]:
        if result:
            column = "lovo" if (name == "lovo" or not has_ualpha) else "unseen_signer"
            table[f"{column}_recall"] = recall_by_letter(result)
            table[f"{column}_confused_with"] = confusions_by_letter(result)
    table.index.name = "label"
    table.to_csv(config.RESULTS_DIR / "mlp_per_letter.csv", encoding="utf-8-sig")
    (config.RESULTS_DIR / "mlp_report.txt").write_text(report, encoding="utf-8")
    if main_result:
        save_confusion(main_result["y_true"], main_result["y_pred"], main_result["letters"],
                       config.RESULTS_DIR / "mlp_confusion.png", f"MLP, {main_name}")
        recall = recall_by_letter(main_result)
        weak = recall[recall < 0.7].sort_values()
        if len(weak):
            print(f"\nweak on {main_name} (under 70%):",
                  ", ".join(f"{label} {roman(label)} {r:.0%}" for label, r in weak.items()))
    else:
        save_confusion(test["label"], pred, labels, config.RESULTS_DIR / "mlp_confusion.png",
                       "MLP, source_id split")

    # 5. final model on every row, for the live app
    final_model = fit(cfg, data, feature_cols)
    joblib.dump(final_model, config.MODELS_DIR / "mlp.joblib")
    joblib.dump(eval_model, config.MODELS_DIR / "mlp_eval.joblib")

    card = {
        "model": "MLPClassifier in Pipeline(StandardScaler, MLPClassifier)",
        "files": {
            "mlp.joblib": "trained on all rows; use this in the live app",
            "mlp_eval.joblib": "trained on the training split only; use this for offline comparison",
        },
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "settings": {**cfg, "hidden_layer_sizes": list(cfg["hidden_layer_sizes"]),
                     "max_iter": 1000, "random_state": config.SEED},
        "letters": [str(c) for c in final_model.classes_],
        "feature_columns": feature_cols,
        "training_data": {
            "openpose": "processed_dataset/augmented_features.csv (labels stripped of U+202C)",
            "ualpha": None if not has_ualpha else (
                "processed_dataset/ualpha/new_augmented_features.csv (exact repeats dropped, "
                f"ى mapped to ی, x flipped: {config.UALPHA_FLIP_X})"),
        },
        "rows": {"original": data["is_original"].groupby(data["dataset"]).sum().astype(int).to_dict(),
                 "all": data["dataset"].value_counts().astype(int).to_dict()},
        "scores": {
            "source_id_split": {k: round(float(v), 4) for k, v in split_scores.items()}
            | {"split": args.split_file or "stand-in StratifiedGroupKFold(5), fold 0, seed 42"},
            "unseen_signers": scores(main_result) if has_ualpha else None,
            "leave_one_video_out": scores(lovo),
            "live": None,
        },
        "suggested_threshold": threshold,
    }
    (config.MODELS_DIR / "mlp.json").write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nsaved models/mlp.joblib, models/mlp_eval.joblib, models/mlp.json and results/mlp_*")


if __name__ == "__main__":
    main()
