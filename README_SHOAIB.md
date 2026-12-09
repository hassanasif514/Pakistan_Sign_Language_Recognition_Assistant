# Shoaib Hussain Iqbal: MLP model and live app

## Setup
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt   # scikit-learn must be 1.9.1 so saved models load everywhere
```

## Live app (`app.py`)
```bash
python app.py                                  # uses models/mlp.joblib
python app.py --model models/svm.joblib        # any model in models/
python app.py --tester shoaib --condition room # labels for live-test logs
```
Keys: `q` quit, `m` next model in `models/` (models added while it runs are picked up), `n`/`b` next/previous target letter, `space` log a live-test trial to `results/live_results.csv`, `c` save the current features with the target letter to `processed_dataset/live_samples.csv`, `t` hide/show the top 3.

It shows the smoothed letter (majority vote over the last 10 frames, at least 6 votes with confidence 0.6 or more, otherwise "unknown"), the top 3 letters with confidence, FPS and the model name. Urdu letters are drawn with PIL; if no Urdu-capable font is found, Roman names are shown (`--font path.ttf` to choose one). Options: `--threshold`, `--window`, `--min-votes`, `--any-hand`, `--no-mirror`, `--camera`.

### Plugging in a model (for Hassan's KNN/SVM/RF)
Save it as `models/<name>.joblib`. The app accepts any fitted scikit-learn classifier or Pipeline that:
- takes the 57 features from `camera_pipeline.extract_features`, in `camera_pipeline.feature_columns` order (DataFrame or numpy both work),
- does its own scaling (put the `StandardScaler` inside the Pipeline),
- has `predict_proba` for real confidences (`SVC(probability=True)`); without it the app falls back to `decision_function` or `predict`.

Labels can be the Urdu letters with or without the hidden U+202C. Check a model with `python tools/check_mlp.py models/<name>.joblib`.

## MLP (`train_mlp.py`)
- `python train_mlp.py` trains on the OpenPose video data plus UAlpha40 (if `processed_dataset/ualpha/` exists): 39 letters, about 3 minutes. `--tune` runs the grid search (about 20 minutes), `--signs` trains on a subset, `--no-ualpha` uses the video data only, `--lovo` adds the leave-one-video-out score, `--split-file` uses a shared train/test split (`source_id,split`).
- UAlpha40 handling: ى is mapped to ی, exact repeat rows are dropped (the Gaaf folder has about 1,100), and x is flipped back because `ualpha_extraction.py` mirrors hands compared with `camera_pipeline.py` (see `config.UALPHA_FLIP_X`).
- Saves `models/mlp.joblib` (all rows, for the app), `models/mlp_eval.joblib` (training split only, for offline comparison), `models/mlp.json` (letters, feature order, settings, versions, scores) and `results/mlp_*`.
- Scores: source_id split 96.8%; unseen UAlpha40 signers 95.3% (macro F1 0.943, the honest number); leave-one-video-out on the old videos 80.5%. ط and ڈ are confused with each other about half the time.
- `tools/make_video_ids.py` makes `processed_dataset/video_ids.csv` (which video each `features.csv` row came from).
