"""Live PSL alphabet recognition (Task 5).

Webcam -> MediaPipe hand landmarks -> camera_pipeline.extract_features()
-> any trained model in models/ -> smoothed letter on screen.

Run from the repo root:
    python app.py                                # models/mlp.joblib
    python app.py --model models/svm.joblib      # any model in models/
    python app.py --model signer_models/psl_model.joblib   # Hassan's selected SVM
    python app.py --condition room --tester shoaib   # labels for live-test logs

Keys:
    q        quit
    m        switch to the next model in models/ or signer_models/ (new files are picked up)
    n / b    next / previous target letter (for logging and capture)
    space    log one live-test trial: target vs what's on screen
             -> results/live_results.csv
    c        save the current features with the target letter
             -> processed_dataset/live_samples.csv
    t        hide / show the top 3 letters
    f        flip x-mirroring of the camera features for the current model
             (to confirm a model's orientation during live tests)

Plugging in a model (Hassan's KNN/SVM/RF or any other): save it to
models/<name>.joblib as a fitted scikit-learn estimator or Pipeline that takes
the 57 camera_pipeline features in camera_pipeline.feature_columns order and
does its own scaling (put the scaler inside the Pipeline). predict_proba is
used when the model has it (SVC needs probability=True); otherwise the app
falls back to decision_function or predict. Labels can be the Urdu letters
(with or without the hidden U+202C) or anything str() can show. Models whose
labels are UAlpha class ids (Hassan's signer_models/) are read through the
class_id_mapping.csv beside them and get x flipped to UAlpha's orientation.
"""
import argparse
import collections
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # camera_pipeline loads its files relative to the repo root

import cv2  # noqa: E402
import joblib  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mediapipe.tasks import python as mp_python  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import camera_pipeline as cp  # noqa: E402
import config  # noqa: E402

LIVE_RESULTS_CSV = config.RESULTS_DIR / "live_results.csv"
LIVE_RESULTS_HEADER = ["time", "model", "tester", "condition", "true", "shown", "top1", "top1_conf",
                       "threshold", "window", "x_mirrored"]
LIVE_SAMPLES_CSV = ROOT / "processed_dataset" / "live_samples.csv"

# Urdu letters and English text are drawn with separate fonts, because Urdu
# fonts (e.g. Noto Nastaliq) often have no English letters and show boxes.
URDU_FONTS = [
    "/usr/share/fonts/**/NotoNaskhArabic*.ttf",
    "/usr/share/fonts/**/NotoSansArabic*.ttf",
    "/usr/share/fonts/**/NotoNastaliqUrdu*.ttf",
    "/usr/share/fonts/**/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
]
LATIN_FONTS = [
    "/usr/share/fonts/**/DejaVuSans.ttf",
    "/usr/share/fonts/**/LiberationSans-Regular.ttf",
    "/usr/share/fonts/**/NotoSans-Regular.ttf",
    "/usr/share/fonts/**/NotoSans[[]*.ttf",
    "/usr/share/fonts/**/AdwaitaSans-Regular.ttf",
    "/usr/share/fonts/**/Cantarell*.otf",
    "C:/Windows/Fonts/arial.ttf",
    "/Library/Fonts/Arial.ttf",
]


X_SIGN = np.array([-1.0 if c.endswith("_x") else 1.0 for c in cp.feature_columns])


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def clean(label):
    return str(label).replace(config.HIDDEN_LABEL_CHAR, "").strip()


class LiveModel:
    """Wraps any fitted scikit-learn classifier so the app can treat them the same."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.stem
        self.model = joblib.load(self.path)
        n_features = getattr(self.model, "n_features_in_", len(cp.feature_columns))
        if n_features != len(cp.feature_columns):
            raise ValueError(f"{self.path.name} expects {n_features} features, the camera gives "
                             f"{len(cp.feature_columns)}")
        names = getattr(self.model, "feature_names_in_", None)
        if names is not None and list(names) != list(cp.feature_columns):
            raise ValueError(f"{self.path.name} was trained with different feature columns")
        self.use_frame = names is not None
        self.flip_x = False
        if all(isinstance(c, (int, np.integer)) for c in self.model.classes_):
            # Hassan's models (model_training/) predict UAlpha class ids and were trained on
            # UAlpha rows as-is, which are mirrored compared with the camera (see config.UALPHA_FLIP_X)
            mapping = pd.read_csv(self.path.parent / "class_id_mapping.csv", encoding="utf-8-sig")
            urdu = dict(zip(mapping["class_id"], mapping["urdu_label"]))
            self.classes = [clean(config.UALPHA_LABEL_FIX.get(urdu[c], urdu[c])) for c in self.model.classes_]
            self.flip_x = config.UALPHA_FLIP_X
        else:
            self.classes = [clean(c) for c in self.model.classes_]

    def predict(self, features):
        """Return (labels, probabilities) for one 1x57 feature vector."""
        if self.flip_x:
            features = features * X_SIGN
        x = pd.DataFrame(features, columns=cp.feature_columns) if self.use_frame else features
        if hasattr(self.model, "predict_proba"):
            try:
                return self.classes, self.model.predict_proba(x)[0]
            except AttributeError:  # e.g. SVC(probability=False) exposes it but can't use it
                pass
        if hasattr(self.model, "decision_function"):
            scores = np.atleast_1d(self.model.decision_function(x)[0]).astype(float)
            if len(scores) == len(self.classes):
                scores = np.exp(scores - scores.max())
                return self.classes, scores / scores.sum()
        label = clean(self.model.predict(x)[0])
        return self.classes, np.array([1.0 if c == label else 0.0 for c in self.classes])


def find_models():
    return sorted(config.MODELS_DIR.glob("*.joblib")) + sorted(config.SIGNER_MODELS_DIR.glob("*.joblib"))


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------
class Smoother:
    """Majority vote over the last few confident predictions."""

    def __init__(self, window, min_votes, threshold):
        self.votes = collections.deque(maxlen=window)
        self.min_votes = min_votes
        self.threshold = threshold

    def update(self, label, confidence):
        self.votes.append(label if (label is not None and confidence >= self.threshold) else None)
        counts = collections.Counter(v for v in self.votes if v is not None)
        if counts:
            best, n = counts.most_common(1)[0]
            if n >= self.min_votes:
                return best
        return None

    def reset(self):
        self.votes.clear()


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def find_font(candidates, path=None):
    if path:
        return path
    import glob
    for pattern in candidates:
        hits = sorted(glob.glob(pattern, recursive=True), key=lambda h: ("Regular" not in h, "Bold" in h, h))
        if hits:
            return hits[0]
    return None


def is_urdu(ch):
    return "\u0600" <= ch <= "\u06ff" or "\ufb50" <= ch <= "\ufeff"


class Painter:
    """Draws text with PIL (cv2.putText can't draw Urdu). Each text is split into
    Urdu and non-Urdu runs, drawn with the matching font."""

    def __init__(self, urdu_font, latin_font):
        self.paths = {"urdu": urdu_font, "latin": latin_font}
        self.fonts = {}

    def font(self, kind, size):
        key = (kind, size)
        if key not in self.fonts:
            try:
                self.fonts[key] = ImageFont.truetype(self.paths[kind], size) if self.paths[kind] else None
            except OSError:
                self.fonts[key] = None
        return self.fonts[key]

    @staticmethod
    def runs(text):
        out = []
        for ch in text:
            kind = "urdu" if is_urdu(ch) else "latin"
            if out and out[-1][0] == kind:  # spaces count as English so they stay in place
                out[-1][1] += ch
            else:
                out.append([kind, ch])
        return out

    def draw(self, frame, items):
        """items: list of (text, (x, y), size, (b, g, r))."""
        if self.font("latin", 20) is None:  # no usable fonts: plain OpenCV, English only
            for text, (x, y), size, color in items:
                ascii_text = text.encode("ascii", "ignore").decode().strip() or "?"
                cv2.putText(frame, ascii_text, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, size / 40, color, 2)
            return
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        for text, (x, y), size, (b, g, r) in items:
            for kind, run in self.runs(text):
                font = self.font(kind, size) or self.font("latin", size)
                draw.text((x + 2, y + 2), run, font=font, fill=(0, 0, 0))
                draw.text((x, y), run, font=font, fill=(r, g, b))
                x += int(draw.textlength(run, font=font))
        frame[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def letter_text(label, urdu_ok):
    if label is None:
        return "unknown"
    roman = config.ROMAN.get(label, label)
    return f"{roman}  {label}" if urdu_ok else roman


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def append_row(path, header, row):
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if new:
            writer.writerow(header)
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Frame processing (kept separate from the camera loop so it can be tested on photos)
# ---------------------------------------------------------------------------
def pick_hand(result, hands):
    """Same rule as camera_pipeline.py: the first hand MediaPipe labels as one of `hands`."""
    for i, handedness in enumerate(result.handedness):
        if handedness and handedness[0].category_name in hands:
            return result.hand_landmarks[i], handedness[0].category_name
    return None, None


def analyse(frame, result, model, hands):
    """Return (landmarks, features, top-3 [(label, p)], status)."""
    landmarks, hand = pick_hand(result, hands)
    if landmarks is None:
        return None, None, [], f"no {'/'.join(h.lower() for h in hands)} hand"
    height, width = frame.shape[:2]
    features = cp.extract_features(landmarks, width, height)
    if features is None:
        return landmarks, None, [], "invalid landmarks"
    labels, proba = model.predict(features)
    top = np.argsort(proba)[::-1][:3]
    return landmarks, features, [(labels[k], float(proba[k])) for k in top], f"{hand} hand"


def make_detector(running_mode):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=cp.MODEL_PATH),
        running_mode=running_mode,
        num_hands=2,
        min_hand_detection_confidence=cp.MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=cp.MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=cp.MIN_TRACKING_CONFIDENCE,
    )
    return vision.HandLandmarker.create_from_options(options)


def to_mp_image(frame):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(config.MODELS_DIR / "mlp.joblib"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.6, help="below this confidence a frame doesn't vote")
    parser.add_argument("--window", type=int, default=10, help="frames in the majority vote")
    parser.add_argument("--min-votes", type=int, default=6, help="votes needed to show a letter")
    parser.add_argument("--any-hand", action="store_true", help="accept MediaPipe's Left label as well as Right")
    parser.add_argument("--no-mirror", action="store_true", help="show the camera image unmirrored")
    parser.add_argument("--font", help="path to a .ttf/.otf that can draw Urdu")
    parser.add_argument("--latin-font", help="path to a .ttf/.otf for English text")
    parser.add_argument("--condition", default="normal", help="lighting/room label for live_results.csv")
    parser.add_argument("--tester", default="", help="who is signing, for live_results.csv")
    args = parser.parse_args()

    model_paths = find_models()
    model = LiveModel(args.model)
    print(f"model: {model.path} ({len(model.classes)} letters)")
    print(f"models available (press m): {', '.join(p.stem for p in model_paths) or 'none'}")

    urdu_font = find_font(URDU_FONTS, args.font)
    latin_font = find_font(LATIN_FONTS, args.latin_font)
    painter = Painter(urdu_font, latin_font)
    urdu_ok = urdu_font is not None and latin_font is not None
    print(f"fonts: Urdu {urdu_font or 'none (showing Roman names)'}, English {latin_font or 'none'}")

    hands = ("Right", "Left") if args.any_hand else ("Right",)
    smoother = Smoother(args.window, args.min_votes, args.threshold)
    results_csv = LIVE_RESULTS_CSV
    if results_csv.exists():
        with open(results_csv, encoding="utf-8") as f:
            if f.readline().strip().split(",") != LIVE_RESULTS_HEADER:
                results_csv = config.RESULTS_DIR / "live_results_v2.csv"  # old file has no x_mirrored column
    targets = sorted(model.classes, key=lambda c: config.ROMAN.get(c, c))
    target_index = 0
    show_top = True
    message, message_until = "", 0.0

    with make_detector(vision.RunningMode.VIDEO) as detector:
        camera = cv2.VideoCapture(args.camera)
        if not camera.isOpened():
            sys.exit("could not open webcam (try --camera 1)")
        print("camera started. keys: q quit, m model, n/b target, space log, c capture, t top-3")

        last_timestamp, last_time, fps = 0, time.time(), 0.0
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            last_timestamp = max(int(time.monotonic() * 1000), last_timestamp + 1)
            result = detector.detect_for_video(to_mp_image(frame), last_timestamp)
            landmarks, features, top, status = analyse(frame, result, model, hands)
            shown = smoother.update(top[0][0] if top else None, top[0][1] if top else 0.0)

            # draw: skeleton on the raw frame, then mirror for display, then text
            if landmarks is not None:
                cp.draw_hand(frame, landmarks)
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
            last_time = now
            target = targets[target_index] if targets else None
            green, grey, white, yellow = (80, 220, 80), (170, 170, 170), (255, 255, 255), (0, 220, 255)
            items = [
                (letter_text(shown, urdu_ok), (20, 15), 64, green if shown else grey),
                (f"{status}   {fps:.0f} fps   model: {model.name}{' (x mirrored)' if model.flip_x else ''}",
                 (20, 105), 20, white),
                (f"target (n/b): {letter_text(target, urdu_ok)}", (20, frame.shape[0] - 45), 26, yellow),
            ]
            if show_top:
                for row, (label, p) in enumerate(top):
                    items.append((f"{letter_text(label, urdu_ok)}  {p:.2f}", (20, 140 + 32 * row), 24, white))
            if now < message_until:
                items.append((message, (20, frame.shape[0] - 85), 24, green))
            painter.draw(frame, items)
            cv2.imshow("PSL alphabet recognition (q to quit)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("m"):
                model_paths = find_models()  # pick up models added while running
                if model_paths:
                    names = [p.resolve() for p in model_paths]
                    i = names.index(model.path.resolve()) + 1 if model.path.resolve() in names else 0
                    try:
                        model = LiveModel(model_paths[i % len(model_paths)])
                        message = f"model: {model.name}"
                    except Exception as error:  # a broken model file shouldn't end the demo
                        message = f"can't load {model_paths[i % len(model_paths)].name}: {error}"
                        print(message)
                    targets = sorted(model.classes, key=lambda c: config.ROMAN.get(c, c))
                    target_index %= max(len(targets), 1)
                    smoother.reset()
                    message_until = now + 2
            elif key in (ord("n"), ord("b")) and targets:
                target_index = (target_index + (1 if key == ord("n") else -1)) % len(targets)
            elif key == ord(" ") and target:
                append_row(results_csv, LIVE_RESULTS_HEADER,
                           [datetime.now().isoformat(timespec="seconds"), model.name, args.tester, args.condition,
                            target, shown or "unknown", top[0][0] if top else "", f"{top[0][1]:.3f}" if top else "",
                            args.threshold, args.window, model.flip_x])
                correct = shown == target
                message = f"logged: {config.ROMAN.get(target, target)} -> " \
                          f"{config.ROMAN.get(shown, shown) if shown else 'unknown'} ({'right' if correct else 'wrong'})"
                message_until = now + 1.5
            elif key == ord("c") and target:
                if features is None:
                    message = "no hand to capture"
                else:
                    append_row(LIVE_SAMPLES_CSV, ["label", *cp.feature_columns, "tester", "time"],
                               [target, *features[0].tolist(), args.tester, datetime.now().isoformat(timespec="seconds")])
                    message = f"captured {config.ROMAN.get(target, target)}"
                message_until = now + 1.0
            elif key == ord("t"):
                show_top = not show_top
            elif key == ord("f"):
                model.flip_x = not model.flip_x
                smoother.reset()
                message, message_until = f"x mirrored: {model.flip_x}", now + 2

        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
