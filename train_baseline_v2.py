"""
Phase 1: SisFall preprocessing + baseline fall detection model (v2).

Run:
    python -m pip install numpy scipy scikit-learn joblib
    python train_baseline_v2.py --data_dir "C:\\SisFall_dataset"
"""
import argparse
import glob
import os

import joblib
import numpy as np
from scipy.signal import decimate
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

ORIG_FS = 200
TARGET_FS = 50
DECIM = ORIG_FS // TARGET_FS
WIN_SEC = 3
WIN = WIN_SEC * TARGET_FS
STEP = WIN // 2


def load_file(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip().rstrip(";").strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            try:
                vals = [float(v.strip().rstrip(";")) for v in parts[:6]]
            except ValueError:
                continue
            rows.append(vals)

    if len(rows) < WIN * DECIM:
        return None

    data = np.array(rows, dtype=float)
    acc = data[:, 0:3] * (2 * 16 / 2 ** 13)
    gyro = data[:, 3:6] * (2 * 2000 / 2 ** 16)
    sig = np.hstack([acc, gyro])
    return decimate(sig, DECIM, axis=0, zero_phase=True)


def window_features(w):
    acc_mag = np.linalg.norm(w[:, 0:3], axis=1)
    gyro_mag = np.linalg.norm(w[:, 3:6], axis=1)
    chans = np.column_stack([w, acc_mag, gyro_mag])
    feats = [
        chans.mean(0),
        chans.std(0),
        chans.min(0),
        chans.max(0),
        chans.max(0) - chans.min(0),
        np.abs(np.diff(chans, axis=0)).mean(0),
    ]
    return np.concatenate(feats)


def build_dataset(data_dir):
    X, y, groups = [], [], []
    files = glob.glob(os.path.join(data_dir, "S*", "*.txt"))
    print("Files found:", len(files))
    if len(files) == 0:
        raise SystemExit("No files found. Check the data_dir path (it must contain SA01, SE01, ...).")

    skipped = 0
    for i, p in enumerate(files):
        name = os.path.basename(p)
        if name[0] not in ("D", "F"):
            continue
        parts = name.split("_")
        if len(parts) < 2:
            continue
        subject = parts[1]
        label = 1 if name[0] == "F" else 0

        try:
            sig = load_file(p)
        except Exception as e:
            skipped += 1
            print("Skipped", name, "->", e)
            continue
        if sig is None:
            skipped += 1
            continue

        for s in range(0, len(sig) - WIN + 1, STEP):
            w = sig[s:s + WIN]
            if label == 1 and np.linalg.norm(w[:, 0:3], axis=1).max() < 2.0:
                continue
            X.append(window_features(w))
            y.append(label)
            groups.append(subject)

        if (i + 1) % 500 == 0:
            print("Processed", i + 1, "/", len(files))

    print("Skipped files:", skipped)
    return np.array(X), np.array(y), np.array(groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    args = ap.parse_args()

    X, y, groups = build_dataset(args.data_dir)
    print("Windows:", len(y), "| Fall:", int(y.sum()), "| ADL:", int((y == 0).sum()))

    subjects = np.unique(groups)
    rng = np.random.RandomState(42)
    rng.shuffle(subjects)
    n_test = max(1, int(0.25 * len(subjects)))
    test_subj = set(subjects[:n_test])
    test_mask = np.array([g in test_subj for g in groups])

    clf = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42
    )
    clf.fit(X[~test_mask], y[~test_mask])
    pred = clf.predict(X[test_mask])

    print("\nTest subjects:", sorted(test_subj))
    print(confusion_matrix(y[test_mask], pred))
    print(classification_report(y[test_mask], pred, target_names=["ADL", "Fall"]))

    joblib.dump(clf, "rf_fall_baseline.joblib")
    print("Model saved: rf_fall_baseline.joblib")


if __name__ == "__main__":
    main()
