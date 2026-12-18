"""
CNN v2: softer class weights + decision threshold tuned on validation subjects.

Same folder as train_cnn.py and train_baseline_v2.py. Run:
    python train_cnn_v2.py --data_dir "C:\\Users\\Lenovo-User\\Downloads\\SisFall_dataset"

Outputs:
    fall_cnn_v2.tflite
    norm_params_v2.json   (includes the chosen "threshold" the app must use)
"""
import argparse
import json

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve

from train_cnn import build_model, build_windows


def pick_threshold(y_val, p_val, min_recall=0.90):
    """Highest-F1 threshold, among those that keep recall >= min_recall."""
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    ok = rec >= min_recall
    if not ok.any():
        ok = np.ones_like(ok, dtype=bool)
    best = np.argmax(np.where(ok, f1, -1))
    return float(thr[best])


def report(name, y_true, prob, th):
    pred = (prob >= th).astype(int)
    print("\n=== %s (threshold = %.3f) ===" % (name, th))
    print(confusion_matrix(y_true, pred))
    print(classification_report(y_true, pred, target_names=["ADL", "Fall"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    X, y, groups = build_windows(args.data_dir)
    print("Windows:", len(y), "| Fall:", int(y.sum()), "| ADL:", int((y == 0).sum()))

    # identical subject split to the baseline
    subjects = np.unique(groups)
    rng = np.random.RandomState(42)
    rng.shuffle(subjects)
    n_test = max(1, int(0.25 * len(subjects)))
    test_subj = set(subjects[:n_test])
    rest = subjects[n_test:]
    n_val = max(1, int(0.15 * len(rest)))
    val_subj = set(rest[:n_val])

    test_mask = np.array([g in test_subj for g in groups])
    val_mask = np.array([g in val_subj for g in groups])
    train_mask = ~(test_mask | val_mask)

    mean = X[train_mask].mean(axis=(0, 1))
    std = X[train_mask].std(axis=(0, 1)) + 1e-6
    Xn = (X - mean) / std

    n_fall = y[train_mask].sum()
    n_adl = (y[train_mask] == 0).sum()
    w_fall = float(np.sqrt(n_adl / max(n_fall, 1)))   # softer than the full ratio
    class_weight = {0: 1.0, 1: w_fall}
    print("Class weights:", class_weight)

    model = build_model(Xn.shape[1:])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )
    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc", mode="max", patience=6, restore_best_weights=True)
    model.fit(
        Xn[train_mask], y[train_mask],
        validation_data=(Xn[val_mask], y[val_mask]),
        epochs=args.epochs, batch_size=128,
        class_weight=class_weight, callbacks=[early], verbose=2,
    )

    p_val = model.predict(Xn[val_mask], verbose=0).ravel()
    p_test = model.predict(Xn[test_mask], verbose=0).ravel()

    th = pick_threshold(y[val_mask], p_val)
    print("\nTest subjects:", sorted(test_subj))
    report("TEST @ 0.5", y[test_mask], p_test, 0.5)
    report("TEST @ tuned threshold", y[test_mask], p_test, th)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    with open("fall_cnn_v2.tflite", "wb") as f:
        f.write(tflite_model)
    with open("norm_params_v2.json", "w") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist(),
                   "window": 150, "channels": 6, "fs": 50,
                   "threshold": th}, f, indent=2)
    print("Saved: fall_cnn_v2.tflite (%.1f KB), norm_params_v2.json" % (len(tflite_model) / 1024))


if __name__ == "__main__":
    main()
