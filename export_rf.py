"""
Step 3: train a SMALLER Random Forest, export it to JSON for the Android app,
and create test vectors so the Kotlin code can be verified against Python.

Same folder as train_baseline_v2.py. Requires windows_cache.npz
(created earlier when you ran train_cnn.py). Run:
    python export_rf.py

Outputs:
    rf_model.json         -> goes into the Android app (assets folder)
    rf_test_vectors.json  -> used to check Kotlin gives the same results as Python
"""
import json
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from train_baseline_v2 import window_features

CACHE = "windows_cache.npz"

# (n_estimators, max_depth) options to compare
CONFIGS = [(30, 10), (50, 12), (50, 16), (100, 12)]


def features_of(X):
    return np.array([window_features(w.astype(np.float64)) for w in X])


def export_forest(clf, threshold=0.5):
    trees = []
    for est in clf.estimators_:
        t = est.tree_
        v = t.value[:, 0, :]
        p = v[:, 1] / v.sum(axis=1)          # probability of "fall" at each node
        trees.append({
            "f": t.feature.tolist(),          # feature index (-2 for leaves)
            "t": t.threshold.tolist(),        # go left if value <= threshold
            "l": t.children_left.tolist(),    # -1 for leaves
            "r": t.children_right.tolist(),
            "p": [round(float(x), 8) for x in p],
        })
    return {"n_features": 48, "threshold": threshold, "trees": trees}


def predict_json(model, x):
    """Python version of what the Android app will do."""
    x = np.float32(x)
    s = 0.0
    for tr in model["trees"]:
        n = 0
        while tr["l"][n] != -1:
            n = tr["l"][n] if float(x[tr["f"][n]]) <= tr["t"][n] else tr["r"][n]
        s += tr["p"][n]
    return s / len(model["trees"])


def total_nodes(clf):
    return sum(e.tree_.node_count for e in clf.estimators_)


def main():
    if not os.path.exists(CACHE):
        raise SystemExit("windows_cache.npz not found. Run train_cnn.py once first (it creates it).")

    d = np.load(CACHE, allow_pickle=True)
    X, y, groups = d["X"], d["y"], d["groups"]
    print("Windows:", len(y))

    # same subject split as before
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

    print("Computing features...")
    F = features_of(X)

    # 1) choose a config using the validation subjects
    print("\nComparing sizes (selection on validation subjects):")
    print("%-12s %-8s %-8s %-8s %-8s" % ("config", "prec", "recall", "f1", "nodes"))
    results = []
    for n_est, depth in CONFIGS:
        clf = RandomForestClassifier(
            n_estimators=n_est, max_depth=depth, min_samples_leaf=5,
            class_weight="balanced", n_jobs=-1, random_state=42)
        clf.fit(F[train_mask], y[train_mask])
        pred = clf.predict(F[val_mask])
        p, r, f, _ = precision_recall_fscore_support(
            y[val_mask], pred, labels=[1], zero_division=0)
        nodes = total_nodes(clf)
        results.append((f[0], nodes, n_est, depth))
        print("%-12s %-8.3f %-8.3f %-8.3f %-8d" % ("%d trees/d%d" % (n_est, depth), p[0], r[0], f[0], nodes))

    best_f1 = max(r[0] for r in results)
    # smallest model whose F1 is within 0.01 of the best
    ok = [r for r in results if r[0] >= best_f1 - 0.01]
    _, _, n_est, depth = min(ok, key=lambda r: r[1])
    print("\nChosen: %d trees, max depth %d" % (n_est, depth))

    # 2) final model on train + val, evaluated on test subjects
    final_mask = train_mask | val_mask
    clf = RandomForestClassifier(
        n_estimators=n_est, max_depth=depth, min_samples_leaf=5,
        class_weight="balanced", n_jobs=-1, random_state=42)
    clf.fit(F[final_mask], y[final_mask])
    pred = clf.predict(F[test_mask])
    print("\n=== TEST subjects:", sorted(test_subj))
    print(confusion_matrix(y[test_mask], pred))
    p, r, f, _ = precision_recall_fscore_support(y[test_mask], pred, labels=[1], zero_division=0)
    print("Fall -> precision %.3f | recall %.3f | f1 %.3f" % (p[0], r[0], f[0]))

    # 3) export + check that the JSON reproduces sklearn exactly
    model = export_forest(clf)
    with open("rf_model.json", "w") as fh:
        json.dump(model, fh)
    size_kb = os.path.getsize("rf_model.json") / 1024
    print("\nSaved rf_model.json (%.0f KB)" % size_kb)

    idx_test = np.where(test_mask)[0]
    check = np.random.RandomState(0).choice(idx_test, size=300, replace=False)
    sk = clf.predict_proba(F[check])[:, 1]
    js = np.array([predict_json(model, F[i]) for i in check])
    max_diff = float(np.abs(sk - js).max())
    print("Max difference JSON vs sklearn on 300 windows: %.2e" % max_diff)
    if max_diff > 1e-4:
        print("WARNING: export does not match sklearn. Send me this output.")

    # 4) test vectors for Kotlin
    r2 = np.random.RandomState(1)
    falls = r2.choice(idx_test[y[idx_test] == 1], size=10, replace=False)
    adls = r2.choice(idx_test[y[idx_test] == 0], size=10, replace=False)
    vectors = []
    for i in list(falls) + list(adls):
        vectors.append({
            "label": int(y[i]),
            "window": X[i].astype(np.float64).tolist(),     # 150 x 6 (ax,ay,az,gx,gy,gz)
            "features": F[i].tolist(),                      # 48 expected features
            "expected_prob": float(predict_json(model, F[i])),
        })
    with open("rf_test_vectors.json", "w") as fh:
        json.dump(vectors, fh)
    print("Saved rf_test_vectors.json (20 windows)")


if __name__ == "__main__":
    main()
