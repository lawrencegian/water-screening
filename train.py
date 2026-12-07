"""
train.py - Water screening model (Kenya IoT water quality dataset)

Task   : binary classification. Positive class (1) = "Needs treatment" (Unsafe),
         because missing an unsafe sample is the costliest error.
Data   : kenya_water_quality.csv  (pH, TDS_ppm, Turbidity_NTU, Temperature_C, Label)
Split  : the file is ordered in 40 blocks of 2,520 rows (12 Safe, 28 Unsafe).
         Neighbouring rows are near-identical, so we split BY BLOCK, never by row.
         NOTE: this relies on the CSV keeping its original row order.

Run    : python train.py
Output : model.joblib, model_meta.json, results.json, confusion_matrix.png,
         feature_importance.png
"""
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
SEED = 42
BLOCK = 2520
FEATURES = ["pH", "TDS_ppm", "Turbidity_NTU", "Temperature_C"]

# ------------------------------------------------------------------ data
df = pd.read_csv("kenya_water_quality.csv")
assert len(df) == 100800 and df.isna().sum().sum() == 0, "unexpected file"
y = (df["Label"] == "Unsafe").astype(int).values      # 1 = needs treatment
X = df[FEATURES]
blocks = np.arange(len(df)) // BLOCK

# Hold out whole blocks: 2 of 12 Safe blocks + 6 of 28 Unsafe blocks (20%)
rng = np.random.default_rng(SEED)
block_label = pd.Series(y).groupby(blocks).first()
safe_b = block_label[block_label == 0].index.values
unsafe_b = block_label[block_label == 1].index.values
test_blocks = np.r_[rng.choice(safe_b, 2, replace=False),
                    rng.choice(unsafe_b, 6, replace=False)]
is_test = np.isin(blocks, test_blocks)
Xtr, Xte, ytr, yte = X[~is_test], X[is_test], y[~is_test], y[is_test]
gtr = blocks[~is_test]
print(f"train rows {len(Xtr):,} | test rows {len(Xte):,} | "
      f"test blocks {sorted(test_blocks.tolist())}")


# --------------------------------------------------------------- helpers
def metrics(model, Xt, yt):
    pred = model.predict(Xt)
    try:
        auc = roc_auc_score(yt, model.predict_proba(Xt)[:, 1])
    except Exception:
        auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(accuracy_score(yt, pred), 4),
        "precision_unsafe": round(precision_score(yt, pred, zero_division=0), 4),
        "recall_unsafe": round(recall_score(yt, pred, zero_division=0), 4),
        "f1_unsafe": round(f1_score(yt, pred, zero_division=0), 4),
        "recall_safe": round(recall_score(yt, pred, pos_label=0, zero_division=0), 4),
        "roc_auc": round(auc, 4),
        "confusion": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }


class TDSRule:
    """Rule baseline: Unsafe if TDS > threshold (threshold learned on train)."""
    def fit(self, X, y):
        stump = DecisionTreeClassifier(max_depth=1, random_state=SEED)
        stump.fit(X[["TDS_ppm"]], y)
        self.threshold_ = float(stump.tree_.threshold[0])
        return self
    def predict(self, X):
        return (X["TDS_ppm"].values > self.threshold_).astype(int)
    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.c_[1 - p, p]


models = {
    "Majority class":       DummyClassifier(strategy="most_frequent"),
    "TDS threshold rule":   TDSRule(),
    "Logistic Regression":  make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Decision Tree":        DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                   random_state=SEED),
    "Random Forest":        RandomForestClassifier(n_estimators=200, max_depth=12,
                                class_weight="balanced", random_state=SEED, n_jobs=-1),
}

# ------------------------------------------- 1) model comparison (test set)
results = {"split": {"train_rows": int(len(Xtr)), "test_rows": int(len(Xte)),
                     "test_blocks": sorted(int(b) for b in test_blocks),
                     "test_unsafe_share": round(float(yte.mean()), 3)}}
fitted, cv_f1 = {}, {}
gkf = GroupKFold(n_splits=5)
print("\n=== Model comparison (held-out blocks) ===")
for name, m in models.items():
    m.fit(Xtr, ytr)
    fitted[name] = m
    r = metrics(m, Xte, yte)
    if name in ("Logistic Regression", "Decision Tree", "Random Forest"):
        cv_f1[name] = float(cross_val_score(clone(m), Xtr, ytr, groups=gtr, cv=gkf,
                                            scoring="f1").mean())
        r["cv_f1_unsafe_grouped"] = round(cv_f1[name], 4)
    results[name] = r
    print(f"{name:20s} acc {r['accuracy']:.4f} | recall(unsafe) {r['recall_unsafe']:.4f} "
          f"| precision {r['precision_unsafe']:.4f} | F1 {r['f1_unsafe']:.4f} "
          f"| FN {r['confusion']['FN']}")
results["TDS threshold rule"]["threshold_ppm"] = round(fitted["TDS threshold rule"].threshold_, 2)

# ----------------------------------- 2) feature ablation (does ML add value?)
subsets = {
    "All 4 features":            FEATURES,
    "Without TDS":               ["pH", "Turbidity_NTU", "Temperature_C"],
    "Without TDS & turbidity":   ["pH", "Temperature_C"],
    "TDS only":                  ["TDS_ppm"],
    "Turbidity only":            ["Turbidity_NTU"],
}
ablation = {}
print("\n=== Feature ablation (Random Forest vs Logistic Regression) ===")
for sname, cols in subsets.items():
    ablation[sname] = {}
    for mname in ("Logistic Regression", "Random Forest"):
        m = clone(models[mname]).fit(Xtr[cols], ytr)
        r = metrics(m, Xte[cols], yte)
        ablation[sname][mname] = {k: r[k] for k in ("accuracy", "recall_unsafe", "f1_unsafe")}
    a = ablation[sname]
    print(f"{sname:26s} LogReg F1 {a['Logistic Regression']['f1_unsafe']:.4f} | "
          f"RF F1 {a['Random Forest']['f1_unsafe']:.4f} | "
          f"RF acc {a['Random Forest']['accuracy']:.4f}")
results["ablation"] = ablation

# ----------------------------------------- 3) robustness to sensor noise
noise = {}
print("\n=== Robustness: Gaussian noise added to test inputs (x std of each feature) ===")
std = Xtr.std()
for level in (0.0, 0.1, 0.25, 0.5, 1.0):
    Xn = Xte + rng.normal(0, 1, Xte.shape) * std.values * level
    noise[str(level)] = {}
    for mname in ("TDS threshold rule", "Logistic Regression", "Random Forest"):
        r = metrics(fitted[mname], Xn, yte)
        noise[str(level)][mname] = {"accuracy": r["accuracy"], "f1_unsafe": r["f1_unsafe"]}
    n = noise[str(level)]
    print(f"noise {level:<4} rule F1 {n['TDS threshold rule']['f1_unsafe']:.4f} | "
          f"LogReg F1 {n['Logistic Regression']['f1_unsafe']:.4f} | "
          f"RF F1 {n['Random Forest']['f1_unsafe']:.4f}")
results["noise_robustness"] = noise

# --------------------------------------- 4) pick best model (by train CV!)
# Selection uses grouped CV on the TRAINING data only, never the test set.
# If models are within 0.001 F1 of each other, prefer the simpler one.
order = ["Logistic Regression", "Decision Tree", "Random Forest"]
best_f1 = max(cv_f1.values())
best = next(n for n in order if cv_f1[n] >= best_f1 - 0.001)
print(f"\nSelected model: {best} (grouped-CV F1 {cv_f1[best]:.4f})")
results["selected_model"] = best

final = clone(models[best]).fit(Xtr, ytr)
rf = fitted["Random Forest"]
results["rf_feature_importance"] = {f: round(float(v), 4)
                                    for f, v in zip(FEATURES, rf.feature_importances_)}
print("RF feature importance:", results["rf_feature_importance"])

joblib.dump(final, "model.joblib")
meta = {
    "model": best,
    "features": FEATURES,
    "positive_class": "Unsafe (needs treatment) = 1",
    "feature_ranges_train": {f: [round(float(Xtr[f].min()), 2), round(float(Xtr[f].max()), 2)]
                             for f in FEATURES},
    "tds_rule_threshold_ppm": results["TDS threshold rule"]["threshold_ppm"],
    "test_metrics": results[best],
}
json.dump(meta, open("model_meta.json", "w"), indent=2)
json.dump(results, open("results.json", "w"), indent=2)

# -------------------------------------------------------------- figures
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = results[best]["confusion"]
    cm = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Safe", "Unsafe"]); ax.set_yticks([0, 1], ["Safe", "Unsafe"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{best} - test set")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig("confusion_matrix.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3))
    imp = results["rf_feature_importance"]
    ax.barh(list(imp.keys()), list(imp.values()), color="#2b6cb0")
    ax.set_xlabel("Importance"); ax.set_title("Random Forest feature importance")
    fig.tight_layout(); fig.savefig("feature_importance.png", dpi=150); plt.close(fig)
except Exception as e:
    print("(figures skipped:", e, ")")

print("\nSaved: model.joblib, model_meta.json, results.json, confusion_matrix.png, feature_importance.png")
