"""
train.py - Optimized end-to-end training script for the Invoice Expense Classifier.

Improvements over v1
--------------------
* Tries multiple classifiers (LR, LinearSVC, RandomForest, GradientBoosting)
  and selects the best-performing one automatically.
* GridSearchCV + StratifiedKFold for robust hyper-parameter tuning.
* Uses FeatureUnion to combine Word TF-IDF and Char TF-IDF features.
* Saves a JSON metrics report (models/metrics.json) for the Streamlit dashboard.
* All key constants are at the top for easy tweaking.

Usage
-----
    python training/train.py
"""

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from app.preprocess import preprocess_batch

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
DATA_PATH       = PROJECT_ROOT / "data" / "invoice_expense_classification_dataset_1000.csv"
MODELS_DIR      = PROJECT_ROOT / "models"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"
MODEL_PATH      = MODELS_DIR / "model.pkl"
METRICS_PATH    = MODELS_DIR / "metrics.json"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

TEST_SIZE   = 0.2
RANDOM_SEED = 42
CV_FOLDS    = 5          # StratifiedKFold folds for cross-validation

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
SEP = "=" * 65

def banner(title: str) -> None:
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


# ---------------------------------------------------------------------------
# 1. Load & validate data
# ---------------------------------------------------------------------------
banner("Step 1 â€” Loading dataset")

if not DATA_PATH.exists():
    print(f"[ERROR] Dataset not found at {DATA_PATH}")
    print("Run `python data/generate_data.py` first.")
    sys.exit(1)

df = pd.read_csv(DATA_PATH)
print(f"  Loaded {len(df)} rows  |  columns: {list(df.columns)}")

before = len(df)
df.dropna(subset=["text", "category"], inplace=True)
df = df[df["text"].str.strip() != ""]
print(f"  Dropped {before - len(df)} invalid rows â†’ {len(df)} usable rows")

print("\n  Category distribution:")
vc = df["category"].value_counts()
for cat, cnt in vc.items():
    bar = "â–ˆ" * int(cnt / vc.max() * 30)
    print(f"    {cat:<22} {cnt:>4}  {bar}")

# ---------------------------------------------------------------------------
# 2. Preprocess text
# ---------------------------------------------------------------------------
banner("Step 2 â€” Preprocessing text")

df["clean_text"] = preprocess_batch(df["text"].tolist())
df = df[df["clean_text"].str.strip() != ""]
print(f"  After cleaning: {len(df)} rows remain")
sample = df.iloc[0]
print(f"  Sample: '{sample['text']}'\n       â†’ '{sample['clean_text']}'")

# ---------------------------------------------------------------------------
# 3. Train / test split
# ---------------------------------------------------------------------------
banner(f"Step 3 â€” Train / test split ({int((1-TEST_SIZE)*100)}% / {int(TEST_SIZE*100)}%, stratified)")

X = df["clean_text"].values
y = df["category"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)
print(f"  Training samples : {len(X_train)}")
print(f"  Test samples     : {len(X_test)}")

# ---------------------------------------------------------------------------
# 4. Build TF-IDF FeatureUnion (word n-grams + char n-grams)
# ---------------------------------------------------------------------------
banner("Step 4 â€” Fitting FeatureUnion Vectorizer")

vectorizer = FeatureUnion([
    ("word", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 3),       # unigrams, bigrams, trigrams
        max_features=10_000,
        min_df=1,
        sublinear_tf=True,
    )),
    ("char", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=10_000,
        min_df=2,
        sublinear_tf=True,
    ))
])

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

print(f"  Combined features: {X_train_vec.shape[1]:,}")

# ---------------------------------------------------------------------------
# 5. Train & compare multiple classifiers
# ---------------------------------------------------------------------------
banner("Step 5 â€” Evaluating multiple classifiers (5-fold CV)")

CANDIDATES = {
    "Logistic Regression": LogisticRegression(
        C=5.0, max_iter=2_000, solver="lbfgs",
        multi_class="auto", random_state=RANDOM_SEED,
    ),
    "LinearSVC": LinearSVC(
        C=1.0, max_iter=3_000, random_state=RANDOM_SEED,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=1,
        random_state=RANDOM_SEED, n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=5,
        random_state=RANDOM_SEED,
    ),
}

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
cv_results = {}

for name, clf in CANDIDATES.items():
    t0 = time.time()
    scores = cross_val_score(clf, X_train_vec, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    elapsed = time.time() - t0
    mean, std = scores.mean(), scores.std()
    cv_results[name] = {"mean": mean, "std": std, "scores": scores.tolist()}
    print(f"  {name:<24}  CV acc = {mean:.4f} Â± {std:.4f}  ({elapsed:.1f}s)")

best_name = max(cv_results, key=lambda k: cv_results[k]["mean"])
print(f"\n  âœ”  Best model: {best_name}  (CV acc = {cv_results[best_name]['mean']:.4f})")

# ---------------------------------------------------------------------------
# 6. Hyper-parameter tuning for the winning model
# ---------------------------------------------------------------------------
banner(f"Step 6 â€” GridSearchCV on {best_name}")

PARAM_GRIDS = {
    "Logistic Regression": {
        "C": [1.0, 5.0, 10.0, 20.0],
        "solver": ["lbfgs"],
    },
    "LinearSVC": {
        "C": [0.1, 0.5, 1.0, 5.0],
    },
    "Random Forest": {
        "n_estimators": [200, 300],
        "max_features": ["sqrt"],
    },
    "Gradient Boosting": {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1, 0.2],
    },
}

base_clf   = CANDIDATES[best_name]
param_grid = PARAM_GRIDS[best_name]

grid_search = GridSearchCV(
    base_clf, param_grid,
    cv=cv, scoring="accuracy", n_jobs=-1, verbose=1,
)
grid_search.fit(X_train_vec, y_train)
best_clf = grid_search.best_estimator_

print(f"\n  Best params : {grid_search.best_params_}")
print(f"  Best CV acc : {grid_search.best_score_:.4f}")

# ---------------------------------------------------------------------------
# 7. Final evaluation on held-out test set
# ---------------------------------------------------------------------------
banner("Step 7 â€” Final evaluation on test set")

# LinearSVC doesn't support predict_proba natively â€” wrap if needed
if isinstance(best_clf, LinearSVC):
    from sklearn.calibration import CalibratedClassifierCV
    best_clf = CalibratedClassifierCV(best_clf, cv=3)
    best_clf.fit(X_train_vec, y_train)

y_pred = best_clf.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)
report_dict = classification_report(y_test, y_pred, output_dict=True)
report_str  = classification_report(y_test, y_pred, digits=4)
cm = confusion_matrix(y_test, y_pred, labels=sorted(set(y)))

print(f"\n  âœ”  Overall Accuracy : {acc * 100:.2f}%\n")
print(report_str)
print("  Confusion matrix:")
labels = sorted(set(y))
header = "               " + "  ".join(f"{l[:8]:>8}" for l in labels)
print(header)
for i, row in enumerate(cm):
    print(f"  {labels[i]:<14}" + "  ".join(f"{v:>8}" for v in row))

# ---------------------------------------------------------------------------
# 8. Save artefacts + metrics report
# ---------------------------------------------------------------------------
banner("Step 8 â€” Saving artefacts")

joblib.dump(vectorizer, VECTORIZER_PATH)
joblib.dump(best_clf,   MODEL_PATH)

metrics = {
    "best_model":       best_name,
    "best_params":      grid_search.best_params_,
    "cv_accuracy":      round(grid_search.best_score_, 6),
    "test_accuracy":    round(acc, 6),
    "test_accuracy_pct": round(acc * 100, 2),
    "cv_results":       {k: {"mean": round(v["mean"], 6), "std": round(v["std"], 6)} for k, v in cv_results.items()},
    "classification_report": report_dict,
    "confusion_matrix": cm.tolist(),
    "labels": labels,
    "n_train": int(len(X_train)),
    "n_test":  int(len(X_test)),
    "vocab_size": X_train_vec.shape[1],
}

with open(METRICS_PATH, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print(f"  Vectorizer â†’ {VECTORIZER_PATH}")
print(f"  Model      â†’ {MODEL_PATH}")
print(f"  Metrics    â†’ {METRICS_PATH}")
print(f"\n  ðŸŽ‰  Training complete!  Test accuracy = {acc*100:.2f}%\n")

