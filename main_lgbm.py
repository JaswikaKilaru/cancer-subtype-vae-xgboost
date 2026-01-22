import os
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
DATA_DIR = "data"
def load_labels(path):
    df = pd.read_csv(path, dtype=str)
    if df.shape[1] == 1:
        df = pd.read_csv(path, dtype=str, index_col=0)
    df.columns = [c.strip() for c in df.columns]
    label_col = "label" if "label" in df.columns else df.columns[-1]
    tcga_cols = [
        c for c in df.columns
        if df[c].astype(str).str.startswith("TCGA-").any()
    ]
    id_col = tcga_cols[0] if tcga_cols else None
    if df.index.astype(str).str.startswith("TCGA-").any():
        labels = df[[label_col]].copy()
        labels.index = labels.index.astype(str)
    else:
        labels = df[[id_col, label_col]].copy()
        labels.set_index(id_col, inplace=True)
    labels["label"] = (
        labels["label"]
        .astype(str)
        .str.strip()
        .astype("category")
        .cat.codes
        .astype(int)
    )
    return labels
labels = load_labels(os.path.join(DATA_DIR, "label.csv"))
print("Labels:", labels.shape)
def load_omics(name):
    df = pd.read_csv(os.path.join(DATA_DIR, name), index_col=0)
    df = df[~df.index.duplicated()]
    df = df.loc[:, ~df.columns.duplicated()]
    return df
cnv = load_omics("cnv.csv")
mrna = load_omics("mrna.csv")
rppa = load_omics("rppa.csv")
def clean_ids(idx):
    fixed = []
    for i in idx:
        s = str(i).replace(".", "-").strip()
        if s.startswith("TCGA-"):
            fixed.append("-".join(s.split("-")[:3]))
        else:
            fixed.append(s)
    return fixed
cnv.index = clean_ids(cnv.index)
mrna.index = clean_ids(mrna.index)
rppa.index = clean_ids(rppa.index)
labels.index = clean_ids(labels.index)
common = sorted(
    set(cnv.index) &
    set(mrna.index) &
    set(rppa.index) &
    set(labels.index)
)
if not common:
    raise SystemExit("❌ No common samples after cleaning.")
cnv = cnv.loc[common]
mrna = mrna.loc[common]
rppa = rppa.loc[common]
y = labels.loc[common, "label"]
X = pd.concat([cnv, mrna, rppa], axis=1)
print("Raw feature matrix:", X.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
pipeline = Pipeline([
    ("variance", VarianceThreshold(threshold=0.0)),
    ("scaler", StandardScaler()),
    ("model", LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="multiclass",
        verbosity=-1,
        random_state=42
    ))
])
pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)
print("\n==============================")
print("   LEAKAGE-FREE RESULTS")
print("==============================")
print("Accuracy:", accuracy_score(y_test, pred))
print("\nClassification Report:\n")
print(classification_report(y_test, pred))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(
    pipeline, X, y,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)
print("\n==============================")
print(" 5-FOLD CROSS-VALIDATION")
print("==============================")
print("Mean Accuracy:", cv_scores.mean())
print("Std Dev:", cv_scores.std())
