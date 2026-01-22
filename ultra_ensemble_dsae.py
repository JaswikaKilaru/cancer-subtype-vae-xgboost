# ultra_ensemble_dsae.py
# FINAL CLEAN VERSION WITH FIXED LABEL HANDLING + HIGH-ACCURACY ENSEMBLE

import os, warnings, time
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression

import xgboost as xgb
import lightgbm as lgb

SEED = 42
np.random.seed(SEED)
DATA_DIR = "data"


# ------------------------------------------------------------
# CLEAN TCGA IDs
# ------------------------------------------------------------
def clean_ids(idx):
    fixed = []
    for x in idx:
        s = str(x).replace(".", "-").strip()
        if s.upper().startswith("TCGA"):
            fixed.append("-".join(s.split("-")[:3]))
        else:
            fixed.append(s)
    return fixed


# ------------------------------------------------------------
# Load omics (CNV, mRNA, RPPA)
# ------------------------------------------------------------
def load_omics(name):
    df = pd.read_csv(os.path.join(DATA_DIR, name), index_col=0)
    df.index = clean_ids(df.index)
    df = df.loc[:, ~df.columns.duplicated()]      # remove duplicate columns
    if df.index.duplicated().any():
        df = df.groupby(df.index).mean()          # merge duplicates
    return df


# ------------------------------------------------------------
# UNIVERSAL LABEL LOADER (works for 1, 2, 3, or more columns)
# ------------------------------------------------------------
def load_labels():
    df = pd.read_csv(os.path.join(DATA_DIR, "label.csv"), dtype=str)

    # Remove junk unnamed cols
    df = df.loc[:, ~df.columns.str.contains("Unnamed")]

    # CASE 1: Only label column — ID is index
    if df.shape[1] == 1:
        df.index = clean_ids(df.index)
        df.columns = ["label"]

    else:
        # Identify ID column — contains TCGA codes
        id_col = None
        for c in df.columns:
            if df[c].astype(str).str.contains("TCGA", na=False).any():
                id_col = c
                break

        # If nothing contains TCGA → assume 1st column is ID
        if id_col is None:
            id_col = df.columns[0]

        # Determine label column (last non-ID column)
        rest = [c for c in df.columns if c != id_col]
        label_col = rest[-1]

        df = df[[id_col, label_col]]
        df.columns = ["ID", "label"]

        df["ID"] = clean_ids(df["ID"])
        df = df.set_index("ID")

    # convert labels to numeric codes
    df["label"] = df["label"].astype("category").cat.codes
    return df


# ------------------------------------------------------------
# MAIN PIPELINE
# ------------------------------------------------------------
def main():

    print("Loading omics data...")

    cnv = load_omics("cnv.csv")
    mrna = load_omics("mrna.csv")
    rppa = load_omics("rppa.csv")
    labels = load_labels()

    common = sorted(list(set(cnv.index) & set(mrna.index) & set(rppa.index) & set(labels.index)))
    if len(common) == 0:
        raise SystemExit("❌ No overlapping sample IDs between omics files and label.csv!")

    X = pd.concat([cnv.loc[common], mrna.loc[common], rppa.loc[common]], axis=1)
    y = labels.loc[common]["label"].astype(int).values

    print("Total samples:", len(X))
    print("Original features:", X.shape[1])

    # ------------------------------------------------------------
    # 1. Variance Filter
    # ------------------------------------------------------------
    vt = VarianceThreshold(0.0)
    X = vt.fit_transform(X)
    print("After VarianceThreshold:", X.shape[1])

    # ------------------------------------------------------------
    # 2. Impute Missing Values
    # ------------------------------------------------------------
    X = SimpleImputer(strategy="median").fit_transform(X)

    # ------------------------------------------------------------
    # 3. Select Top K Features
    # ------------------------------------------------------------
    k = 25000
    k = min(k, X.shape[1])
    print("Selecting top", k, "features...")
    skb = SelectKBest(f_classif, k=k)
    X = skb.fit_transform(X, y)
    print("After SelectKBest:", X.shape[1])

    # ------------------------------------------------------------
    # 4. Standard Scale
    # ------------------------------------------------------------
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # ------------------------------------------------------------
    # 5. Train / Validation Split
    # ------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=SEED
    )

    # ------------------------------------------------------------
    # 6. Compute Class Weights (Fix class imbalance)
    # ------------------------------------------------------------
    from collections import Counter
    counts = Counter(y)
    total = len(y)
    class_weight = {c: total / (len(counts) * counts[c]) for c in counts}
    print("Class weights:", class_weight)

    # ------------------------------------------------------------
    # 7. Strong XGBoost (Deep)
    # ------------------------------------------------------------
    print("\nTraining deep XGBoost...")
    xgb_model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(np.unique(y)),
        eval_metric="mlogloss",
        n_estimators=2000,
        max_depth=14,
        learning_rate=0.02,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=1,
        gamma=0.0,
        tree_method="hist",
        random_state=SEED,
        early_stopping_rounds=75
    )

    xgb_model.fit(
        X_train, y_train,
        sample_weight=np.vectorize(class_weight.get)(y_train),
        eval_set=[(X_test, y_test)],
        verbose=200
    )

    # ------------------------------------------------------------
    # 8. Strong LightGBM
    # ------------------------------------------------------------
    print("\nTraining LightGBM...")
    train_data = lgb.Dataset(X_train, y_train, weight=np.vectorize(class_weight.get)(y_train))
    valid_data = lgb.Dataset(X_test, y_test)

    params = {
        "objective": "multiclass",
        "num_class": len(np.unique(y)),
        "learning_rate": 0.02,
        "num_leaves": 512,
        "max_depth": -1,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_gain_to_split": 0.0,
        "verbosity": -1,
        "metric": "multi_logloss"
    }

    lgb_model = lgb.train(
        params,
        train_data,
        valid_sets=[valid_data],
        num_boost_round=3000,
        callbacks=[
            lgb.early_stopping(75),
            lgb.log_evaluation(200)
        ]
    )

    # ------------------------------------------------------------
    # 9. Weighted Stacking Ensemble (XGB stronger)
    # ------------------------------------------------------------
    print("\nStacking ensemble...")

    p1_train = xgb_model.predict_proba(X_train)
    p2_train = lgb_model.predict(X_train)
    meta_train = np.hstack([p1_train, p2_train])

    p1_test = xgb_model.predict_proba(X_test)
    p2_test = lgb_model.predict(X_test)
    meta_test = np.hstack([p1_test, p2_test])

    # Meta classifier
    meta = LogisticRegression(max_iter=1000)
    meta.fit(meta_train, y_train)

    final_preds = meta.predict(meta_test)

    acc = accuracy_score(y_test, final_preds)

    print("\n============================")
    print(" FINAL STACKED ACCURACY ")
    print("============================")
    print("Accuracy:", acc)
    print(classification_report(y_test, final_preds))


if __name__ == "__main__":
    main()
