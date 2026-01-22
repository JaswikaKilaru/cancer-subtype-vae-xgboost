import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
import lightgbm as lgb

# ---------- LOAD CLEAN FUNCTION ----------
def load_omics(path):
    df = pd.read_csv(path, index_col=0)
    df = df[~df.index.duplicated()]
    df = df.loc[:, ~df.columns.duplicated()]
    return df

# ---------- LOAD DATA ----------
cnv = load_omics("data/cnv.csv")
mrna = load_omics("data/mrna.csv")
rppa = load_omics("data/rppa.csv")

labels = pd.read_csv("data/label.csv", index_col=0)
labels = labels.iloc[:, 0].astype("category").cat.codes
labels = labels[~labels.index.duplicated()]

# ---------- ALIGN ----------
common = cnv.index.intersection(mrna.index).intersection(rppa.index).intersection(labels.index)
cnv = cnv.loc[common]
mrna = mrna.loc[common]
rppa = rppa.loc[common]
labels = labels.loc[common]

# ---------- MERGE ----------
X = pd.concat([cnv, mrna, rppa], axis=1)
X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median())

# ---------- FAST SCALE ----------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ---------- TRAIN/TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.2, random_state=42, stratify=labels
)

# ---------- FAST LIGHTGBM FOR FEATURE SELECTION ----------
print("Selecting top features using LightGBM…")

selector_params = {
    "objective": "multiclass",
    "num_class": len(np.unique(labels)),
    "learning_rate": 0.05,
    "num_leaves": 80,
    "verbosity": -1
}

lgb_sel = lgb.train(
    selector_params,
    lgb.Dataset(X_train, label=y_train),
    num_boost_round=80
)

# Get feature importance
importance = np.array(lgb_sel.feature_importance())
top_idx = np.argsort(importance)[-2000:]   # KEEP TOP 2,000 FEATURES

# Reduce dataset instantly
X_train = X_train[:, top_idx]
X_test = X_test[:, top_idx]

print("Reduced features:", X_train.shape[1])

# ---------- XGBOOST TRAIN ----------
xgb = XGBClassifier(
    n_estimators=150,
    learning_rate=0.04,
    max_depth=8,
    subsample=0.9,
    colsample_bytree=0.7,
    tree_method="hist",
    eval_metric="mlogloss"
)
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict_proba(X_test)

# ---------- LIGHTGBM TRAIN ----------
lgb_model = lgb.train(
    selector_params,
    lgb.Dataset(X_train, label=y_train),
    num_boost_round=150
)
lgb_pred = lgb_model.predict(X_test)

# ---------- ENSEMBLE ----------
final = 0.6 * xgb_pred + 0.4 * lgb_pred
final_labels = np.argmax(final, axis=1)

# ---------- RESULTS ----------
acc = accuracy_score(y_test, final_labels)
print("\n======================")
print(" ULTRAFAST ENSEMBLE ACCURACY")
print("======================")
print("Accuracy:", acc)
print("\nClassification Report:\n")
print(classification_report(y_test, final_labels))
