import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
def load_safe(path):
    df = pd.read_csv(path, index_col=0)
    df = df[~df.index.duplicated()]
    df = df.loc[:, ~df.columns.duplicated()]
    return df
cnv = load_safe("data/cnv.csv")
mrna = load_safe("data/mrna.csv")
rppa = load_safe("data/rppa.csv")
labels = pd.read_csv("data/label.csv", index_col=0)
y = labels.iloc[:, 0].astype("category").cat.codes
y = y[~y.index.duplicated()]
common = cnv.index.intersection(mrna.index).intersection(rppa.index).intersection(y.index)
cnv, mrna, rppa, y = cnv.loc[common], mrna.loc[common], rppa.loc[common], y.loc[common]
def prep(df, k):
    X = VarianceThreshold(0.0).fit_transform(df.fillna(0))
    X = StandardScaler().fit_transform(X)
    return X[:, :k]
cnv_X  = prep(cnv, 800)
mrna_X = prep(mrna, 2000)
rppa_X = prep(rppa, 200)
X = np.hstack([cnv_X, mrna_X, rppa_X])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
lgbm = LGBMClassifier(
    n_estimators=600,
    learning_rate=0.05,
    num_leaves=63,
    subsample=0.9,
    colsample_bytree=0.8,
    objective="multiclass",
    verbosity=-1
)
xgb = XGBClassifier(
    n_estimators=600,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.8,
    tree_method="hist",
    eval_metric="mlogloss"
)
base_models = [lda, lgbm, xgb]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros((X_train.shape[0], len(np.unique(y)) * len(base_models)))
for i, model in enumerate(base_models):
    for train_idx, val_idx in skf.split(X_train, y_train):
        model.fit(X_train[train_idx], y_train.iloc[train_idx])
        proba = model.predict_proba(X_train[val_idx])
        oof_preds[val_idx, i*3:(i+1)*3] = proba
meta = LogisticRegression(
    multi_class="multinomial",
    max_iter=1000
)
meta.fit(oof_preds, y_train)
test_meta = []
for model in base_models:
    model.fit(X_train, y_train)
    test_meta.append(model.predict_proba(X_test))
test_meta = np.hstack(test_meta)
pred = meta.predict(test_meta)
acc = accuracy_score(y_test, pred)
print("\n====================================")
print(" STACKED TCGA CLASSIFIER")
print("====================================")
print("Accuracy:", acc)
print("\nClassification Report:\n")
print(classification_report(y_test, pred))
