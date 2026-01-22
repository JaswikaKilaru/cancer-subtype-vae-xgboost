import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ---------------- LOAD ----------------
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

# ---------------- ALIGN ----------------
common = cnv.index.intersection(mrna.index).intersection(rppa.index).intersection(y.index)
cnv, mrna, rppa, y = cnv.loc[common], mrna.loc[common], rppa.loc[common], y.loc[common]

# ---------------- PREP ----------------
def prep(df, k):
    X = VarianceThreshold(0.0).fit_transform(df.fillna(0))
    X = StandardScaler().fit_transform(X)
    return X[:, :k]

X = np.hstack([
    prep(cnv, 600),
    prep(mrna, 1800),
    prep(rppa, 200)
])

# ---------------- MODEL ----------------
model = LogisticRegression(
    penalty="l2",
    C=1.0,
    solver="saga",
    multi_class="multinomial",
    max_iter=3000,
    n_jobs=-1
)

# ---------------- CV ----------------
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
accs = []

for tr, te in skf.split(X, y):
    model.fit(X[tr], y.iloc[tr])
    pred = model.predict(X[te])
    accs.append(accuracy_score(y.iloc[te], pred))

print("\n====================================")
print(" RIDGE MULTINOMIAL LOGISTIC REGRESSION")
print("====================================")
print(f"Mean Accuracy: {np.mean(accs)*100:.2f}%")
print(f"Std Dev: {np.std(accs)*100:.2f}%")
