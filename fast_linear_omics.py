import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, classification_report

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
def top_var(df, k):
    return df.loc[:, df.var().nlargest(k).index]

cnv = top_var(cnv.fillna(0), 800)
mrna = top_var(mrna.fillna(0), 2000)
rppa = top_var(rppa.fillna(0), 200)

X = pd.concat([cnv, mrna, rppa], axis=1)
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
lda1 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
lda2 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.1)
lda1.fit(X_train, y_train)
lda2.fit(X_train, y_train)
p1 = lda1.predict_proba(X_test)
p2 = lda2.predict_proba(X_test)

p = 0.5 * p1 + 0.5 * p2
pred = np.argmax(p, axis=1)
acc = accuracy_score(y_test, pred)
print("\n==============================")
print(" ULTRAFAST DUAL-SHRINKAGE LDA")
print("==============================")
print("Accuracy:", acc)
print("\nClassification Report:\n")
print(classification_report(y_test, pred))
