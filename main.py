import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
DATA_DIR = "data"
def load_labels(label_path):
    df = pd.read_csv(label_path, dtype=str)
    if df.shape[1] == 1:
        df = pd.read_csv(label_path, dtype=str, index_col=0)
    df.columns = [c.strip() for c in df.columns]
    label_col = None
    if "label" in df.columns:
        label_col = "label"
    if label_col is None:
        label_col = df.columns[-1]
    id_col = None
    possible_id_cols = []
    for c in df.columns:
        if df[c].astype(str).str.startswith("TCGA-").any():
            possible_id_cols.append(c)
    if len(possible_id_cols) == 1:
        id_col = possible_id_cols[0]
    elif len(possible_id_cols) > 1:
        id_col = possible_id_cols[0]
    if df.index.astype(str).str.startswith("TCGA-").any():
        df.index = df.index.astype(str)
        labels = df[[label_col]].copy()
    else:
        labels = df[[id_col, label_col]].copy()
        labels.set_index(id_col, inplace=True)
    labels["label"] = labels["label"].astype(str).str.strip()
    labels["label"] = labels["label"].astype("category").cat.codes
    labels["label"] = labels["label"].astype(int)
    return labels
labels = load_labels(os.path.join(DATA_DIR, "label.csv"))
print("Loaded labels:", labels.shape)
print(labels.head())
cnv = pd.read_csv(os.path.join(DATA_DIR, "cnv.csv"), index_col=0)
mrna = pd.read_csv(os.path.join(DATA_DIR, "mrna.csv"), index_col=0)
rppa = pd.read_csv(os.path.join(DATA_DIR, "rppa.csv"), index_col=0)
def fix_duplicates(df):
    df = df[~df.index.duplicated(keep="first")]
    df = df.loc[:, ~df.columns.duplicated()]
    return df
cnv = fix_duplicates(cnv)
mrna = fix_duplicates(mrna)
rppa = fix_duplicates(rppa)
labels = labels[~labels.index.duplicated()]
def clean_ids(idx): #unnecessary stuff is removed
    fixed = []
    for i in idx:
        s = str(i).replace(".", "-").strip()
        if s.upper().startswith("TCGA"):
            parts = s.split("-")
            fixed.append("-".join(parts[:3]))  
        else:
            fixed.append(s)
    return fixed
cnv.index = clean_ids(cnv.index)
mrna.index = clean_ids(mrna.index)
rppa.index = clean_ids(rppa.index)
labels.index = clean_ids(labels.index)
common = sorted(list(set(cnv.index) & set(mrna.index) & set(rppa.index) & set(labels.index))) #common samples should be>0
if len(common) == 0:
    raise SystemExit("❌ No common samples after cleaning.")
cnv = cnv.loc[common]
mrna = mrna.loc[common]
rppa = rppa.loc[common]
y = labels.loc[common]["label"] #y is required variavle
X = pd.concat([cnv, mrna, rppa], axis=1) #matrix
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split( #train data 80 test data 20
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = XGBClassifier(
    n_estimators=100,     #no of dec tree 
    learning_rate=0.1,    #how much contribution to final dt
    max_depth=3,          #of each tree
    subsample=0.9,         #fraction of sample used
    colsample_bytree=0.7,   #fraction of features used
    tree_method="hist",    #histogram based tree
    eval_metric="mlogloss" #multiclasslogloss
)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("\n======================")
print("   MODEL RESULTS")
print("======================")
print("Accuracy:", accuracy_score(y_test, pred))
print("\nClassification Report:\n")
print(classification_report(y_test, pred))