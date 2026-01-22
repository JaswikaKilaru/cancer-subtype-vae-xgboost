import os
import numpy as np
import pandas as pd
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neural_network import MLPRegressor
from lightgbm import LGBMClassifier
from joblib import dump

warnings.filterwarnings("ignore")

DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# ======================================================
# BULLETPROOF LABEL LOADER (LAST COLUMN = LABEL)
# ======================================================
def load_labels(path):
    df = pd.read_csv(path, header=0)

    # If only one column → index is sample, column is label
    if df.shape[1] == 1:
        df = pd.read_csv(path, index_col=0)
        label_series = df.iloc[:, 0]

    # If multiple columns → first = ID, last = label
    else:
        sample_col = df.columns[0]
        label_col = df.columns[-1]
        df = df.set_index(sample_col)
        label_series = df[label_col]

    # Clean sample IDs safely
    clean_index = [str(x).replace(".", "-").strip() for x in label_series.index]

    labels = pd.DataFrame(
        {
            "label": pd.Categorical(
                label_series.astype(str).str.strip()
            ).codes.astype(int)
        },
        index=clean_index
    )

    return labels


# ======================================================
# LOAD OMICS
# ======================================================
def load_omics(filename):
    df = pd.read_csv(os.path.join(DATA_DIR, filename), index_col=0)
    df.index = [str(x).replace(".", "-").strip() for x in df.index]
    df = df.loc[:, ~df.columns.duplicated()]
    return df


# ======================================================
# AUTOENCODER
# ======================================================
def autoencoder_features(X, latent_dim=256):
    ae = MLPRegressor(
        hidden_layer_sizes=(512, latent_dim, 512),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        max_iter=120,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1
    )
    ae.fit(X, X)
    return ae.predict(X)


# ======================================================
# MAIN
# ======================================================
def main():

    print("Loading data...")

    labels = load_labels(os.path.join(DATA_DIR, "label.csv"))
    cnv = load_omics("cnv.csv")
    mrna = load_omics("mrna.csv")
    rppa = load_omics("rppa.csv")

    # --------------------------------------------------
    # INTERSECTION
    # --------------------------------------------------
    common = sorted(set(labels.index) & set(cnv.index) & set(mrna.index) & set(rppa.index))
    if len(common) == 0:
        raise RuntimeError("No common samples found!")

    cnv = cnv.loc[common]
    mrna = mrna.loc[common]
    rppa = rppa.loc[common]
    y = labels.loc[common, "label"]

    # --------------------------------------------------
    # REMOVE CONSTANT FEATURES
    # --------------------------------------------------
    vt = VarianceThreshold(0.0)
    cnv = vt.fit_transform(cnv)
    mrna = vt.fit_transform(mrna)
    rppa = vt.fit_transform(rppa)

    # --------------------------------------------------
    # IMPUTE
    # --------------------------------------------------
    imputer = SimpleImputer(strategy="median")
    cnv = imputer.fit_transform(cnv)
    mrna = imputer.fit_transform(mrna)
    rppa = imputer.fit_transform(rppa)

    # --------------------------------------------------
    # STANDARDIZE
    # --------------------------------------------------
    cnv = StandardScaler().fit_transform(cnv)
    mrna = StandardScaler().fit_transform(mrna)
    rppa = StandardScaler().fit_transform(rppa)

    # --------------------------------------------------
    # OMICS WEIGHTING (PAPER-INSPIRED)
    # --------------------------------------------------
    cnv *= 0.3
    mrna *= 0.4
    rppa *= 0.3

    X = np.hstack([cnv, mrna, rppa])
    print("Total features:", X.shape[1])

    # --------------------------------------------------
    # AUTOENCODER
    # --------------------------------------------------
    print("Training autoencoder...")
    X_latent = autoencoder_features(X, latent_dim=256)
    print("Latent shape:", X_latent.shape)

    # --------------------------------------------------
    # TRAIN / TEST
    # --------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_latent,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    # --------------------------------------------------
    # LIGHTGBM
    # --------------------------------------------------
    model = LGBMClassifier(
        boosting_type="dart",
        n_estimators=2500,
        learning_rate=0.02,
        num_leaves=127,
        min_child_samples=3,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_alpha=0.05,
        reg_lambda=0.5,
        class_weight="balanced",
        objective="multiclass",
        random_state=42,
        verbosity=-1
    )

    print("Training LightGBM...")
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print("\n======================")
    print(" FINAL RESULTS")
    print("======================")
    print("Accuracy:", acc)
    print("\nClassification Report:\n")
    print(classification_report(y_test, preds))

    dump(model, os.path.join(MODEL_DIR, "final_lgbm.pkl"))
    print("\nModel saved successfully.")


if __name__ == "__main__":
    main()
