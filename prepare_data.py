import pandas as pd
import os

data_dir = r"C:\Users\jaswi\OneDrive\Desktop\cancer_subtype_xgboost\data"

def clean_id(x):
    x = str(x).replace(".", "-")
    parts = x.split("-")
    if len(parts) >= 3:
        return "-".join(parts[:3])
    return x

def load_matrix(path):
    df = pd.read_csv(path, sep="\t", index_col=0)
    df.columns = [clean_id(c) for c in df.columns]
    return df

# Load mRNA
mrna = pd.concat([
    load_matrix(os.path.join(data_dir, "KICH", "TCGA-KICH.htseq_fpkm.tsv")),
    load_matrix(os.path.join(data_dir, "KIRC", "TCGA-KIRC.htseq_fpkm.tsv")),
    load_matrix(os.path.join(data_dir, "KIRP", "TCGA-KIRP.htseq_fpkm.tsv")),
], axis=1)

# Load CNV
cnv = pd.concat([
    load_matrix(os.path.join(data_dir, "KICH", "TCGA-KICH.gistic.tsv")),
    load_matrix(os.path.join(data_dir, "KIRC", "TCGA-KIRC.gistic.tsv")),
    load_matrix(os.path.join(data_dir, "KIRP", "TCGA-KIRP.gistic.tsv")),
], axis=1)

# Load RPPA
rppa = pd.concat([
    load_matrix(os.path.join(data_dir, "KICH", "KICH-RPPA")),
    load_matrix(os.path.join(data_dir, "KIRC", "KIRC-RPPA")),
    load_matrix(os.path.join(data_dir, "KIRP", "KIRP-RPPA")),
], axis=1)

# Load labels
labels = pd.read_csv(os.path.join(data_dir, "sample_classes.csv"), index_col=0)
labels.index = [clean_id(i) for i in labels.index]

# Find intersections
common = set(mrna.columns) & set(cnv.columns) & set(rppa.columns) & set(labels.index)
print("Common Samples:", len(common))

if len(common) == 0:
    print("\n❌ STILL ZERO COMMON SAMPLES.")
    print("I need you to run: python show_ids_next.py")
    exit()

common = list(common)

# Subset to common samples
mrna = mrna[common].T
cnv = cnv[common].T
rppa = rppa[common].T
labels = labels.loc[common]

# Save output
mrna.to_csv(os.path.join(data_dir, "mrna.csv"))
cnv.to_csv(os.path.join(data_dir, "cnv.csv"))
rppa.to_csv(os.path.join(data_dir, "rppa.csv"))
labels.to_csv(os.path.join(data_dir, "label.csv"))

print("\n✔ Saved mrna.csv, cnv.csv, rppa.csv, label.csv")
