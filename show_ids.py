import pandas as pd
import os

path = r"C:\Users\jaswi\OneDrive\Desktop\cancer_subtype_xgboost\data"

def show(name):
    df = pd.read_csv(os.path.join(path, name), index_col=0)
    print("\n---", name, "---")
    if name == "sample_classes.csv":
        print(list(df.index)[:20])
    else:
        print(list(df.columns)[:20])

show("fpkm.csv")
show("gistic.csv")
show("rppa.csv")
show("sample_classes.csv")
