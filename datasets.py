# datasets.py
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def load_housing(path="data/housing.csv"):
    # Read CSV with header (comma-separated). The provided `data/housing.csv`
    # has a header row and the target column is named 'MEDV' (second-last).
    # Try reading with header (normal case). If column names are not present
    # (some CSVs may be saved without header or be malformed), fall back to
    # a header-less read and use positional indexing.
    df = pd.read_csv(path)
    if "MEDV" in df.columns:
        y = df["MEDV"].values
        # drop the target and any helper columns such as 'BIAS_COL' if present
        X = df.drop(columns=[c for c in ["MEDV", "BIAS_COL"] if c in df.columns]).values
    else:
        # fallback read (no header or header mis-parsed) -> use positional
        df2 = pd.read_csv(path, header=None)
        if df2.shape[1] < 2:
            raise ValueError(f"Unexpected housing.csv format: {path} (need >=2 columns)")
        # assume the second-last column is the target (MEDV)
        y = df2.iloc[:, -2].values
        # X is all columns except the last two if there is a helper BIAS_COL; if only 2 cols then X will be empty
        if df2.shape[1] >= 3:
            X = df2.iloc[:, :-2].values
        else:
            X = df2.iloc[:, :-1].values
    scaler = MinMaxScaler()
    Xs = scaler.fit_transform(X)
    return Xs, y

def load_concrete(path="data/concrete.csv"):
    df = pd.read_csv(path)
    X = df.drop(columns=["Concrete_compressive_strength"]).values
    y = df["Concrete_compressive_strength"].values
    scaler = MinMaxScaler()
    Xs = scaler.fit_transform(X)
    return Xs, y

def load_abalone(path="data/abalone.csv"):
    df = pd.read_csv(path)
    # Convert 'Sex' categorical to numeric
    df["Sex"] = df["Sex"].map({"M": 1, "F": 2, "I": 3})
    X = df.drop(columns=["Rings"]).values
    y = df["Rings"].values
    scaler = MinMaxScaler()
    Xs = scaler.fit_transform(X)
    return Xs, y
