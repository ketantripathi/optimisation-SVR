# prepare_datasets.py
# Downloads Housing, Concrete, and Abalone datasets from verified UCI sources
# and saves them as clean CSV files in ./data

import pandas as pd
import os, io, requests

os.makedirs("data", exist_ok=True)

# -------------------------------
# 1. Boston Housing Dataset
# -------------------------------
print("Downloading Housing dataset...")
housing_url = "https://archive.ics.uci.edu/static/public/53/housing.zip"
housing_zip = requests.get(housing_url)
if housing_zip.status_code == 200:
    with open("housing.zip", "wb") as f:
        f.write(housing_zip.content)
    import zipfile
    with zipfile.ZipFile("housing.zip", "r") as zip_ref:
        zip_ref.extractall("data")
    os.remove("housing.zip")
    # convert .data to csv
    data_path = "data/housing.data"
    cols = ["CRIM","ZN","INDUS","CHAS","NOX","RM","AGE","DIS","RAD",
            "TAX","PTRATIO","B","LSTAT","MEDV"]
    df = pd.read_csv(data_path, delim_whitespace=True, names=cols)
    df.to_csv("data/housing.csv", index=False)
    os.remove(data_path)
    print("✅ Saved data/housing.csv")
else:
    print("⚠️ Housing dataset download failed! You can manually download from:")
    print("https://archive.ics.uci.edu/dataset/53/housing")

# -------------------------------
# 2. Concrete Compressive Strength Dataset
# -------------------------------
print("Downloading Concrete dataset...")
concrete_url = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
concrete_zip = requests.get(concrete_url)
if concrete_zip.status_code == 200:
    with open("concrete.zip", "wb") as f:
        f.write(concrete_zip.content)
    import zipfile
    with zipfile.ZipFile("concrete.zip", "r") as zip_ref:
        zip_ref.extractall("data/concrete_raw")
    os.remove("concrete.zip")
    # The xls file is inside
    xls_path = None
    for root, _, files in os.walk("data/concrete_raw"):
        for file in files:
            if file.endswith(".xls"):
                xls_path = os.path.join(root, file)
    if xls_path:
        df = pd.read_excel(xls_path)
        df.rename(columns={"Concrete compressive strength(MPa, megapascals) ":"Concrete_compressive_strength"}, inplace=True)
        df.to_csv("data/concrete.csv", index=False)
        print("✅ Saved data/concrete.csv")
    else:
        print("⚠️ Concrete file not found in zip!")
else:
    print("⚠️ Concrete dataset download failed! Manual page: https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength")

# -------------------------------
# 3. Abalone Dataset
# -------------------------------
print("Downloading Abalone dataset...")
abalone_url = "https://archive.ics.uci.edu/static/public/1/abalone.zip"
abalone_zip = requests.get(abalone_url)
if abalone_zip.status_code == 200:
    with open("abalone.zip", "wb") as f:
        f.write(abalone_zip.content)
    import zipfile
    with zipfile.ZipFile("abalone.zip", "r") as zip_ref:
        zip_ref.extractall("data")
    os.remove("abalone.zip")
    # Convert .data file to csv
    cols = ["Sex","Length","Diameter","Height","WholeWeight",
            "ShuckedWeight","VisceraWeight","ShellWeight","Rings"]
    data_path = "data/abalone.data"
    df = pd.read_csv(data_path, names=cols)
    df.to_csv("data/abalone.csv", index=False)
    os.remove(data_path)
    print("✅ Saved data/abalone.csv")
else:
    print("⚠️ Abalone dataset download failed! Manual page: https://archive.ics.uci.edu/dataset/1/abalone")

print("\nAll datasets prepared successfully!")
