# run_day3.py
# Day 3 - Comparative experiments: PSO-only, GA-only, PSO-GA
# Research: Improving Support Vector Regression (SVR) via Hybrid PSO–GA Optimization

import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from psoga_svr import PSO_GA, PSO_only, decode_params
from ga_optimizer import GA_optimizer

# -------------------------
# Load datasets
# -------------------------
def load_dataset(path):
    df = pd.read_csv(path)
    # Handle categorical 'Sex' column in abalone.csv
    if 'Sex' in df.columns:
        df["Sex"] = df["Sex"].map({"M": 1, "F": 2, "I": 3})
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    X = MinMaxScaler().fit_transform(X)
    return X, y

datasets = {
    "Housing": "data/housing.csv",
    "Concrete": "data/concrete.csv",
    "Abalone": "data/abalone.csv"
}

# -------------------------
# Helper: run optimizer and evaluate test performance
# -------------------------
def evaluate_optimizer(name, solver, X, y, folds=3, test_ratio=0.2, seed=42, verbose=False):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_ratio, random_state=seed)
    res = solver.fit(Xtr, ytr, folds=folds, verbose=verbose)
    params = decode_params(res['best_pos'])
    from sklearn.svm import SVR
    model = SVR(C=params['C'], gamma=params['gamma'], epsilon=params['epsilon'])
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)

    rmse = np.sqrt(mean_squared_error(yte, pred))
    mae = mean_absolute_error(yte, pred)
    r2 = r2_score(yte, pred)

    # save plot
    os.makedirs("plots", exist_ok=True)
    plt.figure()
    plt.plot(res['history'])
    plt.title(f"{name} Convergence")
    plt.xlabel("Iteration")
    plt.ylabel("Best CV-MSE")
    plt.grid(True)
    plt.savefig(f"plots/{name}_convergence.png", dpi=200, bbox_inches="tight")
    plt.close()

    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Best_CV_MSE": res['best_val'],
        "Time(s)": res['time'],
        "Best_Params": params
    }

# -------------------------
# Main experiments
# -------------------------
if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    results = []

    for dname, path in datasets.items():
        print(f"\n=== Dataset: {dname} ===")
        X, y = load_dataset(path)

        optimizers = {
            "A-PSO-GA": PSO_GA(pop_size=20, iter_max=50, T_ga=5, random_state=42),
            "PSO-only": PSO_only(pop_size=20, iter_max=50, random_state=42),
            "GA-only": GA_optimizer(pop_size=20, generations=50, random_state=42)
        }

        for name, solver in optimizers.items():
            print(f"\n▶ Running {name} on {dname} ...")
            metrics = evaluate_optimizer(name, solver, X, y, folds=3, verbose=False)
            row = {"Dataset": dname, "Algorithm": name}
            row.update(metrics)
            results.append(row)
            print(f"{name} finished: RMSE={metrics['RMSE']:.4f}, R2={metrics['R2']:.4f}, Time={metrics['Time(s)']:.2f}s")

    df = pd.DataFrame(results)
    df.to_csv("results/results_day3.csv", index=False)
    print("\n✅ All experiments completed.")
    print("Results saved to results/results_day3.csv and plots/ folder.")
