# run_day7.py
# Day 7 – Implementation of Math Model + Ablation Study + Metrics + Graphs

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from datasets import load_housing, load_concrete, load_abalone
from psoga_svr import PSO_only, decode_params
from ga_optimizer import GA_optimizer
from apsoga_math_model import APSOGA_Math


# -----------------------------------------------------------
# Extra Ablation Variants
# -----------------------------------------------------------

# Variant: No diversity trigger
class APSO_NoDiversity(APSOGA_Math):
    def fit(self, X, y, folds=3, verbose=False):
        self.div_thresh = -1e9  # disables diversity trigger
        return super().fit(X, y, folds, verbose)


# Variant: Fixed mutation (no adaptive sigma)
class APSO_FixedMutation(APSOGA_Math):
    def fit(self, X, y, folds=3, verbose=False):
        self.sigma_low = 0.1
        self.sigma_high = 0.1
        return super().fit(X, y, folds, verbose)


# -----------------------------------------------------------
# Metric Function
# -----------------------------------------------------------
def get_metrics(model, X_test, y_test):
    pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)
    mape = np.mean(np.abs((y_test - pred) / (y_test + 1e-8))) * 100
    r2 = r2_score(y_test, pred)
    return rmse, mae, mape, r2


# -----------------------------------------------------------
# Datasets
# -----------------------------------------------------------
datasets = {
    "Abalone": load_abalone
}

# -----------------------------------------------------------
# Make directories
# -----------------------------------------------------------
os.makedirs("results", exist_ok=True)
os.makedirs("plots/figs_day7", exist_ok=True)
os.makedirs("plots/ablation", exist_ok=True)

results = []


# -----------------------------------------------------------
# Run Experiments
# -----------------------------------------------------------
for dname, loader in datasets.items():

    print(f"\n================ Dataset: {dname} ================")
    X, y = loader()

    for seed in range(5):

        print(f"\nSeed = {seed}")

        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.2, random_state=seed
        )

        # ------------------------------------------
        # Define all optimizers
        # ------------------------------------------
        optimizers = {
            "A-PSO-GA": APSOGA_Math(pop_size=30, max_iter=40, random_state=seed),
            "PSO-only": PSO_only(pop_size=30, iter_max=40, random_state=seed),
            "GA-only": GA_optimizer(pop_size=30, generations=40, random_state=seed),
            "Abl_NoDiversity": APSO_NoDiversity(pop_size=30, max_iter=40, random_state=seed),
            "Abl_FixedMutation": APSO_FixedMutation(pop_size=30, max_iter=40, random_state=seed)
        }

        # ------------------------------------------
        # Loop through optimizers
        # ------------------------------------------
        for name, solver in optimizers.items():

            print(f"→ Running {name}")

            # Fit hyperparameters
            res = solver.fit(Xtr, ytr, folds=3, verbose=False)

            # Decode SVR params
            params = decode_params(res["best_pos"])
            model = SVR(C=params['C'], gamma=params['gamma'], epsilon=params['epsilon'])

            # Train and evaluate
            model.fit(Xtr, ytr)
            rmse, mae, mape, r2 = get_metrics(model, Xte, yte)

            # Save result row
            results.append({
                "Dataset": dname,
                "Algorithm": name,
                "Seed": seed,
                "RMSE": rmse,
                "MAE": mae,
                "MAPE": mape,
                "R2": r2,
                "CV-MSE": res["best_val"],
                "Time": res["time"]
            })

            # Plot convergence
            plt.figure(figsize=(6, 4))
            plt.plot(res["history"], label=name, linewidth=2)
            plt.title(f"{dname} - {name} (Seed {seed})")
            plt.xlabel("Iteration")
            plt.ylabel("CV-MSE")
            plt.grid(True)
            plt.legend()
            plt.savefig(f"plots/figs_day7/{dname}_{name}_seed{seed}.png", dpi=200)
            plt.close()


# -----------------------------------------------------------
# Save Results
# -----------------------------------------------------------
df = pd.DataFrame(results)
df.to_csv("results/results_day7.csv", index=False)
print("\nSaved → results/results_day7.csv")

# Summary table
summary = df.groupby(["Dataset", "Algorithm"])[["RMSE", "MAE", "MAPE", "R2"]].mean()
summary.to_csv("results/summary_day7.csv")
print("Saved → results/summary_day7.csv")

print("\nDAY 7 COMPLETED.")
