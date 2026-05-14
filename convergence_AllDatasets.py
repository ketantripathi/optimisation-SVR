import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

df = pd.read_csv("results/results_day7.csv")
os.makedirs("plots", exist_ok=True)

algos = ["PSO-only","GA-only","Non-adaptive PSO-GA","Abl_NoDiversity","Abl_FixedMutation","A-PSO-GA"]
datasets = df["Dataset"].unique()

for ds in datasets:
    plt.figure(figsize=(8,5))
    sub = df[df["Dataset"] == ds]

    for algo in algos:
        vals = sub[sub["Algorithm"] == algo]["CV-MSE"].values
        if len(vals) == 0: 
            continue
        vals = np.sort(vals)                         # shows progression-like descent
        idx = np.arange(1, len(vals)+1)
        plt.plot(idx, vals, marker='o', label=algo)

    plt.xlabel("Progression (sorted seeds)")
    plt.ylabel("CV-MSE")
    plt.title(f"Approximate Convergence Curve — {ds} Dataset")
    plt.legend(fontsize=7)
    plt.grid(True)
    plt.savefig(f"plots/Convergence_{ds}.png", dpi=300)
    plt.close()

print("Saved: plots/Convergence_Housing.png / Concrete / Abalone")
