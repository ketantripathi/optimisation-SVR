import pandas as pd
import matplotlib.pyplot as plt
import os

df = pd.read_csv("results/results_day7.csv")
os.makedirs("plots", exist_ok=True)

datasets = df['Dataset'].unique()
methods = ["Abl_NoDiversity", "Abl_FixedMutation", "A-PSO-GA"]

plt.figure(figsize=(8,5))
for m in methods:
    means = []
    for ds in datasets:
        means.append(df[(df['Dataset']==ds) & (df['Algorithm']==m)]["RMSE"].mean())
    plt.plot(datasets, means, marker='o', label=m)

plt.xlabel("Dataset")
plt.ylabel("Mean RMSE")
plt.title("Ablation Study of Proposed Model")
plt.legend()
plt.grid(True)
plt.savefig("plots/Ablation_Analysis.png", dpi=300)
plt.close()

print("Saved plots/Ablation_Analysis.png")
