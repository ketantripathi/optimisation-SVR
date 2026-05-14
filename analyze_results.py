# analyze_results.py
import pandas as pd
import matplotlib.pyplot as plt
import os

# Read results
df = pd.read_csv("results/results_day3.csv")
os.makedirs("plots", exist_ok=True)

# --- Summary table (mean ± std per dataset & algorithm) ---
summary = df.groupby(["Dataset", "Algorithm"])[["RMSE", "R2", "Time(s)"]].agg(['mean','std'])
summary.columns = ['_'.join(col).strip() for col in summary.columns.values]
summary = summary.reset_index()
summary["RMSE_summary"] = summary["RMSE_mean"].round(4).astype(str) + " ± " + summary["RMSE_std"].round(4).astype(str)
summary.to_csv("results/summary_day3.csv", index=False)
print("✅ Saved summary -> results/summary_day3.csv")

# --- Boxplots per dataset ---
for dataset in df["Dataset"].unique():
    sub = df[df["Dataset"] == dataset]
    plt.figure(figsize=(7,5))
    plt.boxplot(
        [sub[sub["Algorithm"]==alg]["RMSE"] for alg in sub["Algorithm"].unique()],
        labels=sub["Algorithm"].unique(),
        patch_artist=True
    )
    plt.title(f"{dataset} - RMSE by Algorithm")
    plt.ylabel("Test RMSE")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"plots/{dataset}_rmse_box.png", dpi=200)
    plt.close()
print("✅ Saved RMSE boxplots in plots/")