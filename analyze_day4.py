# analyze_day4.py
# Summarize results_day4.csv, create boxplots, run Friedman & paired Wilcoxon tests.

import os, math
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from scipy import stats

os.makedirs("results_day4/analysis", exist_ok=True)

df = pd.read_csv("results_day4/results_day4.csv")

# Summary table (mean ± std)
summary = df.groupby(["Dataset","Algorithm"])["RMSE"].agg(["mean","std","count"]).reset_index()
summary["mean_std"] = summary["mean"].round(4).astype(str) + " ± " + summary["std"].round(4).astype(str)
summary.to_csv("results_day4/analysis/summary_rmse_day4.csv", index=False)
print("Saved summary -> results_day4/analysis/summary_rmse_day4.csv")

# Boxplots per dataset
for d in df["Dataset"].unique():
    sub = df[df["Dataset"] == d]
    algs = sub["Algorithm"].unique()
    data = [sub[sub["Algorithm"]==a]["RMSE"].values for a in algs]
    plt.figure(figsize=(7,4))
    plt.boxplot(data, labels=algs, patch_artist=True)
    plt.title(f"{d} - RMSE by Algorithm")
    plt.ylabel("Test RMSE")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.savefig(f"results_day4/analysis/{d}_rmse_box.png", dpi=200, bbox_inches="tight")
    plt.close()

# Statistical tests per dataset
tests = []
for d in df["Dataset"].unique():
    sub = df[df["Dataset"]==d]
    # require same seeds and algorithms
    algs = sorted(sub["Algorithm"].unique())
    # pivot seeds x alg
    pivot = sub.pivot(index="Seed", columns="Algorithm", values="RMSE")
    # drop rows with NaN
    pivot = pivot.dropna()
    # Friedman test (k samples)
    if pivot.shape[0] >= 2 and pivot.shape[1] >= 2:
        stat, p_friedman = stats.friedmanchisquare(*[pivot[col].values for col in pivot.columns])
    else:
        stat, p_friedman = (np.nan, np.nan)
    # pairwise Wilcoxon: A-PSO-GA vs others
    base = "A-PSO-GA"
    row = {"Dataset": d, "friedman_stat": stat, "friedman_p": p_friedman}
    for comp in pivot.columns:
        if comp == base: continue
        try:
            wstat, pval = stats.wilcoxon(pivot[base].values, pivot[comp].values)
        except Exception as e:
            wstat, pval = (np.nan, np.nan)
        # effect size (Cohen's d for paired)
        diff = pivot[base].values - pivot[comp].values
        if len(diff) > 1:
            d_cohen = diff.mean() / (diff.std(ddof=1) + 1e-12)
        else:
            d_cohen = np.nan
        row[f"wilcoxon_{comp}_stat"] = float(wstat) if not np.isnan(wstat) else np.nan
        row[f"wilcoxon_{comp}_p"] = float(pval) if not np.isnan(pval) else np.nan
        row[f"cohen_d_{comp}"] = float(d_cohen) if not np.isnan(d_cohen) else np.nan
    tests.append(row)

tests_df = pd.DataFrame(tests)
tests_df.to_csv("results_day4/analysis/pairwise_tests_day4.csv", index=False)
print("Saved pairwise tests -> results_day4/analysis/pairwise_tests_day4.csv")

# Save combined plots: mean +/- std bar plot
for d in df["Dataset"].unique():
    sub = df[df["Dataset"]==d]
    agg = sub.groupby("Algorithm")["RMSE"].agg(["mean","std"]).reindex()
    plt.figure(figsize=(7,4))
    x = np.arange(len(agg))
    plt.bar(x, agg["mean"], yerr=agg["std"], capsize=6)
    plt.xticks(x, agg.index, rotation=20)
    plt.ylabel("RMSE (mean ± std)")
    plt.title(f"{d} - Mean RMSE")
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(f"results_day4/analysis/{d}_rmse_bar.png", dpi=200)
    plt.close()

print("Analysis complete. Plots and tables saved to results_day4/analysis/")
