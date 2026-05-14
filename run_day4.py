# run_day4.py
# Day 4 runner: runs PSO-only, GA-only, PSO-GA, A-PSO-GA (improved) across seeds
# Produces results_day4.csv and plots in results_day4/

import os, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR

from datasets import load_housing, load_concrete, load_abalone
from psoga_day4 import PSO_GA, PSO_only, decode_params
from ga_optimizer import GA_optimizer

# Config
DATASETS = {
    "Housing": load_housing,
    "Concrete": load_concrete,
    "Abalone": load_abalone
}
ALGORITHMS = {
    "A-PSO-GA": lambda seed: PSO_GA(pop_size=20, iter_max=40, T_ga=4, p_ga=0.35,
                                    mutation_prob=0.4, mut_std_low=0.02, mut_std_high=0.6,
                                    use_levy=True, random_state=seed),
    "PSO-only": lambda seed: PSO_only(pop_size=20, iter_max=40, random_state=seed),
    "GA-only": lambda seed: GA_optimizer(pop_size=20, generations=40, random_state=seed)
}
SEEDS = [0,1,2,3,4]
FOLDS = 3
TEST_RATIO = 0.2

os.makedirs("results_day4/plots", exist_ok=True)

def evaluate_solver(solver, Xtr, Xte, ytr, yte, folds, seed):
    # run the optimizer on Xtr,ytr
    res = solver.fit(Xtr, ytr, folds=folds, verbose=False, random_state=seed)
    best_pos = res['best_pos']
    best_val = res['best_val']
    params = decode_params(best_pos)
    model = SVR(C=params['C'], gamma=params['gamma'], epsilon=params['epsilon'])
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    rmse = np.sqrt(mean_squared_error(yte, pred))
    mae = mean_absolute_error(yte, pred)
    r2 = r2_score(yte, pred)
    return {
        "best_pos": best_pos,
        "best_val": best_val,
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "time": float(res.get('time', 0.0)),
        "history": res.get('history', [])
    }

if __name__ == "__main__":
    out_rows = []
    for dname, loader in DATASETS.items():
        X, y = loader()
        print(f"\n=== Dataset: {dname} | n={X.shape[0]} features={X.shape[1]} ===")
        for seed in SEEDS:
            # deterministic split per seed
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_RATIO, random_state=seed)
            for alg_name, alg_fn in ALGORITHMS.items():
                print(f"Running {alg_name} | dataset={dname} | seed={seed} ...", end=" ")
                solver = alg_fn(seed)
                start_t = time.time()
                try:
                    stats = evaluate_solver(solver, Xtr, Xte, ytr, yte, folds=FOLDS, seed=seed)
                except Exception as e:
                    print("ERROR:", e)
                    continue
                elapsed = time.time() - start_t
                print(f"done RMSE={stats['rmse']:.4f} R2={stats['r2']:.4f} time={stats['time']:.2f}s")
                row = {
                    "Dataset": dname,
                    "Algorithm": alg_name,
                    "Seed": seed,
                    "RMSE": stats['rmse'],
                    "MAE": stats['mae'],
                    "R2": stats['r2'],
                    "Best_CV_MSE": stats['best_val'],
                    "Time(s)": stats['time'],
                    "C": float(decode_params(stats['best_pos'])['C']),
                    "gamma": float(decode_params(stats['best_pos'])['gamma']),
                    "epsilon": float(decode_params(stats['best_pos'])['epsilon'])
                }
                out_rows.append(row)

                # save convergence plot for this run
                hist = stats['history']
                plt.figure(figsize=(6,3))
                if len(hist) > 0:
                    plt.plot(hist, marker='o', markersize=3, linewidth=1)
                else:
                    plt.plot([0], [stats['best_val']])
                plt.title(f"{alg_name} Convergence ({dname})")
                plt.xlabel("Iteration")
                plt.ylabel("Best CV-MSE")
                plt.grid(True, linestyle="--", alpha=0.4)
                pfile = f"results_day4/plots/{dname}_{alg_name}_seed{seed}.png"
                plt.savefig(pfile, dpi=180, bbox_inches="tight")
                plt.close()

    df = pd.DataFrame(out_rows)
    df.to_csv("results_day4/results_day4.csv", index=False)
    print("\nAll runs finished. Saved -> results_day4/results_day4.csv")
