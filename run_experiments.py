# run_experiments.ipynb
from psoga_svr import PSO_GA, decode_params
from datasets import load_housing, load_concrete, load_abalone
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np, pandas as pd, matplotlib.pyplot as plt, os

# ----- choose dataset -----
X, y = load_housing()   # switch to load_concrete() or load_abalone()

# Split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

# Run hybrid PSO-GA
solver = PSO_GA(pop_size=20, iter_max=60, T_ga=10, random_state=42)
res = solver.fit(Xtr, ytr, folds=3, verbose=True)

# Evaluate best model
params = decode_params(res['best_pos'])
print("Best decoded params:", params)

from sklearn.svm import SVR
model = SVR(C=params['C'], gamma=params['gamma'], epsilon=params['epsilon'])
model.fit(Xtr, ytr)
pred = model.predict(Xte)
# scikit-learn versions before a 'squared' kwarg require computing RMSE via sqrt(MSE)
rmse = np.sqrt(mean_squared_error(yte, pred))
mae = mean_absolute_error(yte, pred)
r2 = r2_score(yte, pred)
print(f"Test RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")

# Save
os.makedirs("results", exist_ok=True)
pd.DataFrame({"Iteration": range(len(res['history'])), "BestCV_MSE": res['history']})\
  .to_csv("results/housing_convergence.csv", index=False)

# Plot
plt.plot(res['history'])
plt.xlabel("Iteration"); plt.ylabel("Best CV-MSE"); plt.title("PSO-GA Convergence"); plt.show()
