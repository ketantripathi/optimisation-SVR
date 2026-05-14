# psoga_svr.py
# PSO–GA hybrid and PSO-only for SVR hyperparameter optimization
# Requirements: numpy, scikit-learn, matplotlib, pandas
# python >= 3.8

import numpy as np
import math
import time
from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# -------------------------
# Mapping functions (log-space)
# -------------------------
def decode_params(pos):
    """pos = [X,Y,Z]; X=log2(C), Y=log2(gamma), Z=log2(1/eps)"""
    X, Y, Z = pos
    C = 2.0 ** X
    gamma = 2.0 ** Y
    eps = 1.0 / (2.0 ** Z)
    return {'C': float(C), 'gamma': float(gamma), 'epsilon': float(eps)}

def encode_params(C, gamma, epsilon):
    return np.array([math.log2(C), math.log2(gamma), math.log2(1.0 / epsilon)])

# -------------------------
# Fitness function: mean CV-MSE (lower is better)
# -------------------------
def fitness_function(pos, X_data, y_data, folds=3, random_state=None):
    params = decode_params(pos)
    model = SVR(C=params['C'], kernel='rbf', gamma=params['gamma'], epsilon=params['epsilon'])
    kf = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    mses = []
    for train_idx, val_idx in kf.split(X_data):
        Xtr, Xv = X_data[train_idx], X_data[val_idx]
        ytr, yv = y_data[train_idx], y_data[val_idx]
        model.fit(Xtr, ytr)
        pred = model.predict(Xv)
        mses.append(mean_squared_error(yv, pred))
    return float(np.mean(mses))

# -------------------------
# PSO–GA Hybrid
# -------------------------
class PSO_GA:
    def __init__(self,
                 pop_size=30,
                 dim=3,
                 bounds=[(-10,10), (-10,10), (-2,5)],
                 w_max=0.9, w_min=0.4,
                 c1=2.0, c2=2.0,
                 iter_max=100,
                 T_ga=3, p_ga=0.4,
                 crossover_prob=0.9, mutation_prob=0.35,
                 mut_std_low=0.2, mut_std_high=2.0,
                 tournament_k=2,
                 patience=20,
                 random_state=None):
        self.pop_size = pop_size
        self.dim = dim
        self.bounds = np.array(bounds)
        self.w_max = w_max
        self.w_min = w_min
        self.c1 = c1
        self.c2 = c2
        self.iter_max = iter_max
        self.T_ga = T_ga
        self.p_ga = p_ga
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.mut_std_low = mut_std_low
        self.mut_std_high = mut_std_high
        self.tournament_k = tournament_k
        self.patience = patience
        self.rs = np.random.RandomState(random_state)

    # Initialization
    def initialize(self):
        low, high = self.bounds[:,0], self.bounds[:,1]
        self.positions = self.rs.uniform(low=low, high=high, size=(self.pop_size, self.dim))
        vmax = (high - low) * 0.2
        self.velocities = self.rs.uniform(low=-vmax, high=vmax, size=(self.pop_size, self.dim))
        self.pbest_pos = self.positions.copy()
        self.pbest_val = np.array([np.inf]*self.pop_size)
        self.gbest_pos = None
        self.gbest_val = np.inf

    def clip_positions(self):
        for d in range(self.dim):
            self.positions[:, d] = np.clip(self.positions[:, d], self.bounds[d,0], self.bounds[d,1])

    def swarm_diversity(self):
        pos = self.positions
        n = pos.shape[0]
        if n <= 1:
            return 0.0
        dsum, cnt = 0.0, 0
        for i in range(n):
            for j in range(i+1, n):
                dsum += np.linalg.norm(pos[i] - pos[j])
                cnt += 1
        return dsum / max(1, cnt)

    def tournament_select(self, fitness_vals, num_select):
        selected = []
        for _ in range(num_select):
            participants = self.rs.choice(self.pop_size, self.tournament_k, replace=False)
            best = participants[np.argmin(fitness_vals[participants])]
            selected.append(best)
        return selected

    def crossover_arithmetic(self, p1, p2):
        alpha = self.rs.rand()
        return alpha*p1 + (1-alpha)*p2

    def mutate(self, vec, std):
        return vec + self.rs.normal(0, std, size=vec.shape)

    def apply_ga_injection(self, fitness_vals):
        num_replace = max(1, int(self.p_ga * self.pop_size))
        worst_idx = np.argsort(fitness_vals)[-num_replace:]
        half = max(2, self.pop_size // 2)
        parent_pool = np.argsort(fitness_vals)[:half]
        children = []
        for _ in range(num_replace):
            p1, p2 = self.rs.choice(parent_pool, size=2, replace=False)
            c1 = self.positions[p1].copy()
            if self.rs.rand() < self.crossover_prob:
                c1 = self.crossover_arithmetic(self.positions[p1], self.positions[p2])
            if self.rs.rand() < self.mutation_prob:
                c1 = self.mutate(c1, std=self.mut_std_low)
            children.append(c1)
        return worst_idx, np.array(children)

    def fit(self, X_data, y_data, folds=3, verbose=True):
        start_time = time.time()
        self.initialize()
        low, high = self.bounds[:,0], self.bounds[:,1]
        no_improve, best_history = 0, []

        for it in range(1, self.iter_max+1):
            w = self.w_max - (self.w_max - self.w_min) * (it / self.iter_max)
            fitness_vals = np.array([
                fitness_function(self.positions[i], X_data, y_data, folds=folds)
                for i in range(self.pop_size)
            ])

            improved = fitness_vals < self.pbest_val
            self.pbest_val[improved] = fitness_vals[improved]
            self.pbest_pos[improved] = self.positions[improved].copy()

            min_idx = np.argmin(self.pbest_val)
            if self.pbest_val[min_idx] < self.gbest_val:
                self.gbest_val = self.pbest_val[min_idx]
                self.gbest_pos = self.pbest_pos[min_idx].copy()
                no_improve = 0
            else:
                no_improve += 1

            best_history.append(self.gbest_val)
            if verbose and it % 5 == 0:
                print(f"Iter {it:03d} best CV-MSE: {self.gbest_val:.6f} diversity: {self.swarm_diversity():.4f}")

            # --- Adaptive GA Injection ---
            diversity = self.swarm_diversity()
            div_thresh = 0.2 * np.mean(self.bounds[:,1] - self.bounds[:,0])
            trigger_ga = (it % self.T_ga == 0) or (no_improve >= 3 and diversity < div_thresh)

            if trigger_ga:
                mut_std = self.mut_std_high if diversity < div_thresh else self.mut_std_low
                worst_idx, children = self.apply_ga_injection(fitness_vals)
                for i in range(children.shape[0]):
                    if self.rs.rand() < self.mutation_prob:
                        children[i] = self.mutate(children[i], std=mut_std)
                for k, idx in enumerate(worst_idx):
                    self.positions[idx] = np.clip(children[k], low, high)
                    self.velocities[idx] = (self.rs.rand(self.dim) - 0.5) * (high - low) * 0.1


            # PSO updates
            r1 = self.rs.rand(self.pop_size, self.dim)
            r2 = self.rs.rand(self.pop_size, self.dim)
            cognitive = self.c1 * r1 * (self.pbest_pos - self.positions)
            social = self.c2 * r2 * (self.gbest_pos - self.positions)
            self.velocities = w * self.velocities + cognitive + social
            self.positions += self.velocities
            self.clip_positions()

            if no_improve >= self.patience:
                if verbose:
                    print(f"No improvement in {self.patience} iterations. Early stop at iter {it}.")
                break

        self.history = best_history
        total_time = time.time() - start_time
        return {
            'best_pos': self.gbest_pos,
            'best_val': self.gbest_val,
            'history': best_history,
            'time': total_time
        }

# -------------------------
# PSO-only wrapper
# -------------------------
class PSO_only(PSO_GA):
    """Pure PSO variant that disables GA injection."""
    def __init__(self, **kwargs):
        # set T_ga to a very large value so GA never triggers
        kwargs['T_ga'] = kwargs.get('iter_max', 100) + 1
        super().__init__(**kwargs)

# -------------------------
# Example standalone test
# -------------------------
def run_example():
    from sklearn.datasets import make_regression
    X, y = make_regression(n_samples=300, n_features=10, noise=0.1, random_state=42)
    X = MinMaxScaler().fit_transform(X)

    solver = PSO_GA(pop_size=20, iter_max=50, T_ga=3, p_ga=0.4,
                mutation_prob=0.35, mut_std_high=2.0, mut_std_low=0.2,
                random_state=42)
    res = solver.fit(X, y, folds=3, verbose=True)
    print("Best (log-space):", res['best_pos'])
    print("Decoded params:", decode_params(res['best_pos']))
    print(f"Time elapsed: {res['time']:.2f}s")

    plt.plot(res['history'])
    plt.xlabel("Iteration"); plt.ylabel("Best CV MSE")
    plt.title("PSO-GA Convergence")
    plt.show()

if __name__ == "__main__":
    run_example()
