# ga_optimizer.py
# Pure Genetic Algorithm (GA) optimizer for SVR hyperparameter tuning
# Compatible API with PSO_GA and PSO_only classes

import numpy as np
import time
from psoga_svr import decode_params, fitness_function  # reuse same definitions

class GA_optimizer:
    def __init__(self,
                 pop_size=30,
                 dim=3,
                 bounds=[(-10,10), (-10,10), (-2,5)],
                 generations=100,
                 crossover_prob=0.9,
                 mutation_prob=0.2,
                 tournament_k=2,
                 mut_std_low=0.1,
                 mut_std_high=1.0,
                 patience=20,
                 random_state=None):
        self.pop_size = pop_size
        self.dim = dim
        self.bounds = np.array(bounds)
        self.generations = generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.tournament_k = tournament_k
        self.mut_std_low = mut_std_low
        self.mut_std_high = mut_std_high
        self.patience = patience
        self.rs = np.random.RandomState(random_state)

        self.positions = None
        self.fitness_vals = None
        self.best_pos = None
        self.best_val = np.inf
        self.history = []

    # -------------------------
    # Helper methods
    # -------------------------
    def initialize(self):
        low, high = self.bounds[:,0], self.bounds[:,1]
        self.positions = self.rs.uniform(low=low, high=high, size=(self.pop_size, self.dim))
        self.fitness_vals = np.array([np.inf]*self.pop_size)

    def clip_positions(self):
        for d in range(self.dim):
            self.positions[:,d] = np.clip(self.positions[:,d], self.bounds[d,0], self.bounds[d,1])

    def swarm_diversity(self):
        pos = self.positions
        n = pos.shape[0]
        if n <= 1: return 0.0
        dsum, cnt = 0.0, 0
        for i in range(n):
            for j in range(i+1, n):
                dsum += np.linalg.norm(pos[i]-pos[j])
                cnt += 1
        return dsum / max(1, cnt)

    def tournament_select(self, num_select):
        """Select indices of individuals via tournament selection"""
        selected = []
        for _ in range(num_select):
            participants = self.rs.choice(self.pop_size, self.tournament_k, replace=False)
            best = participants[np.argmin(self.fitness_vals[participants])]
            selected.append(best)
        return np.array(selected)

    def crossover_arithmetic(self, p1, p2):
        alpha = self.rs.rand()
        return alpha * p1 + (1 - alpha) * p2

    def mutate(self, vec, std):
        return vec + self.rs.normal(0, std, size=vec.shape)

        # -------------------------
    # Main GA routine
    # -------------------------
    def fit(self, X_data, y_data, folds=3, verbose=True, random_state=None):
        # random_state is accepted for API compatibility — GA uses its own internal RNG (self.rs)
        start_time = time.time()
        self.initialize()
        low, high = self.bounds[:,0], self.bounds[:,1]
        no_improve = 0

        for gen in range(1, self.generations+1):
            # evaluate all individuals
            for i in range(self.pop_size):
                self.fitness_vals[i] = fitness_function(
                    self.positions[i], X_data, y_data, folds=folds, random_state=random_state
                )

            # update best
            min_idx = np.argmin(self.fitness_vals)
            if self.fitness_vals[min_idx] < self.best_val:
                self.best_val = self.fitness_vals[min_idx]
                self.best_pos = self.positions[min_idx].copy()
                no_improve = 0
            else:
                no_improve += 1

            self.history.append(self.best_val)

            if verbose and gen % 5 == 0:
                print(f"Gen {gen:03d} best CV-MSE: {self.best_val:.6f} diversity: {self.swarm_diversity():.4f}")

            # Early stop
            if no_improve >= self.patience:
                if verbose:
                    print(f"No improvement in {self.patience} gens. Early stopping at gen {gen}.")
                break

            # selection + genetic operations
            parents_idx = self.tournament_select(self.pop_size)
            new_population = []

            diversity = self.swarm_diversity()
            div_thresh = 0.5 * np.mean(self.bounds[:,1] - self.bounds[:,0])
            mut_std = self.mut_std_high if diversity < div_thresh else self.mut_std_low

            for i in range(0, self.pop_size, 2):
                p1 = self.positions[parents_idx[i]].copy()
                p2 = self.positions[parents_idx[(i+1) % self.pop_size]].copy()
                c1, c2 = p1.copy(), p2.copy()

                # crossover
                if self.rs.rand() < self.crossover_prob:
                    c1 = self.crossover_arithmetic(p1, p2)
                    c2 = self.crossover_arithmetic(p2, p1)

                # mutation
                if self.rs.rand() < self.mutation_prob:
                    c1 = self.mutate(c1, mut_std)
                if self.rs.rand() < self.mutation_prob:
                    c2 = self.mutate(c2, mut_std)

                new_population.append(c1)
                new_population.append(c2)

            self.positions = np.array(new_population)
            self.clip_positions()

        total_time = time.time() - start_time
        return {
            'best_pos': self.best_pos,
            'best_val': self.best_val,
            'history': self.history,
            'time': total_time
        }

# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    from sklearn.datasets import make_regression
    from sklearn.preprocessing import MinMaxScaler
    import matplotlib.pyplot as plt

    X, y = make_regression(n_samples=300, n_features=10, noise=0.1, random_state=42)
    X = MinMaxScaler().fit_transform(X)

    solver = GA_optimizer(pop_size=20, generations=50, random_state=42)
    res = solver.fit(X, y, folds=3, verbose=True)
    print("\nBest (log-space):", res['best_pos'])
    print("Decoded params:", decode_params(res['best_pos']))
    print(f"Time elapsed: {res['time']:.2f}s")

    plt.plot(res['history'])
    plt.xlabel("Generation"); plt.ylabel("Best CV MSE")
    plt.title("GA Convergence")
    plt.show()
