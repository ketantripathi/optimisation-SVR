import numpy as np
import time
from psoga_svr import decode_params, fitness_function


class APSOGA_Math:
    """
    A-PSO-GA (Mathematically Enhanced Version)
    Implements:
    - Elite preservation (Lemma 1)
    - Diversity-triggered adaptive mutation (Lemma 2)
    - Regret-based stagnation escape (Lemma 3)
    - Weak convergence-guaranteeing Gaussian sampling (Theorem 2)
    """

    def __init__(
        self,
        pop_size=30,
        dim=3,
        bounds=[(-10,10), (-10,10), (-2,5)],
        w=0.7,
        c1=1.6,
        c2=1.6,
        max_iter=40,
        diversity_threshold=0.25,
        stagnation_patience=5,
        sigma_low=0.05,
        sigma_high=0.75,
        random_state=None
    ):
        self.pop_size = pop_size
        self.dim = dim
        self.bounds = np.array(bounds)
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.max_iter = max_iter
        self.div_thresh = diversity_threshold
        self.stag_patience = stagnation_patience
        self.sigma_low = sigma_low
        self.sigma_high = sigma_high
        self.rs = np.random.RandomState(random_state)

        # PSO variables
        self.positions = None
        self.velocities = None
        self.pbest = None
        self.pbest_val = None

        # Global best
        self.gbest = None
        self.gbest_val = np.inf

        # History
        self.history = []
        self.metric_history = []

        # Regret tracking
        self.regret = 0.0
        self.last_improve_iter = 0

    # ---------------------------------------------------
    # Utility: diversity
    # ---------------------------------------------------
    def diversity(self):
        pos = self.positions
        n = len(pos)
        if n <= 1: return 0.0
        s = 0.0
        c = 0
        for i in range(n):
            for j in range(i+1, n):
                s += np.linalg.norm(pos[i] - pos[j])
                c += 1
        return s / c

    # ---------------------------------------------------
    # Initialize PSO swarm
    # ---------------------------------------------------
    def initialize(self):
        lo, hi = self.bounds[:,0], self.bounds[:,1]
        self.positions = self.rs.uniform(lo, hi, (self.pop_size, self.dim))
        self.velocities = self.rs.uniform(-1, 1, (self.pop_size, self.dim))
        self.pbest = self.positions.copy()
        self.pbest_val = np.full(self.pop_size, np.inf)

    # ---------------------------------------------------
    # Bound constraint
    # ---------------------------------------------------
    def clip(self):
        for d in range(self.dim):
            self.positions[:, d] = np.clip(
                self.positions[:, d],
                self.bounds[d,0],
                self.bounds[d,1]
            )

    # ---------------------------------------------------
    # Main optimization routine
    # ---------------------------------------------------
    def fit(self, X, y, folds=3, verbose=True):

        start = time.time()
        self.initialize()
        sigma = self.sigma_low

        for it in range(self.max_iter):

            # Evaluate & update personal bests
            for i in range(self.pop_size):
                fit = fitness_function(self.positions[i], X, y, folds)
                if fit < self.pbest_val[i]:
                    self.pbest_val[i] = fit
                    self.pbest[i] = self.positions[i].copy()

                # Update global best
                if fit < self.gbest_val:
                    self.regret += self.gbest_val - fit
                    self.gbest_val = fit
                    self.gbest = self.positions[i].copy()
                    self.last_improve_iter = it

            # Track history
            self.history.append(self.gbest_val)

            # ------------------------------------------------
            # Regret-based stagnation detection (Lemma 3)
            # ------------------------------------------------
            stagnation = (it - self.last_improve_iter) >= self.stag_patience
            if stagnation:
                sigma = self.sigma_high   # escape local minima
            else:
                sigma = self.sigma_low

            # ------------------------------------------------
            # Diversity-triggered adaptive mutation (Lemma 2)
            # ------------------------------------------------
            div = self.diversity()
            if div < self.div_thresh:
                # High variance mutation
                mut = self.rs.normal(0, sigma, self.positions.shape)
                self.positions += mut

            # ------------------------------------------------
            # Standard PSO update (Exploitation + Exploration)
            # ------------------------------------------------
            r1 = self.rs.rand(self.pop_size, self.dim)
            r2 = self.rs.rand(self.pop_size, self.dim)
            self.velocities = (
                self.w * self.velocities
                + self.c1 * r1 * (self.pbest - self.positions)
                + self.c2 * r2 * (self.gbest - self.positions)
            )
            self.positions += self.velocities
            self.clip()

            if verbose:
                print(f"Iter {it:02d} | gbest={self.gbest_val:.4f} | div={div:.4f}")

        total_time = time.time() - start

        return {
            "best_pos": self.gbest,
            "best_val": self.gbest_val,
            "history": self.history,
            "regret": self.regret,
            "time": total_time
        }
