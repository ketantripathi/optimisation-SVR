# psoga_day4.py
# Adaptive PSO-GA for SVR hyperparameter tuning (Day-4)
# Features: adaptive inertia, Levy mutation, velocity clamping, elitism, adaptive GA injection
# API: PSO_GA(...).fit(X, y, folds=3) -> dict with keys: best_pos, best_val, history, time

import numpy as np, math, time
from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

# -------------------------
# Mapping functions (log-space) and fitness
# -------------------------
def decode_params(pos):
    """pos = [X,Y,Z] where X=log2(C), Y=log2(gamma), Z=log2(1/eps)"""
    X, Y, Z = pos
    C = 2.0 ** X
    gamma = 2.0 ** Y
    eps = 1.0 / (2.0 ** Z)
    # sanitize
    C = max(1e-6, float(C))
    gamma = max(1e-12, float(gamma))
    eps = max(1e-12, float(eps))
    return {'C': C, 'gamma': gamma, 'epsilon': eps}

def fitness_function(pos, X_data, y_data, folds=3, random_state=None):
    params = decode_params(pos)
    model = SVR(C=params['C'], kernel='rbf', gamma=params['gamma'], epsilon=params['epsilon'])
    kf = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    mses = []
    for tr, va in kf.split(X_data):
        model.fit(X_data[tr], y_data[tr])
        pred = model.predict(X_data[va])
        mses.append(mean_squared_error(y_data[va], pred))
    return float(np.mean(mses))

# -------------------------
# Levy flight (for mutation)
# -------------------------
def levy_step(dim, beta=1.5, scale=0.01):
    # Mantegna's algorithm
    sigma_u = (math.gamma(1+beta) * math.sin(math.pi*beta/2) /
               (math.gamma((1+beta)/2) * beta * 2**((beta-1)/2))) ** (1/beta)
    u = np.random.normal(0, sigma_u, size=dim)
    v = np.random.normal(0, 1, size=dim)
    step = u / (np.abs(v) ** (1.0 / beta))
    return scale * step

# -------------------------
# PSO-GA Adaptive Class
# -------------------------
class PSO_GA:
    def __init__(self,
                 pop_size=20,
                 dim=3,
                 bounds=[(-5,15), (-15,3), (-10,0)], # safer ranges
                 w_max=0.9, w_min=0.3,
                 c1=1.8, c2=1.8,
                 iter_max=40,
                 T_ga=5, p_ga=0.3,
                 crossover_prob=0.9,
                 mutation_prob=0.35,
                 mut_std_low=0.05,
                 mut_std_high=0.5,
                 tournament_k=2,
                 patience=12,
                 use_levy=True,
                 random_state=None):
        self.pop_size = pop_size
        self.dim = dim
        self.bounds = np.array(bounds, dtype=float)
        self.w_max = w_max; self.w_min = w_min
        self.c1 = c1; self.c2 = c2
        self.iter_max = iter_max
        self.T_ga = T_ga; self.p_ga = p_ga
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.mut_std_low = mut_std_low; self.mut_std_high = mut_std_high
        self.tournament_k = tournament_k
        self.patience = patience
        self.use_levy = use_levy
        self.rs = np.random.RandomState(random_state)

        # internal
        self.positions = None
        self.velocities = None
        self.pbest_pos = None
        self.pbest_val = None
        self.gbest_pos = None
        self.gbest_val = np.inf
        self.history = []

    def initialize(self):
        low = self.bounds[:,0]; high = self.bounds[:,1]
        self.positions = self.rs.uniform(low=low, high=high, size=(self.pop_size, self.dim))
        vmax = (high - low) * 0.2
        self.velocities = self.rs.uniform(low=-vmax, high=vmax, size=(self.pop_size, self.dim))
        self.pbest_pos = self.positions.copy()
        self.pbest_val = np.array([np.inf]*self.pop_size)
        self.gbest_pos = None
        self.gbest_val = np.inf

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

    def tournament_select(self, fitness_vals, k=2):
        participants = self.rs.choice(self.pop_size, size=k, replace=False)
        return participants[np.argmin(fitness_vals[participants])]

    def crossover_arithmetic(self, p1, p2):
        alpha = self.rs.rand()
        return alpha*p1 + (1-alpha)*p2

    def mutate_ga(self, vec, std):
        return vec + self.rs.normal(0, std, size=vec.shape)

    def apply_ga_injection(self, fitness_vals):
        num_replace = max(1, int(self.p_ga * self.pop_size))
        worst_idx = np.argsort(fitness_vals)[-num_replace:]
        parent_pool = np.argsort(fitness_vals)[:max(2, self.pop_size//2)]
        children = []
        for _ in range(num_replace):
            p1 = self.rs.choice(parent_pool)
            p2 = self.rs.choice(parent_pool)
            if p1 == p2:
                p2 = (p1 + 1) % len(parent_pool)
                p2 = parent_pool[p2]
            child = self.positions[p1].copy()
            if self.rs.rand() < self.crossover_prob:
                child = self.crossover_arithmetic(self.positions[p1], self.positions[p2])
            # initial small mutation
            if self.rs.rand() < self.mutation_prob:
                child = self.mutate_ga(child, std=self.mut_std_low)
            children.append(child)
        return worst_idx, np.array(children)

    def fit(self, X_data, y_data, folds=3, verbose=True, random_state=None):
        start_time = time.time()
        self.initialize()
        low = self.bounds[:,0]; high = self.bounds[:,1]
        no_improve = 0
        # initial diversity baseline
        div_init = self.swarm_diversity() + 1e-8

        for it in range(1, self.iter_max+1):
            # evaluate fitness
            fitness_vals = np.array([fitness_function(self.positions[i], X_data, y_data, folds=folds, random_state=random_state)
                                     for i in range(self.pop_size)])

            # update pbest & gbest
            improved = fitness_vals < self.pbest_val
            self.pbest_val[improved] = fitness_vals[improved]
            self.pbest_pos[improved] = self.positions[improved].copy()
            min_idx = np.argmin(self.pbest_val)
            if self.pbest_val[min_idx] < self.gbest_val:
                self.gbest_val = float(self.pbest_val[min_idx])
                self.gbest_pos = self.pbest_pos[min_idx].copy()
                no_improve = 0
            else:
                no_improve += 1

            self.history.append(self.gbest_val)

            # adaptive inertia based on diversity & progress
            div = self.swarm_diversity()
            div_norm = div / (div_init + 1e-8)
            # base linear schedule
            w = self.w_max - (self.w_max - self.w_min) * (it / max(1, self.iter_max))
            # adapt: if no improvement, increase exploration (larger w)
            if no_improve >= 3:
                w = min(self.w_max, w * 1.05)
            else:
                w = max(self.w_min, w * 0.98)

            # adaptive GA trigger
            trigger_ga = (self.T_ga > 0 and it % self.T_ga == 0) or (no_improve >= 5) or (div < 0.25 * div_init)

            if trigger_ga:
                # choose mutation strength
                mut_std = self.mut_std_high if div < 0.2 * div_init else self.mut_std_low
                worst_idx, children = self.apply_ga_injection(fitness_vals)
                # mutate children (Levy or Gaussian)
                for i in range(children.shape[0]):
                    if self.rs.rand() < self.mutation_prob:
                        if self.use_levy:
                            children[i] = children[i] + levy_step(self.dim, beta=1.5, scale=mut_std)
                        else:
                            children[i] = self.mutate_ga(children[i], std=mut_std)
                # replace worst
                for k, idx in enumerate(worst_idx):
                    self.positions[idx] = np.clip(children[k], low, high)
                    # small velocity reset
                    self.velocities[idx] = (self.rs.rand(self.dim) - 0.5) * (high - low) * 0.05

            # PSO velocity & position update
            r1 = self.rs.rand(self.pop_size, self.dim)
            r2 = self.rs.rand(self.pop_size, self.dim)
            cognitive = self.c1 * r1 * (self.pbest_pos - self.positions)
            social = self.c2 * r2 * (self.gbest_pos - self.positions)
            self.velocities = w * self.velocities + cognitive + social

            # velocity clamping and cooling
            vmax = (self.bounds[:,1] - self.bounds[:,0]) * 0.15
            self.velocities = np.clip(self.velocities, -vmax, vmax)
            self.velocities *= 0.98  # cooling

            self.positions = self.positions + self.velocities
            self.clip_positions()

            # elitism: preserve global best into population (replace worst pbest)
            if self.gbest_pos is not None:
                worst_pbest_idx = np.argmax(self.pbest_val)
                self.positions[worst_pbest_idx] = self.gbest_pos.copy()
                self.pbest_pos[worst_pbest_idx] = self.gbest_pos.copy()
                self.pbest_val[worst_pbest_idx] = self.gbest_val

            if verbose and it % 5 == 0:
                print(f"Iter {it:03d} best CV-MSE: {self.gbest_val:.6f} div={div:.4f} no_imp={no_improve}")

            # early stop
            if no_improve >= self.patience:
                if verbose:
                    print(f"No improvement for {self.patience} iters. Early stop at iter {it}.")
                break

        total_time = time.time() - start_time
        return {
            'best_pos': self.gbest_pos,
            'best_val': float(self.gbest_val),
            'history': self.history,
            'time': total_time
        }

# -------------------------
# PSO-only wrapper
# -------------------------
class PSO_only(PSO_GA):
    def __init__(self, **kwargs):
        kwargs['T_ga'] = kwargs.get('iter_max', 40) + 9999
        super().__init__(**kwargs)
