# a_psoga_svr.py
# Adaptive PSO–GA (A-PSO-GA) with Lévy Mutation

import numpy as np, math, time
from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

def decode_params(pos):
    X, Y, Z = pos
    return {'C': 2**X, 'gamma': 2**Y, 'epsilon': 1.0 / (2**Z)}

def fitness_function(pos, X_data, y_data, folds=3):
    params = decode_params(pos)
    model = SVR(C=params['C'], kernel='rbf', gamma=params['gamma'], epsilon=params['epsilon'])
    kf = KFold(n_splits=folds, shuffle=True, random_state=None)
    mses = []
    for tr, va in kf.split(X_data):
        model.fit(X_data[tr], y_data[tr])
        pred = model.predict(X_data[va])
        mses.append(mean_squared_error(y_data[va], pred))
    return float(np.mean(mses))

class A_PSO_GA:
    def __init__(self, pop_size=30, dim=3, bounds=[(-10,10),(-10,10),(-2,5)],
                 w_max=0.9, w_min=0.4, c1=2.0, c2=2.0,
                 iter_max=100, T_ga=5, p_ga=0.3, random_state=None):
        self.pop_size = pop_size; self.dim = dim
        self.bounds = np.array(bounds)
        self.w_max, self.w_min = w_max, w_min
        self.c1, self.c2 = c1, c2
        self.iter_max = iter_max
        self.T_ga = T_ga; self.p_ga = p_ga
        self.rs = np.random.RandomState(random_state)

    def levy_mutation(self, vec):
        beta = 1.5
        sigma = (math.gamma(1+beta) * math.sin(math.pi*beta/2) /
                 (math.gamma((1+beta)/2)*beta*2**((beta-1)/2))) ** (1/beta)
        u = np.random.randn(len(vec)) * sigma
        v = np.random.randn(len(vec))
        step = u / np.abs(v)**(1/beta)
        return vec + 0.01 * step

    def swarm_diversity(self):
        pos = self.positions
        n = pos.shape[0]
        dsum, cnt = 0.0, 0
        for i in range(n):
            for j in range(i+1,n):
                dsum += np.linalg.norm(pos[i]-pos[j])
                cnt += 1
        return dsum / max(cnt,1)

    def initialize(self):
        low, high = self.bounds[:,0], self.bounds[:,1]
        self.positions = self.rs.uniform(low, high, (self.pop_size, self.dim))
        vmax = (high - low) * 0.2
        self.velocities = self.rs.uniform(-vmax, vmax, (self.pop_size, self.dim))
        self.pbest_pos = self.positions.copy()
        self.pbest_val = np.ones(self.pop_size)*np.inf
        self.gbest_pos = None
        self.gbest_val = np.inf

    def fit(self, X, y, folds=3, verbose=True):
        self.initialize()
        div_init = self.swarm_diversity()
        history = []; t0 = time.time()

        for it in range(1, self.iter_max+1):
            # Adaptive inertia
            div = self.swarm_diversity()
            div_norm = div / (div_init + 1e-8)
            w = self.w_min + (self.w_max - self.w_min)*np.exp(-2*div_norm)

            fitness = np.array([fitness_function(p, X, y, folds) for p in self.positions])
            improved = fitness < self.pbest_val
            self.pbest_val[improved] = fitness[improved]
            self.pbest_pos[improved] = self.positions[improved].copy()
            if np.min(self.pbest_val) < self.gbest_val:
                self.gbest_val = np.min(self.pbest_val)
                self.gbest_pos = self.pbest_pos[np.argmin(self.pbest_val)].copy()

            # PSO update
            r1 = self.rs.rand(self.pop_size, self.dim)
            r2 = self.rs.rand(self.pop_size, self.dim)
            cognitive = self.c1 * r1 * (self.pbest_pos - self.positions)
            social = self.c2 * r2 * (self.gbest_pos - self.positions)
            self.velocities = w*self.velocities + cognitive + social
            self.positions += self.velocities

            # Periodic GA injection with Lévy mutation
            if it % self.T_ga == 0:
                worst_idx = np.argsort(fitness)[-int(self.p_ga*self.pop_size):]
                for i in worst_idx:
                    self.positions[i] = self.levy_mutation(self.positions[i])
            history.append(self.gbest_val)

            if verbose and it % 5 == 0:
                print(f"Iter {it:03d} | Best CV-MSE: {self.gbest_val:.6f}")

        return {'best_pos': self.gbest_pos, 'best_val': self.gbest_val,
                'history': history, 'time': time.time()-t0}
