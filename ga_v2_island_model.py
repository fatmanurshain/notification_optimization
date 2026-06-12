"""
ga_v2_island_model.py
======================
GA Varyant 2 — Ada Modeli (Island Model GA)

Orijinalden farklar:
  ✦ Tek popülasyon yerine → K=4 bağımsız "ada" popülasyonu
  ✦ Her ada kendi parametreleriyle evrim geçirir
      Ada 0: yüksek çeşitlilik (düşük seçim baskısı, yüksek mutasyon)
      Ada 1: dengeli (orijinal ayarlar)
      Ada 2: sömürü ağırlıklı (yüksek turnuva, düşük mutasyon)
      Ada 3: karışık (çok noktalı çaprazlama)
  ✦ Her migration_interval neslinde adalar arası göç:
      Her adanın en iyisi → komşu adaya aktarılır
  ✦ Çok noktalı çaprazlama (2-point): orijinal uniform yerine

Beklendi davranış:
  Paralel keşif sayesinde yerel optimumdan kaçma oranı artar;
  göç mekanizması iyi genlerin tüm adalara yayılmasını sağlar.
"""

import numpy as np
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

from problem import (
    UserProfile, generate_users, random_solution,
    fitness, repair, MINUTES_PER_DAY, QUIET_END
)


@dataclass
class GAv2Params:
    n_islands:          int   = 4
    island_size:        int   = 60       # Her ada popülasyonu (toplam = n_islands × island_size)
    n_generations:      int   = 400
    migration_interval: int   = 25       # Kaç nesilde bir göç olsun
    migration_size:     int   = 3        # Göç eden birey sayısı
    elitism_ratio:      float = 0.05
    max_evaluations:    int   = 50_000
    seed:               int   = 42

# Ada başına parametre seti
ISLAND_CONFIGS = [
    {"crossover_prob": 0.70, "mutation_prob": 0.05, "tournament_size": 3,  "crossover_type": "two_point"},  # yüksek çeşitlilik
    {"crossover_prob": 0.85, "mutation_prob": 0.01, "tournament_size": 5,  "crossover_type": "uniform"},    # dengeli (orijinal)
    {"crossover_prob": 0.90, "mutation_prob": 0.005,"tournament_size": 7,  "crossover_type": "uniform"},    # yoğun sömürü
    {"crossover_prob": 0.80, "mutation_prob": 0.03, "tournament_size": 4,  "crossover_type": "two_point"},  # karışık
]


class GA_IslandModel:
    def __init__(self, users, n_categories, params=GAv2Params()):
        self.users   = users
        self.n_cat   = n_categories
        self.params  = params
        self.rng     = np.random.default_rng(params.seed)

        self.best_solution: Optional[np.ndarray] = None
        self.best_fitness   = -np.inf
        self.history        = []
        self.island_history = [[] for _ in range(params.n_islands)]
        self.eval_count     = 0
        self.elapsed_time   = 0.0

    def _evaluate(self, ind):
        self.eval_count += 1
        return fitness(ind, self.users)

    def _tournament(self, pop, scores, τ):
        idxs = self.rng.integers(0, len(pop), size=τ)
        best = idxs[int(np.argmax([scores[i] for i in idxs]))]
        return pop[best].copy()

    def _crossover_uniform(self, p1, p2, pc):
        if self.rng.random() > pc:
            return p1.copy(), p2.copy()
        mask = self.rng.random(p1.shape) < 0.5
        return (np.where(mask, p1, p2).astype(np.int32),
                np.where(mask, p2, p1).astype(np.int32))

    def _crossover_two_point(self, p1, p2, pc):
        if self.rng.random() > pc:
            return p1.copy(), p2.copy()
        flat1 = p1.flatten()
        flat2 = p2.flatten()
        n     = len(flat1)
        pts   = sorted(self.rng.choice(n, size=2, replace=False))
        c1    = flat1.copy(); c1[pts[0]:pts[1]] = flat2[pts[0]:pts[1]]
        c2    = flat2.copy(); c2[pts[0]:pts[1]] = flat1[pts[0]:pts[1]]
        return (c1.reshape(p1.shape).astype(np.int32),
                c2.reshape(p2.shape).astype(np.int32))

    def _mutate(self, ind, p_m):
        out = ind.copy()
        for i in range(out.shape[0]):
            for k in range(out.shape[1]):
                if self.rng.random() < p_m:
                    out[i, k] = int(self.rng.integers(QUIET_END, MINUTES_PER_DAY))
        return repair(out, self.users, self.n_cat, self.rng)

    def _evolve_island(self, pop, scores, cfg, budget):
        """Tek bir adayı bir nesil ilerletir."""
        p         = self.params
        n_elite   = max(1, int(len(pop) * p.elitism_ratio))
        pc        = cfg["crossover_prob"]
        pm        = cfg["mutation_prob"]
        τ         = cfg["tournament_size"]
        cx_type   = cfg["crossover_type"]
        used      = 0

        sorted_idx  = np.argsort(scores)[::-1]
        new_pop     = [pop[i].copy()  for i in sorted_idx[:n_elite]]
        new_scores  = [scores[i]      for i in sorted_idx[:n_elite]]

        while len(new_pop) < len(pop) and used < budget:
            p1 = self._tournament(pop, scores, τ)
            p2 = self._tournament(pop, scores, τ)
            if cx_type == "two_point":
                c1, c2 = self._crossover_two_point(p1, p2, pc)
            else:
                c1, c2 = self._crossover_uniform(p1, p2, pc)
            c1 = self._mutate(c1, pm)
            c2 = self._mutate(c2, pm)
            sc1 = self._evaluate(c1); used += 1
            sc2 = self._evaluate(c2); used += 1
            new_pop.append(c1);  new_scores.append(sc1)
            if len(new_pop) < len(pop):
                new_pop.append(c2); new_scores.append(sc2)

        return new_pop, new_scores

    def _migrate(self, islands_pop, islands_scores):
        """
        Halka topoloji: ada i'nin en iyisi → ada (i+1) % K'ya göç eder.
        Hedef adadaki en kötü birey silinir.
        """
        p  = self.params
        K  = p.n_islands
        emigrants = []
        for i in range(K):
            best_idx = int(np.argmax(islands_scores[i]))
            emigrants.append((islands_pop[i][best_idx].copy(),
                              islands_scores[i][best_idx]))

        for i in range(K):
            target = (i + 1) % K
            for emig, emig_score in emigrants[:p.migration_size]:
                worst_idx = int(np.argmin(islands_scores[target]))
                if emig_score > islands_scores[target][worst_idx]:
                    islands_pop[target][worst_idx]    = emig.copy()
                    islands_scores[target][worst_idx] = emig_score

    def run(self):
        p     = self.params
        start = time.time()

        # Her adayı başlat
        islands_pop    = []
        islands_scores = []
        for i in range(p.n_islands):
            pop    = [random_solution(self.users, self.n_cat, self.rng)
                      for _ in range(p.island_size)]
            scores = [self._evaluate(ind) for ind in pop]
            islands_pop.append(pop)
            islands_scores.append(scores)

        budget_per_island = max(1, p.island_size // 2)

        for gen in range(p.n_generations):
            if self.eval_count >= p.max_evaluations:
                break

            for i in range(p.n_islands):
                cfg = ISLAND_CONFIGS[i % len(ISLAND_CONFIGS)]
                islands_pop[i], islands_scores[i] = self._evolve_island(
                    islands_pop[i], islands_scores[i], cfg, budget_per_island
                )
                best_i = max(islands_scores[i])
                self.island_history[i].append(best_i)

                if best_i > self.best_fitness:
                    self.best_fitness  = best_i
                    idx                = int(np.argmax(islands_scores[i]))
                    self.best_solution = islands_pop[i][idx].copy()

            # Göç
            if (gen + 1) % p.migration_interval == 0:
                self._migrate(islands_pop, islands_scores)
                print(f"  [GA-v2] Göç gerçekleşti — Nesil {gen+1} | "
                      f"En iyi: {self.best_fitness:.5f}")

            self.history.append(self.best_fitness)

            if (gen + 1) % 50 == 0:
                island_bests = [max(sc) for sc in islands_scores]
                print(f"  [GA-v2] Nesil {gen+1:4d} | "
                      f"Küresel en iyi: {self.best_fitness:.5f} | "
                      f"Ada en iyileri: {[f'{b:.4f}' for b in island_bests]} | "
                      f"Değ.: {self.eval_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[GA-v2] Tamamlandı — F(X): {self.best_fitness:.5f} | "
              f"Süre: {self.elapsed_time:.2f}s")
        return self.best_solution, self.best_fitness, self.history


if __name__ == "__main__":
    users = generate_users(n_users=50, seed=42)
    ga = GA_IslandModel(users, n_categories=3,
            params=GAv2Params(island_size=30, max_evaluations=10_000, seed=42))
    best_sol, best_fit, hist = ga.run()
    print(f"Final F(X): {best_fit:.5f}")
