"""
genetic_algorithm.py
====================
Bildirim Zamanlama Optimizasyonu — Genetik Algoritma (GA)

Özellikler:
  - Tam sayı kodlamalı kromozom (N_users × N_categories)
  - Turnuva seçimi (τ = 5)
  - Uniform çaprazlama (p_c = 0.85)
  - Rastgele yeniden atama mutasyonu (p_m = 0.01)
  - Elitizm (%5)
  - Onarım operatörü ile kısıt yönetimi
"""

import numpy as np
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

from problem import (
    UserProfile, generate_users, random_solution,
    fitness, repair, MINUTES_PER_DAY, QUIET_END, MIN_GAP_MINUTES
)


# ─── Parametre Sınıfı ─────────────────────────────────────────────────────────
@dataclass
class GAParams:
    population_size:    int   = 200
    n_generations:      int   = 500
    crossover_prob:     float = 0.85
    mutation_prob:      float = 0.01
    tournament_size:    int   = 5
    elitism_ratio:      float = 0.05
    max_evaluations:    int   = 50_000
    seed:               int   = 42


# ─── GA Sınıfı ───────────────────────────────────────────────────────────────
class GeneticAlgorithm:
    def __init__(self,
                 users: List[UserProfile],
                 n_categories: int,
                 params: GAParams = GAParams()):
        self.users        = users
        self.n_cat        = n_categories
        self.params       = params
        self.rng          = np.random.default_rng(params.seed)

        # İzleme
        self.best_solution:    Optional[np.ndarray] = None
        self.best_fitness:     float                = -np.inf
        self.history:          List[float]          = []   # nesil başına en iyi
        self.avg_history:      List[float]          = []   # nesil başına ortalama
        self.eval_count:       int                  = 0
        self.elapsed_time:     float                = 0.0

    # ── Başlangıç Popülasyonu ─────────────────────────────────────────────────
    def _init_population(self) -> List[np.ndarray]:
        return [
            random_solution(self.users, self.n_cat, self.rng)
            for _ in range(self.params.population_size)
        ]

    # ── Uygunluk Değerlendirmesi ──────────────────────────────────────────────
    def _evaluate(self, individual: np.ndarray) -> float:
        self.eval_count += 1
        return fitness(individual, self.users)

    # ── Turnuva Seçimi ────────────────────────────────────────────────────────
    def _tournament_select(self,
                           population: List[np.ndarray],
                           scores: List[float]) -> np.ndarray:
        τ = self.params.tournament_size
        idxs = self.rng.integers(0, len(population), size=τ)
        best_idx = idxs[int(np.argmax([scores[i] for i in idxs]))]
        return population[best_idx].copy()

    # ── Uniform Çaprazlama ────────────────────────────────────────────────────
    def _crossover(self,
                   parent1: np.ndarray,
                   parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.rng.random() > self.params.crossover_prob:
            return parent1.copy(), parent2.copy()

        mask     = self.rng.random(parent1.shape) < 0.5
        child1   = np.where(mask, parent1, parent2)
        child2   = np.where(mask, parent2, parent1)
        return child1.astype(np.int32), child2.astype(np.int32)

    # ── Mutasyon ──────────────────────────────────────────────────────────────
    def _mutate(self, individual: np.ndarray) -> np.ndarray:
        ind = individual.copy()
        for i in range(ind.shape[0]):
            for k in range(ind.shape[1]):
                if self.rng.random() < self.params.mutation_prob:
                    # Geçerli bir dakikaya rastgele yeniden ata
                    new_t = int(self.rng.integers(QUIET_END, MINUTES_PER_DAY))
                    ind[i, k] = new_t
        return repair(ind, self.users, self.n_cat, self.rng)

    # ── Ana GA Döngüsü ────────────────────────────────────────────────────────
    def run(self) -> Tuple[np.ndarray, float, List[float]]:
        p      = self.params
        start  = time.time()

        # 1. Başlangıç popülasyonu
        population = self._init_population()
        scores     = [self._evaluate(ind) for ind in population]

        n_elite = max(1, int(p.population_size * p.elitism_ratio))

        for gen in range(p.n_generations):
            if self.eval_count >= p.max_evaluations:
                break

            # Elitizm: en iyi n_elite bireyi koru
            sorted_idx = np.argsort(scores)[::-1]
            elites     = [population[i].copy() for i in sorted_idx[:n_elite]]
            elite_scores = [scores[i] for i in sorted_idx[:n_elite]]

            # Yeni nesil üret
            new_pop    = elites[:]
            new_scores = elite_scores[:]

            while len(new_pop) < p.population_size:
                p1 = self._tournament_select(population, scores)
                p2 = self._tournament_select(population, scores)
                c1, c2 = self._crossover(p1, p2)
                c1 = self._mutate(c1)
                c2 = self._mutate(c2)

                new_pop.append(c1);   new_scores.append(self._evaluate(c1))
                if len(new_pop) < p.population_size:
                    new_pop.append(c2); new_scores.append(self._evaluate(c2))

                if self.eval_count >= p.max_evaluations:
                    break

            population = new_pop
            scores     = new_scores

            # İzleme
            gen_best = max(scores)
            gen_avg  = float(np.mean(scores))
            self.history.append(gen_best)
            self.avg_history.append(gen_avg)

            if gen_best > self.best_fitness:
                self.best_fitness   = gen_best
                best_idx_           = int(np.argmax(scores))
                self.best_solution  = population[best_idx_].copy()

            if (gen + 1) % 50 == 0:
                print(f"  [GA] Nesil {gen+1:4d} | "
                      f"En iyi: {self.best_fitness:.5f} | "
                      f"Ort: {gen_avg:.5f} | "
                      f"Değ. sayısı: {self.eval_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[GA] Tamamlandı — "
              f"En iyi F(X): {self.best_fitness:.5f} | "
              f"Süre: {self.elapsed_time:.2f}s | "
              f"Değerlendirme: {self.eval_count}")
        return self.best_solution, self.best_fitness, self.history


# ─── Test ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Genetik Algoritma — Bildirim Zamanlama Optimizasyonu")
    print("=" * 60)

    users  = generate_users(n_users=50, seed=42)
    params = GAParams(
        population_size = 100,
        n_generations   = 200,
        max_evaluations = 10_000,
        seed            = 42,
    )

    ga = GeneticAlgorithm(users, n_categories=3, params=params)
    best_sol, best_fit, history = ga.run()

    print(f"\nEn iyi çözümün ilk 5 kullanıcısı:")
    for i in range(min(5, len(users))):
        times = [f"{best_sol[i,k]//60:02d}:{best_sol[i,k]%60:02d}"
                 for k in range(3)]
        print(f"  Kullanıcı {i}: {times}")
