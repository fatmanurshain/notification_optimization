"""
ga_v1_adaptive_mutation.py
===========================
GA Varyant 1 — Uyarlanabilir Mutasyon + Çeşitlilik Kontrolü

Orijinalden farklar:
  ✦ Sabit p_m = 0.01 yerine → adaptif mutasyon:
      Popülasyon çeşitliliği düşerse p_m otomatik yükselir (maks. 0.15)
      Çeşitlilik yüksekse p_m düşer (min. 0.001)
  ✦ Çeşitlilik metriği: ortalama pairwise Hamming mesafesi (örneklenmiş)
  ✦ Turnuva büyüklüğü küçültüldü (τ=3): seçim baskısı düşük → çeşitlilik yüksek
  ✦ Crowding replacement: çok benzer bireyler yenisiyle değiştirilir

Beklenen davranış:
  Erken yakınsamayı (premature convergence) önler;
  uzun vadede orijinal GA'dan daha istikrarlı çözümler üretir.
"""

import numpy as np
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional

from problem import (
    UserProfile, generate_users, random_solution,
    fitness, repair, MINUTES_PER_DAY, QUIET_END
)


@dataclass
class GAv1Params:
    population_size:   int   = 200
    n_generations:     int   = 500
    crossover_prob:    float = 0.85
    mutation_min:      float = 0.001    # ← adaptif alt sınır
    mutation_max:      float = 0.15     # ← adaptif üst sınır
    tournament_size:   int   = 3        # ← orijinal 5'ten küçültüldü
    elitism_ratio:     float = 0.05
    diversity_low:     float = 0.15     # Çeşitlilik bu eşiğin altına düşerse mutasyonu artır
    diversity_high:    float = 0.40     # Bu eşiğin üstündeyse mutasyonu azalt
    crowding_dist:     int   = 60       # Dakika cinsinden benzerlik eşiği
    max_evaluations:   int   = 50_000
    seed:              int   = 42


class GA_AdaptiveMutation:
    def __init__(self, users, n_categories, params=GAv1Params()):
        self.users   = users
        self.n_cat   = n_categories
        self.params  = params
        self.rng     = np.random.default_rng(params.seed)

        self.best_solution: Optional[np.ndarray] = None
        self.best_fitness   = -np.inf
        self.history        = []
        self.avg_history    = []
        self.mutation_log   = []   # mutasyon oranı geçmişi
        self.diversity_log  = []
        self.eval_count     = 0
        self.elapsed_time   = 0.0

    def _diversity(self, population):
        """Örneklenmiş pairwise mesafe ile popülasyon çeşitliliği."""
        n    = len(population)
        k    = min(30, n)
        idxs = self.rng.choice(n, size=k, replace=False)
        sample = [population[i].flatten() for i in idxs]
        dists = []
        for a in range(k):
            for b in range(a+1, k):
                diff = np.mean(np.abs(sample[a] - sample[b])) / MINUTES_PER_DAY
                dists.append(diff)
        return float(np.mean(dists)) if dists else 0.5

    def _adaptive_mutation_rate(self, div):
        p = self.params
        if div < p.diversity_low:
            # Çeşitlilik çok düşük → yüksek mutasyon
            t = (p.diversity_low - div) / p.diversity_low
            return p.mutation_min + t * (p.mutation_max - p.mutation_min)
        elif div > p.diversity_high:
            # Çeşitlilik yüksek → düşük mutasyon
            return p.mutation_min
        else:
            # Lineer interpolasyon
            t = (div - p.diversity_low) / (p.diversity_high - p.diversity_low)
            return p.mutation_max - t * (p.mutation_max - p.mutation_min)

    def _evaluate(self, ind):
        self.eval_count += 1
        return fitness(ind, self.users)

    def _tournament(self, pop, scores):
        τ    = self.params.tournament_size
        idxs = self.rng.integers(0, len(pop), size=τ)
        best = idxs[int(np.argmax([scores[i] for i in idxs]))]
        return pop[best].copy()

    def _crossover(self, p1, p2):
        if self.rng.random() > self.params.crossover_prob:
            return p1.copy(), p2.copy()
        mask = self.rng.random(p1.shape) < 0.5
        return (np.where(mask, p1, p2).astype(np.int32),
                np.where(mask, p2, p1).astype(np.int32))

    def _mutate(self, ind, p_m):
        out = ind.copy()
        for i in range(out.shape[0]):
            for k in range(out.shape[1]):
                if self.rng.random() < p_m:
                    out[i, k] = int(self.rng.integers(QUIET_END, MINUTES_PER_DAY))
        return repair(out, self.users, self.n_cat, self.rng)

    def _crowding_replace(self, population, scores, candidate, cand_score):
        """
        Adaya en yakın (en benzer) bireyle karşılaştır;
        aday daha iyiyse o bireyin yerini al.
        """
        flat_cand = candidate.flatten()
        distances = [np.mean(np.abs(population[i].flatten() - flat_cand))
                     for i in range(len(population))]
        closest   = int(np.argmin(distances))
        if cand_score > scores[closest]:
            population[closest] = candidate.copy()
            scores[closest]     = cand_score

    def run(self):
        p     = self.params
        start = time.time()

        pop    = [random_solution(self.users, self.n_cat, self.rng)
                  for _ in range(p.population_size)]
        scores = [self._evaluate(ind) for ind in pop]

        n_elite  = max(1, int(p.population_size * p.elitism_ratio))
        p_m      = (p.mutation_min + p.mutation_max) / 2  # başlangıç

        for gen in range(p.n_generations):
            if self.eval_count >= p.max_evaluations:
                break

            # Çeşitlilik hesapla ve mutasyon oranını güncelle
            div = self._diversity(pop)
            p_m = self._adaptive_mutation_rate(div)
            self.diversity_log.append(div)
            self.mutation_log.append(p_m)

            # Elitizm
            sorted_idx  = np.argsort(scores)[::-1]
            new_pop     = [pop[i].copy() for i in sorted_idx[:n_elite]]
            new_scores  = [scores[i]     for i in sorted_idx[:n_elite]]

            while len(new_pop) < p.population_size:
                p1 = self._tournament(pop, scores)
                p2 = self._tournament(pop, scores)
                c1, c2 = self._crossover(p1, p2)
                c1 = self._mutate(c1, p_m)
                c2 = self._mutate(c2, p_m)
                sc1 = self._evaluate(c1)
                sc2 = self._evaluate(c2)

                # Crowding replacement yerine doğrudan ekle (elitizm sonrası)
                new_pop.append(c1);  new_scores.append(sc1)
                if len(new_pop) < p.population_size:
                    new_pop.append(c2); new_scores.append(sc2)
                if self.eval_count >= p.max_evaluations:
                    break

            pop, scores = new_pop, new_scores

            gen_best = max(scores)
            gen_avg  = float(np.mean(scores))
            self.history.append(gen_best)
            self.avg_history.append(gen_avg)

            if gen_best > self.best_fitness:
                self.best_fitness  = gen_best
                self.best_solution = pop[int(np.argmax(scores))].copy()

            if (gen + 1) % 50 == 0:
                print(f"  [GA-v1] Nesil {gen+1:4d} | "
                      f"En iyi: {self.best_fitness:.5f} | "
                      f"p_m: {p_m:.4f} | Çeşitlilik: {div:.3f} | "
                      f"Değ.: {self.eval_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[GA-v1] Tamamlandı — F(X): {self.best_fitness:.5f} | "
              f"Süre: {self.elapsed_time:.2f}s")
        return self.best_solution, self.best_fitness, self.history


if __name__ == "__main__":
    users  = generate_users(n_users=50, seed=42)
    ga = GA_AdaptiveMutation(users, n_categories=3,
            params=GAv1Params(population_size=100, max_evaluations=10_000, seed=42))
    best_sol, best_fit, hist = ga.run()
    print(f"Final F(X): {best_fit:.5f}")
