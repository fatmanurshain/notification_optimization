"""
ga_v3_steady_state.py
======================
GA Varyant 3 — Sabit Durum GA (Steady-State) + Sıra Tabanlı Seçim

Orijinalden farklar:
  ✦ Nesil tabanlı (generational) evrim yerine → sabit durum:
      Her adımda sadece 2 birey (1 çift) üretilir, en kötü 2 birey silinir.
      Popülasyon hiçbir zaman tamamen yenilenmez → iyi bireyler çok uzun yaşar.
  ✦ Turnuva seçimi yerine → sıra tabanlı (rank-based) lineer seçim:
      P(seçilme) = (2 - s + 2*(s-1)*rank/(N-1)) / N  [s: seçim baskısı]
      Bu, uygunluk değeri ölçeğinden bağımsız ve daha kontrollü bir seçim sağlar.
  ✦ Sıralı (order-based) çaprazlama: OX1 (Order Crossover)
      Permütasyon benzeri bir operatör; bildirimin sırasını ve konumunu birlikte taşır.
  ✦ Gauss mutasyonu: rastgele yeniden atama yerine komşu zamana küçük kayma (σ=45dk)
  ✦ Erken durdurma: son 200 adımda iyileşme yoksa restart

Beklenen davranış:
  Çok daha yavaş çeşitlilik kaybı; orijinal GA'dan daha pürüzsüz yakınsama eğrisi.
  Sıra tabanlı seçim, büyük uygunluk farklarından oluşan seçim baskısı sorununu önler.
"""

import numpy as np
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional

from problem import (
    UserProfile, generate_users, random_solution,
    fitness, repair, MINUTES_PER_DAY, QUIET_END, MIN_GAP_MINUTES
)


@dataclass
class GAv3Params:
    population_size:    int   = 150
    max_steps:          int   = 25_000    # Adım = 1 çift üretim
    crossover_prob:     float = 0.85
    mutation_prob:      float = 0.02
    mutation_sigma:     float = 45.0      # Gauss mutasyon standart sapması (dk)
    selection_pressure: float = 1.7       # s parametresi [1,2]: yüksek → daha güçlü baskı
    restart_patience:   int   = 300       # İyileşmesiz adım sayısı → restart
    restart_fraction:   float = 0.5       # Yeniden başlatılan birey oranı
    max_evaluations:    int   = 50_000
    seed:               int   = 42


class GA_SteadyState:
    def __init__(self, users, n_categories, params=GAv3Params()):
        self.users   = users
        self.n_cat   = n_categories
        self.params  = params
        self.rng     = np.random.default_rng(params.seed)

        self.best_solution: Optional[np.ndarray] = None
        self.best_fitness   = -np.inf
        self.history        = []          # 100 adımda bir kayıt
        self.eval_count     = 0
        self.elapsed_time   = 0.0
        self.restart_count  = 0

    def _evaluate(self, ind):
        self.eval_count += 1
        return fitness(ind, self.users)

    # ── Sıra Tabanlı Lineer Seçim ─────────────────────────────────────────────
    def _rank_select(self, pop, scores):
        """
        Sıraya göre seçim olasılığı hesapla, çark döndür.
        """
        n   = len(pop)
        s   = self.params.selection_pressure
        # Sıralar: en kötü=0, en iyi=n-1
        ranks     = np.argsort(np.argsort(scores))   # 0..n-1
        probs     = (2 - s + 2*(s-1)*ranks/(n-1)) / n
        probs    /= probs.sum()                        # normalize (float hataları için)
        chosen    = int(self.rng.choice(n, p=probs))
        return pop[chosen].copy()

    # ── Gauss Mutasyonu ───────────────────────────────────────────────────────
    def _mutate_gauss(self, ind):
        out = ind.copy()
        for i in range(out.shape[0]):
            for k in range(out.shape[1]):
                if self.rng.random() < self.params.mutation_prob:
                    delta    = int(self.rng.normal(0, self.params.mutation_sigma))
                    new_val  = int(np.clip(out[i,k] + delta, QUIET_END, MINUTES_PER_DAY-1))
                    out[i,k] = new_val
        return repair(out, self.users, self.n_cat, self.rng)

    # ── OX1 Benzeri Çaprazlama (Sıralı/Uniform hibrit) ───────────────────────
    def _crossover_ox(self, p1, p2):
        """
        Uniform çaprazlama temel alınmış OX1 uyarlaması:
        Rastgele bir segment p1'den alınır, kalan genler p2'nin değerleriyle doldurulur
        (segment dışındaki pozisyonlarda). Zaman dizisini korur.
        """
        if self.rng.random() > self.params.crossover_prob:
            return p1.copy(), p2.copy()

        n_users, n_cat = p1.shape
        c1 = p1.copy(); c2 = p2.copy()
        # Kullanıcı bazında segment çaprazlama
        for i in range(n_users):
            if self.rng.random() < 0.5:  # Her kullanıcı için bağımsız karar
                # p1'in i. satırındaki k1..k2 segmentini c2'ye aktar
                k1, k2 = sorted(self.rng.choice(n_cat+1, 2, replace=False))
                c2[i, k1:k2] = p1[i, k1:k2]
                c1[i, k1:k2] = p2[i, k1:k2]
        return (repair(c1, self.users, self.n_cat, self.rng),
                repair(c2, self.users, self.n_cat, self.rng))

    # ── Kısmi Yeniden Başlatma ────────────────────────────────────────────────
    def _partial_restart(self, pop, scores):
        n        = len(pop)
        n_reinit = max(1, int(n * self.params.restart_fraction))
        # En kötü bireyleri değiştir
        worst_idx = np.argsort(scores)[:n_reinit]
        for idx in worst_idx:
            pop[idx]    = random_solution(self.users, self.n_cat, self.rng)
            scores[idx] = self._evaluate(pop[idx])
        self.restart_count += 1
        print(f"  [GA-v3] Kısmi yeniden başlatma #{self.restart_count} | "
              f"En iyi: {self.best_fitness:.5f}")
        return pop, scores

    # ── Ana Döngü ─────────────────────────────────────────────────────────────
    def run(self):
        p     = self.params
        start = time.time()

        # Başlangıç popülasyonu
        pop    = [random_solution(self.users, self.n_cat, self.rng)
                  for _ in range(p.population_size)]
        scores = [self._evaluate(ind) for ind in pop]

        # İlk en iyi
        best_idx           = int(np.argmax(scores))
        self.best_fitness  = scores[best_idx]
        self.best_solution = pop[best_idx].copy()

        no_improve = 0

        for step in range(p.max_steps):
            if self.eval_count >= p.max_evaluations:
                break

            # Seçim
            parent1 = self._rank_select(pop, scores)
            parent2 = self._rank_select(pop, scores)

            # Çaprazlama + mutasyon
            child1, child2 = self._crossover_ox(parent1, parent2)
            child1 = self._mutate_gauss(child1)
            child2 = self._mutate_gauss(child2)
            sc1    = self._evaluate(child1)
            sc2    = self._evaluate(child2)

            # Sabit durum ekleme: en kötü 2 bireyi sil
            worst2 = np.argsort(scores)[:2]
            pop[worst2[0]]    = child1;  scores[worst2[0]] = sc1
            pop[worst2[1]]    = child2;  scores[worst2[1]] = sc2

            # En iyi güncelle
            step_best = max(sc1, sc2)
            if step_best > self.best_fitness:
                self.best_fitness  = step_best
                self.best_solution = (child1 if sc1 >= sc2 else child2).copy()
                no_improve = 0
            else:
                no_improve += 1

            # Kayıt (her 100 adımda)
            if step % 100 == 0:
                self.history.append(self.best_fitness)

            # Yeniden başlatma
            if no_improve >= p.restart_patience:
                pop, scores = self._partial_restart(pop, scores)
                no_improve  = 0

            if step % 2000 == 0 and step > 0:
                print(f"  [GA-v3] Adım {step:6d} | "
                      f"En iyi: {self.best_fitness:.5f} | "
                      f"Değ.: {self.eval_count} | "
                      f"Restart: {self.restart_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[GA-v3] Tamamlandı — F(X): {self.best_fitness:.5f} | "
              f"Süre: {self.elapsed_time:.2f}s | "
              f"Restart sayısı: {self.restart_count}")
        return self.best_solution, self.best_fitness, self.history


if __name__ == "__main__":
    users = generate_users(n_users=50, seed=42)
    ga = GA_SteadyState(users, n_categories=3,
            params=GAv3Params(population_size=80, max_evaluations=10_000, seed=42))
    best_sol, best_fit, hist = ga.run()
    print(f"Final F(X): {best_fit:.5f}")
