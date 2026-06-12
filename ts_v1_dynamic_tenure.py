"""
ts_v1_dynamic_tenure.py
========================
TA Varyant 1 — Dinamik Tabu Süresi + Frekans Belleği

Orijinalden farklar:
  ✦ Sabit tabu süresi (L=20) yerine → dinamik tabu süresi:
      Hareket ne kadar sık tekrarlanıyorsa tabu süresi o kadar uzar
      L_dinamik = L_min + freq(hareket) × freq_factor
  ✦ İkinci bellek katmanı — frekans belleği (long-term memory):
      Kaç kez ziyaret edildiğini saklar (hareket başına sayaç)
      Çeşitlendirmede sık ziyaret edilen bölgelerden kaçılır
  ✦ Yoğunlaştırma stratejisi geliştirildi:
      Sadece en iyiye dönmek yerine, en iyi D komşuluğunda sistematik arama
  ✦ Referans çözüm güncelleme: her 200 iterasyonda en iyi çözümü kaydet,
      platoya girilince referans etrafında yoğunlaştır

Beklenen davranış:
  Döngüsel arama daha etkin engellenir; sık ziyaret edilen bölgelerden
  aktif olarak kaçış sayesinde orijinal TA'dan daha geniş keşif sağlanır.
"""

import numpy as np
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

from problem import (
    UserProfile, generate_users, random_solution,
    fitness, repair, MINUTES_PER_DAY, QUIET_END
)


@dataclass
class TSv1Params:
    tabu_tenure_min:     int   = 10      # Minimum tabu süresi
    tabu_tenure_max:     int   = 40      # Maksimum tabu süresi
    freq_factor:         float = 2.0     # Frekans × bu katsayı → ekstra süre
    neighborhood_size:   int   = 60
    neighbor_sigma:      float = 30.0

    intensify_period:    int   = 60
    intensify_depth:     int   = 5       # Yoğunlaştırmada kaç komşu daha üretilsin
    diversify_threshold: int   = 120
    diversify_fraction:  float = 0.35

    freq_penalty_weight: float = 0.05    # Frekans cezasının uygunluğa etkisi

    max_evaluations:     int   = 50_000
    max_iterations:      int   = 5000
    seed:                int   = 42


class TS_DynamicTenure:
    def __init__(self, users, n_categories, params=TSv1Params()):
        self.users   = users
        self.n_cat   = n_categories
        self.params  = params
        self.rng     = np.random.default_rng(params.seed)

        self.best_solution: Optional[np.ndarray] = None
        self.best_fitness   = -np.inf
        self.history        = []
        self.eval_count     = 0
        self.elapsed_time   = 0.0

        # Bellek yapıları
        self.tabu_dict: Dict[tuple, int]   = {}       # hareket → yasak kalma süresi
        self.freq_mem:  Dict[tuple, int]   = defaultdict(int)  # hareket → frekans

    def _evaluate(self, ind):
        self.eval_count += 1
        return fitness(ind, self.users)

    def _move_key(self, i, k, val):
        # (kullanıcı, kategori, değer_bölgesi) → 30 dakikalık bantlara grupla
        return (i, k, val // 30)

    def _is_tabu(self, move_key, iteration):
        expire = self.tabu_dict.get(move_key, 0)
        return iteration < expire

    def _add_tabu(self, move_key, iteration):
        p     = self.params
        freq  = self.freq_mem[move_key]
        tenure = int(min(
            p.tabu_tenure_min + freq * p.freq_factor,
            p.tabu_tenure_max
        ))
        self.tabu_dict[move_key] = iteration + tenure
        self.freq_mem[move_key] += 1

    def _penalized_fitness(self, f, move_key):
        """Sık ziyaret edilen bölgelere ceza uygula."""
        freq    = self.freq_mem.get(move_key, 0)
        penalty = self.params.freq_penalty_weight * freq
        return f - penalty

    def _generate_neighborhood(self, current, iteration):
        neighbors = []
        p         = self.params
        for _ in range(p.neighborhood_size):
            candidate = current.copy()
            i   = int(self.rng.integers(0, len(self.users)))
            k   = int(self.rng.integers(0, self.n_cat))
            old = int(candidate[i, k])
            delta   = int(self.rng.normal(0, p.neighbor_sigma))
            new_val = int(np.clip(old + delta, QUIET_END, MINUTES_PER_DAY - 1))
            candidate[i, k] = new_val
            candidate = repair(candidate, self.users, self.n_cat, self.rng)
            f        = self._evaluate(candidate)
            mk       = self._move_key(i, k, new_val)
            is_tabu  = self._is_tabu(mk, iteration)
            pen_f    = self._penalized_fitness(f, mk)
            neighbors.append((candidate, (i, k, old, new_val), mk, f, pen_f, is_tabu))
        return neighbors

    def _intensify(self, center, iteration, depth):
        """Merkez çevresinde sistematik derinleşme."""
        best_local, best_f = center.copy(), self._evaluate(center)
        for _ in range(depth * self.params.neighborhood_size // 3):
            if self.eval_count >= self.params.max_evaluations:
                break
            candidate = center.copy()
            i   = int(self.rng.integers(0, len(self.users)))
            k   = int(self.rng.integers(0, self.n_cat))
            delta   = int(self.rng.normal(0, 15.0))   # küçük adım
            new_val = int(np.clip(candidate[i,k]+delta, QUIET_END, MINUTES_PER_DAY-1))
            candidate[i, k] = new_val
            candidate = repair(candidate, self.users, self.n_cat, self.rng)
            f         = self._evaluate(candidate)
            if f > best_f:
                best_local, best_f = candidate.copy(), f
        return best_local, best_f

    def _diversify(self, solution):
        diversified = solution.copy()
        n_change    = max(1, int(len(self.users) * self.params.diversify_fraction))
        # Frekans belleğine göre en çok ziyaret edilen kullanıcıları seç
        user_visit  = defaultdict(int)
        for (i, k, _), cnt in self.freq_mem.items():
            user_visit[i] += cnt
        if user_visit:
            sorted_users = sorted(user_visit, key=user_visit.get, reverse=True)
            users_to_change = sorted_users[:n_change]
        else:
            users_to_change = self.rng.choice(len(self.users), n_change, replace=False)

        for i in users_to_change:
            for k in range(self.n_cat):
                diversified[i, k] = int(self.rng.integers(QUIET_END, MINUTES_PER_DAY))
        return repair(diversified, self.users, self.n_cat, self.rng)

    def run(self):
        p     = self.params
        start = time.time()

        current   = random_solution(self.users, self.n_cat, self.rng)
        current_f = self._evaluate(current)
        self.best_solution = current.copy()
        self.best_fitness  = current_f

        no_improve = 0
        ref_solution = current.copy()   # Referans çözüm

        for iteration in range(p.max_iterations):
            if self.eval_count >= p.max_evaluations:
                break

            neighbors = self._generate_neighborhood(current, iteration)

            # En iyi kabul edilebilir komşuyu seç (penalized fitness üzerinden)
            best_cand = best_move = best_mk = None
            best_pen_f = best_real_f = -np.inf

            for (candidate, move, mk, real_f, pen_f, is_tabu) in neighbors:
                aspiration = real_f > self.best_fitness
                if (not is_tabu or aspiration) and pen_f > best_pen_f:
                    best_cand, best_move, best_mk = candidate, move, mk
                    best_pen_f, best_real_f = pen_f, real_f

            if best_cand is None:
                best_cand, best_move, best_mk, best_real_f = max(
                    neighbors, key=lambda x: x[4]
                )[:4]

            i, k, old_val, new_val = best_move
            self._add_tabu(self._move_key(i, k, new_val), iteration)
            current, current_f = best_cand, best_real_f

            if current_f > self.best_fitness:
                self.best_fitness  = current_f
                self.best_solution = current.copy()
                no_improve = 0
            else:
                no_improve += 1

            self.history.append(self.best_fitness)

            # Yoğunlaştırma
            if (iteration + 1) % p.intensify_period == 0:
                intense_sol, intense_f = self._intensify(
                    self.best_solution, iteration, p.intensify_depth
                )
                if intense_f > self.best_fitness:
                    self.best_fitness  = intense_f
                    self.best_solution = intense_sol.copy()
                    current, current_f = intense_sol.copy(), intense_f

            # Çeşitlendirme
            if no_improve >= p.diversify_threshold:
                current   = self._diversify(self.best_solution)
                current_f = self._evaluate(current)
                no_improve = 0
                self.tabu_dict.clear()
                print(f"  [TA-v1] Çeşitlendirme — iter {iteration} | "
                      f"En iyi: {self.best_fitness:.5f}")

            if iteration % 500 == 0 and iteration > 0:
                print(f"  [TA-v1] İter {iteration:5d} | "
                      f"En iyi: {self.best_fitness:.5f} | "
                      f"Tabu: {len(self.tabu_dict)} | Değ.: {self.eval_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[TA-v1] Tamamlandı — F(X): {self.best_fitness:.5f} | "
              f"Süre: {self.elapsed_time:.2f}s")
        return self.best_solution, self.best_fitness, self.history


if __name__ == "__main__":
    users  = generate_users(n_users=50, seed=42)
    ts = TS_DynamicTenure(users, n_categories=3,
            params=TSv1Params(max_evaluations=10_000, max_iterations=2000, seed=42))
    best_sol, best_fit, hist = ts.run()
    print(f"Final F(X): {best_fit:.5f}")
