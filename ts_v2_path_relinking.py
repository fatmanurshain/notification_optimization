"""
ts_v2_path_relinking.py
========================
TA Varyant 2 — Olasılıksal Tabu + Path Relinking

Orijinalden farklar:
  ✦ Deterministik tabu yasağı yerine → olasılıksal tabu:
      Tabu listedeki bir hareket P_tabu = 1 - exp(-tenure/T_accept) olasılığıyla reddedilir.
      Bu sayede iyi tabu hareketlerin zaman zaman kabul edilmesi mümkün olur.
  ✦ Path Relinking (Yol Yeniden Bağlama) stratejisi:
      Mevcut çözüm ile elit havuzdaki referans çözümler arasında
      bir "yol" oluşturulur; bu yol boyunca en iyi çözüm seçilir.
      Yoğunlaştırma için kullanılır — orijinalin basit "en iyiye dön" yerine.
  ✦ Elit arşiv (Elite Archive):
      En iyi K=5 çözüm saklanır; path relinking bu arşivi referans alır.
  ✦ Reaktif tabu süresi:
      Aynı uygunluk değerine tekrar tekrar ulaşılırsa tabu süresi uzatılır.

Beklened davranış:
  Elit arşiv ve path relinking sayesinde iyi çözüm bölgeleri sistematik biçimde
  taranır; orijinal TA'nın gözden kaçırdığı yüksek kaliteli çözümler bulunur.
"""

import numpy as np
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Deque

from problem import (
    UserProfile, generate_users, random_solution,
    fitness, repair, MINUTES_PER_DAY, QUIET_END
)


@dataclass
class TSv2Params:
    tabu_tenure:          int   = 15
    tabu_accept_temp:     float = 10.0   # Olasılıksal kabul için "sıcaklık"
    neighborhood_size:    int   = 50
    neighbor_sigma:       float = 30.0

    elite_size:           int   = 5      # Elit arşiv kapasitesi
    path_relink_steps:    int   = 8      # Yol yeniden bağlama adım sayısı
    relink_period:        int   = 80     # Kaç iterasyonda bir path relinking

    reactive_window:      int   = 30     # Reaktif tabu için izleme penceresi
    reactive_factor:      float = 1.5    # Tekrar tespitinde tabu süresi çarpanı

    diversify_threshold:  int   = 100
    diversify_fraction:   float = 0.30
    max_evaluations:      int   = 50_000
    max_iterations:       int   = 5000
    seed:                 int   = 42


class TS_PathRelinking:
    def __init__(self, users, n_categories, params=TSv2Params()):
        self.users   = users
        self.n_cat   = n_categories
        self.params  = params
        self.rng     = np.random.default_rng(params.seed)

        self.best_solution: Optional[np.ndarray] = None
        self.best_fitness   = -np.inf
        self.history        = []
        self.eval_count     = 0
        self.elapsed_time   = 0.0

        # Yapılar
        self.tabu_list: Deque  = deque(maxlen=params.tabu_tenure * 3)
        self.tabu_tenure_map   = {}           # hareket → mevcut süre
        self.elite_archive     = []           # (fitness, solution) listesi
        self.fitness_window    = deque(maxlen=params.reactive_window)
        self.reactive_tenure   = params.tabu_tenure

    def _evaluate(self, ind):
        self.eval_count += 1
        return fitness(ind, self.users)

    def _is_tabu_prob(self, move_key):
        """Olasılıksal tabu kontrolü."""
        if move_key not in self.tabu_tenure_map:
            return False
        remaining = self.tabu_tenure_map[move_key]
        if remaining <= 0:
            del self.tabu_tenure_map[move_key]
            return False
        p_tabu = 1 - np.exp(-remaining / self.params.tabu_accept_temp)
        return self.rng.random() < p_tabu

    def _add_tabu(self, move_key):
        self.tabu_tenure_map[move_key] = self.reactive_tenure
        self.tabu_list.append(move_key)

    def _decay_tabu(self):
        """Her iterasyonda tabu sürelerini 1 azalt."""
        to_delete = [k for k, v in self.tabu_tenure_map.items() if v <= 1]
        for k in to_delete:
            del self.tabu_tenure_map[k]
        for k in self.tabu_tenure_map:
            self.tabu_tenure_map[k] -= 1

    def _update_elite(self, solution, f):
        """Elit arşivi güncelle."""
        self.elite_archive.append((f, solution.copy()))
        self.elite_archive.sort(key=lambda x: x[0], reverse=True)
        if len(self.elite_archive) > self.params.elite_size:
            self.elite_archive = self.elite_archive[:self.params.elite_size]

    def _path_relinking(self, source, target):
        """
        source → target arasında bir yol oluştur:
        Her adımda source ile target arasındaki farkı azaltan
        en iyi tek gen değişikliğini seç.
        """
        current     = source.copy()
        current_f   = self._evaluate(current)
        best_on_path = current.copy()
        best_f_path  = current_f

        diff_mask = (current != target)  # Farklı olan genler
        diff_positions = list(zip(*np.where(diff_mask)))

        if not diff_positions:
            return best_on_path, best_f_path

        steps = min(self.params.path_relink_steps, len(diff_positions))
        chosen_positions = self.rng.choice(
            len(diff_positions), size=steps, replace=False
        )

        for pos_idx in chosen_positions:
            if self.eval_count >= self.params.max_evaluations:
                break
            i, k     = diff_positions[pos_idx]
            candidate = current.copy()
            candidate[i, k] = target[i, k]
            candidate = repair(candidate, self.users, self.n_cat, self.rng)
            f         = self._evaluate(candidate)
            if f > current_f:
                current, current_f = candidate, f
            if f > best_f_path:
                best_on_path, best_f_path = candidate.copy(), f

        return best_on_path, best_f_path

    def _generate_neighborhood(self, current):
        neighbors = []
        p = self.params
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
            mk       = (i, k, old // 30)
            is_tabu  = self._is_tabu_prob(mk)
            neighbors.append((candidate, (i, k, old, new_val), mk, f, is_tabu))
        return neighbors

    def _diversify(self, solution):
        out      = solution.copy()
        n_change = max(1, int(len(self.users) * self.params.diversify_fraction))
        idxs     = self.rng.choice(len(self.users), n_change, replace=False)
        for i in idxs:
            for k in range(self.n_cat):
                out[i, k] = int(self.rng.integers(QUIET_END, MINUTES_PER_DAY))
        return repair(out, self.users, self.n_cat, self.rng)

    def run(self):
        p     = self.params
        start = time.time()

        current   = random_solution(self.users, self.n_cat, self.rng)
        current_f = self._evaluate(current)
        self.best_solution = current.copy()
        self.best_fitness  = current_f
        self._update_elite(current, current_f)

        no_improve = 0

        for iteration in range(p.max_iterations):
            if self.eval_count >= p.max_evaluations:
                break

            # Reaktif tabu süresi: tekrar tespiti
            self.fitness_window.append(round(current_f, 4))
            if len(self.fitness_window) == p.reactive_window:
                unique_ratio = len(set(self.fitness_window)) / p.reactive_window
                if unique_ratio < 0.3:   # Çok az farklı değer → döngüde takılmış
                    self.reactive_tenure = int(
                        min(self.reactive_tenure * p.reactive_factor, p.tabu_tenure * 3)
                    )
                else:
                    self.reactive_tenure = p.tabu_tenure  # Normale dön

            # Komşuluk üret ve seç
            neighbors = self._generate_neighborhood(current)
            best_cand = best_move = best_mk = None
            best_f    = -np.inf

            for (candidate, move, mk, f, is_tabu) in neighbors:
                aspiration = f > self.best_fitness
                if (not is_tabu or aspiration) and f > best_f:
                    best_cand, best_move, best_mk, best_f = candidate, move, mk, f

            if best_cand is None:
                best_cand, best_move, best_mk, best_f = max(
                    neighbors, key=lambda x: x[3]
                )[:4]

            i, k, old_val, new_val = best_move
            self._add_tabu((i, k, old_val // 30))
            self._decay_tabu()
            current, current_f = best_cand, best_f

            if current_f > self.best_fitness:
                self.best_fitness  = current_f
                self.best_solution = current.copy()
                no_improve = 0
            else:
                no_improve += 1

            self._update_elite(current, current_f)
            self.history.append(self.best_fitness)

            # Path Relinking yoğunlaştırma
            if (iteration + 1) % p.relink_period == 0 and self.elite_archive:
                ref_f, ref_sol = self.elite_archive[
                    int(self.rng.integers(0, len(self.elite_archive)))
                ]
                pr_sol, pr_f = self._path_relinking(current, ref_sol)
                if pr_f > self.best_fitness:
                    self.best_fitness  = pr_f
                    self.best_solution = pr_sol.copy()
                    current, current_f = pr_sol.copy(), pr_f
                    no_improve = 0
                    print(f"  [TA-v2] Path Relinking iyileştirdi — "
                          f"iter {iteration} | F(X): {self.best_fitness:.5f}")

            # Çeşitlendirme
            if no_improve >= p.diversify_threshold:
                current   = self._diversify(self.best_solution)
                current_f = self._evaluate(current)
                no_improve = 0
                self.tabu_tenure_map.clear()
                print(f"  [TA-v2] Çeşitlendirme — iter {iteration} | "
                      f"En iyi: {self.best_fitness:.5f}")

            if iteration % 500 == 0 and iteration > 0:
                print(f"  [TA-v2] İter {iteration:5d} | "
                      f"En iyi: {self.best_fitness:.5f} | "
                      f"Reaktif süre: {self.reactive_tenure} | "
                      f"Elit: {len(self.elite_archive)} | Değ.: {self.eval_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[TA-v2] Tamamlandı — F(X): {self.best_fitness:.5f} | "
              f"Süre: {self.elapsed_time:.2f}s")
        return self.best_solution, self.best_fitness, self.history


if __name__ == "__main__":
    users  = generate_users(n_users=50, seed=42)
    ts = TS_PathRelinking(users, n_categories=3,
            params=TSv2Params(max_evaluations=10_000, max_iterations=2000, seed=42))
    best_sol, best_fit, hist = ts.run()
    print(f"Final F(X): {best_fit:.5f}")
