"""
sa_v1_reheating.py
===================
BT Varyant 1 — Yeniden Isıtmalı BT + Uyarlanabilir Komşuluk

Orijinalden farklar:
  ✦ Sabit geometrik soğutma yerine → çok aşamalı soğutma + yeniden ısıtma:
      Belirli aralıklarla sıcaklık kısmen yükseltilir (reheat_factor × T_mevcut)
      Bu sayede yerel optimumdan periyodik olarak kaçış sağlanır.
  ✦ Komşuluk boyutu adaptif:
      Sıcaklık yüksekken büyük adımlar (σ=90 dk) → geniş keşif
      Sıcaklık düşükken küçük adımlar (σ=10 dk) → hassas ince ayar
  ✦ Yeniden ısıtma tetikleyicisi iki koşuldan biri:
      (a) Sabit yeniden ısıtma periyodu (her reheat_period adımda bir)
      (b) Kabul oranı eşiğin altına düşünce (accept_rate < 0.02)
  ✦ En iyi çözümden yeniden başlatma (best-restart): her reheat sonrası
      mevcut çözümü küresel en iyiye döndür + ısıyı yükselt

Beklenen davranış:
  Çok modlu uygunluk manzaralarında orijinal BT'den üstün;
  yakınsama eğrisinde periyodik iyileşme sıçramaları görülür.
"""

import numpy as np
import math
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional
from collections import deque

from problem import (
    UserProfile, generate_users, random_solution,
    fitness, get_neighbor, MINUTES_PER_DAY
)


@dataclass
class SAv1Params:
    initial_temp:        float = None     # None → otomatik kalibrasyon
    cooling_rate:        float = 0.997    # orijinalden biraz yavaş soğutma
    final_temp:          float = 0.0001
    target_accept_rate:  float = 0.80
    calibration_steps:   int   = 100

    # Uyarlanabilir komşuluk
    sigma_hot:           float = 90.0    # Yüksek sıcaklıkta büyük adım (dk)
    sigma_cold:          float = 10.0   # Düşük sıcaklıkta küçük adım (dk)
    temp_ratio_threshold:float = 0.1    # T/T0 < bu eşik → soğuk komşuluk

    # Yeniden ısıtma
    reheat_period:       int   = 3000   # Her N adımda bir ısıt
    reheat_factor:       float = 2.5    # T_yeni = reheat_factor × T_mevcut
    reheat_max_ratio:    float = 0.30   # T0'ın maksimum %30'una kadar ısıt
    accept_rate_min:     float = 0.02   # Kabul oranı bu altına düşünce de ısıt
    max_reheats:         int   = 8      # Toplam yeniden ısıtma limiti

    max_evaluations:     int   = 50_000
    seed:                int   = 42


class SA_Reheating:
    def __init__(self, users, n_categories, params=SAv1Params()):
        self.users   = users
        self.n_cat   = n_categories
        self.params  = params
        self.rng     = np.random.default_rng(params.seed)

        self.best_solution: Optional[np.ndarray] = None
        self.best_fitness   = -np.inf
        self.history        = []
        self.temp_history   = []
        self.reheat_points  = []   # Yeniden ısıtma anındaki değerlendirme sayıları
        self.eval_count     = 0
        self.elapsed_time   = 0.0
        self.reheat_count   = 0

    def _calibrate_temperature(self, sol):
        deltas = []
        cur_f  = fitness(sol, self.users); self.eval_count += 1
        for _ in range(self.params.calibration_steps):
            nb  = get_neighbor(sol, self.users, self.n_cat, self.rng, 60.0)
            nbf = fitness(nb, self.users); self.eval_count += 1
            d   = cur_f - nbf
            if d > 0: deltas.append(d)
            sol, cur_f = nb, nbf
        if not deltas: return 1.0
        avg = np.mean(deltas)
        T0  = -avg / math.log(self.params.target_accept_rate)
        print(f"  [BT-v1] Otomatik T₀ = {T0:.4f}")
        return max(T0, 0.01)

    @staticmethod
    def _accept(delta_f, T, rng):
        if delta_f > 0: return True
        if T <= 0: return False
        return rng.random() < math.exp(delta_f / T)

    def _adaptive_sigma(self, T, T0):
        """Sıcaklık oranına göre komşuluk boyutunu lineer interpole et."""
        p     = self.params
        ratio = T / max(T0, 1e-9)
        if ratio < p.temp_ratio_threshold:
            return p.sigma_cold
        t     = min(ratio / 1.0, 1.0)
        return p.sigma_cold + t * (p.sigma_hot - p.sigma_cold)

    def run(self):
        p     = self.params
        start = time.time()

        current   = random_solution(self.users, self.n_cat, self.rng)
        current_f = fitness(current, self.users); self.eval_count += 1

        T0 = p.initial_temp if p.initial_temp else self._calibrate_temperature(current)
        T  = T0

        self.best_solution = current.copy()
        self.best_fitness  = current_f

        window   = deque(maxlen=200)
        step     = 0
        steps_since_reheat = 0

        while T > p.final_temp and self.eval_count < p.max_evaluations:
            sigma    = self._adaptive_sigma(T, T0)
            neighbor = get_neighbor(current, self.users, self.n_cat, self.rng, sigma)
            nb_f     = fitness(neighbor, self.users); self.eval_count += 1

            accepted = self._accept(nb_f - current_f, T, self.rng)
            window.append(1 if accepted else 0)
            if accepted:
                current, current_f = neighbor, nb_f

            if current_f > self.best_fitness:
                self.best_fitness  = current_f
                self.best_solution = current.copy()

            self.history.append(self.best_fitness)
            self.temp_history.append(T)
            T *= p.cooling_rate
            step += 1
            steps_since_reheat += 1

            # Yeniden ısıtma koşulları
            accept_rate = np.mean(window) if window else 1.0
            do_reheat   = (
                self.reheat_count < p.max_reheats and (
                    steps_since_reheat >= p.reheat_period or
                    (len(window) == 200 and accept_rate < p.accept_rate_min)
                )
            )

            if do_reheat:
                T_new = min(T * p.reheat_factor, T0 * p.reheat_max_ratio)
                T     = max(T_new, p.final_temp * 10)
                # Mevcut çözümü küresel en iyiye döndür
                current   = self.best_solution.copy()
                current_f = self.best_fitness
                self.reheat_count += 1
                steps_since_reheat = 0
                self.reheat_points.append(self.eval_count)
                print(f"  [BT-v1] Yeniden ısıtma #{self.reheat_count} — "
                      f"T: {T:.4f} | Kabul: {accept_rate:.2%} | "
                      f"En iyi: {self.best_fitness:.5f}")

            if step % 5000 == 0:
                print(f"  [BT-v1] Adım {step:6d} | T: {T:.4f} | σ: {sigma:.1f} | "
                      f"En iyi: {self.best_fitness:.5f} | Değ.: {self.eval_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[BT-v1] Tamamlandı — F(X): {self.best_fitness:.5f} | "
              f"Reheat: {self.reheat_count} | Süre: {self.elapsed_time:.2f}s")
        return self.best_solution, self.best_fitness, self.history


if __name__ == "__main__":
    users  = generate_users(n_users=50, seed=42)
    sa = SA_Reheating(users, n_categories=3,
            params=SAv1Params(max_evaluations=10_000, seed=42))
    best_sol, best_fit, hist = sa.run()
    print(f"Final F(X): {best_fit:.5f}")
