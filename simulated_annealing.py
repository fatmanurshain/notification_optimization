"""
simulated_annealing.py
======================
Bildirim Zamanlama Optimizasyonu — Benzetilmiş Tavlama (BT)

Özellikler:
  - Otomatik başlangıç sıcaklığı kalibrasyonu (%80 kabul oranı hedefi)
  - Geometrik soğutma çizelgesi (α = 0.995)
  - Gauss pertürbasyon komşuluğu (σ = 30 dk)
  - Onarım operatörü ile kısıt yönetimi
  - Yeniden başlatma (restart) mekanizması
"""

import numpy as np
import math
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional

from problem import (
    UserProfile, generate_users, random_solution,
    fitness, get_neighbor, MINUTES_PER_DAY
)


# ─── Parametre Sınıfı ─────────────────────────────────────────────────────────
@dataclass
class SAParams:
    initial_temp:       float = None     # None → otomatik kalibrasyon
    cooling_rate:       float = 0.995
    final_temp:         float = 0.001
    target_accept_rate: float = 0.80     # Kalibrasyon hedefi
    calibration_steps:  int   = 100
    neighbor_sigma:     float = 30.0
    max_evaluations:    int   = 50_000
    restart_threshold:  int   = 2000     # Bu kadar yinelemede iyileşme yoksa yeniden başlat
    seed:               int   = 42


# ─── SA Sınıfı ────────────────────────────────────────────────────────────────
class SimulatedAnnealing:
    def __init__(self,
                 users: List[UserProfile],
                 n_categories: int,
                 params: SAParams = SAParams()):
        self.users    = users
        self.n_cat    = n_categories
        self.params   = params
        self.rng      = np.random.default_rng(params.seed)

        # İzleme
        self.best_solution:  Optional[np.ndarray] = None
        self.best_fitness:   float                = -np.inf
        self.history:        List[float]          = []   # yineleme başına en iyi
        self.temp_history:   List[float]          = []   # sıcaklık eğrisi
        self.accept_history: List[float]          = []   # kayan kabul oranı
        self.eval_count:     int                  = 0
        self.elapsed_time:   float                = 0.0

    # ── Otomatik Sıcaklık Kalibrasyonu ───────────────────────────────────────
    def _calibrate_temperature(self, initial_solution: np.ndarray) -> float:
        """
        100 rastgele hamle üzerinden ortalama kötüleşmeyi hesaplar,
        ardından Boltzmann denkleminden T₀ türetir.
        """
        deltas = []
        current = initial_solution.copy()
        current_f = fitness(current, self.users)
        self.eval_count += 1

        for _ in range(self.params.calibration_steps):
            neighbor  = get_neighbor(current, self.users, self.n_cat,
                                     self.rng, self.params.neighbor_sigma)
            neighbor_f = fitness(neighbor, self.users)
            self.eval_count += 1
            delta = current_f - neighbor_f
            if delta > 0:
                deltas.append(delta)
            current, current_f = neighbor, neighbor_f

        if not deltas:
            return 1.0
        avg_delta = np.mean(deltas)
        # P(kabul) = exp(-Δ/T) = target_accept_rate  →  T = -Δ / ln(target)
        T0 = -avg_delta / math.log(self.params.target_accept_rate)
        print(f"  [BT] Otomatik T₀ = {T0:.4f}  (ort. Δ = {avg_delta:.5f})")
        return max(T0, 0.01)

    # ── Kabul Kriteri ─────────────────────────────────────────────────────────
    @staticmethod
    def _accept(delta_f: float, temperature: float, rng) -> bool:
        """delta_f = f_yeni - f_mevcut  (pozitif → iyileşme)"""
        if delta_f > 0:
            return True
        if temperature <= 0:
            return False
        prob = math.exp(delta_f / temperature)
        return rng.random() < prob

    # ── Ana SA Döngüsü ────────────────────────────────────────────────────────
    def run(self) -> Tuple[np.ndarray, float, List[float]]:
        p     = self.params
        start = time.time()

        # Başlangıç çözümü
        current     = random_solution(self.users, self.n_cat, self.rng)
        current_f   = fitness(current, self.users)
        self.eval_count += 1

        # Sıcaklık kalibrasyonu
        T = p.initial_temp if p.initial_temp else self._calibrate_temperature(current)

        self.best_solution = current.copy()
        self.best_fitness  = current_f

        no_improve_count = 0
        window_accepts   = []   # kayan pencere: son 200 hamle kabul durumu
        iteration        = 0

        while T > p.final_temp and self.eval_count < p.max_evaluations:
            # Komşu üret ve değerlendir
            neighbor   = get_neighbor(current, self.users, self.n_cat,
                                      self.rng, p.neighbor_sigma)
            neighbor_f = fitness(neighbor, self.users)
            self.eval_count += 1

            delta_f  = neighbor_f - current_f
            accepted = self._accept(delta_f, T, self.rng)

            if accepted:
                current, current_f = neighbor, neighbor_f
                no_improve_count   = 0 if delta_f > 0 else no_improve_count + 1
            else:
                no_improve_count += 1

            # Küresel en iyi güncelle
            if current_f > self.best_fitness:
                self.best_fitness  = current_f
                self.best_solution = current.copy()
                no_improve_count   = 0

            # İzleme
            self.history.append(self.best_fitness)
            self.temp_history.append(T)
            window_accepts.append(1 if accepted else 0)
            if len(window_accepts) > 200:
                window_accepts.pop(0)

            # Soğutma
            T *= p.cooling_rate
            iteration += 1

            # Yeniden başlatma
            if no_improve_count >= p.restart_threshold:
                current    = self.best_solution.copy()
                current_f  = self.best_fitness
                T          = max(T * 5, 0.1)   # sıcaklığı biraz ısıt
                no_improve_count = 0
                print(f"  [BT] Yeniden başlatma — iter {iteration}, "
                      f"T = {T:.4f}, kabul = {np.mean(window_accepts):.2%}")

            if iteration % 5000 == 0:
                accept_rate = np.mean(window_accepts) if window_accepts else 0
                self.accept_history.append(accept_rate)
                print(f"  [BT] İter {iteration:6d} | T = {T:.4f} | "
                      f"En iyi: {self.best_fitness:.5f} | "
                      f"Kabul: {accept_rate:.2%} | "
                      f"Değ.: {self.eval_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[BT] Tamamlandı — "
              f"En iyi F(X): {self.best_fitness:.5f} | "
              f"Süre: {self.elapsed_time:.2f}s | "
              f"İterasyon: {iteration} | "
              f"Değerlendirme: {self.eval_count}")
        return self.best_solution, self.best_fitness, self.history


# ─── Test ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Benzetilmiş Tavlama — Bildirim Zamanlama Optimizasyonu")
    print("=" * 60)

    users  = generate_users(n_users=50, seed=42)
    params = SAParams(
        cooling_rate    = 0.995,
        max_evaluations = 10_000,
        seed            = 42,
    )

    sa = SimulatedAnnealing(users, n_categories=3, params=params)
    best_sol, best_fit, history = sa.run()

    print(f"\nEn iyi çözümün ilk 5 kullanıcısı:")
    for i in range(min(5, len(users))):
        times = [f"{best_sol[i,k]//60:02d}:{best_sol[i,k]%60:02d}"
                 for k in range(3)]
        print(f"  Kullanıcı {i}: {times}")
