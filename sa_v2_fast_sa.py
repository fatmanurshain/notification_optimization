"""
sa_v2_fast_sa.py
=================
BT Varyant 2 — Hızlı BT (Fast SA) + Paralel Zincirler

Orijinalden farklar:
  ✦ Geometrik soğutma yerine → Cauchy soğutma çizelgesi:
      T(k) = T₀ / (1 + k)   [daha hızlı soğur ama Cauchy dağılımıyla dengelenir]
  ✦ Gauss pertürbasyon yerine → Cauchy dağılımı ile komşuluk:
      Cauchy'nin kalın kuyruğu → zaman zaman çok büyük sıçramalara izin verir
      Bu, Gauss'tan çok daha iyi yerel optimumdan kaçış sağlar
  ✦ Çok zincirli (multi-chain) yapı:
      n_chains=3 bağımsız BT zinciri paralel çalışır
      Her N adımda bir en iyi zincir diğerlerine "bilgi yayar"
  ✦ Soğutma hızı uyarlanabilir:
      Kabul oranı çok düşerse → soğutma yavaşlatılır
      Kabul oranı çok yüksekse → soğutma hızlandırılır

Beklenen davranış:
  Orijinal BT'den daha hızlı yakınsama; çok modlu problemlerde
  birden fazla zincir sayesinde farklı bölgeler aynı anda keşfedilir.
"""

import numpy as np
import math
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional
from collections import deque

from problem import (
    UserProfile, generate_users, random_solution,
    fitness, repair, MINUTES_PER_DAY, QUIET_END
)


@dataclass
class SAv2Params:
    initial_temp:        float = None
    target_accept_rate:  float = 0.80
    calibration_steps:   int   = 100
    final_temp:          float = 0.0001

    # Cauchy soğutma
    cauchy_scale:        float = 1.0    # Cauchy dağılımı ölçek parametresi (γ)
    cooling_speed:       float = 1.0    # T(k) = T0 / (1 + cooling_speed*k)

    # Uyarlanabilir soğutma
    adapt_cooling:       bool  = True
    accept_high:         float = 0.50   # Bu üstündeyse soğutmayı hızlandır
    accept_low:          float = 0.05   # Bu altındaysa soğutmayı yavaşlat
    cooling_adapt_rate:  float = 0.05

    # Çoklu zincir
    n_chains:            int   = 3
    sync_interval:       int   = 500    # Kaç adımda bir zincirler senkronize edilsin

    max_evaluations:     int   = 50_000
    seed:                int   = 42


class SA_FastSA:
    def __init__(self, users, n_categories, params=SAv2Params()):
        self.users   = users
        self.n_cat   = n_categories
        self.params  = params
        self.rng     = np.random.default_rng(params.seed)

        self.best_solution: Optional[np.ndarray] = None
        self.best_fitness   = -np.inf
        self.history        = []
        self.chain_history  = [[] for _ in range(params.n_chains)]
        self.eval_count     = 0
        self.elapsed_time   = 0.0

    def _calibrate(self, sol):
        deltas = []
        cur_f  = fitness(sol, self.users); self.eval_count += 1
        for _ in range(self.params.calibration_steps):
            nb    = self._cauchy_neighbor(sol, 60.0)
            nb_f  = fitness(nb, self.users); self.eval_count += 1
            d     = cur_f - nb_f
            if d > 0: deltas.append(d)
            sol, cur_f = nb, nb_f
        if not deltas: return 1.0
        T0 = -np.mean(deltas) / math.log(self.params.target_accept_rate)
        print(f"  [BT-v2] Otomatik T₀ = {T0:.4f}")
        return max(T0, 0.01)

    def _cauchy_neighbor(self, solution, scale):
        """
        Cauchy dağılımı ile pertürbasyon.
        Cauchy'nin kalın kuyruğu büyük sıçramalara olanak tanır.
        """
        neighbor = solution.copy()
        i = int(self.rng.integers(0, len(self.users)))
        k = int(self.rng.integers(0, self.n_cat))
        # Cauchy örneği: tan(π(U - 0.5)) × scale
        u       = self.rng.uniform(0.001, 0.999)
        delta   = int(scale * math.tan(math.pi * (u - 0.5)))
        new_val = int(np.clip(neighbor[i, k] + delta, QUIET_END, MINUTES_PER_DAY - 1))
        neighbor[i, k] = new_val
        return repair(neighbor, self.users, self.n_cat, self.rng)

    @staticmethod
    def _accept(delta_f, T, rng):
        if delta_f > 0: return True
        if T <= 0: return False
        return rng.random() < math.exp(delta_f / T)

    def run(self):
        p     = self.params
        start = time.time()

        # Zincir başlatma
        chains   = [random_solution(self.users, self.n_cat, self.rng)
                    for _ in range(p.n_chains)]
        chain_f  = [fitness(c, self.users) for c in chains]
        self.eval_count += p.n_chains

        T0 = p.initial_temp if p.initial_temp else self._calibrate(chains[0].copy())
        Ts = [T0] * p.n_chains   # Her zincirine ait sıcaklık

        # Başlangıç en iyisi
        best_chain = int(np.argmax(chain_f))
        self.best_fitness  = chain_f[best_chain]
        self.best_solution = chains[best_chain].copy()

        windows  = [deque(maxlen=100) for _ in range(p.n_chains)]
        step     = 0
        cs       = p.cooling_speed   # Soğutma hızı (adaptif değişebilir)

        while self.eval_count < p.max_evaluations and max(Ts) > p.final_temp:
            for c_idx in range(p.n_chains):
                if self.eval_count >= p.max_evaluations:
                    break

                T   = Ts[c_idx]
                scale = max(5.0, p.cauchy_scale * T * 20)  # sıcaklıkla orantılı ölçek
                nb    = self._cauchy_neighbor(chains[c_idx], scale)
                nb_f  = fitness(nb, self.users); self.eval_count += 1

                accepted = self._accept(nb_f - chain_f[c_idx], T, self.rng)
                windows[c_idx].append(1 if accepted else 0)
                if accepted:
                    chains[c_idx], chain_f[c_idx] = nb, nb_f

                if chain_f[c_idx] > self.best_fitness:
                    self.best_fitness  = chain_f[c_idx]
                    self.best_solution = chains[c_idx].copy()

                self.chain_history[c_idx].append(chain_f[c_idx])

                # Cauchy soğutma
                Ts[c_idx] = T0 / (1 + cs * (step * p.n_chains + c_idx + 1))

                # Uyarlanabilir soğutma hızı
                if p.adapt_cooling and len(windows[c_idx]) == 100:
                    ar = np.mean(windows[c_idx])
                    if ar > p.accept_high:
                        cs = min(cs * (1 + p.cooling_adapt_rate), 5.0)
                    elif ar < p.accept_low:
                        cs = max(cs * (1 - p.cooling_adapt_rate), 0.1)

            # Zincirler arası senkronizasyon
            if (step + 1) % p.sync_interval == 0:
                # En iyi zinciri bul, en kötüsüne kopyala (bilgi yayılımı)
                best_c = int(np.argmax(chain_f))
                worst_c = int(np.argmin(chain_f))
                chains[worst_c]  = chains[best_c].copy()
                chain_f[worst_c] = chain_f[best_c]
                Ts[worst_c]      = Ts[best_c] * 1.5   # En kötü zinciri biraz ısıt
                print(f"  [BT-v2] Senkron. adım {step+1} — "
                      f"En iyi: {self.best_fitness:.5f} | "
                      f"Sıcaklıklar: {[f'{t:.4f}' for t in Ts]}")

            self.history.append(self.best_fitness)
            step += 1

            if step % 2000 == 0:
                print(f"  [BT-v2] Adım {step:6d} | cs: {cs:.3f} | "
                      f"En iyi: {self.best_fitness:.5f} | Değ.: {self.eval_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[BT-v2] Tamamlandı — F(X): {self.best_fitness:.5f} | "
              f"Süre: {self.elapsed_time:.2f}s | Değ.: {self.eval_count}")
        return self.best_solution, self.best_fitness, self.history


if __name__ == "__main__":
    users  = generate_users(n_users=50, seed=42)
    sa = SA_FastSA(users, n_categories=3,
            params=SAv2Params(n_chains=3, max_evaluations=10_000, seed=42))
    best_sol, best_fit, hist = sa.run()
    print(f"Final F(X): {best_fit:.5f}")
