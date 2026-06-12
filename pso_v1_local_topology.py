"""
pso_v1_local_topology.py
=========================
PSO Varyant 1 — Yerel Topoloji (lBest) + Hız Sıfırlama

Orijinalden farklar:
  ✦ Küresel en iyi (gBest) topoloji yerine → Halka topoloji (lBest):
      Her parçacık sadece K=3 komşusunun en iyisini çeker (küresel değil)
      Bu, daha yavaş ama daha sağlam yakınsama sağlar; yerel optimuma daha az takılır
  ✦ Hız sıfırlama mekanizması (velocity reset):
      Bir parçacık çok uzun süre iyileşmezse hızı sıfırlanır
      Böylece "donmuş" parçacıklar yeniden aktif hale gelir
  ✦ Constriction faktörü ile hız güncelleme (Clerc & Kennedy, 2002):
      χ = 2 / |2 - φ - √(φ²-4φ)|  [φ = c1+c2 > 4]
      Standart ağırlıklı güncellemeden daha kararlı yakınsama garantisi verir
  ✦ Adaptif komşuluk büyüklüğü:
      Durgunluk tespitinde komşuluk genişletilir (K: 3 → 7)
      İyileşme başlayınca tekrar daralır (K: 7 → 3)

Beklenen davranış:
  Çok modlu problemlerde gBest PSO'dan üstün; farklı komşuluklar
  farklı yerel optimumları keşfeder ve bilgiyi yavaşça yayar.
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
class PSOv1Params:
    n_particles:         int   = 150
    max_iterations:      int   = 500
    c1:                  float = 2.05     # φ₁
    c2:                  float = 2.05     # φ₂  (φ = c1+c2 = 4.1 > 4 → constriction)
    v_max:               float = 60.0
    neighborhood_k:      int   = 3        # Başlangıç komşuluk büyüklüğü
    neighborhood_k_max:  int   = 7        # Maksimum komşuluk büyüklüğü
    stagnation_particle: int   = 30       # Parçacık başına durgunluk eşiği
    stagnation_global:   int   = 60       # Küresel durgunluk → k büyüt
    velocity_reset_std:  float = 5.0      # Hız sıfırlama standart sapması
    max_evaluations:     int   = 50_000
    seed:                int   = 42


class PSO_LocalTopology:
    def __init__(self, users, n_categories, params=PSOv1Params()):
        self.users   = users
        self.n_cat   = n_categories
        self.params  = params
        self.rng     = np.random.default_rng(params.seed)

        self.best_solution: Optional[np.ndarray] = None
        self.best_fitness   = -np.inf
        self.history        = []
        self.eval_count     = 0
        self.elapsed_time   = 0.0

    def _constriction_factor(self):
        """Clerc-Kennedy constriction faktörü."""
        phi = self.params.c1 + self.params.c2
        if phi <= 4:
            return 1.0   # Güvenli fallback
        chi = 2.0 / abs(2 - phi - np.sqrt(phi**2 - 4*phi))
        return chi

    def _lbest(self, particles, fitnesses, k):
        """
        Her parçacık için halka topolojisinde K komşusunun en iyisini bul.
        Döner: her parçacık için lbest konumu listesi.
        """
        n       = len(particles)
        lbests  = []
        for i in range(n):
            neighbors = [(i + j) % n for j in range(-k//2, k//2 + 1)]
            best_nb   = max(neighbors, key=lambda idx: fitnesses[idx])
            lbests.append(particles[best_nb]["pbest_pos"].copy())
        return lbests

    def run(self):
        p     = self.params
        start = time.time()
        chi   = self._constriction_factor()

        # Başlatma
        particles = []
        fitnesses = []
        for _ in range(p.n_particles):
            pos = random_solution(self.users, self.n_cat, self.rng)
            vel = self.rng.uniform(-p.v_max/2, p.v_max/2, size=pos.shape)
            f   = fitness(pos, self.users); self.eval_count += 1
            particles.append({"pos": pos, "vel": vel,
                               "pbest_pos": pos.copy(), "pbest_fit": f,
                               "stagnation": 0})
            fitnesses.append(f)

        best_idx          = int(np.argmax(fitnesses))
        self.best_fitness  = fitnesses[best_idx]
        self.best_solution = particles[best_idx]["pos"].copy()

        current_k    = p.neighborhood_k
        global_stag  = 0

        for iteration in range(p.max_iterations):
            if self.eval_count >= p.max_evaluations:
                break

            # lBest hesapla
            pbest_fits = [pt["pbest_fit"] for pt in particles]
            lbest_positions = self._lbest(particles, pbest_fits, current_k)

            improved_global = False

            for i, particle in enumerate(particles):
                r1  = self.rng.random(particle["pos"].shape)
                r2  = self.rng.random(particle["pos"].shape)

                # Constriction faktörlü güncelleme
                cognitive = p.c1 * r1 * (particle["pbest_pos"] - particle["pos"])
                social    = p.c2 * r2 * (lbest_positions[i]    - particle["pos"])
                new_vel   = chi * (particle["vel"] + cognitive + social)
                new_vel   = np.clip(new_vel, -p.v_max, p.v_max)

                # Hız sıfırlama (uzun durgunluk)
                if particle["stagnation"] >= p.stagnation_particle:
                    new_vel = self.rng.normal(0, p.velocity_reset_std,
                                               size=new_vel.shape)
                    particle["stagnation"] = 0

                new_pos = particle["pos"] + np.round(new_vel).astype(np.int32)
                new_pos = new_pos % MINUTES_PER_DAY
                mask    = (new_pos >= 0) & (new_pos < QUIET_END)
                new_pos[mask] = QUIET_END + (QUIET_END - new_pos[mask])
                new_pos = np.clip(new_pos, QUIET_END, MINUTES_PER_DAY - 1)
                new_pos = repair(new_pos.astype(np.int32), self.users, self.n_cat, self.rng)

                particle["vel"] = new_vel
                particle["pos"] = new_pos
                f = fitness(new_pos, self.users); self.eval_count += 1
                fitnesses[i] = f

                if f > particle["pbest_fit"]:
                    particle["pbest_pos"] = new_pos.copy()
                    particle["pbest_fit"] = f
                    particle["stagnation"] = 0
                else:
                    particle["stagnation"] += 1

                if f > self.best_fitness:
                    self.best_fitness  = f
                    self.best_solution = new_pos.copy()
                    improved_global    = True

                if self.eval_count >= p.max_evaluations:
                    break

            # Adaptif komşuluk büyüklüğü
            if improved_global:
                global_stag = 0
                current_k   = max(p.neighborhood_k, current_k - 1)
            else:
                global_stag += 1
                if global_stag >= p.stagnation_global:
                    current_k   = min(p.neighborhood_k_max, current_k + 1)
                    global_stag = 0

            self.history.append(self.best_fitness)

            if (iteration + 1) % 50 == 0:
                print(f"  [PSO-v1] İter {iteration+1:4d} | "
                      f"En iyi: {self.best_fitness:.5f} | "
                      f"k: {current_k} | χ: {chi:.4f} | Değ.: {self.eval_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[PSO-v1] Tamamlandı — F(X): {self.best_fitness:.5f} | "
              f"Süre: {self.elapsed_time:.2f}s")
        return self.best_solution, self.best_fitness, self.history


if __name__ == "__main__":
    users  = generate_users(n_users=50, seed=42)
    pso = PSO_LocalTopology(users, n_categories=3,
            params=PSOv1Params(n_particles=60, max_iterations=200,
                               max_evaluations=10_000, seed=42))
    best_sol, best_fit, hist = pso.run()
    print(f"Final F(X): {best_fit:.5f}")
