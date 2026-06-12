"""
pso_v2_quantum_pso.py
======================
PSO Varyant 2 — Kuantum PSO (QPSO)

Orijinalden farklar:
  ✦ Klasik PSO'nun Newton mekaniği yerine → Kuantum mekaniği temelli hareket:
      Parçacıklar belirsizlik ilkesi gereği kesin hız taşımaz;
      konum Delta potansiyel kuyusundan örneklenir.
      Bu sayede klasik PSO'nun erişemediği bölgelere ulaşılabilir.
  ✦ QPSO güncelleme denklemi (Sun vd., 2004):
      mbest = (1/N) Σ pbest_i          (ortalama en iyi konum)
      u, φ ~ Uniform(0,1)
      p_i  = φ·pbest_i + (1-φ)·gbest  (yerel çekim merkezi)
      x_i  = p_i ± β·|mbest - x_i|·ln(1/u)
  ✦ β (kontraksiyon-genişleme katsayısı) doğrusal azalır: 1.0 → 0.5
      Yüksek β → geniş keşif; düşük β → hassas sömürü
  ✦ Değişken mbest güncelleme stratejisi:
      mbest yalnızca pbest güncellenen parçacıklar üzerinden hesaplanır
      (standart ortalama yerine → "seçici mbest")
  ✦ Çeşitlendirme: durgunlukta en kötü parçacıkları mbest etrafında yeniden dağıt

Beklened davranış:
  Klasik PSO'dan daha az parametre (v_max, w yok) ve teorik olarak
  küresel yakınsama garantisi; çok modlu problemlerde üstün keşif.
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
class PSOv2Params:
    n_particles:         int   = 150
    max_iterations:      int   = 500
    beta_start:          float = 1.0     # Başlangıç β (geniş keşif)
    beta_end:            float = 0.5     # Bitiş β (hassas sömürü)
    selective_mbest:     bool  = True    # Sadece iyileşen pbest'lerden mbest al
    stagnation_limit:    int   = 50
    reinit_fraction:     float = 0.15
    max_evaluations:     int   = 50_000
    seed:                int   = 42


class PSO_Quantum:
    def __init__(self, users, n_categories, params=PSOv2Params()):
        self.users   = users
        self.n_cat   = n_categories
        self.params  = params
        self.rng     = np.random.default_rng(params.seed)

        self.best_solution: Optional[np.ndarray] = None
        self.best_fitness   = -np.inf
        self.history        = []
        self.mbest_history  = []   # mbest'in norm'u (keşif kapsamı için)
        self.eval_count     = 0
        self.elapsed_time   = 0.0

    def _compute_mbest(self, particles, updated_mask=None):
        """
        Ortalama en iyi konum (mbest).
        selective=True ise sadece bu iterasyonda pbest güncellenenleri kullan.
        """
        if updated_mask is not None and self.params.selective_mbest and any(updated_mask):
            pool = [particles[i]["pbest_pos"]
                    for i in range(len(particles)) if updated_mask[i]]
        else:
            pool = [pt["pbest_pos"] for pt in particles]
        return np.mean(np.stack(pool), axis=0)

    def _quantum_update(self, particle, gbest, mbest, beta):
        """
        QPSO konum güncelleme.
        x_new = p ± β·|mbest - x|·ln(1/u)
        """
        phi = self.rng.random(particle["pos"].shape)
        p   = phi * particle["pbest_pos"] + (1 - phi) * gbest   # yerel çekim

        u   = self.rng.uniform(1e-9, 1.0, size=particle["pos"].shape)
        delta = beta * np.abs(mbest - particle["pos"]) * np.log(1.0 / u)
        sign  = np.where(self.rng.random(particle["pos"].shape) < 0.5, 1, -1)

        new_pos = p + sign * delta
        new_pos = np.round(new_pos).astype(np.int32)

        # Sınır yönetimi
        new_pos = new_pos % MINUTES_PER_DAY
        mask    = (new_pos >= 0) & (new_pos < QUIET_END)
        new_pos[mask] = QUIET_END + (QUIET_END - new_pos[mask])
        new_pos = np.clip(new_pos, QUIET_END, MINUTES_PER_DAY - 1)
        return repair(new_pos, self.users, self.n_cat, self.rng)

    def run(self):
        p     = self.params
        start = time.time()

        # Başlatma (hız yok — QPSO hız kullanmaz)
        particles = []
        for _ in range(p.n_particles):
            pos = random_solution(self.users, self.n_cat, self.rng)
            f   = fitness(pos, self.users); self.eval_count += 1
            particles.append({"pos": pos, "pbest_pos": pos.copy(),
                               "pbest_fit": f, "stagnation": 0})

        # Başlangıç gbest
        best_idx          = int(np.argmax([pt["pbest_fit"] for pt in particles]))
        gbest_pos         = particles[best_idx]["pbest_pos"].copy()
        self.best_fitness  = particles[best_idx]["pbest_fit"]
        self.best_solution = gbest_pos.copy()

        stagnation_global = 0

        # İlk mbest
        mbest = self._compute_mbest(particles)

        for iteration in range(p.max_iterations):
            if self.eval_count >= p.max_evaluations:
                break

            # Doğrusal azalan β
            beta = p.beta_start - (p.beta_start - p.beta_end) * (iteration / p.max_iterations)

            updated_mask   = [False] * p.n_particles
            improved_global = False

            for i, particle in enumerate(particles):
                new_pos = self._quantum_update(particle, gbest_pos, mbest, beta)
                f       = fitness(new_pos, self.users); self.eval_count += 1

                particle["pos"] = new_pos

                if f > particle["pbest_fit"]:
                    particle["pbest_pos"] = new_pos.copy()
                    particle["pbest_fit"] = f
                    particle["stagnation"] = 0
                    updated_mask[i]        = True
                else:
                    particle["stagnation"] += 1

                if f > self.best_fitness:
                    self.best_fitness  = f
                    self.best_solution = new_pos.copy()
                    gbest_pos          = new_pos.copy()
                    improved_global    = True

                if self.eval_count >= p.max_evaluations:
                    break

            # mbest güncelle
            mbest = self._compute_mbest(particles, updated_mask)
            self.mbest_history.append(float(np.mean(np.abs(mbest))))

            # Küresel durgunluk kontrolü
            if improved_global:
                stagnation_global = 0
            else:
                stagnation_global += 1

            # Çeşitlendirme: en kötüleri mbest etrafında yeniden dağıt
            if stagnation_global >= p.stagnation_limit:
                n_reinit = max(1, int(p.n_particles * p.reinit_fraction))
                worst    = sorted(range(p.n_particles),
                                  key=lambda i: particles[i]["pbest_fit"])[:n_reinit]
                for idx in worst:
                    # mbest etrafında rastgele pertürbasyon
                    noise   = self.rng.normal(0, 30, size=mbest.shape)
                    new_pos = np.clip(np.round(mbest + noise).astype(np.int32),
                                      QUIET_END, MINUTES_PER_DAY - 1)
                    new_pos = repair(new_pos, self.users, self.n_cat, self.rng)
                    f       = fitness(new_pos, self.users); self.eval_count += 1
                    particles[idx]["pos"]       = new_pos
                    particles[idx]["pbest_pos"] = new_pos.copy()
                    particles[idx]["pbest_fit"] = f
                    particles[idx]["stagnation"] = 0
                stagnation_global = 0
                print(f"  [PSO-v2] Çeşitlendirme — iter {iteration}, "
                      f"{n_reinit} parçacık mbest etrafında yenilendi")

            self.history.append(self.best_fitness)

            if (iteration + 1) % 50 == 0:
                print(f"  [PSO-v2] İter {iteration+1:4d} | "
                      f"En iyi: {self.best_fitness:.5f} | "
                      f"β: {beta:.3f} | mbest norm: {self.mbest_history[-1]:.1f} | "
                      f"Değ.: {self.eval_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[PSO-v2] Tamamlandı — F(X): {self.best_fitness:.5f} | "
              f"Süre: {self.elapsed_time:.2f}s")
        return self.best_solution, self.best_fitness, self.history


if __name__ == "__main__":
    users  = generate_users(n_users=50, seed=42)
    pso = PSO_Quantum(users, n_categories=3,
            params=PSOv2Params(n_particles=60, max_iterations=200,
                               max_evaluations=10_000, seed=42))
    best_sol, best_fit, hist = pso.run()
    print(f"Final F(X): {best_fit:.5f}")
