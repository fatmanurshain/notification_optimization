"""
pso.py
======
Bildirim Zamanlama Optimizasyonu — Parçacık Sürüsü Optimizasyonu (PSO)

Özellikler:
  - Ayrık (discrete) PSO — tam sayı konumlar
  - Doğrusal azalan atalet ağırlığı (w: 0.9 → 0.4)
  - Bireysel (pbest) ve sosyal (gbest) öğrenme
  - Hız sınırlama: v_max = 60 dakika
  - Yansıma sınır yöntemi (kısıt ihlalleri için)
  - Çeşitlendirme: durgunluk tespitinde rastgele yeniden başlatma
"""

import numpy as np
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

from problem import (
    UserProfile, generate_users, random_solution,
    fitness, repair, MINUTES_PER_DAY, QUIET_END
)


# ─── Parametre Sınıfı ─────────────────────────────────────────────────────────
@dataclass
class PSOParams:
    n_particles:        int   = 150
    max_iterations:     int   = 500
    w_start:            float = 0.9     # Başlangıç atalet ağırlığı
    w_end:              float = 0.4     # Bitiş atalet ağırlığı
    c1:                 float = 2.0     # Bireysel öğrenme katsayısı
    c2:                 float = 2.0     # Sosyal öğrenme katsayısı
    v_max:              float = 60.0    # Maksimum hız (dakika)
    stagnation_limit:   int   = 50      # Durgunluk eşiği
    reinit_fraction:    float = 0.20    # Yeniden başlatılan parçacık oranı
    max_evaluations:    int   = 50_000
    seed:               int   = 42


# ─── Parçacık ─────────────────────────────────────────────────────────────────
class Particle:
    def __init__(self,
                 position:  np.ndarray,
                 velocity:  np.ndarray,
                 fit_value: float):
        self.position  = position.copy()
        self.velocity  = velocity.copy()
        self.fitness   = fit_value
        self.pbest_pos = position.copy()
        self.pbest_fit = fit_value


# ─── PSO Sınıfı ───────────────────────────────────────────────────────────────
class ParticleSwarmOptimization:
    def __init__(self,
                 users: List[UserProfile],
                 n_categories: int,
                 params: PSOParams = PSOParams()):
        self.users    = users
        self.n_cat    = n_categories
        self.params   = params
        self.rng      = np.random.default_rng(params.seed)

        # Boyut: n_users × n_categories
        self.dim = len(users) * n_categories

        # İzleme
        self.best_solution:  Optional[np.ndarray] = None
        self.best_fitness:   float                = -np.inf
        self.history:        List[float]          = []
        self.diversity_hist: List[float]          = []
        self.eval_count:     int                  = 0
        self.elapsed_time:   float                = 0.0

    # ── Parçacık Başlatma ─────────────────────────────────────────────────────
    def _init_particles(self) -> List[Particle]:
        particles = []
        for _ in range(self.params.n_particles):
            pos = random_solution(self.users, self.n_cat, self.rng)
            # Başlangıç hızı: [-v_max/2, v_max/2] düzgün dağılım
            vel = self.rng.uniform(
                -self.params.v_max / 2,
                 self.params.v_max / 2,
                size=pos.shape
            )
            f   = fitness(pos, self.users)
            self.eval_count += 1
            particles.append(Particle(pos, vel, f))
        return particles

    # ── Hız ve Konum Güncelleme ───────────────────────────────────────────────
    def _update_particle(self,
                          particle: Particle,
                          gbest_pos: np.ndarray,
                          w: float) -> None:
        p = self.params
        r1 = self.rng.random(particle.position.shape)
        r2 = self.rng.random(particle.position.shape)

        # Hız güncelleme
        cognitive = p.c1 * r1 * (particle.pbest_pos - particle.position)
        social    = p.c2 * r2 * (gbest_pos          - particle.position)
        new_vel   = w * particle.velocity + cognitive + social

        # Hız kırpma
        new_vel = np.clip(new_vel, -p.v_max, p.v_max)

        # Konum güncelleme (ayrıklaştırma: yuvarlama)
        new_pos = particle.position + np.round(new_vel).astype(np.int32)

        # Sınır yönetimi: yansıma
        new_pos = new_pos % MINUTES_PER_DAY   # döngüsel sınır
        # Sessiz dönem → sessiz dönem sonrasına kaydır
        mask    = (new_pos >= 0) & (new_pos < QUIET_END)
        new_pos[mask] = QUIET_END + (QUIET_END - new_pos[mask])
        new_pos = np.clip(new_pos, QUIET_END, MINUTES_PER_DAY - 1)

        # Kısıt onarımı
        new_pos_repaired = repair(
            new_pos.astype(np.int32), self.users, self.n_cat, self.rng
        )

        particle.velocity = new_vel
        particle.position = new_pos_repaired

    # ── Sürü Çeşitlilik Ölçümü ───────────────────────────────────────────────
    def _diversity(self, particles: List[Particle]) -> float:
        positions = np.stack([p.position.flatten() for p in particles])
        return float(np.mean(np.std(positions, axis=0)))

    # ── Ana PSO Döngüsü ───────────────────────────────────────────────────────
    def run(self) -> Tuple[np.ndarray, float, List[float]]:
        p     = self.params
        start = time.time()

        # Parçacıkları başlat
        particles = self._init_particles()

        # Küresel en iyi
        gbest_particle = max(particles, key=lambda x: x.fitness)
        gbest_pos      = gbest_particle.position.copy()
        gbest_fit      = gbest_particle.fitness
        self.best_solution = gbest_pos.copy()
        self.best_fitness  = gbest_fit

        stagnation_count = 0

        for iteration in range(p.max_iterations):
            if self.eval_count >= p.max_evaluations:
                break

            # Doğrusal azalan atalet ağırlığı
            w = p.w_start - (p.w_start - p.w_end) * (iteration / p.max_iterations)

            improved_this_iter = False

            for particle in particles:
                # Güncelle
                self._update_particle(particle, gbest_pos, w)

                # Değerlendir
                particle.fitness = fitness(particle.position, self.users)
                self.eval_count += 1

                # Bireysel en iyi güncelle
                if particle.fitness > particle.pbest_fit:
                    particle.pbest_pos = particle.position.copy()
                    particle.pbest_fit = particle.fitness

                # Küresel en iyi güncelle
                if particle.fitness > gbest_fit:
                    gbest_pos  = particle.position.copy()
                    gbest_fit  = particle.fitness
                    self.best_fitness  = gbest_fit
                    self.best_solution = gbest_pos.copy()
                    improved_this_iter = True

                if self.eval_count >= p.max_evaluations:
                    break

            # Durgunluk kontrolü
            if improved_this_iter:
                stagnation_count = 0
            else:
                stagnation_count += 1

            # Çeşitlendirme: durgunsa en kötü parçacıkları yeniden başlat
            if stagnation_count >= p.stagnation_limit:
                n_reinit = max(1, int(p.n_particles * p.reinit_fraction))
                # En düşük pbest'e sahip parçacıkları seç
                sorted_particles = sorted(particles, key=lambda x: x.pbest_fit)
                for particle in sorted_particles[:n_reinit]:
                    new_pos = random_solution(self.users, self.n_cat, self.rng)
                    new_vel = self.rng.uniform(-p.v_max/2, p.v_max/2,
                                               size=new_pos.shape)
                    new_f   = fitness(new_pos, self.users)
                    self.eval_count += 1
                    particle.position  = new_pos
                    particle.velocity  = new_vel
                    particle.fitness   = new_f
                    particle.pbest_pos = new_pos.copy()
                    particle.pbest_fit = new_f
                stagnation_count = 0
                print(f"  [PSO] Çeşitlendirme — iter {iteration}, "
                      f"{n_reinit} parçacık yeniden başlatıldı")

            # İzleme
            self.history.append(self.best_fitness)
            self.diversity_hist.append(self._diversity(particles))

            if (iteration + 1) % 50 == 0:
                print(f"  [PSO] İter {iteration+1:4d} | "
                      f"En iyi: {self.best_fitness:.5f} | "
                      f"w: {w:.3f} | "
                      f"Çeşit: {self.diversity_hist[-1]:.2f} | "
                      f"Değ.: {self.eval_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[PSO] Tamamlandı — "
              f"En iyi F(X): {self.best_fitness:.5f} | "
              f"Süre: {self.elapsed_time:.2f}s | "
              f"İterasyon: {iteration+1} | "
              f"Değerlendirme: {self.eval_count}")
        return self.best_solution, self.best_fitness, self.history


# ─── Test ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Parçacık Sürüsü Optimizasyonu — Bildirim Zamanlama")
    print("=" * 60)

    users  = generate_users(n_users=50, seed=42)
    params = PSOParams(
        n_particles     = 50,
        max_iterations  = 200,
        max_evaluations = 10_000,
        seed            = 42,
    )

    pso = ParticleSwarmOptimization(users, n_categories=3, params=params)
    best_sol, best_fit, history = pso.run()

    print(f"\nEn iyi çözümün ilk 5 kullanıcısı:")
    for i in range(min(5, len(users))):
        times = [f"{best_sol[i,k]//60:02d}:{best_sol[i,k]%60:02d}"
                 for k in range(3)]
        print(f"  Kullanıcı {i}: {times}")
