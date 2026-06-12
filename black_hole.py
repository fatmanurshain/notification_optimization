"""
black_hole.py
=============
Bildirim Zamanlama Optimizasyonu — Kara Delik Optimizasyon Algoritması
(Black Hole Algorithm — BHA)

Referans:
  Hatamlou, A. (2013). Black hole: A new heuristic optimization approach.
  Information Sciences, 222, 175-184.

─────────────────────────────────────────────────────────────────────────────
Astronomi Analojisi:
  Evrende yıldızlar (çözümler) kara deliğin (en iyi çözüm) etrafında
  yörüngede döner. Kara delik çevresindeki olay ufku (event horizon)
  yarıçapına giren yıldızlar yutulur ve yerlerine yeni yıldızlar doğar.
  Yıldızlar kara deliğe doğru hareket ederken uzaydaki konumlarını günceller.

─────────────────────────────────────────────────────────────────────────────
Algoritma Akışı:
  1. N yıldız (çözüm) rastgele başlatılır
  2. Tüm yıldızlar değerlendirilir; en iyi yıldız → Kara Delik seçilir
  3. Her iterasyonda:
     a) Her yıldız kara deliğe doğru çekilir:
        X_i(t+1) = X_i(t) + rand × (X_BH - X_i(t))
     b) Olay ufku kontrolü:
        R = F_BH / Σ F_i   (kara deliğin uygunluğu / toplam uygunluk)
        Eğer ||X_i - X_BH|| / ||X_BH|| < R  →  yıldız yutulur, yenisi doğar
     c) Yutulup yeniden doğan yıldızlar rastgele evrenin herhangi bir
        noktasına yerleştirilir (büyük patlama / yeni yıldız oluşumu)
  4. Kara delik güncellenir (yıldızlardan daha iyisi varsa yer değiştirir)
  5. Durdurma kriterine ulaşılana dek 3-4 tekrarlanır

─────────────────────────────────────────────────────────────────────────────
Bu Uygulamadaki Geliştirmeler:
  ✦ Uyarlanabilir olay ufku yarıçapı:
      Standart R = F_BH / ΣF_i formülüne ek olarak
      iterasyon ilerledikçe R kademeli olarak daralır (hassas ince ayar)
  ✦ Gravitasyonel katsayı (α):
      Sabit rand yerine α-ağırlıklı çekim:
      X_i(t+1) = X_i(t) + α × rand × (X_BH - X_i(t))
      α başlangıçta 1.0 → iterasyon sonunda 0.2'ye düşer (sömürü artışı)
  ✦ Beyaz delik mekanizması (White Hole):
      Yutulacak yıldız yerine bazen en kötü yıldız elenir (çeşitlendirme)
  ✦ Yeniden doğuş stratejisi seçimi:
      %70 tam rastgele  → keşif
      %30 kara delik etrafında Gauss → sömürü
"""

import numpy as np
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional

from problem import (
    UserProfile, generate_users, random_solution,
    fitness, repair, MINUTES_PER_DAY, QUIET_END
)


# ─── Parametre Sınıfı ─────────────────────────────────────────────────────────
@dataclass
class BHParams:
    n_stars:             int   = 200     # Popülasyon büyüklüğü (yıldız sayısı)
    max_iterations:      int   = 500     # Maksimum iterasyon
    alpha_start:         float = 1.0     # Başlangıç gravitasyonel katsayı
    alpha_end:           float = 0.2     # Bitiş gravitasyonel katsayı
    white_hole_prob:     float = 0.15    # Beyaz delik mekanizması olasılığı
    rebirth_explore:     float = 0.70    # Yeniden doğuşta tam rastgele oranı
    rebirth_sigma:       float = 60.0    # Gauss yeniden doğuş standart sapması (dk)
    horizon_decay:       float = 0.98    # Olay ufku yarıçapı azalma katsayısı
    min_horizon:         float = 0.01    # Minimum olay ufku yarıçapı
    max_evaluations:     int   = 50_000
    seed:                int   = 42


# ─── Yıldız Veri Yapısı ───────────────────────────────────────────────────────
class Star:
    def __init__(self, position: np.ndarray, fit: float):
        self.position = position.copy()
        self.fitness  = fit
        self.absorbed_count = 0   # Bu yıldızın kaç kez yutulduğu (istatistik)


# ─── Kara Delik Algoritması ───────────────────────────────────────────────────
class BlackHoleOptimizer:
    def __init__(self,
                 users: List[UserProfile],
                 n_categories: int,
                 params: BHParams = BHParams()):
        self.users    = users
        self.n_cat    = n_categories
        self.params   = params
        self.rng      = np.random.default_rng(params.seed)

        # İzleme
        self.best_solution:    Optional[np.ndarray] = None
        self.best_fitness:     float                = -np.inf
        self.history:          List[float]          = []   # iterasyon başına en iyi
        self.absorption_log:   List[int]            = []   # kaç yıldız yutuldu
        self.horizon_log:      List[float]          = []   # olay ufku yarıçapı
        self.eval_count:       int                  = 0
        self.elapsed_time:     float                = 0.0

    # ── Değerlendirme ─────────────────────────────────────────────────────────
    def _evaluate(self, position: np.ndarray) -> float:
        self.eval_count += 1
        return fitness(position, self.users)

    # ── Yıldız Hareketi: Kara Deliğe Çekim ───────────────────────────────────
    def _move_toward_black_hole(self,
                                 star:     Star,
                                 bh_pos:   np.ndarray,
                                 alpha:    float) -> np.ndarray:
        """
        X_i(t+1) = X_i(t) + α × rand × (X_BH - X_i(t))

        Ayrık uzayda:
          - Fark hesapla (tam sayı)
          - α × rand ile ölçekle
          - Yuvarlayarak tam sayıya dönüştür
          - Kısıt onarımı uygula
        """
        rand    = self.rng.random(star.position.shape)
        delta   = bh_pos - star.position
        move    = np.round(alpha * rand * delta).astype(np.int32)
        new_pos = (star.position + move).astype(np.int32)

        # Sınır kontrolü
        new_pos = np.clip(new_pos, QUIET_END, MINUTES_PER_DAY - 1)
        return repair(new_pos, self.users, self.n_cat, self.rng)

    # ── Olay Ufku Kontrolü ────────────────────────────────────────────────────
    def _event_horizon_radius(self,
                               bh_fitness:    float,
                               total_fitness: float,
                               decay_factor:  float) -> float:
        """
        R = (F_BH / Σ F_i) × decay_factor

        Tüm uygunluklar negatif olabileceğinden normalize ederiz.
        """
        if total_fitness <= 0:
            return self.params.min_horizon
        R = (bh_fitness / total_fitness) * decay_factor
        return float(np.clip(R, self.params.min_horizon, 0.5))

    def _is_absorbed(self,
                     star_pos:  np.ndarray,
                     bh_pos:    np.ndarray,
                     R:         float) -> bool:
        """
        Yıldız olay ufku içinde mi?
        Normalize Öklid mesafesi: ||X_i - X_BH|| / ||X_BH|| < R
        """
        diff     = star_pos.flatten().astype(float) - bh_pos.flatten().astype(float)
        dist     = np.linalg.norm(diff)
        bh_norm  = np.linalg.norm(bh_pos.flatten().astype(float))
        if bh_norm < 1e-9:
            return False
        return (dist / bh_norm) < R

    # ── Yeniden Doğuş (Rebirth) ───────────────────────────────────────────────
    def _rebirth(self, bh_pos: np.ndarray) -> np.ndarray:
        """
        Yutulmuş yıldız için yeni konum üret.
        %rebirth_explore → tam rastgele (keşif)
        %(1-rebirth_explore) → kara delik etrafında Gauss (sömürü)
        """
        p = self.params
        if self.rng.random() < p.rebirth_explore:
            # Tam rastgele yeni yıldız
            return random_solution(self.users, self.n_cat, self.rng)
        else:
            # Kara delik etrafında Gauss pertürbasyon
            noise   = self.rng.normal(0, p.rebirth_sigma, size=bh_pos.shape)
            new_pos = np.round(bh_pos + noise).astype(np.int32)
            new_pos = np.clip(new_pos, QUIET_END, MINUTES_PER_DAY - 1)
            return repair(new_pos, self.users, self.n_cat, self.rng)

    # ── Ana Döngü ─────────────────────────────────────────────────────────────
    def run(self) -> Tuple[np.ndarray, float, List[float]]:
        p     = self.params
        start = time.time()

        print(f"\n{'═'*60}")
        print(f"  KARA DELİK OPTİMİZASYON ALGORİTMASI (BHA)")
        print(f"  Yıldız: {p.n_stars} | Maks. iter: {p.max_iterations} | "
              f"Maks. değ.: {p.max_evaluations}")
        print(f"{'═'*60}")

        # ── 1. Yıldızları Başlat ─────────────────────────────────────────────
        stars = []
        for _ in range(p.n_stars):
            pos = random_solution(self.users, self.n_cat, self.rng)
            f   = self._evaluate(pos)
            stars.append(Star(pos, f))

        # ── 2. Kara Deliği Seç (başlangıçta en iyi yıldız) ──────────────────
        bh_idx        = int(np.argmax([s.fitness for s in stars]))
        black_hole    = Star(stars[bh_idx].position, stars[bh_idx].fitness)
        self.best_fitness  = black_hole.fitness
        self.best_solution = black_hole.position.copy()

        horizon_decay = 1.0   # Olay ufku kümülatif azalma çarpanı

        # ── 3. Ana İterasyon Döngüsü ─────────────────────────────────────────
        for iteration in range(p.max_iterations):
            if self.eval_count >= p.max_evaluations:
                break

            # Doğrusal azalan gravitasyonel katsayı
            progress = iteration / p.max_iterations
            alpha    = p.alpha_start - (p.alpha_start - p.alpha_end) * progress

            # Olay ufku yarıçapı hesapla
            all_fitness   = [s.fitness for s in stars]
            total_fitness = sum(f for f in all_fitness if f > 0) or 1e-9
            horizon_decay *= p.horizon_decay
            R = self._event_horizon_radius(black_hole.fitness,
                                           total_fitness,
                                           max(horizon_decay, p.min_horizon))

            absorbed_count = 0

            for i, star in enumerate(stars):
                if self.eval_count >= p.max_evaluations:
                    break

                # ── a) Hareketi Güncelle ───────────────────────────────────
                new_pos = self._move_toward_black_hole(
                    star, black_hole.position, alpha
                )
                new_f   = self._evaluate(new_pos)
                star.position = new_pos
                star.fitness  = new_f

                # ── b) Kara Delik Güncelle (yıldız daha iyiyse) ───────────
                if new_f > black_hole.fitness:
                    # Eski kara delik sıradan yıldız olur
                    old_bh_pos = black_hole.position.copy()
                    old_bh_f   = black_hole.fitness
                    black_hole = Star(new_pos, new_f)
                    star.position = old_bh_pos
                    star.fitness  = old_bh_f
                    self.best_fitness  = black_hole.fitness
                    self.best_solution = black_hole.position.copy()

                # ── c) Olay Ufku Kontrolü ──────────────────────────────────
                if self._is_absorbed(star.position, black_hole.position, R):
                    star.absorbed_count += 1
                    absorbed_count      += 1

                    # Beyaz Delik: belirli olasılıkla en kötü yıldızı da yut
                    if self.rng.random() < p.white_hole_prob:
                        worst_idx = int(np.argmin([s.fitness for s in stars]))
                        stars[worst_idx].position = self._rebirth(black_hole.position)
                        stars[worst_idx].fitness  = self._evaluate(stars[worst_idx].position)
                        stars[worst_idx].absorbed_count += 1

                    # Yeniden doğuş
                    star.position = self._rebirth(black_hole.position)
                    star.fitness  = self._evaluate(star.position)

                    # Yeniden doğan yıldız da kara delikten iyiyse güncelle
                    if star.fitness > black_hole.fitness:
                        black_hole = Star(star.position, star.fitness)
                        self.best_fitness  = black_hole.fitness
                        self.best_solution = black_hole.position.copy()

            # ── İzleme ────────────────────────────────────────────────────────
            self.history.append(self.best_fitness)
            self.absorption_log.append(absorbed_count)
            self.horizon_log.append(R)

            if (iteration + 1) % 50 == 0:
                avg_f = float(np.mean([s.fitness for s in stars]))
                print(f"  [BHA] İter {iteration+1:4d} | "
                      f"Kara Delik F(X): {self.best_fitness:.5f} | "
                      f"Ort. F(X): {avg_f:.5f} | "
                      f"Yutulma: {absorbed_count:3d} | "
                      f"Ufuk R: {R:.4f} | "
                      f"α: {alpha:.3f} | "
                      f"Değ.: {self.eval_count}")

        self.elapsed_time = time.time() - start

        total_absorbed = sum(self.absorption_log)
        print(f"\n{'═'*60}")
        print(f"  [BHA] TAMAMLANDI")
        print(f"  En iyi F(X)      : {self.best_fitness:.5f}")
        print(f"  Toplam yutulma   : {total_absorbed}")
        print(f"  Son ufuk yarıçapı: {self.horizon_log[-1]:.5f}")
        print(f"  Süre             : {self.elapsed_time:.2f}s")
        print(f"  Değerlendirme    : {self.eval_count}")
        print(f"{'═'*60}")

        return self.best_solution, self.best_fitness, self.history


# ─── Test ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    users  = generate_users(n_users=50, seed=42)
    params = BHParams(
        n_stars         = 80,
        max_iterations  = 200,
        max_evaluations = 10_000,
        alpha_start     = 1.0,
        alpha_end       = 0.2,
        white_hole_prob = 0.15,
        rebirth_explore = 0.70,
        seed            = 42,
    )

    bha = BlackHoleOptimizer(users, n_categories=3, params=params)
    best_sol, best_fit, history = bha.run()

    print(f"\nEn iyi çözümün ilk 5 kullanıcısı:")
    for i in range(min(5, len(users))):
        times = [f"{best_sol[i,k]//60:02d}:{best_sol[i,k]%60:02d}"
                 for k in range(3)]
        print(f"  Kullanıcı {i}: {times}")

    print(f"\nYutulma istatistiği:")
    print(f"  Toplam yutulma : {sum(bha.absorption_log)}")
    print(f"  Ort. yutulma/iter: {np.mean(bha.absorption_log):.1f}")
    print(f"  Maks. yutulma  : {max(bha.absorption_log)}")
