"""
tabu_search.py
==============
Bildirim Zamanlama Optimizasyonu — Tabu Arama (TA)

Özellikler:
  - FIFO tabu listesi (L = 20 hareket)
  - Yoğunlaştırma: her 50 iterasyonda en iyiye dön
  - Çeşitlendirme: 100 iterasyon boyunca iyileşme yoksa kısmi yeniden başlatma
  - Özlem (Aspiration) kriteri: tabu hareketi küresel en iyiyi geçerse izin ver
  - Değişken komşuluk büyüklüğü
"""

import numpy as np
import time
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional, Deque

from problem import (
    UserProfile, generate_users, random_solution,
    fitness, repair, MINUTES_PER_DAY, QUIET_END, MIN_GAP_MINUTES
)


# ─── Tabu Hareketi ────────────────────────────────────────────────────────────
TabuMove = Tuple[int, int, int]   # (kullanıcı_idx, kategori_idx, eski_değer)


# ─── Parametre Sınıfı ─────────────────────────────────────────────────────────
@dataclass
class TSParams:
    tabu_tenure:            int   = 20      # Tabu listesi kapasitesi
    neighborhood_size:      int   = 50      # Her iterasyonda üretilen komşu sayısı
    intensify_period:       int   = 50      # Yoğunlaştırma periyodu (iterasyon)
    diversify_threshold:    int   = 100     # Çeşitlendirme eşiği (iyileşmesiz iter.)
    diversify_fraction:     float = 0.3     # Yeniden başlatılan gen oranı
    neighbor_sigma:         float = 30.0    # Gauss pertürbasyon standart sapması
    max_evaluations:        int   = 50_000
    max_iterations:         int   = 5000
    seed:                   int   = 42


# ─── TA Sınıfı ────────────────────────────────────────────────────────────────
class TabuSearch:
    def __init__(self,
                 users: List[UserProfile],
                 n_categories: int,
                 params: TSParams = TSParams()):
        self.users    = users
        self.n_cat    = n_categories
        self.params   = params
        self.rng      = np.random.default_rng(params.seed)

        # İzleme
        self.best_solution:  Optional[np.ndarray] = None
        self.best_fitness:   float                = -np.inf
        self.history:        List[float]          = []
        self.eval_count:     int                  = 0
        self.elapsed_time:   float                = 0.0

    # ── Komşu Üretme ──────────────────────────────────────────────────────────
    def _generate_neighborhood(self,
                                current: np.ndarray
                                ) -> List[Tuple[np.ndarray, TabuMove, float]]:
        """
        neighborhood_size adet komşu üretir.
        Her komşu için (çözüm, hareket, uygunluk) döner.
        """
        neighbors = []
        p = self.params
        for _ in range(p.neighborhood_size):
            candidate = current.copy()
            i = int(self.rng.integers(0, len(self.users)))
            k = int(self.rng.integers(0, self.n_cat))
            old_val = int(candidate[i, k])

            # Gauss pertürbasyon
            delta   = int(self.rng.normal(0, p.neighbor_sigma))
            new_val = int(np.clip(old_val + delta, 0, MINUTES_PER_DAY - 1))
            # Sessiz dönem kontrolü
            if 0 <= new_val < QUIET_END:
                new_val = QUIET_END + abs(delta) % (MINUTES_PER_DAY - QUIET_END)

            candidate[i, k] = new_val
            candidate = repair(candidate, self.users, self.n_cat, self.rng)
            f = fitness(candidate, self.users)
            self.eval_count += 1

            move = (i, k, old_val)
            neighbors.append((candidate, move, f))

        return neighbors

    # ── Tabu Kontrolü ─────────────────────────────────────────────────────────
    @staticmethod
    def _is_tabu(move: TabuMove, tabu_list: Deque) -> bool:
        return move in tabu_list

    # ── Çeşitlendirme ─────────────────────────────────────────────────────────
    def _diversify(self, solution: np.ndarray) -> np.ndarray:
        """
        Çözümün rastgele seçilmiş bir bölümünü yeniden başlatır.
        """
        diversified = solution.copy()
        n_users     = len(self.users)
        n_change    = max(1, int(n_users * self.params.diversify_fraction))
        users_to_change = self.rng.choice(n_users, size=n_change, replace=False)

        for i in users_to_change:
            user = self.users[i]
            for k in range(self.n_cat):
                new_t = int(self.rng.integers(QUIET_END, MINUTES_PER_DAY))
                diversified[i, k] = new_t

        return repair(diversified, self.users, self.n_cat, self.rng)

    # ── Ana TA Döngüsü ────────────────────────────────────────────────────────
    def run(self) -> Tuple[np.ndarray, float, List[float]]:
        p     = self.params
        start = time.time()

        # Başlangıç çözümü
        current   = random_solution(self.users, self.n_cat, self.rng)
        current_f = fitness(current, self.users)
        self.eval_count += 1

        self.best_solution = current.copy()
        self.best_fitness  = current_f

        tabu_list:    Deque[TabuMove] = deque(maxlen=p.tabu_tenure)
        no_improve    = 0
        iteration     = 0

        while iteration < p.max_iterations and self.eval_count < p.max_evaluations:
            # Komşuları üret
            neighbors = self._generate_neighborhood(current)

            # En iyi kabul edilebilir komşuyu seç
            best_candidate      = None
            best_candidate_f    = -np.inf
            best_move           = None

            for candidate, move, f in neighbors:
                is_tabu = self._is_tabu(move, tabu_list)

                # Özlem kriteri: tabu olsa bile küresel en iyiyi aşıyorsa kabul et
                aspiration_met = f > self.best_fitness

                if (not is_tabu or aspiration_met) and f > best_candidate_f:
                    best_candidate   = candidate
                    best_candidate_f = f
                    best_move        = move

            if best_candidate is None:
                # Tüm komşular tabu ve özlem kriteri sağlanmadı → en iyiyi al
                best_candidate, best_move, best_candidate_f = max(
                    neighbors, key=lambda x: x[2]
                )

            # Hareketi tabu listesine ekle
            tabu_list.append(best_move)
            current   = best_candidate
            current_f = best_candidate_f

            # Küresel en iyi güncelle
            if current_f > self.best_fitness:
                self.best_fitness  = current_f
                self.best_solution = current.copy()
                no_improve = 0
            else:
                no_improve += 1

            self.history.append(self.best_fitness)

            # ── Yoğunlaştırma ─────────────────────────────────────────────
            if (iteration + 1) % p.intensify_period == 0:
                current   = self.best_solution.copy()
                current_f = self.best_fitness

            # ── Çeşitlendirme ──────────────────────────────────────────────
            if no_improve >= p.diversify_threshold:
                current   = self._diversify(self.best_solution)
                current_f = fitness(current, self.users)
                self.eval_count += 1
                no_improve = 0
                tabu_list.clear()
                print(f"  [TA] Çeşitlendirme — iter {iteration}, "
                      f"en iyi: {self.best_fitness:.5f}")

            iteration += 1

            if iteration % 500 == 0:
                print(f"  [TA] İter {iteration:5d} | "
                      f"En iyi: {self.best_fitness:.5f} | "
                      f"Mevcut: {current_f:.5f} | "
                      f"Tabu: {len(tabu_list):2d} | "
                      f"Değ.: {self.eval_count}")

        self.elapsed_time = time.time() - start
        print(f"\n[TA] Tamamlandı — "
              f"En iyi F(X): {self.best_fitness:.5f} | "
              f"Süre: {self.elapsed_time:.2f}s | "
              f"İterasyon: {iteration} | "
              f"Değerlendirme: {self.eval_count}")
        return self.best_solution, self.best_fitness, self.history


# ─── Test ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Tabu Arama — Bildirim Zamanlama Optimizasyonu")
    print("=" * 60)

    users  = generate_users(n_users=50, seed=42)
    params = TSParams(
        tabu_tenure      = 20,
        neighborhood_size = 30,
        max_evaluations  = 10_000,
        max_iterations   = 2000,
        seed             = 42,
    )

    ts = TabuSearch(users, n_categories=3, params=params)
    best_sol, best_fit, history = ts.run()

    print(f"\nEn iyi çözümün ilk 5 kullanıcısı:")
    for i in range(min(5, len(users))):
        times = [f"{best_sol[i,k]//60:02d}:{best_sol[i,k]%60:02d}"
                 for k in range(3)]
        print(f"  Kullanıcı {i}: {times}")
