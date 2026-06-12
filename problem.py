"""
problem.py
==========
Bildirim Zamanlama Optimizasyonu — Ortak Problem Tanımı
Tüm algoritmalar bu modülü kullanır.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

# ─── Sabitler ────────────────────────────────────────────────────────────────
MINUTES_PER_DAY   = 1440          # Bir günün dakika sayısı
QUIET_START       = 0             # Sessiz dönem başlangıcı (00:00)
QUIET_END         = 420           # Sessiz dönem bitişi   (07:00)
MAX_NOTIF_PER_DAY = 3             # Kullanıcı başına günlük maks. bildirim
MIN_GAP_MINUTES   = 90            # Ardışık bildirimler arası min. süre (dk)

# Uygunluk fonksiyonu ağırlıkları (α + β + γ = 1)
ALPHA = 0.45   # CTR ağırlığı
BETA  = 0.35   # İptal oranı ağırlığı
GAMMA = 0.20   # Aktiflik olasılığı ağırlığı


# ─── Kullanıcı Profili ────────────────────────────────────────────────────────
@dataclass
class UserProfile:
    """Bir kullanıcının davranış profilini temsil eder."""
    user_id: int
    segment: str                  # 'morning', 'evening', 'irregular'
    app_type: str                 # 'ecommerce', 'news', 'fitness'
    peak_hours: List[float]       # Pik aktivite saatleri (dakika cinsinden)
    peak_widths: List[float]      # Her pikin standart sapması (dakika)
    peak_weights: List[float]     # GMM ağırlıkları (toplamı=1)
    base_dismiss_rate: float      # Baz iptal oranı [0,1]
    timezone_offset: int          # UTC'ye göre dakika farkı


# ─── Veri Üreteci ────────────────────────────────────────────────────────────
def generate_users(n_users: int = 100,
                   n_categories: int = 3,
                   seed: int = 42) -> List[UserProfile]:
    """Gerçekçi kullanıcı profilleri sentezler."""
    rng = np.random.default_rng(seed)
    segments  = ['morning', 'evening', 'irregular']
    app_types = ['ecommerce', 'news', 'fitness']

    # Segment bazlı pik saatler (dakika)
    segment_peaks = {
        'morning':   [480, 720, 1080],   # 08:00, 12:00, 18:00
        'evening':   [720, 1080, 1260],  # 12:00, 18:00, 21:00
        'irregular': [600, 900, 1200],   # 10:00, 15:00, 20:00
    }

    users = []
    for i in range(n_users):
        seg      = rng.choice(segments)
        app      = rng.choice(app_types)
        peaks    = segment_peaks[seg]
        # Her pike ±30 dk gürültü ekle
        peaks    = [p + rng.integers(-30, 30) for p in peaks]
        widths   = rng.uniform(20, 60, size=3).tolist()
        weights  = rng.dirichlet([1, 1, 1]).tolist()
        dismiss  = rng.uniform(0.05, 0.40)
        tz       = int(rng.choice([-180, -60, 0, 60, 120, 180]))
        users.append(UserProfile(i, seg, app, peaks, widths, weights, dismiss, tz))
    return users


# ─── Uygunluk Bileşenleri ─────────────────────────────────────────────────────
def ctr_estimate(minute: int, user: UserProfile) -> float:
    """Gaussian Karışım Modeli ile CTR tahmini."""
    t = float(minute)
    ctr = 0.0
    for mu, sigma, w in zip(user.peak_hours, user.peak_widths, user.peak_weights):
        ctr += w * np.exp(-0.5 * ((t - mu) / sigma) ** 2)
    return float(np.clip(ctr, 0.0, 1.0))


def active_probability(minute: int, user: UserProfile) -> float:
    """Poisson sürecine dayalı aktiflik olasılığı."""
    # Basit saatlik lambda tahmini: pik etrafında yüksek, diğerlerinde düşük
    lambda_t = 0.01
    for mu, sigma, w in zip(user.peak_hours, user.peak_widths, user.peak_weights):
        lambda_t += w * 0.05 * np.exp(-0.5 * ((minute - mu) / sigma) ** 2)
    delta_t = 15.0  # 15 dakikalık pencere
    return float(1 - np.exp(-lambda_t * delta_t))


def dismiss_rate(minute: int, user: UserProfile) -> float:
    """
    Gece saatlerinde ve yoğunluk dışında iptal oranı artar.
    Quiet hours içindeyse maksimum iptal.
    """
    if QUIET_START <= minute < QUIET_END:
        return 1.0
    # CTR düşükse iptal oranı artar
    ctr = ctr_estimate(minute, user)
    rate = user.base_dismiss_rate + (1 - ctr) * 0.3
    return float(np.clip(rate, 0.0, 1.0))


# ─── Çözüm Gösterimi ─────────────────────────────────────────────────────────
def random_solution(users: List[UserProfile],
                    n_categories: int,
                    rng: np.random.Generator) -> np.ndarray:
    """
    Rastgele geçerli bir çözüm üretir.
    Şekil: (n_users, n_categories) — her eleman bir dakika değeri [0, 1439]
    """
    n = len(users)
    sol = np.zeros((n, n_categories), dtype=np.int32)
    for i, user in enumerate(users):
        times = _sample_valid_times(user, n_categories, rng)
        sol[i] = times
    return sol


def _sample_valid_times(user: UserProfile,
                        n_categories: int,
                        rng: np.random.Generator) -> List[int]:
    """Kısıtlara uyan n_categories adet zaman üretir."""
    valid_pool = [m for m in range(MINUTES_PER_DAY)
                  if not (QUIET_START <= m < QUIET_END)]
    chosen = []
    attempts = 0
    while len(chosen) < n_categories and attempts < 5000:
        candidate = int(rng.choice(valid_pool))
        if all(abs(candidate - c) >= MIN_GAP_MINUTES for c in chosen):
            chosen.append(candidate)
        attempts += 1
    # Yeterli bulunamazsa doldur (kısıtı gevşet)
    while len(chosen) < n_categories:
        chosen.append(int(rng.choice(valid_pool)))
    return sorted(chosen)


def repair(solution: np.ndarray,
           users: List[UserProfile],
           n_categories: int,
           rng: np.random.Generator) -> np.ndarray:
    """Kısıt ihlallerini onarır (in-place)."""
    sol = solution.copy()
    for i, user in enumerate(users):
        times = sorted(sol[i].tolist())
        # Sessiz dönem ihlali
        times = [t if not (QUIET_START <= t < QUIET_END)
                 else int(rng.integers(QUIET_END, MINUTES_PER_DAY))
                 for t in times]
        # Min-gap ihlali: ihlal eden zamanı kaydır
        times = sorted(times)
        for j in range(1, len(times)):
            if times[j] - times[j-1] < MIN_GAP_MINUTES:
                times[j] = min(times[j-1] + MIN_GAP_MINUTES,
                               MINUTES_PER_DAY - 1)
        sol[i] = times
    return sol


# ─── Ana Uygunluk Fonksiyonu ──────────────────────────────────────────────────
def fitness(solution: np.ndarray, users: List[UserProfile]) -> float:
    """
    F(X) = Σᵢ Σₖ [α·CTR + β·(1 - DismissRate) + γ·ActiveProb]
    Normalize: kullanıcı × kategori sayısına böl → [0, 1] aralığı
    """
    n_users, n_cat = solution.shape
    total = 0.0
    for i, user in enumerate(users):
        for k in range(n_cat):
            t = int(solution[i, k])
            ctr  = ctr_estimate(t, user)
            dr   = dismiss_rate(t, user)
            ap   = active_probability(t, user)
            total += ALPHA * ctr + BETA * (1 - dr) + GAMMA * ap
    return total / (n_users * n_cat)


# ─── Komşu Üreteci (BT ve TA için) ───────────────────────────────────────────
def get_neighbor(solution: np.ndarray,
                 users: List[UserProfile],
                 n_categories: int,
                 rng: np.random.Generator,
                 sigma: float = 30.0) -> np.ndarray:
    """
    Tek bir (kullanıcı, kategori) çiftini Gauss pertürbasyonla değiştirir.
    """
    neighbor = solution.copy()
    i = int(rng.integers(0, len(users)))
    k = int(rng.integers(0, n_categories))
    current = neighbor[i, k]
    delta   = int(rng.normal(0, sigma))
    new_val = int(np.clip(current + delta, 0, MINUTES_PER_DAY - 1))
    neighbor[i, k] = new_val
    return repair(neighbor, users, n_categories, rng)


if __name__ == "__main__":
    users = generate_users(n_users=10, n_categories=3)
    rng   = np.random.default_rng(0)
    sol   = random_solution(users, n_categories=3, rng=rng)
    f     = fitness(sol, users)
    print(f"Örnek çözüm uygunluk değeri: {f:.4f}")
    print(f"Çözüm şekli: {sol.shape}")
