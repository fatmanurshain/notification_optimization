"""
benchmark.py
============
Bildirim Zamanlama Optimizasyonu — Karşılaştırmalı Benchmark

Tüm 4 algoritmayı ortak koşullarda çalıştırır,
istatistiksel sonuçları hesaplar ve grafikleri üretir.
"""

import numpy as np
import time
import json
from typing import Dict, List

from problem import generate_users

from genetic_algorithm    import GeneticAlgorithm,           GAParams
from simulated_annealing  import SimulatedAnnealing,          SAParams
from tabu_search          import TabuSearch,                  TSParams
from pso                  import ParticleSwarmOptimization,   PSOParams

# ─── Benchmark Konfigürasyonu ─────────────────────────────────────────────────
N_USERS      = 50
N_CATEGORIES = 3
N_RUNS       = 5          # Makale için 30; hız testi için 5
MAX_EVALS    = 5_000      # Makale için 50_000; hız testi için 5_000
BASE_SEED    = 100


def run_benchmark() -> Dict:
    print("=" * 70)
    print("  Bildirim Zamanlama Optimizasyonu — Karşılaştırmalı Benchmark")
    print("=" * 70)
    print(f"  Kullanıcı: {N_USERS} | Kategori: {N_CATEGORIES} | "
          f"Çalıştırma: {N_RUNS} | Maks. değ.: {MAX_EVALS}\n")

    users = generate_users(n_users=N_USERS, seed=42)

    results = {name: {"best": [], "mean_history": [], "times": []}
               for name in ["GA", "BT", "TA", "PSO"]}

    for run in range(N_RUNS):
        seed = BASE_SEED + run
        print(f"\n{'─'*70}")
        print(f"  ÇALIŞTIRMA {run+1}/{N_RUNS}  (seed={seed})")
        print(f"{'─'*70}")

        # ── GA ──────────────────────────────────────────────────────────────
        print("\n[GA] başlatılıyor...")
        ga = GeneticAlgorithm(users, N_CATEGORIES,
            GAParams(population_size=80, n_generations=300,
                     max_evaluations=MAX_EVALS, seed=seed))
        _, best_f, hist = ga.run()
        results["GA"]["best"].append(best_f)
        results["GA"]["mean_history"].append(hist)
        results["GA"]["times"].append(ga.elapsed_time)

        # ── BT ──────────────────────────────────────────────────────────────
        print("\n[BT] başlatılıyor...")
        sa = SimulatedAnnealing(users, N_CATEGORIES,
            SAParams(cooling_rate=0.995, max_evaluations=MAX_EVALS, seed=seed))
        _, best_f, hist = sa.run()
        results["BT"]["best"].append(best_f)
        results["BT"]["mean_history"].append(hist)
        results["BT"]["times"].append(sa.elapsed_time)

        # ── TA ──────────────────────────────────────────────────────────────
        print("\n[TA] başlatılıyor...")
        ts = TabuSearch(users, N_CATEGORIES,
            TSParams(tabu_tenure=20, neighborhood_size=30,
                     max_evaluations=MAX_EVALS, max_iterations=2000, seed=seed))
        _, best_f, hist = ts.run()
        results["TA"]["best"].append(best_f)
        results["TA"]["mean_history"].append(hist)
        results["TA"]["times"].append(ts.elapsed_time)

        # ── PSO ─────────────────────────────────────────────────────────────
        print("\n[PSO] başlatılıyor...")
        pso = ParticleSwarmOptimization(users, N_CATEGORIES,
            PSOParams(n_particles=60, max_iterations=300,
                      max_evaluations=MAX_EVALS, seed=seed))
        _, best_f, hist = pso.run()
        results["PSO"]["best"].append(best_f)
        results["PSO"]["mean_history"].append(hist)
        results["PSO"]["times"].append(pso.elapsed_time)

    # ── İstatistiksel Özet ───────────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print("  İSTATİSTİKSEL ÖZET")
    print(f"{'='*70}")
    print(f"{'Algoritma':<12} {'En İyi':>10} {'Ortalama':>10} {'Std':>10} "
          f"{'En Kötü':>10} {'Süre(s)':>10}")
    print(f"{'─'*70}")

    summary = {}
    for name, data in results.items():
        bests = data["best"]
        times = data["times"]
        row = {
            "max":  float(np.max(bests)),
            "mean": float(np.mean(bests)),
            "std":  float(np.std(bests)),
            "min":  float(np.min(bests)),
            "time": float(np.mean(times)),
        }
        summary[name] = row
        print(f"{name:<12} {row['max']:>10.5f} {row['mean']:>10.5f} "
              f"{row['std']:>10.5f} {row['min']:>10.5f} {row['time']:>10.2f}")

    # Sonuçları kaydet
    output = {"summary": summary, "raw": {
        k: {"best": v["best"], "times": v["times"]}
        for k, v in results.items()
    }}
    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("\nSonuçlar 'benchmark_results.json' dosyasına kaydedildi.")

    return results, summary


if __name__ == "__main__":
    results, summary = run_benchmark()
    print("\nBenchmark tamamlandı.")
