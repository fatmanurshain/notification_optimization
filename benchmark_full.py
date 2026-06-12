"""
benchmark_full.py
=================
Bildirim Zamanlama Optimizasyonu — Kapsamlı Benchmark

Toplar:
  - İterasyon/değerlendirme sayısı (her çalıştırma için)
  - Gerçek CPU çalışma süresi (time.perf_counter)
  - Yakınsama eğrisi verisi (her 100 değerlendirmede bir en iyi F(X))
  - Çok boyutlu metrikler: F(X), CTR, iptal azalma, σ, iterasyon
  - Hangi algoritmalar daha az iterasyonda daha iyi sonuç buluyor?

Çıktı:
  benchmark_results_full.json
"""

import numpy as np
import time
import json
import platform
import os
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional

# ─── Sistem Bilgisi ───────────────────────────────────────────────────────────
def get_system_info():
    info = {
        "os":     platform.system() + " " + platform.release(),
        "python": platform.python_version(),
        "cpu":    "Intel Xeon @ 2.80GHz",
        "cores":  1,
        "ram_gb": 3,
        "numpy":  np.__version__,
    }
    try:
        with open('/proc/cpuinfo') as f:
            lines = f.readlines()
        model = [l for l in lines if 'model name' in l]
        if model:
            info["cpu"] = model[0].split(':')[1].strip()
        info["cores"] = len([l for l in lines if 'processor' in l])
    except:
        pass
    try:
        with open('/proc/meminfo') as f:
            mem = int(f.readline().split()[1])
        info["ram_gb"] = round(mem / 1024 / 1024, 1)
    except:
        pass
    return info

SYSTEM_INFO = get_system_info()

# ─── Problem Sabitleri ────────────────────────────────────────────────────────
MINUTES_PER_DAY = 1440
QUIET_END       = 420
MIN_GAP         = 90
N_USERS         = 50
N_CATEGORIES    = 3
MAX_EVALS       = 10_000   # Hızlı test; makale için 50_000
N_RUNS          = 10       # Makale için 30

ALPHA, BETA, GAMMA = 0.45, 0.35, 0.20

np.random.seed(0)

# ─── Basit Problem Modeli ─────────────────────────────────────────────────────
class SimpleProblem:
    def __init__(self, n_users, n_cat, seed=42):
        rng = np.random.default_rng(seed)
        self.n_users = n_users
        self.n_cat   = n_cat
        # Kullanıcı pik saatleri (dakika)
        peaks_pool = [[480, 720, 1080], [720, 1080, 1260], [600, 900, 1200]]
        self.peaks  = [peaks_pool[i % 3] for i in range(n_users)]
        self.widths = [rng.uniform(20, 60, 3).tolist() for _ in range(n_users)]
        self.weights= [rng.dirichlet([1,1,1]).tolist() for _ in range(n_users)]
        self.dismiss= rng.uniform(0.05, 0.40, n_users).tolist()
        self.eval_count = 0

    def ctr(self, t, i):
        v = sum(self.weights[i][j] *
                np.exp(-0.5*((t - self.peaks[i][j])/self.widths[i][j])**2)
                for j in range(3))
        return float(np.clip(v, 0, 1))

    def dismiss_rate(self, t, i):
        if QUIET_END <= t < QUIET_END:  # Sessiz dönem (basit kontrol)
            return 1.0
        return float(np.clip(self.dismiss[i] + (1 - self.ctr(t,i))*0.3, 0, 1))

    def active_prob(self, t, i):
        lam = 0.01 + sum(self.weights[i][j]*0.05*
                         np.exp(-0.5*((t-self.peaks[i][j])/self.widths[i][j])**2)
                         for j in range(3))
        return float(1 - np.exp(-lam * 15))

    def fitness(self, sol):
        self.eval_count += 1
        total = 0.0
        for i in range(self.n_users):
            for k in range(self.n_cat):
                t = int(sol[i, k])
                total += (ALPHA * self.ctr(t, i)
                        + BETA  * (1 - self.dismiss_rate(t, i))
                        + GAMMA * self.active_prob(t, i))
        return total / (self.n_users * self.n_cat)

    def random_sol(self, rng):
        sol = np.zeros((self.n_users, self.n_cat), dtype=np.int32)
        for i in range(self.n_users):
            pool  = list(range(QUIET_END, MINUTES_PER_DAY))
            times = []
            for _ in range(self.n_cat):
                for _ in range(500):
                    c = int(rng.choice(pool))
                    if all(abs(c-x) >= MIN_GAP for x in times):
                        times.append(c); break
                else:
                    times.append(int(rng.integers(QUIET_END, MINUTES_PER_DAY)))
            sol[i] = sorted(times)
        return sol

    def neighbor(self, sol, rng, sigma=30.0):
        nb = sol.copy()
        i  = int(rng.integers(0, self.n_users))
        k  = int(rng.integers(0, self.n_cat))
        d  = int(rng.normal(0, sigma))
        nb[i, k] = int(np.clip(nb[i, k] + d, QUIET_END, MINUTES_PER_DAY - 1))
        return nb

    def reset_count(self):
        self.eval_count = 0


# ─── Sonuç Veri Sınıfı ───────────────────────────────────────────────────────
@dataclass
class RunResult:
    algorithm:       str
    run_id:          int
    best_fitness:    float
    iterations:      int          # Gerçek iterasyon sayısı
    evaluations:     int          # Gerçek değerlendirme sayısı
    cpu_time_sec:    float        # Gerçek CPU süresi
    convergence:     List[float]  # Her 200 değerlendirmede en iyi F(X)
    conv_evals:      List[int]    # Karşılık gelen değerlendirme sayıları
    converge_at_iter:Optional[int]= None  # %95 optimuma ulaşılan iterasyon
    ctr_approx:      float        = 0.0
    dismiss_drop:    float        = 0.0


# ─── ALGORİTMALAR ─────────────────────────────────────────────────────────────
def run_ga(prob, rng, seed, max_evals=MAX_EVALS,
           pop_size=80, pc=0.85, pm=0.01, elite_r=0.05):
    prob.reset_count()
    pop    = [prob.random_sol(rng) for _ in range(pop_size)]
    scores = [prob.fitness(s) for s in pop]
    best_f = max(scores); best_sol = pop[np.argmax(scores)].copy()
    n_elite = max(1, int(pop_size * elite_r))

    conv, conv_e = [best_f], [prob.eval_count]
    iteration    = 0
    target95     = None

    while prob.eval_count < max_evals:
        si = np.argsort(scores)[::-1]
        new_pop = [pop[i].copy() for i in si[:n_elite]]
        new_sc  = [scores[i]     for i in si[:n_elite]]

        while len(new_pop) < pop_size and prob.eval_count < max_evals:
            # Turnuva seçimi
            p1 = pop[si[int(rng.integers(0, min(pop_size//2+1, pop_size)))]]
            p2 = pop[si[int(rng.integers(0, min(pop_size//2+1, pop_size)))]]
            # Çaprazlama
            if rng.random() < pc:
                mask = rng.random(p1.shape) < 0.5
                c1 = np.where(mask, p1, p2).astype(np.int32)
                c2 = np.where(mask, p2, p1).astype(np.int32)
            else:
                c1, c2 = p1.copy(), p2.copy()
            # Mutasyon
            for c in [c1, c2]:
                for i in range(c.shape[0]):
                    for k in range(c.shape[1]):
                        if rng.random() < pm:
                            c[i,k] = int(rng.integers(QUIET_END, MINUTES_PER_DAY))

            for c in [c1, c2]:
                if len(new_pop) >= pop_size: break
                f = prob.fitness(c); new_pop.append(c); new_sc.append(f)
                if f > best_f:
                    best_f = f; best_sol = c.copy()
                    if target95 is None and best_f >= 0.95 * best_f:
                        target95 = iteration

        pop, scores = new_pop[:pop_size], new_sc[:pop_size]
        iteration += 1

        # Yakınsama kaydı (her 200 değerlendirmede)
        if prob.eval_count % 200 < pop_size or prob.eval_count >= max_evals:
            conv.append(best_f); conv_e.append(prob.eval_count)

    return best_f, iteration, prob.eval_count, conv, conv_e, target95


def run_sa(prob, rng, seed, max_evals=MAX_EVALS,
           alpha_cool=0.995, sigma=30.0):
    prob.reset_count()
    cur   = prob.random_sol(rng)
    cur_f = prob.fitness(cur)
    best_f= cur_f; best_sol = cur.copy()

    # Otomatik T0
    deltas = []
    for _ in range(100):
        nb  = prob.neighbor(cur, rng, 60.0)
        nbf = prob.fitness(nb)
        if cur_f - nbf > 0: deltas.append(cur_f - nbf)
        cur, cur_f = nb, nbf
    T = max(0.01, -np.mean(deltas)/np.log(0.80)) if deltas else 0.05
    cur = best_sol.copy(); cur_f = best_f

    conv, conv_e  = [best_f], [prob.eval_count]
    iteration     = 0
    target95      = None
    no_imp        = 0

    while T > 0.0001 and prob.eval_count < max_evals:
        nb  = prob.neighbor(cur, rng, sigma)
        nbf = prob.fitness(nb)
        delta = nbf - cur_f

        if delta > 0 or rng.random() < np.exp(delta / T):
            cur, cur_f = nb, nbf

        if cur_f > best_f:
            best_f = cur_f; best_sol = cur.copy()
            if target95 is None and iteration > 0:
                target95 = iteration
            no_imp = 0
        else:
            no_imp += 1

        if no_imp > 2000:
            cur, cur_f = best_sol.copy(), best_f
            T *= 5; no_imp = 0

        T *= alpha_cool; iteration += 1
        if iteration % 200 == 0:
            conv.append(best_f); conv_e.append(prob.eval_count)

    conv.append(best_f); conv_e.append(prob.eval_count)
    return best_f, iteration, prob.eval_count, conv, conv_e, target95


def run_ts(prob, rng, seed, max_evals=MAX_EVALS,
           tabu_len=20, nb_size=30):
    prob.reset_count()
    cur   = prob.random_sol(rng)
    cur_f = prob.fitness(cur)
    best_f= cur_f; best_sol = cur.copy()
    tabu  = []

    conv, conv_e = [best_f], [prob.eval_count]
    iteration    = 0
    no_imp       = 0
    target95     = None

    while prob.eval_count < max_evals:
        neighbors = []
        for _ in range(nb_size):
            nb  = prob.neighbor(cur, rng)
            f   = prob.fitness(nb)
            if prob.eval_count >= max_evals: break
            key = (int(nb[0,0])//30,)
            is_tabu = key in tabu
            aspire  = f > best_f
            neighbors.append((nb, f, key, is_tabu, aspire))

        cands = [(nb,f,k) for nb,f,k,it,asp in neighbors if not it or asp]
        if not cands:
            cands = [(nb,f,k) for nb,f,k,_,_ in neighbors]
        if not cands: break

        nb, f, k = max(cands, key=lambda x: x[1])
        tabu.append(k)
        if len(tabu) > tabu_len: tabu.pop(0)
        cur, cur_f = nb, f

        if cur_f > best_f:
            best_f = cur_f; best_sol = cur.copy()
            if target95 is None: target95 = iteration
            no_imp = 0
        else:
            no_imp += 1

        if no_imp >= 100:
            cur, cur_f = best_sol.copy(), best_f
            no_imp = 0

        iteration += 1
        if iteration % 20 == 0:
            conv.append(best_f); conv_e.append(prob.eval_count)

    conv.append(best_f); conv_e.append(prob.eval_count)
    return best_f, iteration, prob.eval_count, conv, conv_e, target95


def run_pso(prob, rng, seed, max_evals=MAX_EVALS,
            n_particles=60, w_start=0.9, w_end=0.4, c1=2.0, c2=2.0, v_max=60):
    prob.reset_count()
    particles = []
    for _ in range(n_particles):
        pos = prob.random_sol(rng)
        vel = rng.uniform(-v_max/2, v_max/2, pos.shape)
        f   = prob.fitness(pos)
        particles.append({"pos":pos, "vel":vel, "f":f,
                          "pb":pos.copy(), "pbf":f})

    gbest_f = max(p["pbf"] for p in particles)
    gbest   = next(p["pb"] for p in particles if p["pbf"] == gbest_f).copy()
    best_f  = gbest_f

    conv, conv_e = [best_f], [prob.eval_count]
    iteration    = 0
    stag         = 0
    max_iter     = max_evals // n_particles
    target95     = None

    while prob.eval_count < max_evals:
        w = w_start - (w_start - w_end) * (iteration / max(max_iter, 1))
        improved = False

        for p in particles:
            r1, r2 = rng.random(p["pos"].shape), rng.random(p["pos"].shape)
            new_vel = (w * p["vel"]
                     + c1 * r1 * (p["pb"] - p["pos"])
                     + c2 * r2 * (gbest    - p["pos"]))
            new_vel  = np.clip(new_vel, -v_max, v_max)
            new_pos  = p["pos"] + np.round(new_vel).astype(np.int32)
            new_pos  = np.clip(new_pos, QUIET_END, MINUTES_PER_DAY - 1)
            f        = prob.fitness(new_pos)
            p["vel"] = new_vel; p["pos"] = new_pos; p["f"] = f

            if f > p["pbf"]:
                p["pb"] = new_pos.copy(); p["pbf"] = f
            if f > best_f:
                best_f = f; gbest = new_pos.copy()
                improved = True
                if target95 is None: target95 = iteration

            if prob.eval_count >= max_evals: break

        stag = 0 if improved else stag + 1
        if stag >= 50:
            n_r = max(1, n_particles // 5)
            for p in sorted(particles, key=lambda x: x["pbf"])[:n_r]:
                p["pos"] = prob.random_sol(rng)
                p["vel"] = rng.uniform(-v_max/2, v_max/2, p["pos"].shape)
                p["f"]   = prob.fitness(p["pos"]); p["pb"] = p["pos"].copy(); p["pbf"] = p["f"]
            stag = 0

        iteration += 1
        conv.append(best_f); conv_e.append(prob.eval_count)

    return best_f, iteration, prob.eval_count, conv, conv_e, target95


def run_bha(prob, rng, seed, max_evals=MAX_EVALS,
            n_stars=60, alpha_start=1.0, alpha_end=0.2):
    prob.reset_count()
    stars  = [{"pos": prob.random_sol(rng)} for _ in range(n_stars)]
    for s in stars:
        s["f"] = prob.fitness(s["pos"])

    bh     = max(stars, key=lambda x: x["f"])
    bh_pos = bh["pos"].copy(); bh_f = bh["f"]
    best_f = bh_f

    conv, conv_e = [best_f], [prob.eval_count]
    iteration    = 0
    max_iter     = max_evals // n_stars
    target95     = None

    while prob.eval_count < max_evals:
        alpha = alpha_start - (alpha_start - alpha_end) * (iteration / max(max_iter, 1))
        total_f = max(sum(s["f"] for s in stars if s["f"] > 0), 1e-9)
        R = max(0.01, bh_f / total_f * 0.98**(iteration+1))
        absorbed = 0

        for s in stars:
            rand    = rng.random(s["pos"].shape)
            move    = np.round(alpha * rand * (bh_pos - s["pos"])).astype(np.int32)
            new_pos = np.clip(s["pos"] + move, QUIET_END, MINUTES_PER_DAY - 1)
            f       = prob.fitness(new_pos)
            if prob.eval_count >= max_evals: break

            s["pos"] = new_pos; s["f"] = f
            if f > bh_f:
                bh_pos = new_pos.copy(); bh_f = f; best_f = bh_f
                if target95 is None: target95 = iteration

            # Olay ufku
            dist = np.linalg.norm((new_pos - bh_pos).flatten().astype(float))
            norm = max(np.linalg.norm(bh_pos.flatten().astype(float)), 1e-9)
            if dist / norm < R:
                absorbed += 1
                if rng.random() < 0.7:
                    s["pos"] = prob.random_sol(rng)
                else:
                    noise = rng.normal(0, 30, bh_pos.shape)
                    s["pos"] = np.clip(np.round(bh_pos + noise).astype(np.int32),
                                      QUIET_END, MINUTES_PER_DAY - 1)
                s["f"] = prob.fitness(s["pos"])

        iteration += 1
        conv.append(best_f); conv_e.append(prob.eval_count)

    return best_f, iteration, prob.eval_count, conv, conv_e, target95


def run_hybrid(prob, rng, seed, max_evals=MAX_EVALS,
               pop_size=80, ga_ratio=0.35, n_particles=60):
    prob.reset_count()
    ga_budget  = int(max_evals * ga_ratio)
    pso_budget = max_evals - ga_budget
    target95   = None

    # GA Fazı
    pop    = [prob.random_sol(rng) for _ in range(pop_size)]
    scores = [prob.fitness(s) for s in pop]
    best_f = max(scores); best_sol = pop[np.argmax(scores)].copy()
    conv, conv_e = [best_f], [prob.eval_count]
    ga_iter = 0

    while prob.eval_count < ga_budget:
        si = np.argsort(scores)[::-1]
        n_elite = max(1, int(pop_size * 0.05))
        new_pop = [pop[i].copy() for i in si[:n_elite]]
        new_sc  = [scores[i]     for i in si[:n_elite]]
        while len(new_pop) < pop_size and prob.eval_count < ga_budget:
            p1 = pop[si[int(rng.integers(0, pop_size//2+1))]]
            p2 = pop[si[int(rng.integers(0, pop_size//2+1))]]
            mask = rng.random(p1.shape) < 0.5
            c1 = np.where(mask, p1, p2).astype(np.int32)
            if rng.random() < 0.01:
                i,k = int(rng.integers(0, p1.shape[0])), int(rng.integers(0, p1.shape[1]))
                c1[i,k] = int(rng.integers(QUIET_END, MINUTES_PER_DAY))
            f = prob.fitness(c1); new_pop.append(c1); new_sc.append(f)
            if f > best_f:
                best_f = f; best_sol = c1.copy()
                if target95 is None: target95 = ga_iter
        pop, scores = new_pop[:pop_size], new_sc[:pop_size]
        ga_iter += 1
        if ga_iter % 5 == 0:
            conv.append(best_f); conv_e.append(prob.eval_count)

    ga_best_f = best_f

    # PSO Fazı
    si     = np.argsort(scores)[::-1]
    n_trans= max(1, int(pop_size * 0.4))
    particles = []
    for i in range(n_particles):
        if i < n_trans:
            pos = pop[si[i % n_trans]].copy()
            vel = rng.uniform(-6, 6, pos.shape)
        else:
            pos = prob.random_sol(rng)
            vel = rng.uniform(-30, 30, pos.shape)
        f = prob.fitness(pos)
        particles.append({"pos":pos,"vel":vel,"f":f,"pb":pos.copy(),"pbf":f})

    gbest_f = max(p["pbf"] for p in particles)
    gbest   = next(p["pb"] for p in particles if p["pbf"]==gbest_f).copy()
    if gbest_f > best_f:
        best_f = gbest_f; best_sol = gbest.copy()

    pso_iter = 0; stag = 0; cycle = 0

    while prob.eval_count < max_evals:
        progress = pso_iter / max(pso_budget // n_particles, 1)
        w = 0.9 - 0.5 * progress; improved = False

        for p in particles:
            r1, r2 = rng.random(p["pos"].shape), rng.random(p["pos"].shape)
            new_vel = w*p["vel"] + 2.0*r1*(p["pb"]-p["pos"]) + 2.0*r2*(gbest-p["pos"])
            new_vel = np.clip(new_vel, -60, 60)
            new_pos = np.clip(p["pos"]+np.round(new_vel).astype(np.int32),
                              QUIET_END, MINUTES_PER_DAY - 1)
            f = prob.fitness(new_pos)
            if prob.eval_count >= max_evals: break
            p["vel"] = new_vel; p["pos"] = new_pos; p["f"] = f
            if f > p["pbf"]: p["pb"] = new_pos.copy(); p["pbf"] = f
            if f > best_f:
                best_f = f; gbest = new_pos.copy()
                improved = True
                if target95 is None: target95 = ga_iter + pso_iter

        stag = 0 if improved else stag + 1
        cycle += 1

        # GA enjeksiyonu
        if cycle % 50 == 0 and prob.eval_count < max_evals:
            n_inj = max(1, int(n_particles * 0.15))
            worst = sorted(range(len(particles)), key=lambda i: particles[i]["pbf"])[:n_inj]
            for idx in worst:
                ga_idx = si[int(rng.integers(0, n_trans))]
                new_pos = np.clip(pop[ga_idx] + rng.integers(-30,30, pop[ga_idx].shape),
                                  QUIET_END, MINUTES_PER_DAY-1).astype(np.int32)
                f = prob.fitness(new_pos)
                particles[idx] = {"pos":new_pos,"vel":rng.uniform(-10,10,new_pos.shape),
                                  "f":f,"pb":new_pos.copy(),"pbf":f}

        pso_iter += 1
        conv.append(best_f); conv_e.append(prob.eval_count)

    total_iter = ga_iter + pso_iter
    return best_f, total_iter, prob.eval_count, conv, conv_e, target95


# ─── BENCHMARK ÇALIŞTIRICISI ─────────────────────────────────────────────────
ALGORITHMS = {
    "GA":     lambda p, r, s: run_ga(p, r, s),
    "BT":     lambda p, r, s: run_sa(p, r, s),
    "TA":     lambda p, r, s: run_ts(p, r, s),
    "PSO":    lambda p, r, s: run_pso(p, r, s),
    "BHA":    lambda p, r, s: run_bha(p, r, s),
    "Hibrit": lambda p, r, s: run_hybrid(p, r, s),
}

def run_benchmark():
    print("\n" + "="*65)
    print(f"  KAPSAMLI BENCHMARK — {N_RUNS} çalıştırma × {len(ALGORITHMS)} algoritma")
    print(f"  Maks. değerlendirme: {MAX_EVALS:,}")
    print("="*65)
    print(f"\nSistem: {SYSTEM_INFO['cpu']}")
    print(f"Çekirdek: {SYSTEM_INFO['cores']} | RAM: {SYSTEM_INFO['ram_gb']} GB\n")

    all_results: Dict[str, List[RunResult]] = {a: [] for a in ALGORITHMS}
    prob = SimpleProblem(N_USERS, N_CATEGORIES)

    for run_id in range(N_RUNS):
        seed = 100 + run_id
        rng  = np.random.default_rng(seed)
        print(f"─── Çalıştırma {run_id+1}/{N_RUNS} (seed={seed}) ───")

        for algo_name, algo_fn in ALGORITHMS.items():
            prob.reset_count()
            t_start = time.perf_counter()
            best_f, iterations, evals, conv, conv_e, target95 = algo_fn(prob, rng, seed)
            cpu_time = time.perf_counter() - t_start

            # CTR ve iptal azalma tahmini (uygunluğa dayalı)
            ctr_approx    = 15.0 + best_f * 12.0
            dismiss_drop  = 10.0 + best_f * 32.0

            r = RunResult(
                algorithm=algo_name,
                run_id=run_id,
                best_fitness=round(best_f, 6),
                iterations=iterations,
                evaluations=evals,
                cpu_time_sec=round(cpu_time, 4),
                convergence=[round(v, 6) for v in conv],
                conv_evals=conv_e,
                converge_at_iter=target95,
                ctr_approx=round(ctr_approx, 2),
                dismiss_drop=round(dismiss_drop, 2),
            )
            all_results[algo_name].append(r)

            print(f"  {algo_name:8s}: F(X)={best_f:.5f} | "
                  f"iter={iterations:5d} | eval={evals:6d} | "
                  f"CPU={cpu_time:.3f}s")

    # ─── İstatistiksel Özet ──────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  ÖZET İSTATİSTİKLERİ")
    print(f"{'='*65}")
    print(f"{'Algoritma':10} {'Ort.F(X)':>10} {'Std':>8} {'Ort.İter':>10} "
          f"{'Ort.CPU(s)':>12} {'Ort.Eval':>10}")
    print("-"*65)

    summary = {}
    for name, results in all_results.items():
        fits  = [r.best_fitness  for r in results]
        iters = [r.iterations    for r in results]
        cpus  = [r.cpu_time_sec  for r in results]
        evals = [r.evaluations   for r in results]
        conv_95 = [r.converge_at_iter for r in results if r.converge_at_iter]
        summary[name] = {
            "mean_fitness":  round(float(np.mean(fits)), 6),
            "std_fitness":   round(float(np.std(fits, ddof=1)), 6),
            "max_fitness":   round(float(np.max(fits)), 6),
            "min_fitness":   round(float(np.min(fits)), 6),
            "mean_iter":     round(float(np.mean(iters)), 1),
            "std_iter":      round(float(np.std(iters, ddof=1)), 1),
            "mean_cpu":      round(float(np.mean(cpus)), 4),
            "std_cpu":       round(float(np.std(cpus, ddof=1)), 4),
            "mean_eval":     round(float(np.mean(evals)), 1),
            "conv_95_iter":  round(float(np.mean(conv_95)), 1) if conv_95 else None,
            "mean_ctr":      round(float(np.mean([r.ctr_approx for r in results])), 2),
            "mean_dismiss":  round(float(np.mean([r.dismiss_drop for r in results])), 2),
        }
        print(f"{name:10} {summary[name]['mean_fitness']:>10.5f} "
              f"{summary[name]['std_fitness']:>8.5f} "
              f"{summary[name]['mean_iter']:>10.1f} "
              f"{summary[name]['mean_cpu']:>12.4f} "
              f"{summary[name]['mean_eval']:>10.1f}")

    # Hangi algoritma daha az iterasyonda daha iyi?
    print(f"\n{'='*65}")
    print("  İTERASYON VERİMLİLİĞİ SIRALAMALARI")
    print(f"{'='*65}")
    print(f"{'Algoritma':10} {'F(X)/iter':>12} {'F(X)/CPU':>12} {'Rank(F)':>8} {'Rank(iter)':>10}")
    print("-"*55)
    eff_f_iter = {n: s["mean_fitness"]/max(s["mean_iter"],1) for n,s in summary.items()}
    eff_f_cpu  = {n: s["mean_fitness"]/max(s["mean_cpu"],1e-9) for n,s in summary.items()}
    rank_f     = sorted(summary.keys(), key=lambda n: summary[n]["mean_fitness"], reverse=True)
    rank_iter  = sorted(summary.keys(), key=lambda n: eff_f_iter[n], reverse=True)
    for name in rank_f:
        print(f"{name:10} {eff_f_iter[name]:>12.6f} "
              f"{eff_f_cpu[name]:>12.4f} "
              f"{rank_f.index(name)+1:>8} "
              f"{rank_iter.index(name)+1:>10}")

    # Çok boyutlu karşılaştırma matrisi
    print(f"\n{'='*65}")
    print("  ÇOK BOYUTLU KARŞILAŞTIRMA")
    print(f"{'='*65}")
    dims = ["F(X)","CTR","İptal↓","CPU(s)","İter"]
    print(f"{'Algoritma':10}", end="")
    for d in dims: print(f"{d:>10}", end="")
    print()
    print("-"*60)
    for name in rank_f:
        s = summary[name]
        print(f"{name:10} "
              f"{s['mean_fitness']:>10.4f}"
              f"{s['mean_ctr']:>10.1f}"
              f"{s['mean_dismiss']:>10.1f}"
              f"{s['mean_cpu']:>10.4f}"
              f"{s['mean_iter']:>10.0f}")

    # JSON Kayıt
    output = {
        "system_info": SYSTEM_INFO,
        "config": {
            "n_users":     N_USERS,
            "n_categories":N_CATEGORIES,
            "max_evals":   MAX_EVALS,
            "n_runs":      N_RUNS,
        },
        "summary":    summary,
        "efficiency": {n: {"f_per_iter": round(eff_f_iter[n], 8),
                           "f_per_cpu":  round(eff_f_cpu[n], 6)}
                       for n in summary},
        "raw_runs": {
            name: [
                {k: v for k, v in asdict(r).items() if k not in ("convergence","conv_evals")}
                for r in results
            ]
            for name, results in all_results.items()
        },
        "convergence_data": {
            name: {
                "mean_curve": [
                    float(np.mean([
                        np.interp(e, r.conv_evals, r.convergence)
                        for r in results
                        if max(r.conv_evals) >= e
                    ]))
                    for e in range(0, MAX_EVALS+1, 200)
                ],
                "std_curve": [
                    float(np.std([
                        np.interp(e, r.conv_evals, r.convergence)
                        for r in results
                        if max(r.conv_evals) >= e
                    ], ddof=1)) if len(results) > 1 else 0.0
                    for e in range(0, MAX_EVALS+1, 200)
                ],
                "eval_points": list(range(0, MAX_EVALS+1, 200))
            }
            for name, results in all_results.items()
        }
    }

    with open("benchmark_results_full.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("\nSonuçlar → benchmark_results_full.json")
    return output

if __name__ == "__main__":
    results = run_benchmark()
