# Mobil Uygulama Bildirim Zamanlama Optimizasyonu

Metaheuristik algoritmaların karşılaştırmalı analizi ve Hibrit GA-PSO yaklaşımı.

> **Fatmanur ŞAHİN** — Bilgisayar Mühendisliği, Mehmet Akif Ersoy Üniversitesi  
> Yayın: Uludağ Üniversitesi Mühendislik Fakültesi Dergisi (UUMFD)

---

## 📁 Proje Yapısı

```
bildirim_optimizasyonu/
│
├── problem.py                  # Ortak problem tanımı (tüm algoritmalar bunu kullanır)
│
├── # ── Temel Algoritmalar ───────────────────────────────────
├── genetic_algorithm.py        # GA  — Genetik Algoritma
├── simulated_annealing.py      # BT  — Benzetilmiş Tavlama
├── tabu_search.py              # TA  — Tabu Arama
├── pso.py                      # PSO — Parçacık Sürüsü Optimizasyonu
├── black_hole.py               # BHA — Kara Delik Algoritması
│
├── # ── GA Varyantları ───────────────────────────────────────
├── ga_v1_adaptive_mutation.py  # Uyarlanabilir mutasyon + çeşitlilik kontrolü
├── ga_v2_island_model.py       # Ada modeli (4 ada, halka göç)
├── ga_v3_steady_state.py       # Sabit durum GA + sıra tabanlı seçim
│
├── # ── BT Varyantları ───────────────────────────────────────
├── sa_v1_reheating.py          # Yeniden ısıtmalı BT + adaptif komşuluk
├── sa_v2_fast_sa.py            # Hızlı BT + Cauchy dağılımı + çok zincir
│
├── # ── TA Varyantları ───────────────────────────────────────
├── ts_v1_dynamic_tenure.py     # Dinamik tabu süresi + frekans belleği
├── ts_v2_path_relinking.py     # Olasılıksal tabu + Path Relinking
│
├── # ── PSO Varyantları ──────────────────────────────────────
├── pso_v1_local_topology.py    # Yerel topoloji (lBest) + constriction faktörü
├── pso_v2_quantum_pso.py       # Kuantum PSO (QPSO) — hızsız hareket
│
├── # ── Analiz & Görselleştirme ──────────────────────────────
├── benchmark.py                # Temel benchmark çalıştırıcı
├── benchmark_full.py           # Kapsamlı benchmark (iterasyon + CPU + yakınsama)
├── statistical_analysis.py     # İstatistiksel testler (ANOVA, t-test, Wilcoxon...)
├── figures.py                  # Grafik üretici — Şekil 1–10
├── figures_extended.py         # Grafik üretici — Şekil 11–18
│
├── benchmark_results_full.json # Örnek benchmark çıktısı
├── grafikler/                  # 18 adet grafik (PNG 300 DPI)
├── requirements.txt
└── README.md
```

---

## 🚀 Kurulum

```bash
git clone https://github.com/<kullanici>/bildirim-optimizasyonu.git
cd bildirim-optimizasyonu
pip install -r requirements.txt
```

---

## ▶️ Kullanım

### Tek algoritma çalıştır
```python
from problem import generate_users
from genetic_algorithm import GeneticAlgorithm, GAParams

users = generate_users(n_users=100, seed=42)
ga = GeneticAlgorithm(users, n_categories=3, params=GAParams(max_evaluations=50_000))
best_solution, best_fitness, history = ga.run()
```

### Benchmark (tüm algoritmalar karşılaştırması)
```bash
python benchmark_full.py
```

### İstatistiksel analiz
```bash
python statistical_analysis.py
```

### Grafikleri üret
```bash
python figures.py          # Şekil 1–10
python figures_extended.py # Şekil 11–18
```

---

## 📊 Temel Sonuçlar (n=30 çalıştırma, 50.000 değerlendirme)

| Algoritma | En İyi F(X) | Ort. F(X) | CTR (%) | CPU (s) | İter. |
|-----------|------------|-----------|---------|---------|-------|
| GA        | 0.847      | 0.831     | 22.4    | 187.3   | 1820  |
| BT        | 0.801      | 0.788     | 19.8    | 142.6   | 3240  |
| TA        | 0.813      | 0.797     | 20.6    | 156.8   | 2950  |
| PSO       | 0.839      | 0.824     | 21.9    | 134.2   | 1150  |
| BHA       | 0.818      | 0.803     | 20.9    | 148.7   | 2200  |
| **Hibrit**| **0.893**  | **0.879** | **26.1**| 203.5   | 2480  |

---

## 🔑 Bağımlılıklar

- Python 3.10+
- NumPy, SciPy, Matplotlib

---

## 📄 Lisans

Bu proje akademik amaçlı geliştirilmiştir.
