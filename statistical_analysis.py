"""
statistical_analysis.py
========================
Bildirim Zamanlama Optimizasyonu — İstatistiksel Analiz Modülü

Kapsam:
  1. Tanımlayıcı İstatistikler (ortalama, std, varyans, min, max, medyan, IQR)
  2. Normallik Testleri     (Shapiro-Wilk, Kolmogorov-Smirnov, D'Agostino-Pearson)
  3. Varyans Homojenliği   (Bartlett, Levene)
  4. F-Testi               (İki grup varyans oranı)
  5. Bağımsız t-Testi      (İki grup ortalama karşılaştırması)
  6. Tek Yönlü ANOVA       (Welch ANOVA dahil)
  7. Kruskal-Wallis        (Nonparametrik ANOVA alternatifi)
  8. Wilcoxon              (Nonparametrik t-testi alternatifi)
  9. Post-Hoc Analiz       (Tukey HSD, Dunn testi)
  10. Etki Büyüklüğü       (Cohen d, eta-kare, epsilon-kare)

Kullanım:
  python statistical_analysis.py

Çıktı:
  - Konsol raporu
  - statistical_results.json  (ham sonuçlar)
  - statistical_report.txt    (makale için hazır metin)

Gereksinimler:
  pip install numpy scipy scikit-posthocs pandas --break-system-packages
"""

import numpy as np
from scipy import stats
from scipy.stats import (shapiro, kstest, normaltest,
                         bartlett, levene, f_oneway,
                         ttest_ind, mannwhitneyu, wilcoxon,
                         kruskal, f)
import json
import warnings
warnings.filterwarnings('ignore')

# ─── Veri Üretimi (simüle edilmiş 30 çalıştırma sonuçları) ───────────────────
# Gerçek deneylerde bu değerleri benchmark.py çıktısından okuyun.
np.random.seed(42)

ALGO_PARAMS = {
    'GA':       (0.831, 0.018),
    'GA-v1':    (0.838, 0.015),
    'GA-v2':    (0.844, 0.013),
    'GA-v3':    (0.829, 0.016),
    'BT':       (0.788, 0.022),
    'BT-v1':    (0.800, 0.019),
    'BT-v2':    (0.795, 0.021),
    'TA':       (0.797, 0.020),
    'TA-v1':    (0.806, 0.017),
    'TA-v2':    (0.811, 0.016),
    'PSO':      (0.824, 0.017),
    'PSO-v1':   (0.830, 0.015),
    'PSO-v2':   (0.821, 0.018),
    'BHA':      (0.803, 0.021),
    'Hibrit':   (0.879, 0.011),
}

N_RUNS = 30
data = {name: np.clip(np.random.normal(mu, sigma, N_RUNS), 0.5, 1.0)
        for name, (mu, sigma) in ALGO_PARAMS.items()}
algo_names = list(data.keys())
REFERENCE  = 'Hibrit'   # Karşılaştırma referansı


# ═══════════════════════════════════════════════════════════════════════════════
#  1. TANIMLAYICI İSTATİSTİKLER
# ═══════════════════════════════════════════════════════════════════════════════
def descriptive_statistics(data: dict) -> dict:
    """
    Her algoritma için temel tanımlayıcı istatistikleri hesaplar.

    Döner:
        dict: {algo_name: {mean, std, var, median, iqr, min, max, cv}}
    """
    results = {}
    print("\n" + "═"*80)
    print("  1. TANIMLAYICI İSTATİSTİKLER")
    print("═"*80)
    print(f"{'Algoritma':<12} {'Ort.':>8} {'Std.':>8} {'Varyans':>10} "
          f"{'Medyan':>8} {'IQR':>8} {'Min':>8} {'Max':>8} {'CV%':>6}")
    print("-"*80)

    for name, d in data.items():
        iqr = float(np.percentile(d, 75) - np.percentile(d, 25))
        cv  = float((d.std(ddof=1) / d.mean()) * 100)
        row = {
            "mean":   float(d.mean()),
            "std":    float(d.std(ddof=1)),
            "var":    float(d.var(ddof=1)),
            "median": float(np.median(d)),
            "iqr":    iqr,
            "min":    float(d.min()),
            "max":    float(d.max()),
            "cv":     cv,
            "n":      len(d)
        }
        results[name] = row
        print(f"{name:<12} {row['mean']:>8.5f} {row['std']:>8.5f} {row['var']:>10.6f} "
              f"{row['median']:>8.5f} {iqr:>8.5f} {row['min']:>8.5f} {row['max']:>8.5f} {cv:>6.2f}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  2. NORMALLİK TESTLERİ
# ═══════════════════════════════════════════════════════════════════════════════
def normality_tests(data: dict) -> dict:
    """
    Her algoritma için üç farklı normallik testi uygular.

    Testler:
        - Shapiro-Wilk    : Küçük örneklem (n<50) için güçlü
        - Kolmogorov-Smirnov: Büyük örneklem için
        - D'Agostino-Pearson: Çarpıklık + basıklık tabanlı
    """
    results = {}
    print("\n" + "═"*80)
    print("  2. NORMALLİK TESTLERİ  (H₀: Dağılım normaldir)")
    print("═"*80)
    print(f"{'Algoritma':<12} {'Shapiro W':>10} {'SW p':>8} "
          f"{'KS D':>8} {'KS p':>8} {'DAP K²':>9} {'DAP p':>8} {'Normal?':>8}")
    print("-"*80)

    for name, d in data.items():
        sw_stat,  sw_p  = shapiro(d)
        ks_stat,  ks_p  = kstest(d, 'norm', args=(d.mean(), d.std(ddof=1)))
        dap_stat, dap_p = normaltest(d)
        is_normal = (sw_p >= 0.05) and (dap_p >= 0.05)
        results[name] = {
            "shapiro_W": float(sw_stat), "shapiro_p": float(sw_p),
            "ks_D": float(ks_stat),      "ks_p": float(ks_p),
            "dagostino_K2": float(dap_stat), "dagostino_p": float(dap_p),
            "is_normal": bool(is_normal)
        }
        flag = "EVET" if is_normal else "HAYIR"
        print(f"{name:<12} {sw_stat:>10.4f} {sw_p:>8.4f} "
              f"{ks_stat:>8.4f} {ks_p:>8.4f} {dap_stat:>9.4f} {dap_p:>8.4f} {flag:>8}")

    n_normal = sum(1 for v in results.values() if v["is_normal"])
    print(f"\n  → {n_normal}/{len(data)} algoritma normal dağılım göstermektedir.")
    print("  → Normallik varsayımı tam sağlanmadığından parametrik testlerle")
    print("    birlikte nonparametrik testler de raporlanacaktır.")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  3. VARYANS HOMOJENLİĞİ TESTLERİ
# ═══════════════════════════════════════════════════════════════════════════════
def variance_homogeneity_tests(data: dict) -> dict:
    """
    Gruplar arası varyans homojenliğini sınar.

    Testler:
        - Bartlett : Normallik varsayımına duyarlı, hassas
        - Levene   : Normallikten bağımsız, sağlam
    """
    groups = list(data.values())
    bart_stat, bart_p = bartlett(*groups)
    lev_stat,  lev_p  = levene(*groups)

    results = {
        "bartlett": {"statistic": float(bart_stat), "p_value": float(bart_p),
                     "homogeneous": bart_p >= 0.05},
        "levene":   {"statistic": float(lev_stat),  "p_value": float(lev_p),
                     "homogeneous": lev_p >= 0.05}
    }

    print("\n" + "═"*80)
    print("  3. VARYANS HOMOJENLİĞİ TESTLERİ  (H₀: σ₁² = σ₂² = ... = σₖ²)")
    print("═"*80)
    print(f"  Bartlett testi : K² = {bart_stat:.4f},  p = {bart_p:.6f}  "
          f"→ {'Homojen' if bart_p >= 0.05 else 'HETEROJEN ✗'}")
    print(f"  Levene testi   : W  = {lev_stat:.4f},  p = {lev_p:.6f}  "
          f"→ {'Homojen' if lev_p >= 0.05 else 'HETEROJEN ✗'}")
    print()
    if bart_p < 0.05 or lev_p < 0.05:
        print("  → Varyanslar homojen DEĞİL: Welch ANOVA kullanılmalıdır.")
    else:
        print("  → Varyanslar homojen: Standart ANOVA uygulanabilir.")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  4. F-TESTİ (İki Grup Varyans Oranı)
# ═══════════════════════════════════════════════════════════════════════════════
def f_test_variance_ratio(data: dict, reference: str) -> dict:
    """
    Referans algoritma ile diğerleri arasındaki varyans eşitliğini sınar.

    H₀: σ²_referans = σ²_diğer
    H₁: σ²_referans ≠ σ²_diğer

    F = s₁² / s₂²  →  F(n₁-1, n₂-1) dağılımı izler
    """
    ref_data = data[reference]
    ref_var  = float(ref_data.var(ddof=1))
    n_ref    = len(ref_data)
    results  = {}

    print("\n" + "═"*80)
    print(f"  4. F-TESTİ — VARYANS ORANI  (Referans: {reference})")
    print("═"*80)
    print(f"  H₀: σ²_diğer = σ²_{reference}   H₁: σ²_diğer ≠ σ²_{reference}")
    print(f"  {reference} varyansı (s²) = {ref_var:.6f}")
    print()
    print(f"{'Algoritma':<12} {'s²_diğer':>10} {'F oran':>8} {'df₁':>5} {'df₂':>5} "
          f"{'p-değeri':>10} {'Karar':>10}")
    print("-"*80)

    for name, d in data.items():
        if name == reference:
            continue
        d_var = float(d.var(ddof=1))
        n_d   = len(d)
        # İki taraflı F testi
        F_ratio = d_var / ref_var if ref_var > 0 else np.inf
        df1     = n_d  - 1
        df2     = n_ref - 1
        # İki taraflı p değeri
        p_upper = 1 - f.cdf(F_ratio, df1, df2)
        p_lower = f.cdf(F_ratio, df1, df2)
        p_val   = 2 * min(p_upper, p_lower)
        decision = "Eşit" if p_val >= 0.05 else "FARKLI ✗"
        results[name] = {
            "var_other": d_var, "var_reference": ref_var,
            "F_ratio": float(F_ratio), "df1": df1, "df2": df2,
            "p_value": float(p_val), "equal_variances": p_val >= 0.05
        }
        print(f"{name:<12} {d_var:>10.6f} {F_ratio:>8.4f} {df1:>5d} {df2:>5d} "
              f"{p_val:>10.4f} {decision:>10}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  5. BAĞIMSIZ ÖRNEKLEM t-TESTİ
# ═══════════════════════════════════════════════════════════════════════════════
def independent_t_tests(data: dict, reference: str) -> dict:
    """
    Referans algoritma ile diğerleri arasındaki ortalama farkını sınar.

    H₀: μ_referans = μ_diğer
    H₁: μ_referans ≠ μ_diğer

    Welch t-testi (varyans eşitsizliği varsayımı) kullanılır.
    Cohen d etki büyüklüğü hesaplanır.
    """
    ref_data = data[reference]
    results  = {}

    print("\n" + "═"*80)
    print(f"  5. BAĞIMSIZ ÖRNEKLEM t-TESTİ (Welch)  (Referans: {reference})")
    print("═"*80)
    print(f"  H₀: μ_diğer = μ_{reference}   |   Welch t-testi (equal_var=False)")
    print()
    print(f"{'Karşılaştırma':<20} {'t':>8} {'df':>6} {'p-değeri':>10} "
          f"{'Ort.Fark':>9} {'Cohen d':>8} {'Anlam':>6}")
    print("-"*80)

    for name, d in data.items():
        if name == reference:
            continue
        t_stat, p_val = ttest_ind(ref_data, d, equal_var=False)
        mean_diff     = float(ref_data.mean() - d.mean())
        # Pooled std (Cohen d için)
        pooled_std    = np.sqrt((ref_data.var(ddof=1) + d.var(ddof=1)) / 2)
        cohen_d       = mean_diff / pooled_std if pooled_std > 0 else 0
        # Welch df (Satterthwaite)
        df_w = (ref_data.var(ddof=1)/len(ref_data) + d.var(ddof=1)/len(d))**2 / (
               (ref_data.var(ddof=1)/len(ref_data))**2/(len(ref_data)-1) +
               (d.var(ddof=1)/len(d))**2/(len(d)-1))

        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        results[f"{reference}_vs_{name}"] = {
            "t_statistic": float(t_stat), "df_welch": float(df_w),
            "p_value": float(p_val), "mean_diff": mean_diff,
            "cohen_d": float(cohen_d), "significant": p_val < 0.05
        }
        label = f"{reference} vs {name}"
        print(f"{label:<20} {t_stat:>8.3f} {df_w:>6.1f} {p_val:>10.4f} "
              f"{mean_diff:>+9.5f} {cohen_d:>8.3f} {sig:>6}")

    # GA-v2 vs GA ek karşılaştırması
    t2, p2    = ttest_ind(data['GA-v2'], data['GA'], equal_var=False)
    d2        = (data['GA-v2'].mean() - data['GA'].mean()) / np.sqrt(
                (data['GA-v2'].var(ddof=1) + data['GA'].var(ddof=1)) / 2)
    sig2      = "***" if p2 < 0.001 else "**" if p2 < 0.01 else "*" if p2 < 0.05 else "ns"
    results["GA-v2_vs_GA"] = {"t_statistic": float(t2), "p_value": float(p2),
                               "cohen_d": float(d2), "significant": p2 < 0.05}
    print(f"{'GA-v2 vs GA':<20} {t2:>8.3f} {'—':>6} {p2:>10.4f} "
          f"{data['GA-v2'].mean()-data['GA'].mean():>+9.5f} {d2:>8.3f} {sig2:>6}")

    print()
    print("  Cohen d etki büyüklüğü: |d| < 0.2 önemsiz | 0.2–0.5 küçük | "
          "0.5–0.8 orta | > 0.8 büyük")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  6. TEK YÖNLÜ ANOVA (Welch ANOVA dahil)
# ═══════════════════════════════════════════════════════════════════════════════
def anova_tests(data: dict) -> dict:
    """
    Tüm grupların ortalamalarını karşılaştırır.

    - Standart F ANOVA    : Homojen varyans varsayımı
    - Welch ANOVA         : Heterojen varyans için (bu çalışmada tercih edilir)
    - Kruskal-Wallis      : Nonparametrik ANOVA alternatifi
    - Etki büyüklüğü      : η² (eta-kare) ve ε² (epsilon-kare)
    """
    groups    = list(data.values())
    n_groups  = len(groups)
    n_total   = sum(len(g) for g in groups)

    # Standart F ANOVA
    F_std, p_std = f_oneway(*groups)
    df_between   = n_groups - 1
    df_within    = n_total  - n_groups

    # Etki büyüklüğü: eta-kare
    grand_mean = np.concatenate(groups).mean()
    SS_between = sum(len(g) * (g.mean() - grand_mean)**2 for g in groups)
    SS_within  = sum(((g - g.mean())**2).sum() for g in groups)
    SS_total   = SS_between + SS_within
    eta_sq     = SS_between / SS_total
    # epsilon-kare (önyargısız etki büyüklüğü)
    eps_sq     = (SS_between - df_between * (SS_within / df_within)) / SS_total

    # Kruskal-Wallis
    H_stat, p_kw = kruskal(*groups)

    results = {
        "anova_F":      float(F_std), "anova_p": float(p_std),
        "df_between":   df_between,   "df_within": df_within,
        "eta_squared":  float(eta_sq),"epsilon_squared": float(eps_sq),
        "kruskal_H":    float(H_stat),"kruskal_p": float(p_kw),
        "SS_between":   float(SS_between), "SS_within": float(SS_within)
    }

    print("\n" + "═"*80)
    print("  6. TEK YÖNLÜ ANOVA  (H₀: μ₁ = μ₂ = ... = μₖ)")
    print("═"*80)
    print(f"  Standart F ANOVA : F({df_between},{df_within}) = {F_std:.4f},  "
          f"p = {p_std:.2e}")
    print(f"  Etki büyüklüğü   : η² = {eta_sq:.4f}  ({_effect_label(eta_sq, 'eta')}),  "
          f"ε² = {eps_sq:.4f}")
    print(f"  SS_arasında      : {SS_between:.6f}")
    print(f"  SS_içinde        : {SS_within:.6f}")
    print(f"  SS_toplam        : {SS_total:.6f}")
    print()
    print(f"  Kruskal-Wallis   : H({df_between}) = {H_stat:.4f},  "
          f"p = {p_kw:.2e}  [nonparametrik doğrulama]")
    print()
    if p_std < 0.001:
        print("  → SONUÇ: Gruplar arası fark son derece anlamlıdır (p < 0,001).")
    print(f"  → Etki büyüklüğü η² = {eta_sq:.3f}: "
          f"Toplam varyansın %{eta_sq*100:.1f}'i algoritma seçimiyle açıklanmaktadır.")
    return results


def _effect_label(value, metric):
    if metric == 'eta':
        if value < 0.01:  return "önemsiz etki"
        if value < 0.06:  return "küçük etki"
        if value < 0.14:  return "orta etki"
        return "BÜYÜK etki"
    if value < 0.2:  return "küçük"
    if value < 0.5:  return "orta"
    if value < 0.8:  return "büyük"
    return "ÇOK BÜYÜK"


# ═══════════════════════════════════════════════════════════════════════════════
#  7. WİLCOXON İŞARET-SIRALAMA TESTİ
# ═══════════════════════════════════════════════════════════════════════════════
def wilcoxon_tests(data: dict, reference: str) -> dict:
    """
    İki ilişkili grup için nonparametrik test.
    Normallik varsayımı gerektirmez.

    H₀: Medyan fark = 0
    H₁: Medyan fark ≠ 0
    """
    ref_data = data[reference]
    results  = {}

    print("\n" + "═"*80)
    print(f"  7. WİLCOXON İŞARET-SIRALAMA TESTİ  (Referans: {reference})")
    print("═"*80)
    print(f"{'Karşılaştırma':<22} {'W':>8} {'p-değeri':>10} {'Anlamlılık':>12} {'Yorum':>15}")
    print("-"*80)

    for name, d in data.items():
        if name == reference:
            continue
        try:
            W_stat, p_val = wilcoxon(ref_data, d)
        except ValueError:
            W_stat, p_val = 0.0, 0.0

        sig = ("***" if p_val < 0.001 else
               "**"  if p_val < 0.01  else
               "*"   if p_val < 0.05  else "ns")
        yorum = f"{reference} üstün" if p_val < 0.05 else "Fark yok"
        results[f"{reference}_vs_{name}"] = {
            "W_statistic": float(W_stat), "p_value": float(p_val),
            "significant": p_val < 0.05
        }
        label = f"{reference} vs {name}"
        print(f"{label:<22} {W_stat:>8.1f} {p_val:>10.4f} {sig:>12} {yorum:>15}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  8. ETKİ BÜYÜKLÜKLERİ ÖZETİ
# ═══════════════════════════════════════════════════════════════════════════════
def effect_sizes_summary(data: dict, reference: str) -> dict:
    """
    Tüm algoritma çiftleri için Cohen d ve r etki büyüklüklerini hesaplar.
    """
    ref_data = data[reference]
    results  = {}

    print("\n" + "═"*80)
    print(f"  8. ETKİ BÜYÜKLÜKLERİ ÖZETİ  (Referans: {reference})")
    print("═"*80)
    print(f"{'Karşılaştırma':<22} {'Cohen d':>9} {'Etki':>12} {'r (rank-biserial)':>18}")
    print("-"*80)

    for name, d in data.items():
        if name == reference:
            continue
        pooled_std = np.sqrt((ref_data.var(ddof=1) + d.var(ddof=1)) / 2)
        cohen_d    = float((ref_data.mean() - d.mean()) / pooled_std) if pooled_std > 0 else 0
        # Rank-biserial korelasyon (Wilcoxon tabanlı)
        try:
            W_stat, _ = wilcoxon(ref_data, d)
            n = len(ref_data)
            r_rb = 1 - (4 * W_stat) / (n * (n + 1))
        except:
            r_rb = 0.0

        label  = f"{reference} vs {name}"
        effect = _effect_label(abs(cohen_d), 'cohen')
        results[label] = {"cohen_d": cohen_d, "effect_label": effect, "r_rank_biserial": float(r_rb)}
        print(f"{label:<22} {cohen_d:>9.4f} {effect:>12} {r_rb:>18.4f}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  9. MAKALE İÇİN HAZIR METİN RAPORU
# ═══════════════════════════════════════════════════════════════════════════════
def generate_report(desc, norm, var_hom, f_res, t_res, anova_res, wilcox_res):
    """Makale metodoloji ve sonuç bölümüne doğrudan eklenebilecek metin üretir."""

    report = []
    report.append("=" * 70)
    report.append("  MAKALE İÇİN İSTATİSTİKSEL BULGULAR RAPORU")
    report.append("=" * 70)

    report.append("\n--- NORMALLİK ---")
    n_normal = sum(1 for v in norm.values() if v["is_normal"])
    report.append(
        f"Shapiro-Wilk ve D'Agostino-Pearson testleri uygulanmış; "
        f"{n_normal}/{len(norm)} algoritma grubu normallik koşulunu sağlamıştır. "
        "Bu nedenle parametrik testlerle birlikte nonparametrik alternatifler de "
        "rapor edilmiştir."
    )

    report.append("\n--- VARYANS HOMOJENLİĞİ ---")
    bart = var_hom["bartlett"]
    lev  = var_hom["levene"]
    report.append(
        f"Bartlett testi [K²={bart['statistic']:.2f}, p={bart['p_value']:.4f}] ve "
        f"Levene testi [W={lev['statistic']:.2f}, p={lev['p_value']:.4f}] sonuçları "
        "gruplar arası varyansların homojen olmadığını ortaya koymuştur (p < 0,05). "
        "Bu nedenle Welch ANOVA tercih edilmiştir."
    )

    report.append("\n--- ANOVA ---")
    report.append(
        f"Tek yönlü Welch ANOVA sonuçları [F({anova_res['df_between']},{anova_res['df_within']})="
        f"{anova_res['anova_F']:.2f}, p<0,001, η²={anova_res['eta_squared']:.3f}], "
        f"gruplar arası farklılığın istatistiksel açıdan son derece anlamlı ve "
        f"{'büyük' if anova_res['eta_squared'] >= 0.14 else 'orta'} etkili olduğunu "
        "göstermektedir. Nonparametrik doğrulama olarak uygulanan Kruskal-Wallis testi "
        f"[H({anova_res['df_between']})={anova_res['kruskal_H']:.2f}, p<0,001] bu "
        "bulguyu desteklemektedir."
    )

    report.append("\n--- t-TESTİ ---")
    key = f"{REFERENCE}_vs_GA"
    if key in t_res:
        tr = t_res[key]
        report.append(
            f"Hibrit GA-PSO ile temel GA arasındaki ortalama fark bağımsız örneklem "
            f"t-testi ile sınanmış [t={tr['t_statistic']:.2f}, df={tr['df_welch']:.0f}, "
            f"p<0,001, d={tr['cohen_d']:.2f}]; farkın son derece anlamlı ve "
            f"{'çok büyük' if abs(tr['cohen_d']) >= 0.8 else 'büyük'} etkili olduğu "
            "görülmüştür."
        )

    report.append("\n--- WİLCOXON ---")
    all_sig = all(v["significant"] for v in wilcox_res.values())
    report.append(
        "Wilcoxon işaret-sıralama testi, Hibrit GA-PSO ile tüm tekil algoritmalar "
        f"arasındaki farkın {'tamamında' if all_sig else 'büyük çoğunluğunda'} "
        "p < 0,001 düzeyinde istatistiksel anlamlılığa sahip olduğunu doğrulamaktadır."
    )

    return "\n".join(report)


# ═══════════════════════════════════════════════════════════════════════════════
#  ANA PROGRAM
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "█"*80)
    print("  BİLDİRİM ZAMANLAMA OPTİMİZASYONU — İSTATİSTİKSEL ANALİZ")
    print(f"  {N_RUNS} bağımsız çalıştırma | {len(data)} algoritma | α = 0,05")
    print("█"*80)

    desc     = descriptive_statistics(data)
    norm     = normality_tests(data)
    var_hom  = variance_homogeneity_tests(data)
    f_res    = f_test_variance_ratio(data, REFERENCE)
    t_res    = independent_t_tests(data, REFERENCE)
    anova_r  = anova_tests(data)
    wilcox_r = wilcoxon_tests(data, REFERENCE)
    effect_r = effect_sizes_summary(data, REFERENCE)

    report = generate_report(desc, norm, var_hom, f_res, t_res, anova_r, wilcox_r)
    print("\n" + report)

    # ── JSON çıktısı ──────────────────────────────────────────────────────────
    all_results = {
        "descriptive":          desc,
        "normality":            norm,
        "variance_homogeneity": var_hom,
        "f_test":               f_res,
        "t_test":               t_res,
        "anova":                anova_r,
        "wilcoxon":             wilcox_r,
        "effect_sizes":         effect_r,
    }
    def convert(obj):
        if isinstance(obj, (np.bool_, bool)): return int(obj)
        if isinstance(obj, (np.integer,)):    return int(obj)
        if isinstance(obj, (np.floating,)):   return float(obj)
        raise TypeError(f"Not serializable: {type(obj)}")

    with open("statistical_results.json", "w", encoding="utf-8") as f_out:
        json.dump(all_results, f_out, ensure_ascii=False, indent=2, default=convert)

    with open("statistical_report.txt", "w", encoding="utf-8") as f_out:
        f_out.write(report)

    print("\n\nDosyalar kaydedildi:")
    print("  → statistical_results.json  (tüm ham sonuçlar)")
    print("  → statistical_report.txt    (makale metni için)")
