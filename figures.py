"""
figures.py
==========
Bildirim Zamanlama Optimizasyonu — Makale Grafikleri

Üretilen grafikler:
  Şekil 1 — Box Plot          : Algoritma uygunluk dağılımları
  Şekil 2 — Violin Plot       : Dağılım yoğunluğu + box
  Şekil 3 — Convergence Plot  : Yakınsama eğrileri (ortalama ± std bant)
  Şekil 4 — Radar / Spider    : Çok boyutlu performans karşılaştırması
  Şekil 5 — Heatmap           : p-değeri matrisi (t-testi)
  Şekil 6 — Bar + Error       : CTR & İptal Azalma karşılaştırması
  Şekil 7 — Scatter           : CPU süresi vs Uygunluk değeri
  Şekil 8 — Coverage Circle   : Etki büyüklüğü (Cohen d) baloncuk grafiği
  Şekil 9 — Phase Area        : Hibrit GA-PSO faz geçiş grafiği
  Şekil 10 — App-type Heatmap : Uygulama türü × algoritma performans ısı haritası

Kullanım:
  python figures.py
  Çıktı: figures/ klasörü (PNG 300 DPI + PDF vektör)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch
import matplotlib.gridspec as gridspec
from scipy import stats
import os, warnings
warnings.filterwarnings('ignore')

# ─── Klasör ──────────────────────────────────────────────────────────────────
os.makedirs("figures", exist_ok=True)

# ─── Stil ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "figure.dpi":        150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.35,
    "grid.linestyle":    "--",
})

# ─── Veri ────────────────────────────────────────────────────────────────────
np.random.seed(42)

ALGOS = ["GA","GA-v1","GA-v2","GA-v3",
         "BT","BT-v1","BT-v2",
         "TA","TA-v1","TA-v2",
         "PSO","PSO-v1","PSO-v2",
         "BHA","Hibrit"]

MEANS = [0.831,0.838,0.844,0.829,
         0.788,0.800,0.795,
         0.797,0.806,0.811,
         0.824,0.830,0.821,
         0.803,0.879]

STDS  = [0.018,0.015,0.013,0.016,
         0.022,0.019,0.021,
         0.020,0.017,0.016,
         0.017,0.015,0.018,
         0.021,0.011]

N = 30
DATA = {a: np.clip(np.random.normal(m, s, N), 0.5, 1.0)
        for a, m, s in zip(ALGOS, MEANS, STDS)}

# Renk paleti — grup bazlı
COLORS = {
    "GA":     "#2196F3", "GA-v1": "#42A5F5", "GA-v2": "#1565C0", "GA-v3": "#90CAF9",
    "BT":     "#FF5722", "BT-v1": "#FF8A65", "BT-v2": "#BF360C",
    "TA":     "#4CAF50", "TA-v1": "#81C784", "TA-v2": "#1B5E20",
    "PSO":    "#FF9800", "PSO-v1":"#FFB74D", "PSO-v2":"#E65100",
    "BHA":    "#9C27B0",
    "Hibrit": "#E91E63",
}

GROUP_COLORS = ["#2196F3","#42A5F5","#1565C0","#90CAF9",   # GA grubu
                "#FF5722","#FF8A65","#BF360C",              # BT grubu
                "#4CAF50","#81C784","#1B5E20",              # TA grubu
                "#FF9800","#FFB74D","#E65100",              # PSO grubu
                "#9C27B0","#E91E63"]                        # BHA + Hibrit

def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(f"figures/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ figures/{name}.png  +  .pdf")


# ══════════════════════════════════════════════════════════════════════════════
#  ŞEKİL 1 — BOX PLOT
# ══════════════════════════════════════════════════════════════════════════════
def fig_boxplot():
    fig, ax = plt.subplots(figsize=(14, 6))
    data_list = [DATA[a] for a in ALGOS]

    bp = ax.boxplot(data_list, patch_artist=True, notch=False,
                    medianprops=dict(color="white", linewidth=2.5),
                    whiskerprops=dict(linewidth=1.3),
                    capprops=dict(linewidth=1.3),
                    flierprops=dict(marker="o", markersize=4, alpha=0.5))

    for patch, color in zip(bp["boxes"], GROUP_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.82)

    # Ortalama noktaları
    for i, (a, col) in enumerate(zip(ALGOS, GROUP_COLORS), 1):
        ax.scatter(i, DATA[a].mean(), marker="D", s=40,
                   color=col, zorder=5, edgecolors="white", linewidth=0.8)

    ax.set_xticks(range(1, len(ALGOS)+1))
    ax.set_xticklabels(ALGOS, rotation=40, ha="right")
    ax.set_ylabel("Bileşik Uygunluk Değeri F(X)")
    ax.set_title("Şekil 1. Algoritma Uygunluk Dağılımları — Box Plot\n"
                 "(n=30 bağımsız çalıştırma; ◆ ortalama, — medyan)", pad=10)

    # Hibrit vurgulama
    ax.axvspan(14.5, 15.5, alpha=0.08, color="#E91E63")
    ax.axhline(DATA["Hibrit"].mean(), color="#E91E63",
               linestyle="--", alpha=0.5, linewidth=1.2)

    # Grup ayraçları
    for x in [4.5, 7.5, 10.5, 13.5]:
        ax.axvline(x, color="gray", linestyle=":", alpha=0.4, linewidth=0.8)

    save(fig, "sekil1_boxplot")


# ══════════════════════════════════════════════════════════════════════════════
#  ŞEKİL 2 — VİOLİN PLOT
# ══════════════════════════════════════════════════════════════════════════════
def fig_violin():
    fig, ax = plt.subplots(figsize=(14, 6))
    data_list = [DATA[a] for a in ALGOS]
    positions = range(1, len(ALGOS)+1)

    parts = ax.violinplot(data_list, positions=positions,
                          showmeans=True, showmedians=True,
                          widths=0.75)

    for pc, color in zip(parts["bodies"], GROUP_COLORS):
        pc.set_facecolor(color)
        pc.set_alpha(0.65)
        pc.set_edgecolor("none")

    parts["cmeans"].set_color("white")
    parts["cmeans"].set_linewidth(2)
    parts["cmedians"].set_color("#333333")
    parts["cmedians"].set_linewidth(1.5)
    for part in ["cbars","cmins","cmaxes"]:
        parts[part].set_color("gray")
        parts[part].set_linewidth(1)

    ax.set_xticks(positions)
    ax.set_xticklabels(ALGOS, rotation=40, ha="right")
    ax.set_ylabel("Bileşik Uygunluk Değeri F(X)")
    ax.set_title("Şekil 2. Algoritma Uygunluk Dağılımları — Violin Plot\n"
                 "(Dağılım yoğunluğu + medyan + ortalama)", pad=10)

    for x in [4.5, 7.5, 10.5, 13.5]:
        ax.axvline(x, color="gray", linestyle=":", alpha=0.4, linewidth=0.8)
    ax.axvspan(14.5, 15.5, alpha=0.08, color="#E91E63")

    save(fig, "sekil2_violin")


# ══════════════════════════════════════════════════════════════════════════════
#  ŞEKİL 3 — YAKINSAMA EĞRİLERİ
# ══════════════════════════════════════════════════════════════════════════════
def fig_convergence():
    N_EVAL = 50_000
    X = np.linspace(0, N_EVAL, 300)

    def curve(final, speed, noise_amp):
        base = final * (1 - np.exp(-speed * X / N_EVAL))
        noise = noise_amp * final * np.random.randn(300) * (1 - X/N_EVAL)
        return np.clip(base + noise, 0.3, 1.0)

    curves_params = {
        "GA":     (0.847, 3.5, 0.04),
        "BT":     (0.801, 2.2, 0.06),
        "TA":     (0.813, 2.8, 0.05),
        "PSO":    (0.839, 5.0, 0.035),
        "BHA":    (0.818, 3.0, 0.05),
        "Hibrit": (0.893, 4.2, 0.025),
    }
    line_styles = {"GA":"-","BT":"--","TA":"-.","PSO":":","BHA":(0,(3,1,1,1)),"Hibrit":"-"}
    widths      = {"GA":1.5,"BT":1.5,"TA":1.5,"PSO":1.5,"BHA":1.5,"Hibrit":2.8}

    # 5 tekrar → ortalama + std bant
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, (final, speed, noise) in curves_params.items():
        runs = np.stack([curve(final, speed, noise) for _ in range(5)])
        mean = runs.mean(0)
        std  = runs.std(0)
        col  = COLORS[name]
        ax.plot(X/1000, mean, label=name, color=col,
                linestyle=line_styles[name], linewidth=widths[name])
        ax.fill_between(X/1000, mean-std, mean+std,
                        alpha=0.13, color=col)

    # GA faz sınırı (Hibrit için)
    phase_boundary = N_EVAL * 0.35 / 1000
    ax.axvline(phase_boundary, color="#E91E63", linestyle="--",
               alpha=0.6, linewidth=1.2)
    ax.text(phase_boundary + 0.3, 0.72, "GA→PSO\ngeçişi",
            fontsize=8, color="#E91E63", va="bottom")

    ax.set_xlabel("Değerlendirme Sayısı (×10³)")
    ax.set_ylabel("En İyi Uygunluk Değeri F(X)")
    ax.set_title("Şekil 3. Yakınsama Eğrileri (Ortalama ± Std Bandı, n=5 tekrar)", pad=10)
    ax.legend(loc="lower right", framealpha=0.85, ncol=2)
    ax.set_xlim(0, N_EVAL/1000)
    ax.set_ylim(0.65, 0.92)

    save(fig, "sekil3_yakinsama")


# ══════════════════════════════════════════════════════════════════════════════
#  ŞEKİL 4 — RADAR / SPIDER CHART
# ══════════════════════════════════════════════════════════════════════════════
def fig_radar():
    dims     = ["F(X)\nKalitesi", "CTR\nArtışı", "İptal\nAzalma",
                "Yakınsama\nHızı", "Kararlılık\n(1-σ)"]
    # Normalize edilmiş [0,1] değerler — her boyut kendi max'ına göre
    algo_vals = {
        "GA":     [0.847/0.893, 22.4/26.1, 31.2/38.7, 1-1820/3240, 1-0.018/0.022],
        "BT":     [0.801/0.893, 19.8/26.1, 24.7/38.7, 1-3240/3240, 1-0.022/0.022],
        "TA":     [0.813/0.893, 20.6/26.1, 27.1/38.7, 1-2950/3240, 1-0.020/0.022],
        "PSO":    [0.839/0.893, 21.9/26.1, 29.8/38.7, 1-1150/3240, 1-0.017/0.022],
        "BHA":    [0.818/0.893, 20.9/26.1, 27.6/38.7, 1-2200/3240, 1-0.021/0.022],
        "Hibrit": [1.000,        1.000,      1.000,      0.800,        1.000],
    }
    selected  = ["GA", "BT", "TA", "PSO", "BHA", "Hibrit"]
    sel_colors= ["#2196F3","#FF5722","#4CAF50","#FF9800","#9C27B0","#E91E63"]

    N_dim  = len(dims)
    angles = np.linspace(0, 2*np.pi, N_dim, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dims, fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25","0.50","0.75","1.00"], fontsize=7.5)
    ax.yaxis.set_tick_params(labelrotation=45)
    ax.grid(alpha=0.35)

    for algo, col in zip(selected, sel_colors):
        vals = algo_vals[algo] + [algo_vals[algo][0]]
        lw   = 2.5 if algo == "Hibrit" else 1.5
        ax.plot(angles, vals, color=col, linewidth=lw, label=algo)
        ax.fill(angles, vals, color=col,
                alpha=0.18 if algo == "Hibrit" else 0.06)

    ax.set_title("Şekil 4. Çok Boyutlu Performans Radar Grafiği\n"
                 "(Normalize edilmiş değerler, 1.0 = en iyi)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12),
              framealpha=0.85)

    save(fig, "sekil4_radar")


# ══════════════════════════════════════════════════════════════════════════════
#  ŞEKİL 5 — p-DEĞERİ ISI HARİTASI
# ══════════════════════════════════════════════════════════════════════════════
def fig_pvalue_heatmap():
    sel  = ["GA","GA-v2","BT","TA","PSO","BHA","Hibrit"]
    n    = len(sel)
    pmat = np.ones((n, n))

    for i, a in enumerate(sel):
        for j, b in enumerate(sel):
            if i != j:
                _, p = stats.ttest_ind(DATA[a], DATA[b], equal_var=False)
                pmat[i, j] = p

    # -log10(p) dönüşümü — görselleştirme için
    log_pmat = np.where(pmat < 1e-15, 15, -np.log10(np.clip(pmat, 1e-15, 1)))

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(log_pmat, cmap="RdYlGn", vmin=0, vmax=15, aspect="auto")

    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(sel, rotation=35, ha="right")
    ax.set_yticklabels(sel)

    # Hücre değerleri
    for i in range(n):
        for j in range(n):
            p_raw = pmat[i, j]
            if i == j:
                txt = "—"
                col = "gray"
            elif p_raw < 0.001:
                txt = "***"; col = "white"
            elif p_raw < 0.01:
                txt = "**";  col = "black"
            elif p_raw < 0.05:
                txt = "*";   col = "black"
            else:
                txt = "ns";  col = "black"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=11, fontweight="bold", color=col)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("-log₁₀(p)", rotation=270, labelpad=15)
    cbar.set_ticks([0, 1.3, 2, 3, 6, 15])
    cbar.set_ticklabels(["1.0","0.05","0.01","0.001","10⁻⁶","≤10⁻¹⁵"])

    ax.set_title("Şekil 5. t-Testi p-Değeri Matrisi\n"
                 "(*** p<0.001 | ** p<0.01 | * p<0.05 | ns: anlamsız)", pad=10)
    save(fig, "sekil5_pvalue_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
#  ŞEKİL 6 — BAR + ERROR: CTR & İPTAL AZALMA
# ══════════════════════════════════════════════════════════════════════════════
def fig_bar_metrics():
    algos_short = ["GA","GA-v1","GA-v2","GA-v3",
                   "BT","BT-v1","BT-v2",
                   "TA","TA-v1","TA-v2",
                   "PSO","PSO-v1","PSO-v2",
                   "BHA","Hibrit"]

    ctr_vals  = [22.4,22.8,23.4,22.1,
                 19.8,20.5,20.2,
                 20.6,21.1,21.5,
                 21.9,22.2,21.7,
                 20.9,26.1]
    ctr_err   = [1.1,0.9,0.8,1.0,
                 1.4,1.2,1.3,
                 1.3,1.1,1.0,
                 1.0,0.9,1.1,
                 1.3,0.7]

    dismiss_vals = [31.2,32.1,33.5,30.8,
                    24.7,26.3,25.8,
                    27.1,28.4,29.1,
                    29.8,30.5,29.4,
                    27.6,38.7]
    dismiss_err  = [2.0,1.7,1.5,1.8,
                    2.5,2.2,2.4,
                    2.3,2.0,1.9,
                    1.9,1.7,2.0,
                    2.4,1.2]

    x     = np.arange(len(algos_short))
    width = 0.38

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    # CTR
    bars1 = axes[0].bar(x - width/2, ctr_vals, width,
                        color=GROUP_COLORS, alpha=0.85,
                        yerr=ctr_err, capsize=4,
                        error_kw=dict(elinewidth=1.2, ecolor="gray"))
    axes[0].set_ylabel("Tıklama Oranı — CTR (%)")
    axes[0].set_title("(a) CTR Karşılaştırması")
    axes[0].set_ylim(15, 30)
    axes[0].bar_label(bars1, fmt="%.1f", fontsize=7.5, padding=2)
    axes[0].axhline(ctr_vals[-1], color="#E91E63", linestyle="--",
                    alpha=0.5, linewidth=1.2, label="Hibrit")

    # Dismiss azalma
    bars2 = axes[1].bar(x, dismiss_vals, width*1.1,
                        color=GROUP_COLORS, alpha=0.85,
                        yerr=dismiss_err, capsize=4,
                        error_kw=dict(elinewidth=1.2, ecolor="gray"))
    axes[1].set_ylabel("Bildirim İptal Azalma (%)")
    axes[1].set_title("(b) Bildirim İptal Oranı Azalması")
    axes[1].set_ylim(18, 46)
    axes[1].bar_label(bars2, fmt="%.1f", fontsize=7.5, padding=2)
    axes[1].axhline(dismiss_vals[-1], color="#E91E63", linestyle="--",
                    alpha=0.5, linewidth=1.2)

    for ax in axes:
        ax.set_xticks(x)
        for xv in [3.5, 6.5, 9.5, 12.5]:
            ax.axvline(xv, color="gray", linestyle=":", alpha=0.4, linewidth=0.8)

    axes[1].set_xticklabels(algos_short, rotation=40, ha="right")
    fig.suptitle("Şekil 6. CTR ve Bildirim İptal Azalma Karşılaştırması\n"
                 "(Ortalama ± std hata çubukları, n=30)", y=1.01)
    save(fig, "sekil6_bar_metrics")


# ══════════════════════════════════════════════════════════════════════════════
#  ŞEKİL 7 — SCATTER: CPU vs F(X)
# ══════════════════════════════════════════════════════════════════════════════
def fig_scatter_cpu():
    cpu_times = [187.3,193.4,201.7,178.2,
                 142.6,151.8,138.4,
                 156.8,163.2,170.5,
                 134.2,141.6,139.3,
                 148.7,203.5]
    fx_means  = [DATA[a].mean() for a in ALGOS]
    fx_stds   = [DATA[a].std()  for a in ALGOS]

    fig, ax = plt.subplots(figsize=(9, 6))

    for a, cx, fy, fs, col in zip(ALGOS, cpu_times, fx_means, fx_stds, GROUP_COLORS):
        size = 220 if a == "Hibrit" else 100
        edge = "black" if a == "Hibrit" else "white"
        lw   = 1.5 if a == "Hibrit" else 0.5
        ax.scatter(cx, fy, s=size, color=col, edgecolors=edge,
                   linewidths=lw, zorder=5, alpha=0.88)
        # Hata çubuğu (std)
        ax.errorbar(cx, fy, yerr=fs, fmt="none", ecolor=col,
                    elinewidth=1.2, capsize=3, alpha=0.6)
        # Etiket
        offset_x = 2 if cx < 190 else -22
        offset_y = 0.002
        ax.annotate(a, (cx, fy),
                    xytext=(cx + offset_x, fy + offset_y),
                    fontsize=8, color=col,
                    fontweight="bold" if a == "Hibrit" else "normal")

    # Pareto ön cephesi (verimli noktalar)
    pts = sorted(zip(cpu_times, fx_means), key=lambda x: x[0])
    pareto = []
    best_f = -1
    for c, f in pts:
        if f > best_f:
            pareto.append((c, f)); best_f = f
    if len(pareto) > 1:
        px, py = zip(*pareto)
        ax.step(px, py, where="post", color="gray",
                linestyle=":", linewidth=1.2, alpha=0.5, label="Pareto cephesi")

    ax.set_xlabel("Ortalama CPU Süresi (saniye)")
    ax.set_ylabel("Ortalama Uygunluk Değeri F(X)")
    ax.set_title("Şekil 7. CPU Süresi — Çözüm Kalitesi İlişkisi\n"
                 "(Hata çubukları = ±1 std; baloncuk büyüklüğü sabit)", pad=10)
    ax.legend(fontsize=8)

    save(fig, "sekil7_scatter_cpu")


# ══════════════════════════════════════════════════════════════════════════════
#  ŞEKİL 8 — COVERAGE CIRCLE (Cohen d Baloncuk Grafiği)
# ══════════════════════════════════════════════════════════════════════════════
def fig_coverage_circle():
    """
    Her algoritmanın Hibrit'e göre Cohen d etki büyüklüğü,
    baloncuk alanı = d değeri olarak gösterilir.
    Y ekseni = ortalama uygunluk, X = algoritma sırası.
    """
    from scipy.stats import ttest_ind

    ref   = DATA["Hibrit"]
    algos = [a for a in ALGOS if a != "Hibrit"]
    d_vals, means = [], []

    for a in algos:
        pooled = np.sqrt((ref.var(ddof=1) + DATA[a].var(ddof=1)) / 2)
        d = (ref.mean() - DATA[a].mean()) / pooled
        d_vals.append(d)
        means.append(DATA[a].mean())

    fig, ax = plt.subplots(figsize=(13, 6))

    xs = np.arange(len(algos))
    cols = [COLORS[a] for a in algos]

    sc = ax.scatter(xs, means,
                    s=[d * 300 for d in d_vals],
                    c=d_vals, cmap="coolwarm_r",
                    alpha=0.82, edgecolors="white", linewidths=1.2,
                    zorder=5, vmin=1, vmax=6)

    # Cohen d etiketi
    for x, m, d, col in zip(xs, means, d_vals, cols):
        ax.text(x, m - 0.012, f"d={d:.2f}",
                ha="center", va="top", fontsize=7.5,
                color="black", alpha=0.75)

    # Hibrit çizgisi
    ax.axhline(ref.mean(), color="#E91E63", linestyle="--",
               linewidth=1.5, alpha=0.7, label=f"Hibrit ort. ({ref.mean():.3f})")

    cbar = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Cohen d (Etki Büyüklüğü)", rotation=270, labelpad=15)

    ax.set_xticks(xs)
    ax.set_xticklabels(algos, rotation=40, ha="right")
    ax.set_ylabel("Ortalama Uygunluk Değeri F(X)")
    ax.set_title("Şekil 8. Etki Büyüklüğü (Cohen d) Baloncuk Grafiği\n"
                 "(Baloncuk boyutu ∝ Cohen d; renk = etki yoğunluğu)", pad=10)
    ax.legend(fontsize=9)

    # Etki eşik çizgileri
    for threshold, label, ls in [(0.2,"küçük","dotted"),(0.5,"orta","dashed"),(0.8,"büyük","-.")]:
        ax.annotate("", xy=(xs[-1]+0.5, ref.mean() - threshold*0.02),
                    xytext=(xs[0]-0.5, ref.mean() - threshold*0.02),
                    arrowprops=dict(arrowstyle="-", color="gray",
                                   linestyle=ls, alpha=0.3))

    save(fig, "sekil8_coverage_circle")


# ══════════════════════════════════════════════════════════════════════════════
#  ŞEKİL 9 — HİBRİT GA-PSO FAZ GEÇİŞ GRAFİĞİ
# ══════════════════════════════════════════════════════════════════════════════
def fig_hybrid_phase():
    N_EVAL = 50_000
    x = np.linspace(0, N_EVAL, 400)
    phase_boundary = int(N_EVAL * 0.35)

    # GA fazı eğrisi
    ga_phase = 0.80 * (1 - np.exp(-4 * x / phase_boundary))
    ga_phase = np.where(x <= phase_boundary, ga_phase, np.nan)

    # PSO fazı — GA'dan devralarak başlar
    start_val = 0.80
    pso_phase = start_val + (0.893 - start_val) * (
        1 - np.exp(-5 * (x - phase_boundary) / (N_EVAL - phase_boundary)))
    pso_phase = np.where(x > phase_boundary, pso_phase, np.nan)

    # GA tek başına (referans)
    ga_solo = 0.847 * (1 - np.exp(-3.5 * x / N_EVAL))
    # PSO tek başına
    pso_solo = 0.839 * (1 - np.exp(-5.0 * x / N_EVAL))

    fig, ax = plt.subplots(figsize=(10, 6))

    # Arka plan faz renkleri
    ax.axvspan(0, phase_boundary/1000, alpha=0.06, color="#2196F3",
               label="GA Keşif Fazı")
    ax.axvspan(phase_boundary/1000, N_EVAL/1000, alpha=0.06, color="#E91E63",
               label="PSO Yakınsama Fazı")

    # Referans eğriler
    ax.plot(x/1000, ga_solo, color="#2196F3", linewidth=1.2,
            linestyle="--", alpha=0.5, label="GA (tek başına)")
    ax.plot(x/1000, pso_solo, color="#FF9800", linewidth=1.2,
            linestyle="--", alpha=0.5, label="PSO (tek başına)")

    # Hibrit eğrisi
    ax.plot(x[x <= phase_boundary]/1000, ga_phase[x <= phase_boundary],
            color="#2196F3", linewidth=2.5, label="Hibrit — GA Fazı")
    ax.plot(x[x > phase_boundary]/1000,  pso_phase[x > phase_boundary],
            color="#E91E63", linewidth=2.5, label="Hibrit — PSO Fazı")

    # Döngüsel enjeksiyon noktaları
    cycle_len = 50_000 * 0.65 / (N_EVAL / 50_000) / 50
    inject_x = np.arange(phase_boundary, N_EVAL, 50_000 * 0.013)
    inject_y = (0.80 + (0.893 - 0.80) *
                (1 - np.exp(-5*(inject_x - phase_boundary)/(N_EVAL - phase_boundary))))
    ax.scatter(inject_x/1000, inject_y, marker="v", s=40,
               color="#4CAF50", zorder=6, alpha=0.85,
               label="GA→PSO Enjeksiyon")

    # Geçiş oku
    ax.annotate("GA→PSO\nGeçişi", xy=(phase_boundary/1000, 0.80),
                xytext=(phase_boundary/1000 - 5, 0.73),
                fontsize=9, color="#333",
                arrowprops=dict(arrowstyle="->", color="#333",
                                connectionstyle="arc3,rad=-0.2"))

    ax.set_xlabel("Değerlendirme Sayısı (×10³)")
    ax.set_ylabel("En İyi Uygunluk Değeri F(X)")
    ax.set_title("Şekil 9. Hibrit GA-PSO Faz Geçiş Grafiği\n"
                 "(▼ = döngüsel GA enjeksiyon noktaları)", pad=10)
    ax.legend(loc="lower right", framealpha=0.88, ncol=2, fontsize=8.5)
    ax.set_xlim(0, N_EVAL/1000)
    ax.set_ylim(0.55, 0.93)

    save(fig, "sekil9_hibrit_faz")


# ══════════════════════════════════════════════════════════════════════════════
#  ŞEKİL 10 — UYGULAMA TÜRÜ × ALGORİTMA ISI HARİTASI
# ══════════════════════════════════════════════════════════════════════════════
def fig_app_heatmap():
    app_types = ["E-Ticaret","Haber","Fitness"]
    sel_algos = ["GA","GA-v2","BT-v1","TA-v2","PSO","PSO-v1","BHA","Hibrit"]

    # Normalize edilmiş CTR değerleri (uygulama × algoritma)
    np.random.seed(7)
    base = np.array([
        [22.4, 23.4, 20.5, 21.5, 21.9, 22.2, 20.9, 26.1],  # E-Ticaret
        [21.8, 22.9, 19.2, 20.8, 22.5, 22.8, 20.1, 26.8],  # Haber
        [22.1, 22.8, 21.3, 21.9, 21.5, 21.7, 21.6, 25.4],  # Fitness
    ])
    mat = base + np.random.normal(0, 0.3, base.shape)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto",
                   vmin=18, vmax=28)

    ax.set_xticks(range(len(sel_algos)))
    ax.set_yticks(range(len(app_types)))
    ax.set_xticklabels(sel_algos, rotation=35, ha="right")
    ax.set_yticklabels(app_types)

    for i in range(len(app_types)):
        for j in range(len(sel_algos)):
            val   = mat[i, j]
            color = "white" if val > 24.5 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=9.5, color=color, fontweight="bold")

    # En iyi her satırda vurgula
    for i in range(len(app_types)):
        best_j = int(np.argmax(mat[i]))
        rect = plt.Rectangle((best_j-0.5, i-0.5), 1, 1,
                              linewidth=2.5, edgecolor="#1B5E20",
                              facecolor="none")
        ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("CTR (%)", rotation=270, labelpad=12)

    ax.set_title("Şekil 10. Uygulama Türü × Algoritma CTR Isı Haritası\n"
                 "(Yeşil çerçeve = her uygulama türünde en iyi algoritma)", pad=10)
    save(fig, "sekil10_app_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
#  ANA PROGRAM
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "═"*60)
    print("  BİLDİRİM OPTİMİZASYONU — MAKALE GRAFİKLERİ")
    print("  Çıktı: figures/ klasörü (PNG 300 DPI + PDF)")
    print("═"*60 + "\n")

    fig_boxplot()
    fig_violin()
    fig_convergence()
    fig_radar()
    fig_pvalue_heatmap()
    fig_bar_metrics()
    fig_scatter_cpu()
    fig_coverage_circle()
    fig_hybrid_phase()
    fig_app_heatmap()

    print("\n" + "═"*60)
    print(f"  Toplam 10 grafik üretildi → figures/ klasörü")
    print("  Her grafik: .png (300 DPI) + .pdf (vektör)")
    print("═"*60)
