"""Uji statistik RM3 bagian nonparametrik berpasangan (subbab 3.11.3-3.11.5).

H3d  : uji Friedman 18 konfigurasi (df = 17) + koefisien konkordansi Kendall W.
Lanjut: Wilcoxon peringkat bertanda j* terhadap 17 konfigurasi lain + koreksi Holm (m = 17).
RM3  : kelompok setara K, peringkat gabungan (urut latensi CPU total), optimal Pareto.
       Skor gabungan S (Pers. 3.33-3.34) dan peringkat Tabel 6.28 dihitung oleh
       04_analisis/peringkat_gabungan/peringkat_gabungan.py (berkas baru di repo).
Gambar: diagram kotak MCC per subjek (RM1) dan diagram Pareto (RM3).

Hanya membaca dua CSV ringkasan; tidak mengubah berkas apa pun di proyek.
Semua keluaran ditulis ke folder `keluaran/` di samping skrip ini.

Pemakaian (dari folder skrip ini):
    python statistik_friedman.py      (atur ULDD_ROOT bila data tidak berada di path bawaan)
"""
import argparse
import json
import platform
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DIR = Path(__file__).resolve().parent
UL_DD = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula DIR.parents[2]
SKRIPSI = UL_DD.parents[1]
MASUKAN_MCC = SKRIPSI / "Dokumen" / "data_bab4" / "mcc_matriks_subjek.csv"
MASUKAN_KOMPLEKS = UL_DD / "Train_Model" / "analisis" / "kompleksitas_klasifikasi" / "kompleksitas_konfigurasi.csv"

ALPHA = 0.05
KODE = [f"K{i:02d}" for i in range(1, 19)]
KONDISI = ["IR", "RGB tanpa pengolahan", "RGB + CLAHE", "RGB + Zero-DCE++", "RGB + SCI", "RGB + RUAS"]
ARSITEKTUR = ["MobileNetV4-Conv-S", "FastViT-T8", "EfficientViT-M0"]
# Kategorikal slot 1-3 palet acuan dataviz (lolos validator CVD pada latar putih).
WARNA_ARS = {"MobileNetV4-Conv-S": "#2a78d6", "FastViT-T8": "#eb6834", "EfficientViT-M0": "#1baf7a"}
TINTA = "#2b2b2b"
TINTA_REDUP = "#6b6b6b"
GARIS_KISI = "#e4e3df"


def kondisi_dari(kode):
    return KONDISI[(int(kode[1:]) - 1) // 3]


def arsitektur_dari(kode):
    return ARSITEKTUR[(int(kode[1:]) - 1) % 3]


def holm(p):
    """Koreksi Holm sesuai Persamaan 3.30 (sama dengan p.adjust(method='holm') di R)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    urut = np.argsort(p, kind="stable")
    hasil = np.empty(m)
    berjalan = 0.0
    for posisi, i in enumerate(urut):
        berjalan = max(berjalan, min(1.0, (m - posisi) * p[i]))
        hasil[i] = berjalan
    return hasil


def koma(x, d=3):
    """Format angka untuk naskah: koma desimal, tanda minus tipografis."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:.{d}f}".replace(".", ",")
    return s.replace("-", "−")


def koma_p(p):
    return "< 0,001" if p < 0.001 else koma(p, 3)


def muat_mcc(path):
    df = pd.read_csv(path).set_index("subjek")
    hilang = [k for k in KODE if k not in df.columns]
    if hilang:
        sys.exit(f"Kolom tidak ada di {path}: {hilang}")
    df = df[KODE]
    if df.isna().any().any():
        sys.exit("MCC per subjek mengandung NaN; periksa kriteria tambahan subbab 3.3.2.")
    return df


def friedman(X):
    """Persamaan 3.25-3.27. Peringkat 1 = MCC tertinggi; nilai kembar memakai peringkat rata-rata."""
    n, k = X.shape
    r = stats.rankdata(-X, axis=1, method="average")
    rerata = r.mean(axis=0)
    chi2_pers = 12 * n / (k * (k + 1)) * np.sum(rerata ** 2) - 3 * n * (k + 1)  # Pers. 3.26
    chi2_scipy, p_scipy = stats.friedmanchisquare(*X.T)  # dengan koreksi nilai kembar
    n_kembar = int(sum(len(baris) - len(np.unique(baris)) for baris in X))
    return {
        "n": n,
        "k": k,
        "df": k - 1,
        "chi2": float(chi2_scipy),
        "p": float(p_scipy),
        "chi2_pers_3_18_tanpa_koreksi_kembar": float(chi2_pers),
        "p_pers_3_18": float(stats.chi2.sf(chi2_pers, k - 1)),
        "W_kendall": float(chi2_scipy / (n * (k - 1))),  # Pers. 3.27
        "jumlah_nilai_kembar_dalam_subjek": n_kembar,
    }, rerata


def wilcoxon_berpasangan(a, b):
    """Persamaan 3.28-3.29. Selisih nol dikeluarkan; eksak bila tanpa kembar, normal bila ada kembar."""
    d = a - b
    nz = d[d != 0]
    n_eff = len(nz)
    hasil = {"median_selisih": float(np.median(d)), "n_efektif": n_eff}
    if n_eff == 0:
        hasil.update(T_plus=0.0, T_minus=0.0, T=0.0, r_rb=np.nan, p=1.0, metode="semua selisih nol")
        return hasil
    rk = stats.rankdata(np.abs(nz))
    t_plus, t_minus = float(rk[nz > 0].sum()), float(rk[nz < 0].sum())
    ada_kembar = len(np.unique(np.abs(nz))) < n_eff
    metode = "approx" if ada_kembar else "exact"
    uji = stats.wilcoxon(nz, alternative="two-sided", method=metode)
    hasil.update(
        T_plus=t_plus,
        T_minus=t_minus,
        T=min(t_plus, t_minus),
        r_rb=(t_plus - t_minus) / (t_plus + t_minus),
        p=float(uji.pvalue),
        metode="normal (ada kembar)" if ada_kembar else "eksak",
    )
    return hasil


def optimal_pareto(med, lat):
    """Pers. 3.35: j optimal bila tidak ada i dengan M_i >= M_j dan T_i <= T_j, salah satunya tegas."""
    hasil = []
    for j in range(len(med)):
        didominasi = any(
            (med[i] >= med[j]) and (lat[i] <= lat[j]) and ((med[i] > med[j]) or (lat[i] < lat[j]))
            for i in range(len(med))
            if i != j
        )
        hasil.append(not didominasi)
    return np.array(hasil)


def gaya_sumbu(ax):
    for sisi in ("top", "right"):
        ax.spines[sisi].set_visible(False)
    for sisi in ("left", "bottom"):
        ax.spines[sisi].set_color(TINTA_REDUP)
    ax.tick_params(colors=TINTA, labelsize=8)
    ax.yaxis.grid(True, color=GARIS_KISI, linewidth=0.8)
    ax.set_axisbelow(True)


def format_sumbu_koma(ax, sumbu="y", d=1):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: koma(v, d))
    (ax.yaxis if sumbu == "y" else ax.xaxis).set_major_formatter(fmt)


def gambar_diagram_kotak(mcc, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=300)
    lebar, jarak = 0.24, 0.27
    rng = np.random.default_rng(2026)
    for gi, kondisi in enumerate(KONDISI):
        for ai, ars in enumerate(ARSITEKTUR):
            kode = KODE[gi * 3 + ai]
            x = gi + (ai - 1) * jarak
            nilai = mcc[kode].to_numpy()
            warna = WARNA_ARS[ars]
            bp = ax.boxplot(
                nilai, positions=[x], widths=lebar, patch_artist=True, showfliers=False,
                medianprops={"color": TINTA, "linewidth": 1.4},
                whiskerprops={"color": warna, "linewidth": 1.0},
                capprops={"color": warna, "linewidth": 1.0},
                boxprops={"edgecolor": warna, "linewidth": 1.0},
            )
            bp["boxes"][0].set_facecolor(matplotlib.colors.to_rgba(warna, 0.28))
            jit = rng.uniform(-lebar * 0.3, lebar * 0.3, size=len(nilai))
            ax.scatter(x + jit, nilai, s=6, color=TINTA, alpha=0.55, linewidths=0, zorder=3)
    ax.axhline(0, color=TINTA_REDUP, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    ax.set_xticks(range(len(KONDISI)))
    ax.set_xticklabels([k.replace("RGB tanpa pengolahan", "RGB tanpa\npengolahan") for k in KONDISI], fontsize=8)
    ax.set_xlim(-0.6, len(KONDISI) - 0.4)
    ax.set_ylabel("MCC per subjek", fontsize=9, color=TINTA)
    gaya_sumbu(ax)
    format_sumbu_koma(ax, "y", 1)
    pegangan = [matplotlib.patches.Patch(facecolor=matplotlib.colors.to_rgba(c, 0.28), edgecolor=c, label=a)
                for a, c in WARNA_ARS.items()]
    ax.legend(handles=pegangan, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def gambar_pareto(tab, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)
    for ars, warna in WARNA_ARS.items():
        b = tab[tab["arsitektur"] == ars]
        ax.scatter(b["latensi_cpu_total_ms"], b["median_mcc"], s=36, color=warna, label=ars,
                   edgecolors="white", linewidths=1.0, zorder=3)
    front = tab[tab["optimal_pareto"]].sort_values("latensi_cpu_total_ms")
    ax.step(front["latensi_cpu_total_ms"], front["median_mcc"], where="post",
            color=TINTA_REDUP, linewidth=1.0, linestyle=(0, (4, 2)), zorder=2, label="Batas Pareto")
    ax.scatter(front["latensi_cpu_total_ms"], front["median_mcc"], s=110, facecolors="none",
               edgecolors=TINTA, linewidths=1.0, zorder=4)
    # Titik K05, K06, K08, K09 berdekatan (latensi 17-19 ms); labelnya digeser agar tidak bertumpuk.
    geser = {"K05": (-5, 3, "right"), "K06": (5, -10, "left"), "K08": (7, -4, "left"), "K09": (5, 4, "left")}
    for _, r in tab.iterrows():
        dx, dy, ha = geser.get(r["kode"], (5, 3, "left"))
        ax.annotate(r["kode"], (r["latensi_cpu_total_ms"], r["median_mcc"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7, color=TINTA, ha=ha)
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 200])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Latensi CPU total per frame (ms, skala logaritmik)", fontsize=9, color=TINTA)
    ax.set_ylabel("Median MCC per subjek", fontsize=9, color=TINTA)
    ax.axhline(0, color=TINTA_REDUP, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    gaya_sumbu(ax)
    ax.xaxis.grid(True, color=GARIS_KISI, linewidth=0.8)
    format_sumbu_koma(ax, "y", 1)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mcc", type=Path, default=MASUKAN_MCC)
    ap.add_argument("--kompleksitas", type=Path, default=MASUKAN_KOMPLEKS)
    ap.add_argument("--keluaran", type=Path, default=DIR / "keluaran")
    arg = ap.parse_args()
    arg.keluaran.mkdir(parents=True, exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # konsol Windows cp1252 tidak memuat α, χ, R̄

    mcc = muat_mcc(arg.mcc)
    X = mcc.to_numpy(dtype=float)
    n, k = X.shape
    lat = pd.read_csv(arg.kompleksitas).set_index("kode").loc[KODE, "latensi_cpu_total_ms"].to_numpy(dtype=float)
    median = np.median(X, axis=0)

    # ---- H3d: Friedman + Kendall W (Tabel 3.24) ----
    fr, rerata = friedman(X)
    fr["keputusan"] = "Tolak H0" if fr["p"] < ALPHA else "Gagal tolak H0"
    matriks = pd.DataFrame(rerata.reshape(6, 3), index=KONDISI, columns=ARSITEKTUR)
    matriks.index.name = "kondisi_citra"
    matriks.to_csv(arg.keluaran / "tabel_3_21_rerata_peringkat_friedman.csv")

    # ---- j* (Pers. 3.31); seri rerata peringkat dipecah dengan median MCC tertinggi ----
    urut_peringkat = sorted(range(k), key=lambda j: (rerata[j], -median[j]))
    js = urut_peringkat[0]
    seri_jstar = [KODE[j] for j in range(k) if j != js and np.isclose(rerata[j], rerata[js])]

    # ---- Wilcoxon j* vs 17 + Holm (Tabel 3.25) ----
    baris = []
    for j in urut_peringkat[1:]:
        w = wilcoxon_berpasangan(X[:, js], X[:, j])
        baris.append({"kode": KODE[j], **w})
    p_holm = holm([b["p"] for b in baris])
    for b, ph in zip(baris, p_holm):
        b["p_holm"] = float(ph)
        b["beda_signifikan"] = bool(ph < ALPHA)
    wil = pd.DataFrame(baris)
    wil.insert(0, "urutan_rerata_peringkat", range(2, k + 1))
    wil.insert(2, "rerata_peringkat", [rerata[KODE.index(c)] for c in wil["kode"]])
    wil.to_csv(arg.keluaran / "tabel_3_22_wilcoxon_jstar.csv", index=False)

    # ---- Kelompok setara K dan peringkat gabungan (subbab 3.11.5, Tabel 3.28) ----
    if fr["p"] < ALPHA:
        anggota = {KODE[js]} | set(wil.loc[~wil["beda_signifikan"], "kode"])
        dasar_k = "Friedman signifikan: K = {j*} ∪ {j : p_Holm ≥ 0,05}"
    else:
        anggota = set(KODE)
        dasar_k = "Friedman tidak signifikan: seluruh 18 konfigurasi masuk K"
    tab = pd.DataFrame({
        "kode": KODE,
        "kondisi_citra": [kondisi_dari(c) for c in KODE],
        "arsitektur": [arsitektur_dari(c) for c in KODE],
        "anggota_K": [c in anggota for c in KODE],
        "rerata_peringkat_mcc": rerata,
        "median_mcc": median,
        "latensi_cpu_total_ms": lat,
    })
    tab["optimal_pareto"] = optimal_pareto(median, lat)
    # Seri rerata peringkat dipecah dengan median MCC tertinggi, sama seperti penetapan j*.
    dalam = tab[tab["anggota_K"]].sort_values(["latensi_cpu_total_ms", "rerata_peringkat_mcc", "median_mcc"],
                                              ascending=[True, True, False])
    luar = tab[~tab["anggota_K"]].sort_values(["rerata_peringkat_mcc", "median_mcc"], ascending=[True, False])
    gab = pd.concat([dalam, luar], ignore_index=True)
    gab.insert(0, "peringkat_gabungan", range(1, k + 1))
    gab.to_csv(arg.keluaran / "tabel_3_23_peringkat_gabungan.csv", index=False)

    # ---- Gambar ----
    gambar_diagram_kotak(mcc, arg.keluaran / "gambar_diagram_kotak_mcc.png")
    gambar_pareto(tab, arg.keluaran / "gambar_pareto_mcc_latensi.png")

    # ---- Ringkasan siap salin (koma desimal) ----
    fr["j_star"] = KODE[js]
    fr["seri_rerata_peringkat_dengan_j_star"] = seri_jstar
    fr["dasar_kelompok_K"] = dasar_k
    fr["anggota_K"] = [c for c in gab["kode"] if c in anggota]
    (arg.keluaran / "friedman_ringkasan.json").write_text(json.dumps(fr, indent=2, ensure_ascii=False), encoding="utf-8")

    L = []
    L.append(f"Uji Friedman dan Wilcoxon (n = {n} subjek, k = {k} konfigurasi, α = 0,05)")
    L.append("=" * 72)
    L.append(f"χ²F = {koma(fr['chi2'], 3)}; df = {fr['df']}; p = {koma_p(fr['p'])}; W Kendall = {koma(fr['W_kendall'], 3)}"
             f" -> {fr['keputusan']} (H3d)")
    L.append(f"(Pers. 3.18 tanpa koreksi kembar: χ²F = {koma(fr['chi2_pers_3_18_tanpa_koreksi_kembar'], 3)}; "
             f"nilai kembar dalam subjek = {fr['jumlah_nilai_kembar_dalam_subjek']})")
    L.append("")
    L.append("Tabel 3.21 rerata peringkat MCC (1 = terbaik)")
    L.append(f"{'Kondisi citra':<24}" + "".join(f"{a:>20}" for a in ARSITEKTUR))
    for kond in KONDISI:
        L.append(f"{kond:<24}" + "".join(f"{koma(matriks.loc[kond, a], 2):>20}" for a in ARSITEKTUR))
    L.append("")
    L.append(f"j* = {KODE[js]} ({kondisi_dari(KODE[js])} + {arsitektur_dari(KODE[js])}), "
             f"rerata peringkat {koma(rerata[js], 2)}" + (f"; SERI dengan {seri_jstar}" if seri_jstar else ""))
    L.append("")
    L.append("Tabel 3.22 Wilcoxon j* terhadap konfigurasi lain (Holm, m = 17)")
    L.append(f"{'No':>3} {'Kode':<5} {'R̄':>6} {'Med Δ':>8} {'T':>6} {'r_rb':>7} {'p':>8} {'p Holm':>8}  metode")
    L.append(f"{1:>3} {KODE[js]:<5} {koma(rerata[js], 2):>6} {'–':>8} {'–':>6} {'–':>7} {'–':>8} {'–':>8}  (acuan)")
    for _, b in wil.iterrows():
        L.append(f"{b['urutan_rerata_peringkat']:>3} {b['kode']:<5} {koma(b['rerata_peringkat'], 2):>6} "
                 f"{koma(b['median_selisih']):>8} {koma(b['T'], 1):>6} {koma(b['r_rb']):>7} "
                 f"{koma_p(b['p']):>8} {koma_p(b['p_holm']):>8}  {b['metode']}"
                 + ("  *" if b["beda_signifikan"] else ""))
    L.append("  * = berbeda signifikan dari j* setelah koreksi Holm")
    if fr["p"] >= ALPHA:
        L.append("  Catatan: Friedman tidak signifikan, sehingga menurut subbab 3.11.5 Wilcoxon hanya pelengkap.")
    L.append("")
    L.append(f"Kelompok setara K: {dasar_k}")
    L.append(f"Anggota K ({len(anggota)}): {', '.join(fr['anggota_K'])}")
    L.append("")
    L.append("Tabel 3.23 peringkat gabungan")
    L.append(f"{'#':>3} {'Kode':<5} {'Kondisi':<22} {'Arsitektur':<19} {'K':>3} {'R̄':>6} {'Med MCC':>8} {'CPU ms':>8} {'Pareto':>7}")
    for _, r in gab.iterrows():
        L.append(f"{r['peringkat_gabungan']:>3} {r['kode']:<5} {r['kondisi_citra']:<22} {r['arsitektur']:<19} "
                 f"{'ya' if r['anggota_K'] else '–':>3} {koma(r['rerata_peringkat_mcc'], 2):>6} "
                 f"{koma(r['median_mcc']):>8} {koma(r['latensi_cpu_total_ms'], 2):>8} "
                 f"{'ya' if r['optimal_pareto'] else '–':>7}")
    teks = "\n".join(L)
    (arg.keluaran / "ringkasan_friedman_wilcoxon.txt").write_text(teks + "\n", encoding="utf-8")

    (arg.keluaran / "lingkungan_python.json").write_text(json.dumps({
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        "masukan_mcc": str(arg.mcc), "masukan_kompleksitas": str(arg.kompleksitas),
    }, indent=2), encoding="utf-8")
    print(teks)
    print(f"\nKeluaran ditulis ke {arg.keluaran}")


if __name__ == "__main__":
    main()
