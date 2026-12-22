"""Peringkat gabungan kinerja klasifikasi dan kompleksitas komputasi (subbab 3.11.5, Algoritme 14).

Berkas BARU di repo. Fungsi normalisasi() dan peringkat_gabungan() pada Algoritme 14 belum ada di kode
asli (statistik_friedman.py hanya mengurutkan anggota K menurut latensi). Skrip ini melengkapinya dan
hanya MEMBACA keluaran yang sudah ada; tidak ada uji statistik yang dihitung ulang di sini.

Prosedur (naskah subbab 3.11.5, langkah 1-7):
  1. j* = argmin_j R_j                                     (Pers. 3.31), R_j = rerata peringkat MCC (Pers. 3.25)
  2. Bila Friedman signifikan: K = {j*} U {j != j*: p_Holm,j >= alpha}   (Pers. 3.32)
  3. Bila Friedman tidak signifikan: K = seluruh 18 konfigurasi
  4. M_j (median MCC per subjek) dan T_j (latensi CPU total) dinormalisasi min-max pada 18 konfigurasi
     (Pers. 3.33): benefit r = (x - min) / (max - min), cost r = (max - x) / (max - min);
     lalu S_j = w * r_M,j + (1 - w) * r_T,j                                 (Pers. 3.34), w = 0,5
  5. Anggota K di peringkat teratas, diurutkan menurut S_j menurun; seri dipecah dengan R_j (kecil dulu)
  6. Konfigurasi di luar K ditempatkan setelahnya, juga menurut S_j menurun (seri: R_j)
  7. Langkah 4-6 diulang untuk w = 0,3 dan w = 0,7 (uji kepekaan)
  Pelengkap: optimal Pareto (Pers. 3.35) pada M_j dan T_j sebelum normalisasi.

Masukan bawaan (salinan keluaran asli di folder hasil/ repo ini):
  hasil/bab6/deskriptif/mcc_matriks_subjek.csv                  MCC per subjek, 13 x 18 (deskriptif.py)
  hasil/bab6/kompleksitas_klasifikasi/kompleksitas_konfigurasi.csv   latensi_cpu_total_ms (latensi_klasifikasi.py)
  hasil/bab6/uji_statistik/tabel_3_22_wilcoxon_jstar.csv        p_Holm Wilcoxon j* vs 17 (statistik_friedman.py)
  hasil/bab6/uji_statistik/friedman_ringkasan.json              p Friedman, j*, anggota K (statistik_friedman.py)

Keluaran (folder keluaran/ di samping skrip, atau --keluaran):
  tabel_6_26_benefit.csv, tabel_6_27_cost.csv, tabel_6_28_peringkat_gabungan.csv,
  kepekaan_bobot.csv (peringkat pada w = 0,3; 0,5; 0,7), ringkasan_peringkat_gabungan.txt

Pemakaian:
  python 04_analisis/peringkat_gabungan/peringkat_gabungan.py
  python 04_analisis/peringkat_gabungan/cek_tabel_6_28.py      (mencocokkan hasil dengan Tabel 6.26-6.28 naskah)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
HASIL = REPO / "hasil" / "bab6"
ALPHA = 0.05
W_DASAR = 0.5
W_KEPEKAAN = (0.3, 0.5, 0.7)
KODE = [f"K{i:02d}" for i in range(1, 19)]


# ---------------------------------------------------------------------------- masukan
def muat_masukan(p_mcc, p_kompleks, p_wilcoxon, p_friedman):
    mcc = pd.read_csv(p_mcc).set_index("subjek")[KODE]
    if mcc.isna().any().any():
        raise SystemExit("MCC per subjek mengandung NaN.")
    kom = pd.read_csv(p_kompleks).set_index("kode").loc[KODE]
    wil = pd.read_csv(p_wilcoxon).set_index("kode")
    fr = json.loads(Path(p_friedman).read_text(encoding="utf-8"))
    return mcc, kom, wil, fr


def rerata_peringkat(mcc):
    """Pers. 3.25: peringkat dalam tiap subjek (1 = MCC tertinggi, seri = peringkat rata-rata), lalu dirata-rata."""
    return mcc.rank(axis=1, ascending=False, method="average").mean(axis=0)


def kelompok_setara(R, wil, p_friedman):
    """Pers. 3.31-3.32 (langkah 1-3)."""
    j_star = R.idxmin()
    if p_friedman < ALPHA:
        setara = wil.index[wil["p_holm"] >= ALPHA].tolist()
        K = [j_star] + [j for j in setara if j != j_star]
    else:
        K = list(KODE)
    return j_star, set(K)


# ---------------------------------------------------------------------------- Algoritme 14
def normalisasi(x, jenis):
    """Pers. 3.33: normalisasi min-max pada seluruh konfigurasi; nilai 1 = terbaik, 0 = terburuk."""
    x = pd.Series(x, dtype=float)
    rentang = x.max() - x.min()
    if jenis == "benefit":
        return (x - x.min()) / rentang
    if jenis == "cost":
        return (x.max() - x) / rentang
    raise ValueError(jenis)


def skor_gabungan(r_M, r_T, w):
    """Pers. 3.34: S_j = w * r_M,j + (1 - w) * r_T,j."""
    return w * r_M + (1 - w) * r_T


def peringkat_gabungan(S, R, K):
    """Langkah 5-6: anggota K lebih dulu menurut S menurun, lalu sisanya menurut S menurun.
    Seri S dipecah dengan rerata peringkat MCC R (lebih kecil = lebih baik)."""
    df = pd.DataFrame({"S": S, "R": R})
    df["di_K"] = df.index.isin(list(K))
    urut = df.sort_values(["di_K", "S", "R"], ascending=[False, False, True])
    return pd.Series(np.arange(1, len(urut) + 1), index=urut.index).reindex(S.index)


def optimal_pareto(M, T):
    """Pers. 3.35: j optimal bila tidak ada i dengan M_i >= M_j dan T_i <= T_j, salah satunya tegas."""
    hasil = {}
    for j in M.index:
        lain = M.index != j
        dominan = (M[lain] >= M[j]) & (T[lain] <= T[j]) & ((M[lain] > M[j]) | (T[lain] < T[j]))
        hasil[j] = not dominan.any()
    return pd.Series(hasil)


def peringkat_kriteria(r):
    """Peringkat benefit/cost (Tabel 6.26-6.27): 1 = nilai ternormalisasi tertinggi."""
    return r.rank(ascending=False, method="min").astype(int)


# ---------------------------------------------------------------------------- utama
def hitung(mcc, kom, wil, fr):
    R = rerata_peringkat(mcc)
    j_star, K = kelompok_setara(R, wil, fr["p"])
    M = mcc.median(axis=0)                       # Pers. 3.9
    T = kom["latensi_cpu_total_ms"].astype(float)
    r_M, r_T = normalisasi(M, "benefit"), normalisasi(T, "cost")
    tab = pd.DataFrame({"kondisi": kom["kondisi"], "arsitektur": kom["arsitektur"],
                        "rerata_peringkat_R": R, "median_mcc_M": M, "latensi_cpu_total_T_ms": T,
                        "r_M": r_M, "r_T": r_T, "anggota_K": [j in K for j in KODE],
                        "optimal_pareto": optimal_pareto(M, T)})
    tab["peringkat_benefit"] = peringkat_kriteria(r_M)
    tab["peringkat_cost"] = peringkat_kriteria(r_T)
    kep = pd.DataFrame(index=KODE)
    for w in W_KEPEKAAN:
        S = skor_gabungan(r_M, r_T, w)
        kep[f"S_w{w}"] = S
        kep[f"peringkat_w{w}"] = peringkat_gabungan(S, R, K)
    tab["S"] = kep[f"S_w{W_DASAR}"]
    tab["peringkat_gabungan"] = kep[f"peringkat_w{W_DASAR}"]
    tab.index.name = "kode"
    kep.index.name = "kode"
    return j_star, K, tab, kep


def cek_konsistensi(j_star, K, R, wil, fr):
    """Memastikan j*, K, dan R sama dengan keluaran statistik_friedman.py."""
    masalah = []
    if j_star != fr["j_star"]:
        masalah.append(f"j* {j_star} != {fr['j_star']} (friedman_ringkasan.json)")
    if K != set(fr["anggota_K"]):
        masalah.append(f"K {sorted(K)} != {sorted(fr['anggota_K'])} (friedman_ringkasan.json)")
    if "rerata_peringkat" in wil.columns:
        d = (R.loc[wil.index] - wil["rerata_peringkat"]).abs().max()
        if d > 1e-9:
            masalah.append(f"rerata peringkat berbeda dengan tabel Wilcoxon (selisih maks {d:.2e})")
    if masalah:
        raise SystemExit("Tidak konsisten dengan keluaran uji statistik:\n  " + "\n  ".join(masalah))


def koma(x, d=3):
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def ringkasan(j_star, K, tab, kep):
    L = ["Peringkat gabungan (subbab 3.11.5; Pers. 3.31-3.35)", "=" * 78,
         f"j* = {j_star}; K = {{{', '.join(sorted(K))}}} ({len(K)} konfigurasi); w dasar = {koma(W_DASAR, 1)}", "",
         f"{'Pkt':>3} {'Kode':4} {'Kondisi':22} {'Arsitektur':19} {'K':5} {'rM':>6} {'rT':>6} {'S':>6} {'Pareto':6}"]
    for kode, b in tab.sort_values("peringkat_gabungan").iterrows():
        L.append(f"{b.peringkat_gabungan:>3} {kode:4} {b.kondisi:22} {b.arsitektur:19} "
                 f"{'Ya' if b.anggota_K else 'Tidak':5} {koma(b.r_M):>6} {koma(b.r_T):>6} {koma(b.S):>6} "
                 f"{'Ya' if b.optimal_pareto else 'Tidak':6}")
    L += ["", "Uji kepekaan bobot (langkah 7): peringkat gabungan", f"{'Kode':4} " +
          " ".join(f"{'w=' + koma(w, 1):>7}" for w in W_KEPEKAAN)]
    for kode, b in kep.sort_values(f"peringkat_w{W_DASAR}").iterrows():
        L.append(f"{kode:4} " + " ".join(f"{int(b[f'peringkat_w{w}']):>7}" for w in W_KEPEKAAN))
    dua = {w: kep.sort_values(f"peringkat_w{w}").index[:2].tolist() for w in W_KEPEKAAN}
    tetap = all(v == dua[W_DASAR] for v in dua.values())
    L += ["", f"Dua teratas pada setiap w: {dua} -> {'TIDAK berubah' if tetap else 'BERUBAH'}"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mcc", type=Path, default=HASIL / "deskriptif" / "mcc_matriks_subjek.csv")
    ap.add_argument("--kompleksitas", type=Path, default=HASIL / "kompleksitas_klasifikasi" / "kompleksitas_konfigurasi.csv")
    ap.add_argument("--wilcoxon", type=Path, default=HASIL / "uji_statistik" / "tabel_3_22_wilcoxon_jstar.csv")
    ap.add_argument("--friedman", type=Path, default=HASIL / "uji_statistik" / "friedman_ringkasan.json")
    ap.add_argument("--keluaran", type=Path, default=Path(__file__).resolve().parent / "keluaran")
    a = ap.parse_args()

    mcc, kom, wil, fr = muat_masukan(a.mcc, a.kompleksitas, a.wilcoxon, a.friedman)
    j_star, K, tab, kep = hitung(mcc, kom, wil, fr)
    cek_konsistensi(j_star, K, tab["rerata_peringkat_R"], wil, fr)

    a.keluaran.mkdir(parents=True, exist_ok=True)
    tab[["kondisi", "arsitektur", "median_mcc_M", "r_M", "peringkat_benefit"]].to_csv(a.keluaran / "tabel_6_26_benefit.csv")
    tab[["kondisi", "arsitektur", "latensi_cpu_total_T_ms", "r_T", "peringkat_cost"]].to_csv(a.keluaran / "tabel_6_27_cost.csv")
    tab[["kondisi", "arsitektur", "anggota_K", "rerata_peringkat_R", "median_mcc_M", "latensi_cpu_total_T_ms",
         "r_M", "r_T", "S", "optimal_pareto", "peringkat_gabungan"]].to_csv(a.keluaran / "tabel_6_28_peringkat_gabungan.csv")
    kep.to_csv(a.keluaran / "kepekaan_bobot.csv")
    teks = ringkasan(j_star, K, tab, kep)
    (a.keluaran / "ringkasan_peringkat_gabungan.txt").write_text(teks + "\n", encoding="utf-8")
    print(teks)
    print(f"\nKeluaran ditulis ke {a.keluaran}")


if __name__ == "__main__":
    main()
