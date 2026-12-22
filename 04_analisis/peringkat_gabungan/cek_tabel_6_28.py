"""Mencocokkan keluaran peringkat_gabungan.py dengan Tabel 6.26, 6.27, dan 6.28 naskah skripsi (3 desimal).

Angka acuan di bawah DISALIN dari naskah (Laporan Skripsi, Bab 6). Urutan untuk w = 0,3 dan w = 0,7
diturunkan dari uraian di bawah Tabel 6.28:
  w = 0,7: K07 dan K02 bertukar (peringkat 3-4); K18 naik ke 6 sehingga K08 dan K06 turun satu;
           di luar K, K17 dan K10 bertukar (peringkat 17-18).
  w = 0,3: urutan anggota K sama dengan w = 0,5; di luar K, K17 naik ke 15 sehingga K12 dan K11 turun satu.

Koreksi terhadap draf naskah (22 Des 2026). Draf menormalisasi M_j yang sudah dibulatkan 3 desimal; program
memakai M_j presisi penuh (Pers. 3.9 dan 3.33). Akibatnya 11 nilai r_M dan 6 nilai S pada draf bergeser
0,001-0,002; peringkat, anggota K, r_T, Pareto, dan urutan pada ketiga bobot tidak berubah. Acuan di bawah
memakai nilai presisi penuh (nilai yang dipakai pada naskah akhir). Nilai draf lama -> nilai akhir:
  r_M: K04 0,428->0,427  K05 0,343->0,342  K06 0,294->0,295  K07 0,595->0,597  K08 0,354->0,353
       K09 0,382->0,381  K10 0,237->0,238  K11 0,471->0,473  K13 0,391->0,392  K16 0,478->0,479
       K18 0,674->0,673
  S  : K04 0,714->0,713  K07 0,793->0,794  K08 0,651->0,650  K11 0,237->0,238  K13 0,685->0,686
       K18 0,505->0,504
  Teks Bab 6: "K07 ... S = 0,793" -> 0,794; "selisih skor 0,006 terhadap K02" -> 0,007; "K04 ... rM = 0,428" -> 0,427.

Pemakaian:  python 04_analisis/peringkat_gabungan/cek_tabel_6_28.py
Kode keluar 0 bila semua cocok, 1 bila ada selisih (selisih dicetak).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import peringkat_gabungan as pg  # noqa: E402

# Nilai akhir (presisi penuh). kode: (M_j, r_M, peringkat benefit, T_j, r_T, peringkat cost, anggota K, S, Pareto, peringkat gabungan)
NASKAH = {
    "K01": (0.356, 0.846, 2, 11.51, 0.993, 2, True, 0.920, True, 2),
    "K02": (0.256, 0.616, 5, 17.04, 0.958, 5, True, 0.787, False, 4),
    "K03": (0.423, 1.000, 1, 17.54, 0.954, 7, True, 0.977, True, 1),
    "K04": (0.174, 0.427, 10, 10.44, 1.000, 1, True, 0.713, True, 5),
    "K05": (0.137, 0.342, 14, 17.24, 0.956, 6, False, 0.649, False, 13),
    "K06": (0.116, 0.295, 15, 17.68, 0.953, 8, True, 0.624, False, 7),
    "K07": (0.247, 0.597, 7, 11.77, 0.991, 3, True, 0.794, False, 3),
    "K08": (0.142, 0.353, 13, 18.57, 0.948, 9, True, 0.650, False, 6),
    "K09": (0.154, 0.381, 12, 19.01, 0.945, 10, False, 0.663, False, 12),
    "K10": (0.091, 0.238, 16, 158.69, 0.047, 16, False, 0.142, False, 18),
    "K11": (0.193, 0.473, 9, 165.49, 0.003, 17, False, 0.238, False, 16),
    "K12": (0.248, 0.598, 6, 165.93, 0.000, 18, False, 0.299, False, 15),
    "K13": (0.158, 0.392, 11, 13.61, 0.980, 4, False, 0.686, False, 11),
    "K14": (0.332, 0.791, 3, 20.41, 0.936, 11, False, 0.863, False, 10),
    "K15": (0.085, 0.223, 17, 20.85, 0.933, 12, False, 0.578, False, 14),
    "K16": (0.196, 0.479, 8, 106.52, 0.382, 13, True, 0.430, False, 9),
    "K17": (-0.012, 0.000, 18, 113.32, 0.338, 14, False, 0.169, False, 17),
    "K18": (0.281, 0.673, 4, 113.76, 0.336, 15, True, 0.504, False, 8),
}
URUT_W05 = ["K03", "K01", "K07", "K02", "K04", "K08", "K06", "K18", "K16",
            "K14", "K13", "K09", "K05", "K15", "K12", "K11", "K17", "K10"]
URUT_W07 = ["K03", "K01", "K02", "K07", "K04", "K18", "K08", "K06", "K16",
            "K14", "K13", "K09", "K05", "K15", "K12", "K11", "K10", "K17"]
URUT_W03 = ["K03", "K01", "K07", "K02", "K04", "K08", "K06", "K18", "K16",
            "K14", "K13", "K09", "K05", "K15", "K17", "K12", "K11", "K10"]


def main():
    mcc, kom, wil, fr = pg.muat_masukan(
        pg.HASIL / "deskriptif" / "mcc_matriks_subjek.csv",
        pg.HASIL / "kompleksitas_klasifikasi" / "kompleksitas_konfigurasi.csv",
        pg.HASIL / "uji_statistik" / "tabel_3_22_wilcoxon_jstar.csv",
        pg.HASIL / "uji_statistik" / "friedman_ringkasan.json")
    j_star, K, tab, kep = pg.hitung(mcc, kom, wil, fr)
    pg.cek_konsistensi(j_star, K, tab["rerata_peringkat_R"], wil, fr)

    selisih, n_cek = [], 0
    kolom = [("median_mcc_M", 3), ("r_M", 3), ("peringkat_benefit", None), ("latensi_cpu_total_T_ms", 2),
             ("r_T", 3), ("peringkat_cost", None), ("anggota_K", None), ("S", 3), ("optimal_pareto", None),
             ("peringkat_gabungan", None)]
    for kode, acuan in NASKAH.items():
        for (k, d), v in zip(kolom, acuan):
            x = tab.at[kode, k]
            n_cek += 1
            cocok = (f"{x:.{d}f}" == f"{v:.{d}f}") if d else (x == v)
            if not cocok:
                selisih.append(f"{kode} {k}: program {x!r} vs naskah {v!r}")
    for w, urut in ((0.5, URUT_W05), (0.3, URUT_W03), (0.7, URUT_W07)):
        prog = kep.sort_values(f"peringkat_w{w}").index.tolist()
        n_cek += 1
        if prog != urut:
            selisih.append(f"urutan w={w}: program {prog} vs naskah {urut}")

    print(f"j* = {j_star}; K = {sorted(K)}")
    print(f"{n_cek} pemeriksaan terhadap Tabel 6.26-6.28 dan uji kepekaan bobot")
    if selisih:
        print("SELISIH:")
        print("\n".join("  " + s for s in selisih))
        sys.exit(1)
    print("COCOK: seluruh nilai (3 desimal) dan urutan sama dengan acuan Tabel 6.26-6.28 (nilai akhir).")
    for w in pg.W_KEPEKAAN:
        print(f"  w = {w}: dua teratas {kep.sort_values(f'peringkat_w{w}').index[:2].tolist()}")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
