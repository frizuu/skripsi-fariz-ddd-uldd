# -*- coding: utf-8 -*-
"""
FASE 2 - Pemilihan klip uji video (deterministik, tanpa melihat prediksi).

Aturan:
  1. Semua subjek uji di setiap fold yang memiliki sesi A dan D serta jendela alert (KSS <= 6)
     dan drowsy (KSS >= 7). Subjek yang tidak memenuhi tidak diambil (tanpa fallback alert saja).
  2. Klip alert  : jendela KSS <= 6 di sesi A dengan KSS terendah (seri -> jendela paling awal).
     Klip drowsy : jendela KSS >= 7 di sesi D dengan KSS tertinggi (seri -> jendela paling awal).
     Bila sesi itu tidak punya jendela yang memenuhi, cari di sesi lain dengan aturan yang sama.
  3. Hanya jendela 240 s yang utuh di dalam kedua video (IR dan RGB).
  4. Klip 30 s di tengah jendela: [240(j-1) + 105, 240(j-1) + 135) detik.
  5. IR dan RGB memakai rentang waktu yang sama (kedua kamera 60 fps, frame = round(t*fps),
     tanpa offset; Labeling.py).

Masukan : 3.Hasil-Fold/folds.csv, 1.Pengecekan-Dataset/inventaris.csv,
          2.Hasil-Labeling/manifest_label.csv (path video + pemeriksaan silang KSS)
          hasil_uji_video/klip_uji.csv (baca-saja, pemeriksaan regresi 5 subjek lama)
Keluaran: hasil_uji_video_13subjek/klip_uji.csv, kelayakan_subjek.csv (19 subjek A-S),
          catatan di hasil_uji_video_13subjek/log_uji_video.txt

kelayakan_subjek.csv:
  ada_video          : ada sesi dengan video IR dan RGB (inventaris ada_IR dan ada_L3D)
  ada_sesi_A/D       : sesi itu punya video IR dan RGB serta >= 1 jendela berlabel yang utuh (aturan 3)
  ada_jendela_alert  : aturan 2 menghasilkan klip alert; ada_jendela_drowsy: idem untuk drowsy
  layak              : keempat syarat aturan 1 terpenuhi
"""
import time
import os
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent
OUT = ROOT / "hasil_uji_video_13subjek"
FOLDS = ROOT / "3.Hasil-Fold" / "folds.csv"
INVENTARIS = ROOT / "1.Pengecekan-Dataset" / "inventaris.csv"
MANIFEST = ROOT / "2.Hasil-Labeling" / "manifest_label.csv"
KLIP_LAMA = ROOT / "hasil_uji_video" / "klip_uji.csv"          # arsip 5 subjek, baca-saja
SUBJEK_ULDD = [chr(c) for c in range(ord("A"), ord("S") + 1)]   # 19 subjek A-S

INTERVAL_S = 240          # Labeling.py
N_INTERVAL = 10
TAU = 7                   # KSS >= 7 -> drowsy
DURASI_KLIP = 30
OFFSET_KLIP = (INTERVAL_S - DURASI_KLIP) / 2     # 105 s dari awal jendela

KOLOM = ["subjek", "sesi", "fold_uji", "jendela_kss", "kss", "label", "t_mulai_rgb", "t_selesai_rgb",
         "t_mulai_ir", "t_selesai_ir", "path_rgb", "path_ir"]


def log(teks):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "log_uji_video.txt", "a", encoding="utf-8") as f:
        f.write(teks + "\n")
    print(teks)


def jendela_sesi(inv, subjek, sesi):
    """Daftar (j, kss) untuk jendela yang utuh di kedua video."""
    r = inv[(inv.subjek == subjek) & (inv.sesi == sesi)]
    if r.empty or not (r.ada_IR.iloc[0] and r.ada_L3D.iloc[0]):
        return []
    r = r.iloc[0]
    durasi = min(r.IR_frame / r.IR_fps, r.L3D_frame / r.L3D_fps)
    return [(j, float(r[f"KSS{j}"])) for j in range(1, N_INTERVAL + 1)
            if pd.notna(r[f"KSS{j}"]) and j * INTERVAL_S <= durasi]


def pilih_jendela(inv, subjek, label):
    """Kembalikan (sesi, j, kss) sesuai aturan 2, atau None."""
    utama, cadangan = ("A", "D") if label == 0 else ("D", "A")
    for sesi in (utama, cadangan):
        cocok = [(j, k) for j, k in jendela_sesi(inv, subjek, sesi) if (k >= TAU) == bool(label)]
        if cocok:
            kunci = (lambda x: (x[1], x[0])) if label == 0 else (lambda x: (-x[1], x[0]))
            j, k = min(cocok, key=kunci)
            return sesi, j, k
    return None


def main():
    folds = pd.read_csv(FOLDS)
    inv = pd.read_csv(INVENTARIS)
    man = pd.read_csv(MANIFEST)
    path = man.groupby(["subjek", "sesi"])[["path_rgb", "path_ir"]].first()

    log(f"\n{'=' * 70}\nFASE 2 - pemilihan klip ({time.strftime('%Y-%m-%d %H:%M:%S')})\n"
        + __doc__.split("Masukan")[0].split("Aturan:")[1].rstrip())

    fold_uji = folds.set_index("subjek").fold_uji
    kelayakan = []
    for s in SUBJEK_ULDD:
        r = inv[inv.subjek == s]
        ada_video = bool((r.ada_IR & r.ada_L3D).any())
        sesi_a, sesi_d = (bool(jendela_sesi(inv, s, x)) for x in ("A", "D"))
        alert, drowsy = (pilih_jendela(inv, s, lb) is not None for lb in (0, 1))
        alasan = [] if ada_video else ["tidak ada video"]
        if ada_video:
            alasan += [teks for ok, teks in ((sesi_a, "tidak ada sesi A"), (sesi_d, "tidak ada sesi D"),
                                             (alert, "tidak ada jendela alert"),
                                             (drowsy, "tidak ada jendela drowsy")) if not ok]
        kelayakan.append(dict(subjek=s, fold_uji=int(fold_uji[s]) if s in fold_uji.index else pd.NA,
                              ada_video=ada_video, ada_sesi_A=sesi_a, ada_sesi_D=sesi_d,
                              ada_jendela_alert=alert, ada_jendela_drowsy=drowsy,
                              layak=sesi_a and sesi_d and alert and drowsy, alasan_tidak_layak="; ".join(alasan)))
    kel = pd.DataFrame(kelayakan)
    kel.to_csv(OUT / "kelayakan_subjek.csv", index=False)
    log("kelayakan_subjek.csv (19 subjek A-S):")
    log("  layak      : " + ", ".join(kel[kel.layak].subjek))
    for _, r in kel[~kel.layak].iterrows():
        log(f"  tidak layak: {r.subjek} ({r.alasan_tidak_layak})")
    layak = set(kel[kel.layak].subjek)

    baris = []
    for fold in sorted(folds.fold_uji.unique()):
        kandidat = sorted(folds[folds.fold_uji == fold].subjek)
        dipilih = [s for s in kandidat if s in layak]
        log(f"Fold {fold}: kandidat {kandidat} -> dipilih {dipilih}")
        for s, lb in ((s, lb) for s in dipilih for lb in (0, 1)):
            sesi, j, kss = pilih_jendela(inv, s, lb)
            if sesi != ("A" if lb == 0 else "D"):
                log(f"  {s}: jendela {'alert' if lb == 0 else 'drowsy'} diambil dari sesi cadangan {sesi} (aturan 2)")
            m = man[(man.subjek == s) & (man.sesi == sesi) & (man.interval_j == j)]
            if not (m.kss == kss).all():                 # pemeriksaan silang inventaris vs manifest
                raise RuntimeError(f"KSS {s}_{sesi} jendela {j} tidak konsisten dengan manifest_label")
            t0 = (j - 1) * INTERVAL_S + OFFSET_KLIP
            baris.append(dict(subjek=s, sesi=sesi, fold_uji=int(fold), jendela_kss=j, kss=kss,
                              label=int(kss >= TAU), t_mulai_rgb=t0, t_selesai_rgb=t0 + DURASI_KLIP,
                              t_mulai_ir=t0, t_selesai_ir=t0 + DURASI_KLIP,
                              path_rgb=path.loc[(s, sesi), "path_rgb"],
                              path_ir=path.loc[(s, sesi), "path_ir"]))
            log(f"  {'alert ' if lb == 0 else 'drowsy'}: {s}_{sesi} jendela {j} KSS {kss:g} "
                f"t=[{t0:.0f}, {t0 + DURASI_KLIP:.0f}) s")

    df = pd.DataFrame(baris, columns=KOLOM)
    df.to_csv(OUT / "klip_uji.csv", index=False)
    log(f"klip_uji.csv: {len(df)} klip dari {df.subjek.nunique()} subjek")

    # regresi: klip subjek lama harus identik dengan arsip 5 subjek
    lama = pd.read_csv(KLIP_LAMA)
    baru = pd.read_csv(OUT / "klip_uji.csv")
    baru = baru[baru.subjek.isin(lama.subjek)].reset_index(drop=True)
    kunci = ["subjek", "sesi"]
    sama = (len(baru) == len(lama)) and baru.sort_values(kunci).reset_index(drop=True).equals(
        lama.sort_values(kunci).reset_index(drop=True))
    log(f"Regresi vs hasil_uji_video/klip_uji.csv ({len(lama)} baris, subjek {sorted(lama.subjek.unique())}, "
        f"semua kolom): {'IDENTIK' if sama else 'BERBEDA'}")
    if not sama:
        raise SystemExit("Regresi Fase 2 gagal: klip subjek lama berbeda dengan arsip")


if __name__ == "__main__":
    main()
