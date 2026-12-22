# -*- coding: utf-8 -*-
"""
FASE 4 - Pemeriksaan 2 (regresi): prediksi 10 klip lama (5 subjek) harus sama dengan arsip.

Baris prediksi_per_frame.csv baru untuk klip yang ada di hasil_uji_video/prediksi_per_frame.csv
(baca-saja) dicocokkan pada (klip_id, jalur, timestamp_s).
Kriteria: |selisih prob_drowsy| <= 1e-5, prediksi sama 100%, status deteksi sama 100%,
jumlah baris sama.

Keluaran: catatan di hasil_uji_video_13subjek/log_uji_video.txt; kode keluar 1 bila gagal.
"""
import sys
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD")) / "hasil_uji_video_13subjek"  # semula Path(__file__).resolve().parent
LAMA = OUT.parent / "hasil_uji_video" / "prediksi_per_frame.csv"
TOLERANSI = 1e-5
KUNCI = ["klip_id", "jalur", "timestamp_s"]


def log(teks):
    with open(OUT / "log_uji_video.txt", "a", encoding="utf-8") as f:
        f.write(teks + "\n")
    print(teks, flush=True)


def main():
    lama = pd.read_csv(LAMA)
    baru = pd.read_csv(OUT / "prediksi_per_frame.csv")
    baru = baru[baru.klip_id.isin(lama.klip_id)]
    gab = lama.merge(baru, on=KUNCI, how="outer", suffixes=("_lama", "_baru"), indicator=True)
    lengkap = (gab._merge == "both").all() and len(gab) == len(lama)
    kedua_nan = gab.prob_drowsy_lama.isna() & gab.prob_drowsy_baru.isna()
    selisih = (gab.prob_drowsy_lama - gab.prob_drowsy_baru).abs()
    prob_ok = (kedua_nan | (selisih <= TOLERANSI)).all()
    pred_sama = (gab.prediksi_lama.fillna(-1) == gab.prediksi_baru.fillna(-1))
    status_sama = gab.status_deteksi_lama == gab.status_deteksi_baru
    lulus = bool(lengkap and prob_ok and pred_sama.all() and status_sama.all())

    log(f"Pemeriksaan regresi vs hasil_uji_video/prediksi_per_frame.csv ({time.strftime('%Y-%m-%d %H:%M:%S')}):")
    log(f"  {lama.klip_id.nunique()} klip, {len(lama)} baris lama | cocok (klip_id, jalur, timestamp_s): "
        f"{int((gab._merge == 'both').sum())}/{len(lama)}")
    for jalur, g in gab[gab._merge == "both"].groupby("jalur"):
        s = selisih[g.index]
        log(f"  {jalur}: {len(g)} frame | |selisih prob| maks {np.nanmax(s):.2e}, rerata {np.nanmean(s):.2e}, "
            f"identik (selisih=0) {int((s == 0).sum())}/{len(g)} | prediksi sama {int(pred_sama[g.index].sum())}/{len(g)} "
            f"| status deteksi sama {int(status_sama[g.index].sum())}/{len(g)}")
    log(f"  Hasil: {'LULUS' if lulus else 'GAGAL'} (toleransi |selisih prob| <= {TOLERANSI:g}, prediksi sama 100%)")
    return lulus


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
