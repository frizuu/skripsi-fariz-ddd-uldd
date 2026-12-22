# -*- coding: utf-8 -*-
"""
FASE 5 - Agregasi per klip dan per jalur (deskriptif, tanpa uji statistik).

Prediksi klip = rata-rata prob_drowsy frame yang diprediksi >= ambang (0,5), dibandingkan label KSS klip.
Frame RGB tanpa wajah tidak ikut dirata-rata (tidak diprediksi).

Keluaran: hasil_uji_video/ringkasan_klip.csv
"""
import os
from pathlib import Path

import pandas as pd

OUT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD")) / "hasil_uji_video_13subjek"  # semula Path(__file__).resolve().parent
AMBANG = 0.5          # pelatihan_uldd.AMBANG; sama dengan ambang di semua checkpoint (Fase 1)


def main():
    df = pd.read_csv(OUT / "prediksi_per_frame.csv")
    klip = pd.read_csv(OUT / "klip_uji.csv")
    klip["klip_id"] = klip.subjek + "_" + klip.sesi + "_j" + klip.jendela_kss.astype(str)

    baris = []
    for (klip_id, jalur), g in df.groupby(["klip_id", "jalur"], sort=False):
        tanpa = int((g.status_deteksi == "wajah_tidak_terdeteksi").sum())
        p = g.dropna(subset=["prob_drowsy"])
        rerata = p.prob_drowsy.mean() if len(p) else float("nan")
        pred = int(rerata >= AMBANG) if len(p) else pd.NA
        k = klip.set_index("klip_id").loc[klip_id]
        baris.append(dict(
            klip_id=klip_id, subjek=k.subjek, sesi=k.sesi, fold_uji=int(k.fold_uji), jendela_kss=int(k.jendela_kss),
            kss=k.kss, label=int(k.label), jalur=jalur,
            n_frame=len(g), n_diprediksi=len(p), n_wajah_tidak_terdeteksi=tanpa,
            pct_wajah_tidak_terdeteksi=round(100 * tanpa / len(g), 1),
            n_ir_tanpa_crop=int((g.status_deteksi == "ir_tanpa_crop").sum()),
            n_ir_upscale=int((g.status_deteksi == "upscale").sum()),
            rerata_prob_drowsy=round(rerata, 4),
            proporsi_frame_drowsy=round(p.prediksi.mean(), 4) if len(p) else float("nan"),
            prediksi_klip=pred, benar=(pred == int(k.label)) if len(p) else pd.NA))
    r = pd.DataFrame(baris)
    r.to_csv(OUT / "ringkasan_klip.csv", index=False)

    pd.set_option("display.width", 200)
    print(r[["klip_id", "fold_uji", "kss", "label", "jalur", "n_frame", "pct_wajah_tidak_terdeteksi",
             "rerata_prob_drowsy", "proporsi_frame_drowsy", "prediksi_klip", "benar"]].to_string(index=False))
    print("\nPer jalur:")
    print(r.groupby("jalur").agg(klip=("klip_id", "size"), benar=("benar", "sum"),
                                 frame=("n_frame", "sum"), tanpa_wajah=("n_wajah_tidak_terdeteksi", "sum"),
                                 ir_tanpa_crop=("n_ir_tanpa_crop", "sum")).to_string())


if __name__ == "__main__":
    main()
