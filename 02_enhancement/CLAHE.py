# -*- coding: utf-8 -*-
"""
LANGKAH 6a - Penerapan CLAHE pada citra terdegradasi (Subbab 3.6, Tabel 3.6)

CLAHE diterapkan pada kanal L ruang warna CIELAB (clip limit 2,0; kisi ubin 8x8),
pada FRAME UTUH 440 x 370 sesuai urutan pemrosesan sistem nyata. Hasilnya dipotong
memakai koordinat wajah yang sama dengan seluruh kondisi RGB lain, lalu disimpan
sebagai potongan 224 x 224. Frame utuh hasil enhancement tidak disimpan karena
tidak dibaca oleh tahap mana pun berikutnya.

Catatan: skrip ini TIDAK mengukur latensi. Pengukuran latensi (3.10.2.2: batch 1,
50 iterasi pemanasan, R = 200, tanpa waktu baca-tulis berkas) dilakukan pada
langkah tersendiri agar tidak tercemar I/O dan pemrosesan paralel.

Pemakaian:
  python CLAHE.py            -> semua sesi (yang sudah selesai dilewati)
  python CLAHE.py A_A D_D    -> sesi tertentu saja

Masukan : UL-DD\\4.Hasil-DeteksiWajah\\manifest_wajah.csv
          UL-DD\\dataset_siap_latih\\frame_penuh\\rgb_degradasi\\<S_Sesi>\\<m>.png
Keluaran: UL-DD\\dataset_siap_latih\\crop\\rgb_clahe\\<S_Sesi>\\<m>.png
          UL-DD\\enhacement\\hasil\\laporan_clahe.txt
"""
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))
MANIFEST = ROOT / "4.Hasil-DeteksiWajah" / "manifest_wajah.csv"
DATA = ROOT / "dataset_siap_latih"
OUT = ROOT / "enhacement" / "hasil"

CLIP_LIMIT = 2.0          # Tabel 3.6
TILE_GRID = (8, 8)        # Tabel 3.6
SIZE = 224
N_WORKERS = 4
KONDISI = "rgb_clahe"


def baca(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def simpan(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(str(p))


def clahe_bgr(img_bgr, clahe):
    """CLAHE pada kanal luminansi agar tidak terjadi pergeseran warna (2.2.7)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def potong(img, b):
    x0, y0, s = int(b.rgb_x0), int(b.rgb_y0), int(b.rgb_sisi)
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def proses_sesi(kode, g):
    part = OUT / "_parsial" / f"{KONDISI}_{kode}.csv"
    if part.exists():
        return kode, "dilewati (sudah selesai)"
    clahe = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_GRID)
    rek = []
    for _, b in g.iterrows():
        src = DATA / "frame_penuh" / "rgb_degradasi" / kode / f"{int(b.m):05d}.png"
        hasil = clahe_bgr(baca(src), clahe)                 # enhancement pada frame utuh
        c = potong(hasil, b)                                # potong dengan koordinat sama
        simpan(DATA / "crop" / KONDISI / kode / f"{int(b.m):05d}.png", c)
        rek.append({"sample_id": b.sample_id,
                    "terang_clahe": float(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).mean()),
                    "kontras_clahe": float(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).std())})
    part.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rek).to_csv(part, index=False)
    return kode, f"{len(rek)} frame"


def pratinjau(df):
    """Satu gambar: terdegradasi | hasil CLAHE, untuk 6 subjek berbeda."""
    baris = []
    for _, b in df.groupby("subjek").head(1).head(6).iterrows():
        kode = f"{b.subjek}_{b.sesi}"
        p_deg = DATA / "crop" / "rgb_degradasi" / kode / f"{int(b.m):05d}.png"
        p_cl = DATA / "crop" / KONDISI / kode / f"{int(b.m):05d}.png"
        if not (p_deg.exists() and p_cl.exists()):
            continue
        baris.append(np.hstack([baca(p_deg), baca(p_cl)]))
    if baris:
        simpan(OUT / "pratinjau_clahe.png",
               cv2.resize(np.vstack([np.hstack(baris[i:i + 2])
                                     for i in range(0, len(baris) - 1, 2)]), None, fx=.6, fy=.6))


def laporan(df):
    hasil = pd.concat([pd.read_csv(p) for p in sorted((OUT / "_parsial").glob(f"{KONDISI}_*.csv"))],
                      ignore_index=True)
    gab = df.merge(hasil, on="sample_id", how="inner")
    L = ["LAPORAN LANGKAH 6a - CLAHE", "=" * 60,
         f"Konfigurasi: kanal L CIELAB, clip limit {CLIP_LIMIT}, kisi ubin {TILE_GRID}",
         f"Potongan dihasilkan: {len(gab)} dari {len(df)}",
         "\nKecerahan dan kontras potongan (sebelum vs sesudah CLAHE):",
         f"  terdegradasi : rerata terang {gab.deg_terang.mean():.2f}"
         if "deg_terang" in gab else "  (kolom deg_terang tidak tersedia)",
         f"  CLAHE        : rerata terang {gab.terang_clahe.mean():.2f}, "
         f"rerata kontras {gab.kontras_clahe.mean():.2f}",
         "\nPer sesi x label (pemantauan jalan pintas kecerahan):",
         gab.groupby(["sesi", "label"])[["terang_clahe", "kontras_clahe"]].mean().round(2).to_string()]
    teks = "\n".join(L)
    (OUT / "laporan_clahe.txt").write_text(teks, encoding="utf-8")
    print(teks)


def main():
    df = pd.read_csv(MANIFEST)
    df["kode"] = df.subjek + "_" + df.sesi
    pilih = sys.argv[1:] or sorted(df.kode.unique())
    grup = [(k, df[df.kode == k].copy()) for k in pilih]
    print(f"{len(grup)} sesi, {N_WORKERS} proses paralel")
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        fut = [ex.submit(proses_sesi, k, g) for k, g in grup]
        for i, f in enumerate(as_completed(fut), 1):
            k, info = f.result()
            print(f"[{i:2d}/{len(grup)}] {k}: {info}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pratinjau(df)
    laporan(df)


if __name__ == "__main__":
    main()