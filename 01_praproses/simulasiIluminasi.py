import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "4.Hasil-DeteksiWajah" / "manifest_wajah.csv"
DATA = ROOT / "dataset_siap_latih"
OUT = ROOT / "5.Simulasi-Iluminasi" / "hasil"

RENTANG = {"k": (0.02, 0.10), "a": (5e-4, 5e-3), "sigma_r": (1e-3, 5e-3)}
TARGET_SNR_DB = (5.0, 15.0)
N_KALIBRASI = 300
SEED_GLOBAL = 2026
SIZE = 224
N_WORKERS = 4


def baca(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def simpan(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(str(path))


def benih(subjek, sesi, m):
    """SHA-256, bukan hash() bawaan Python yang diacak ulang tiap proses."""
    t = f"{SEED_GLOBAL}|{subjek}|{sesi}|{int(m)}"
    return int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "little")


def srgb_ke_linier(c):                                    # Pers. 2.5
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linier_ke_srgb(c):                                    # Pers. 2.10
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


# ------------------------------------------------------------------ degradasi
def ambil_parameter(rng):
    """Pers. 3.1. Urutan pengambilan k, a, sigma_r dikunci agar reproducible."""
    return {n: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            for n, (lo, hi) in RENTANG.items()}


def degradasi(img_u8, rng, k, a, sigma_r):
    """Kembalikan (citra_u8, y, z). Derau independen tiap kanal."""
    x_lin = srgb_ke_linier(img_u8.astype(np.float64) / 255.0)
    y = k * x_lin                                                        # Pers. 2.6
    z = a * rng.poisson(y / a) + rng.normal(0.0, sigma_r, y.shape)       # Pers. 2.7
    out = np.round(255.0 * linier_ke_srgb(np.clip(z, 0, 1))).astype(np.uint8)  # 2.10-2.11
    return out, y, z


def snr_wajah_db(y, z, x0, y0, s):                                       # Pers. 3.2
    ys, zs = y[y0:y0 + s, x0:x0 + s], z[y0:y0 + s, x0:x0 + s]
    return float(10 * np.log10(np.sum(ys ** 2) / np.sum((zs - ys) ** 2)))


def olah_satu(b):
    """Degradasi satu stempel waktu. Urutan: parameter -> Poisson -> Gaussian."""
    rng = np.random.default_rng(benih(b.subjek, b.sesi, b.m))
    par = ambil_parameter(rng)
    kode = f"{b.subjek}_{b.sesi}"
    bersih = baca(DATA / "frame_penuh" / "rgb_bersih" / kode / f"{int(b.m):05d}.png")
    out, y, z = degradasi(bersih, rng, **par)
    snr = snr_wajah_db(y, z, int(b.rgb_x0), int(b.rgb_y0), int(b.rgb_sisi))
    return bersih, out, par, snr


def potong(img, b):
    x0, y0, s = int(b.rgb_x0), int(b.rgb_y0), int(b.rgb_sisi)
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)

def kalibrasi(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(SEED_GLOBAL)
    per_subj = max(1, N_KALIBRASI // df.subjek.nunique())
    sampel = pd.concat([g.sample(min(len(g), per_subj), random_state=int(rng.integers(1e9)))
                        for _, g in df.groupby("subjek")], ignore_index=True)

    hasil, contoh = [], []
    for _, b in sampel.iterrows():
        bersih, out, par, snr = olah_satu(b)
        hasil.append({**par, "snr_db": snr, "subjek": b.subjek})
        if len(contoh) < 12:
            contoh.append((potong(bersih, b), potong(out, b), snr, par))
    h = pd.DataFrame(hasil)
    med = h.snr_db.median()
    lo, hi = TARGET_SNR_DB

    OUT.mkdir(parents=True, exist_ok=True)
    h.to_csv(OUT / "kalibrasi_sampel.csv", index=False)
    L = ["LAPORAN KALIBRASI DEGRADASI (tanpa pelatihan model, tanpa kebocoran data)",
         "=" * 62, f"Rentang diuji: {RENTANG}",
         f"Frame: {len(h)} dari {h.subjek.nunique()} subjek",
         f"SNR wajah (dB): median={med:.2f}  IQR=[{h.snr_db.quantile(.25):.2f}, "
         f"{h.snr_db.quantile(.75):.2f}]  min={h.snr_db.min():.2f}  max={h.snr_db.max():.2f}",
         f"Proporsi frame di dalam {lo}-{hi} dB: {h.snr_db.between(lo, hi).mean():.3f}",
         f"Target median {lo}-{hi} dB: {'TERPENUHI' if lo <= med <= hi else 'BELUM - sesuaikan RENTANG'}",
         "\nKorelasi Spearman parameter terhadap SNR:",
         h[["k", "a", "sigma_r", "snr_db"]].corr("spearman")["snr_db"].round(3).to_string(),
         "\nPeriksa kalibrasi_grid.png: wajah harus masih dikenali secara visual."]
    teks = "\n".join(L)
    (OUT / "laporan_kalibrasi.txt").write_text(teks, encoding="utf-8")

    fig, ax = plt.subplots(4, 6, figsize=(15, 10.5))
    for i, (cb, cd, snr, par) in enumerate(contoh):
        r, c = divmod(i, 3)
        ax[r, 2 * c].imshow(cb[..., ::-1]); ax[r, 2 * c].set_title("bersih", fontsize=8)
        ax[r, 2 * c + 1].imshow(cd[..., ::-1])
        ax[r, 2 * c + 1].set_title(f"SNR {snr:.1f} dB | k={par['k']:.3f}", fontsize=8)
    for a_ in ax.ravel():
        a_.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "kalibrasi_grid.png", dpi=110)

    fig, a_ = plt.subplots(figsize=(6, 3.5))
    a_.hist(h.snr_db, bins=30, color="0.4")
    a_.axvspan(lo, hi, alpha=.15, color="tab:blue"); a_.axvline(med, color="k", ls="--", lw=1)
    a_.set_xlabel("SNR wajah (dB)"); a_.set_ylabel("Jumlah frame")
    fig.tight_layout(); fig.savefig(OUT / "kalibrasi_hist.png", dpi=130)
    print(teks)


# ------------------------------------------------------------------ mode penuh
def proses_sesi(kode, g):
    part = OUT / "_parsial" / f"{kode}.csv"
    if part.exists():
        return kode, "dilewati (sudah selesai)"
    rek = []
    for _, b in g.iterrows():
        _, out, par, snr = olah_satu(b)
        simpan(DATA / "frame_penuh" / "rgb_degradasi" / kode / f"{int(b.m):05d}.png", out)
        simpan(DATA / "crop" / "rgb_degradasi" / kode / f"{int(b.m):05d}.png", potong(out, b))
        rek.append({"sample_id": b.sample_id, "deg_k": par["k"], "deg_a": par["a"],
                    "deg_sigma_r": par["sigma_r"], "snr_wajah_db": snr,
                    "deg_terang": float(cv2.cvtColor(potong(out, b), cv2.COLOR_BGR2GRAY).mean())})
    part.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rek).to_csv(part, index=False)
    return kode, f"{len(rek)} frame"


def laporan(df):
    deg = pd.concat([pd.read_csv(p) for p in sorted((OUT / "_parsial").glob("*.csv"))],
                    ignore_index=True)
    out = df.merge(deg, on="sample_id", how="inner")
    out.to_csv(OUT / "manifest_degradasi.csv", index=False)
    L = ["LAPORAN LANGKAH 5 - DEGRADASI PENUH", "=" * 60,
         f"Rentang akhir (laporkan di Bab 4): {RENTANG}",
         f"Frame terdegradasi: {len(out)} dari {len(df)}",
         f"SNR wajah (dB): median={out.snr_wajah_db.median():.2f}  "
         f"IQR=[{out.snr_wajah_db.quantile(.25):.2f}, {out.snr_wajah_db.quantile(.75):.2f}]",
         "\nSNR per kelas (harus setara; perbedaan sistematis = keparahan ikut menandai label):",
         out.groupby("label").snr_wajah_db.describe().round(2).to_string(),
         "\nSNR median per subjek:",
         out.groupby("subjek").snr_wajah_db.median().round(2).to_string(),
         "\nKecerahan potongan terdegradasi per sesi x label (bahan uji jalan pintas):",
         out.groupby(["sesi", "label"]).deg_terang.mean().round(2).to_string()]
    teks = "\n".join(L)
    (OUT / "laporan_degradasi.txt").write_text(teks, encoding="utf-8")
    print(teks)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("kalibrasi", "penuh"):
        sys.exit("Pemakaian: python simulasiIlmuinasi [kalibrasi|penuh] [kode_sesi ...]")
    df = pd.read_csv(MANIFEST)
    df["kode"] = df.subjek + "_" + df.sesi
    if mode == "kalibrasi":
        return kalibrasi(df)

    pilih = sys.argv[2:] or sorted(df.kode.unique())
    grup = [(k, df[df.kode == k].copy()) for k in pilih]
    print(f"{len(grup)} sesi, {N_WORKERS} proses paralel")
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        fut = [ex.submit(proses_sesi, k, g) for k, g in grup]
        for i, f in enumerate(as_completed(fut), 1):
            k, info = f.result()
            print(f"[{i:2d}/{len(grup)}] {k}: {info}", flush=True)
    laporan(df)


if __name__ == "__main__":
    main()