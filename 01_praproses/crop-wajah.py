import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "2.Hasil-Labeling" / "manifest_label.csv"
YUNET = ROOT / "yunet.onnx"
DATA = ROOT / "dataset_siap_latih"
OUT = ROOT / "4.Hasil-DeteksiWajah"

MARGIN = 0.2          # Pers. 2.13
SIZE = 224
SKOR = 0.7            # samakan dengan ambang hasil audit YuNet
NMS = 0.3
IR_UPSCALE = 2        # 0 = nonaktif
N_WORKERS = 4


# ------------------------------------------------------------------ utilitas
def simpan(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(str(path))


def wajah_terbesar(net, img):
    h, w = img.shape[:2]
    net.setInputSize((w, h))
    _, f = net.detect(img)
    if f is None or len(f) == 0:
        return None
    f = f[int(np.argmax(f[:, 2] * f[:, 3]))]
    return float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[14])


def kotak_persegi(x, y, w, h, W, H):
    """Pers. 2.13 lalu dipersegikan; digeser ke dalam frame, tanpa padding."""
    xc, yc = x + w / 2, y + h / 2
    sisi = int(round(min(max((1 + MARGIN) * w, (1 + MARGIN) * h), W, H)))
    x0 = min(max(int(round(xc - sisi / 2)), 0), W - sisi)
    y0 = min(max(int(round(yc - sisi / 2)), 0), H - sisi)
    return x0, y0, sisi


def potong(img, x0, y0, s):
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def frame_terpilih(path, indeks):
    """Baca berurutan dengan grab() agar indeks frame eksak (tanpa seek)."""
    target = set(int(i) for i in indeks)
    cap = cv2.VideoCapture(str(path))
    i, maks = 0, max(target)
    while i <= maks and cap.grab():
        if i in target:
            ok, fr = cap.retrieve()
            if ok:
                yield i, fr
        i += 1
    cap.release()


# ------------------------------------------------------------------ per sesi
def proses_sesi(kode, g):
    part = OUT / "_parsial" / f"{kode}.csv"
    if part.exists():
        return kode, "dilewati (sudah selesai)"
    net = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), SKOR, NMS, 50)
    rek = {}

    # RGB
    by_rgb = g.set_index("frame_rgb")
    for idx, fr in frame_terpilih(g.path_rgb.iloc[0], g.frame_rgb):
        m = int(by_rgb.loc[idx, "m"])
        H, W = fr.shape[:2]
        r = {"m": m, "rgb_terbaca": 1, "rgb_ok": 0}
        d = wajah_terbesar(net, fr)
        if d is not None:
            x0, y0, s = kotak_persegi(*d[:4], W, H)
            c = potong(fr, x0, y0, s)
            simpan(DATA / "frame_penuh" / "rgb_bersih" / kode / f"{m:05d}.png", fr)
            simpan(DATA / "crop" / "rgb_bersih" / kode / f"{m:05d}.png", c)
            r.update(rgb_ok=1, rgb_skor=d[4], rgb_x0=x0, rgb_y0=y0, rgb_sisi=s,
                     rgb_terang=float(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).mean()))
        rek[m] = r

    # IR, hanya untuk stempel waktu yang lolos di RGB
    lolos = g[g.m.map(lambda m: rek.get(m, {}).get("rgb_ok", 0) == 1)]
    by_ir = lolos.set_index("frame_ir")
    for idx, fr in frame_terpilih(g.path_ir.iloc[0], lolos.frame_ir) if len(lolos) else []:
        m = int(by_ir.loc[idx, "m"])
        H, W = fr.shape[:2]
        d, metode = wajah_terbesar(net, fr), "normal"
        if d is None and IR_UPSCALE > 1:
            besar = cv2.resize(fr, None, fx=IR_UPSCALE, fy=IR_UPSCALE)
            d2 = wajah_terbesar(net, besar)
            if d2 is not None:
                d, metode = tuple(v / IR_UPSCALE for v in d2[:4]) + (d2[4],), "upscale"
        if d is not None:
            x0, y0, s = kotak_persegi(*d[:4], W, H)
        else:
            s = min(W, H)
            x0, y0, metode = (W - s) // 2, (H - s) // 2, "fallback"
        c = potong(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), x0, y0, s)
        simpan(DATA / "crop" / "ir" / kode / f"{m:05d}.png", c)
        rek[m].update(ir_ok=1, ir_metode=metode, ir_skor=d[4] if d else np.nan,
                      ir_x0=x0, ir_y0=y0, ir_sisi=s, ir_terang=float(c.mean()))

    out = g.merge(pd.DataFrame(list(rek.values())), on="m", how="left")
    part.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(part, index=False)
    pratinjau(kode, out)
    return kode, f"RGB {int(out.rgb_ok.fillna(0).sum())}/{len(out)}"


def pratinjau(kode, df):
    """8 pasangan acak (RGB | IR) untuk pemeriksaan visual."""
    ok = df[(df.rgb_ok == 1) & (df.ir_ok == 1)]
    if ok.empty:
        return
    baris = []
    for _, r in ok.sample(min(8, len(ok)), random_state=0).sort_values("m").iterrows():
        a = cv2.imdecode(np.fromfile(str(DATA / "crop" / "rgb_bersih" / kode / f"{int(r.m):05d}.png"), np.uint8), 1)
        b = cv2.imdecode(np.fromfile(str(DATA / "crop" / "ir" / kode / f"{int(r.m):05d}.png"), np.uint8), 1)
        baris.append(np.hstack([a, b]))
    grid = np.vstack([np.hstack(baris[i:i + 2]) for i in range(0, len(baris) - 1, 2)])
    simpan(OUT / "pratinjau" / f"{kode}.png", cv2.resize(grid, None, fx=0.5, fy=0.5))


# ------------------------------------------------------------------ laporan
def laporan():
    parts = sorted((OUT / "_parsial").glob("*.csv"))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    for k in ("rgb_ok", "ir_ok", "rgb_terbaca"):
        df[k] = df.get(k, 0).fillna(0).astype(int)
    fin = df[(df.rgb_ok == 1) & (df.ir_ok == 1)].copy()
    fin.to_csv(OUT / "manifest_wajah.csv", index=False)

    det = fin[fin.ir_metode != "fallback"]
    q = lambda s: f"median={s.median():.0f}  IQR=[{s.quantile(.25):.0f}, {s.quantile(.75):.0f}]"
    L = ["LAPORAN LANGKAH 4 - DETEKSI & PEMOTONGAN WAJAH", "=" * 60,
         f"Sesi diproses: {df.groupby(['subjek', 'sesi']).ngroups}  |  stempel waktu: {len(df)}",
         f"Frame ZED gagal dibaca: {int((df.rgb_terbaca == 0).sum())}",
         f"Tingkat deteksi RGB: {df.rgb_ok.mean():.4f}",
         f"Frame IR gagal dibaca: {int(((df.rgb_ok == 1) & (df.ir_ok == 0)).sum())}",
         f"\nIR metode (dari {len(fin)} yang lolos):", fin.ir_metode.value_counts().to_string(),
         f"Tingkat deteksi IR (normal+upscale): {(fin.ir_metode != 'fallback').mean():.4f}",
         "\nPer sesi:",
         df.groupby(["subjek", "sesi"]).agg(rgb_rate=("rgb_ok", "mean")).join(
             fin.groupby(["subjek", "sesi"]).ir_metode.value_counts().unstack(fill_value=0)
         ).round(4).to_string(),
         "\nRESOLUSI EFEKTIF (sisi kotak wajah sebelum resize, piksel):",
         f"  RGB {q(fin.rgb_sisi)}  -> faktor pembesaran ke {SIZE}: {SIZE / fin.rgb_sisi.median():.2f}x",
         f"  IR  {q(det.ir_sisi)}  -> faktor pembesaran ke {SIZE}: {SIZE / det.ir_sisi.median():.2f}x"
         "  (tanpa fallback)",
         f"\nDataset setelah deteksi: {len(fin)} (dikeluarkan {len(df) - len(fin)})",
         f"  alert={int((fin.label == 0).sum())}  drowsy={int((fin.label == 1).sum())}",
         "\nKECERAHAN RATA-RATA POTONGAN per sesi x label (bahan uji jalan pintas):",
         fin.groupby(["sesi", "label"])[["rgb_terang", "ir_terang"]].mean().round(1).to_string()]
    teks = "\n".join(L)
    (OUT / "laporan_wajah.txt").write_text(teks, encoding="utf-8")
    print(teks)


def main():
    if not YUNET.exists():
        sys.exit(f"Model YuNet tidak ditemukan: {YUNET}")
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
    laporan()


if __name__ == "__main__":
    main()