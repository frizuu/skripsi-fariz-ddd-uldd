# -*- coding: utf-8 -*-
"""
FASE 3 - Pra-pemrosesan frame video, identik dengan pipeline pelatihan.

Fungsi diimpor dari kode pipeline (tidak ditulis ulang):
  Preprocessing/crop-wajah.py        wajah_terbesar, kotak_persegi, potong, frame_terpilih, SKOR, NMS, IR_UPSCALE, YUNET
  Preprocessing/simulasiIluminasi.py benih, ambil_parameter, degradasi, SEED_GLOBAL
  Preprocessing/Labeling.py          FS (t = m / FS)
  enhacement/CLAHE.py                clahe_bgr, CLIP_LIMIT, TILE_GRID
  Train_Model/colab/kode/pelatihan_uldd.py  praproses_eval (/255 + normalisasi mean/std), set_benih

Jalur RGB (urutan pelatihan, keputusan pengguna Fase 0 no. 3):
  YuNet pada frame bersih -> degradasi Poisson-Gaussian frame utuh -> CLAHE frame utuh
  -> crop dengan kotak frame bersih -> resize 224 -> BGR->RGB -> normalisasi 3 kanal
Jalur IR: tanpa degradasi, tanpa enhancement -> YuNet (retry upscale 2x) -> crop; gagal -> crop tengah
  persegi min(W,H) seperti pelatihan (status ir_tanpa_crop) -> BGR->GRAY -> resize 224 -> normalisasi 1 kanal

Pemakaian:
  python praproses_video.py validasi   -> validasi training-serving skew terhadap cache pelatihan
"""
import hashlib
import importlib.util
import sys
import time
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent
OUT = ROOT / "hasil_uji_video_13subjek"
REPO = Path(__file__).resolve().parents[1]   # akar repo: skrip langkah sebelumnya diimpor dari repo
FPS_SAMPEL = 2                     # spesifikasi uji video (pelatihan: Labeling.FS = 0,5)


def _impor(nama, path):
    spec = importlib.util.spec_from_file_location(nama, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cw = _impor("crop_wajah", REPO / "01_praproses" / "crop-wajah.py")       # nama berkas memakai '-'
si = _impor("simulasi_iluminasi", REPO / "01_praproses" / "simulasiIluminasi.py")
lb = _impor("labeling", REPO / "01_praproses" / "Labeling.py")
cl = _impor("clahe_langkah6a", REPO / "02_enhancement" / "CLAHE.py")
pu = _impor("pelatihan_uldd", REPO / "03_pelatihan" / "kode" / "pelatihan_uldd.py")

CATATAN_SALINAN = (
    "Logika deteksi IR (retry upscale 2x dan fallback crop tengah) DISALIN dari crop-wajah.py:97-108 "
    "karena berada di dalam proses_sesi() dan tidak tersedia sebagai fungsi yang bisa diimpor. "
    "Fungsi pembentuknya (wajah_terbesar, kotak_persegi, potong) tetap diimpor.")


# ---------------------------------------------------------------- sumber daya
def buat_detektor():
    """Sama dengan crop-wajah.proses_sesi: satu detektor untuk RGB dan IR, setInputSize per frame."""
    return cv2.FaceDetectorYN.create(str(cw.YUNET), "", (320, 320), cw.SKOR, cw.NMS, 50)


def buat_clahe():
    return cv2.createCLAHE(clipLimit=cl.CLIP_LIMIT, tileGridSize=cl.TILE_GRID)


# ---------------------------------------------------------------- pembacaan video (streaming)
def indeks_klip(fps, t_mulai, t_selesai, fps_sampel=FPS_SAMPEL):
    """{indeks frame: t}. frame = round(t * fps), sama dengan Labeling.py."""
    n = int(round((t_selesai - t_mulai) * fps_sampel))
    return {int(round(t * fps)): t for t in (t_mulai + k / fps_sampel for k in range(n))}


def baca_klip(path, t_mulai, t_selesai, fps_sampel=FPS_SAMPEL):
    """Generator (indeks, t, frame BGR). Membaca berurutan dengan grab() dari frame 0 (frame_terpilih
    pelatihan) agar indeks frame eksak; hanya frame terpilih yang di-decode ke memori."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    peta = indeks_klip(fps, t_mulai, t_selesai, fps_sampel)
    for i, fr in cw.frame_terpilih(path, peta):
        yield i, peta[i], fr


# ---------------------------------------------------------------- benih degradasi
def benih_video(subjek, sesi, t):
    """Stempel waktu pelatihan (t = m / FS, m bulat) memakai simulasiIluminasi.benih apa adanya sehingga
    derau identik dengan cache. Stempel waktu lain (hanya ada karena 2 fps) memakai SHA-256 dengan pola
    yang sama dan penanda waktu, sehingga tidak bertabrakan dengan benih m mana pun."""
    m = t * lb.FS
    if abs(m - round(m)) < 1e-9:
        return si.benih(subjek, sesi, int(round(m)))
    teks = f"{si.SEED_GLOBAL}|{subjek}|{sesi}|t={t:.3f}"
    return int.from_bytes(hashlib.sha256(teks.encode()).digest()[:8], "little")


# ---------------------------------------------------------------- pra-pemrosesan
def praproses_frame(frame, modalitas, *, net, clahe=None, subjek=None, sesi=None, t=None):
    """Kembalikan dict:
       status      : RGB 'wajah_terdeteksi' | 'wajah_tidak_terdeteksi'; IR 'normal' | 'upscale' | 'ir_tanpa_crop'
       masukan     : uint8 [C,224,224] siap praproses_eval (None bila RGB tanpa wajah -> tidak diprediksi)
       kotak       : (x0, y0, sisi) pada frame asli atau None
       skor        : skor YuNet atau nan
       frame_tampil: frame utuh untuk overlay (RGB: hasil CLAHE; IR: frame asli)
    """
    H, W = frame.shape[:2]
    if modalitas == "rgb":
        d = cw.wajah_terbesar(net, frame)                       # deteksi pada frame bersih
        rng = np.random.default_rng(benih_video(subjek, sesi, t))
        par = si.ambil_parameter(rng)
        deg, _, _ = si.degradasi(frame, rng, **par)              # frame utuh
        enh = cl.clahe_bgr(deg, clahe)                           # frame utuh
        hasil = dict(frame_tampil=enh, frame_deg=deg, param_degradasi=par)
        if d is None:
            return dict(hasil, status="wajah_tidak_terdeteksi", masukan=None, kotak=None, skor=np.nan,
                        crop=None, crop_deg=None)
        x0, y0, s = cw.kotak_persegi(*d[:4], W, H)
        c = cw.potong(enh, x0, y0, s)
        return dict(hasil, status="wajah_terdeteksi", kotak=(x0, y0, s), skor=d[4], crop=c,
                    crop_deg=cw.potong(deg, x0, y0, s),
                    masukan=cv2.cvtColor(c, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))

    if modalitas == "ir":
        # --- disalin dari crop-wajah.py:97-108 (lihat CATATAN_SALINAN)
        d, metode = cw.wajah_terbesar(net, frame), "normal"
        if d is None and cw.IR_UPSCALE > 1:
            besar = cv2.resize(frame, None, fx=cw.IR_UPSCALE, fy=cw.IR_UPSCALE)
            d2 = cw.wajah_terbesar(net, besar)
            if d2 is not None:
                d, metode = tuple(v / cw.IR_UPSCALE for v in d2[:4]) + (d2[4],), "upscale"
        if d is not None:
            x0, y0, s = cw.kotak_persegi(*d[:4], W, H)
        else:
            s = min(W, H)
            x0, y0, metode = (W - s) // 2, (H - s) // 2, "ir_tanpa_crop"
        c = cw.potong(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), x0, y0, s)
        # ---
        return dict(status=metode, masukan=c[None], kotak=(x0, y0, s), skor=d[4] if d else np.nan,
                    crop=c, frame_tampil=frame)
    raise ValueError(f"modalitas tidak dikenal: {modalitas}")


def ke_tensor(daftar_masukan, device):
    """Tumpukan uint8 [N,C,224,224] -> float ternormalisasi, memakai praproses_eval pelatihan."""
    import torch
    x = torch.from_numpy(np.stack(daftar_masukan)).to(device)
    return pu.praproses_eval(x)


# ---------------------------------------------------------------- validasi terhadap cache pelatihan
def _baca_cache(p, flag):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flag) if p.exists() else None


def _selisih(a, b):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return int(d.max()), float(d.mean())


def validasi():
    import pandas as pd
    klip = pd.read_csv(OUT / "klip_uji.csv")
    man = pd.read_csv(ROOT / "4.Hasil-DeteksiWajah" / "manifest_wajah.csv")
    crop = ROOT / "dataset_siap_latih" / "crop"
    net, clahe = buat_detektor(), buat_clahe()
    rek = []
    t_awal = time.time()
    for _, k in klip.iterrows():
        kode = f"{k.subjek}_{k.sesi}"
        ms = man[(man.subjek == k.subjek) & (man.sesi == k.sesi)].set_index("m")
        for mod in ("rgb", "ir"):
            path, t0, t1 = (k.path_rgb, k.t_mulai_rgb, k.t_selesai_rgb) if mod == "rgb" else \
                           (k.path_ir, k.t_mulai_ir, k.t_selesai_ir)
            for idx, t, fr in baca_klip(path, t0, t1):
                m = t * lb.FS
                if abs(m - round(m)) > 1e-9 or int(round(m)) not in ms.index:
                    continue                                    # bukan stempel waktu pelatihan
                m = int(round(m))
                b = ms.loc[m]
                if idx != int(b[f"frame_{mod}"]):
                    raise RuntimeError(f"{kode} m={m}: indeks frame {idx} != manifest {b[f'frame_{mod}']}")
                h = praproses_frame(fr, mod, net=net, clahe=clahe, subjek=k.subjek, sesi=k.sesi, t=t)
                r = dict(kode=kode, modalitas=mod, m=m, t=t, frame=idx, status=h["status"])
                if mod == "rgb":
                    harap = (int(b.rgb_x0), int(b.rgb_y0), int(b.rgb_sisi))
                    r["kotak_sama"] = h["kotak"] == harap
                    for nama, ours in (("rgb_clahe", h["crop"]), ("rgb_degradasi", h["crop_deg"])):
                        ref = _baca_cache(crop / nama / kode / f"{m:05d}.png", cv2.IMREAD_COLOR)
                        r[f"maks_{nama}"], r[f"rerata_{nama}"] = _selisih(ours, ref) if (
                            ours is not None and ref is not None) else (np.nan, np.nan)
                else:
                    harap = (int(b.ir_x0), int(b.ir_y0), int(b.ir_sisi))
                    r["kotak_sama"] = h["kotak"] == harap
                    r["metode_sama"] = {"fallback": "ir_tanpa_crop"}.get(b.ir_metode, b.ir_metode) == h["status"]
                    ref = _baca_cache(crop / "ir" / kode / f"{m:05d}.png", cv2.IMREAD_UNCHANGED)
                    r["maks_ir"], r["rerata_ir"] = _selisih(h["crop"], ref) if ref is not None else (np.nan, np.nan)
                rek.append(r)
        print(f"{kode}: selesai ({time.time() - t_awal:.0f} s)", flush=True)

    df = pd.DataFrame(rek)
    df.to_csv(OUT / "validasi_praproses_rinci.csv", index=False)
    rgb, ir = df[df.modalitas == "rgb"], df[df.modalitas == "ir"]

    def baris(sub, kol):
        return (f"  {kol:<22}: frame {sub[kol].notna().sum():4d} | identik (maks=0) "
                f"{int((sub[kol] == 0).sum()):4d} | maks {sub[kol].max():.0f} | rerata {sub[kol.replace('maks', 'rerata')].mean():.4f}")

    lulus = (rgb.kotak_sama.all() and ir.kotak_sama.all() and ir.metode_sama.all()
             and (rgb.maks_rgb_clahe == 0).all() and (rgb.maks_rgb_degradasi == 0).all() and (ir.maks_ir == 0).all()
             and len(rgb) >= 5 and len(ir) >= 5)
    L = ["VALIDASI PRA-PEMROSESAN (training-serving skew)", "=" * 70,
         time.strftime("%Y-%m-%d %H:%M:%S"),
         f"OpenCV {cv2.__version__} (pelatihan: 4.14.0), numpy {np.__version__}",
         "Frame uji: stempel waktu klip yang juga sampel pelatihan (t kelipatan 2 s, m ada di manifest_wajah).",
         "Skema benih memungkinkan derau identik (benih(subjek, sesi, m)) -> target selisih piksel = 0.",
         "Pembanding: potongan uint8 224x224 sebelum normalisasi. Normalisasi memakai praproses_eval pelatihan,",
         "sehingga potongan uint8 identik berarti tensor masukan model identik.",
         f"\nRGB: {len(rgb)} frame dari {rgb.kode.nunique()} sesi",
         f"  kotak wajah == manifest : {int(rgb.kotak_sama.sum())}/{len(rgb)}",
         baris(rgb, "maks_rgb_degradasi"), baris(rgb, "maks_rgb_clahe"),
         f"\nIR: {len(ir)} frame dari {ir.kode.nunique()} sesi",
         f"  kotak wajah == manifest : {int(ir.kotak_sama.sum())}/{len(ir)}",
         f"  metode deteksi == manifest: {int(ir.metode_sama.sum())}/{len(ir)}",
         f"  status IR: {ir.status.value_counts().to_dict()}",
         baris(ir, "maks_ir"),
         f"\nPer sesi:\n{df.groupby(['kode', 'modalitas']).size().unstack().to_string()}",
         f"\nCatatan: {CATATAN_SALINAN}",
         f"\nKESIMPULAN: {'LULUS - pra-pemrosesan identik dengan pelatihan' if lulus else 'TIDAK LULUS - lihat validasi_praproses_rinci.csv'}"]
    teks = "\n".join(L)
    (OUT / "validasi_praproses.txt").write_text(teks, encoding="utf-8")
    with open(OUT / "log_uji_video.txt", "a", encoding="utf-8") as f:
        f.write(f"\n{'=' * 70}\nFASE 3 - validasi pra-pemrosesan\n{CATATAN_SALINAN}\n"
                f"Benih frame non-pelatihan: SHA-256('{si.SEED_GLOBAL}|subjek|sesi|t=<t:.3f>'), 8 byte little-endian.\n"
                f"Hasil: {'LULUS' if lulus else 'TIDAK LULUS'} (rinci di validasi_praproses.txt)\n")
    print(teks)
    return lulus


if __name__ == "__main__":
    if sys.argv[1:] != ["validasi"]:
        raise SystemExit(__doc__.split("Pemakaian:")[1])
    sys.exit(0 if validasi() else 1)
