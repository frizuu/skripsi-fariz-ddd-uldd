# -*- coding: utf-8 -*-
"""
LANGKAH 7 - Latensi dan kompleksitas metode enhancement (Subbab 3.10.2.1-3.10.2.3)

Mengukur kolom ENHANCEMENT tabel kompleksitas: latensi CPU (acuan) untuk CLAHE, Zero-DCE++,
SCI, RUAS; latensi GPU (pendukung), jumlah parameter, dan GFLOPs untuk tiga metode deep
learning. Latensi klasifikasi TIDAK diukur di sini.

Protokol 3.10.2.2:
  masukan satu frame RGB terdegradasi UTUH 440x370, batch 1, FP32, model.eval(),
  torch.inference_mode(), 50 iterasi pemanasan, R = 200 pengulangan -> median (+Q1, Q3,
  min, maks), timer time.perf_counter_ns(), thread CPU tetap N_THREAD_CPU,
  torch.cuda.synchronize() sebelum dan sesudah komputasi tiap pengulangan,
  cudnn.benchmark = False. Tambahan (keputusan Langkah 7): flush-denormal CPU aktif, karena
  bobot Zero-DCE++ memuat bilangan denormal; satu blok Zero-DCE++ CPU tanpa flush ikut diukur.
  Yang diukur hanya komputasi metode:
    CLAHE : BGR -> CIELAB -> CLAHE kanal L -> BGR (objek createCLAHE dibuat di luar timer).
    DL    : satu forward pass pada tensor yang sudah ada di perangkat tujuan.
  Tidak diukur: baca berkas, uint8 <-> tensor, transfer CPU <-> GPU, clip/kuantisasi,
  deteksi wajah, crop, resize.

Pemuatan model, CLAHE, pemilihan frame, dan kuantisasi pratinjau DIIMPOR dari skrip
langkah 6a (CLAHE.py) dan 6b (langkah6b_enhancement.py) agar identik.

Pemakaian (dengan python dari UL-DD\\.venv, environment yang sama dengan 6b):
  python langkah7_latensi_enhancement.py
"""
import os

# ---------------------------------------------------------------- konstanta
N_THREAD_CPU = 4                      # WAJIB sama pada langkah latensi klasifikasi
os.environ["OMP_NUM_THREADS"] = str(N_THREAD_CPU)   # sebelum torch/cv2 diimpor
os.environ["MKL_NUM_THREADS"] = str(N_THREAD_CPU)

from pathlib import Path

ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))
SKRIP_6A = Path(__file__).resolve().parent / "CLAHE.py"                    # semula path absolut ke salinan di UL-DD\enhacement
SKRIP_6B = Path(__file__).resolve().parent / "langkah6b_enhancement.py"    # semula path absolut ke salinan di UL-DD\enhacement
OUT = ROOT / "enhacement" / "hasil_latensi_enhancement"

N_PEMANASAN = 50
N_ULANG = 200
JEDA_DETIK = 10                       # jeda antar blok pengukuran (pendinginan)
SEED_SINTETIS = 0                     # hanya dipakai bila frame utuh tidak ada di disk
CUDNN_BENCHMARK = False
CUDNN_DETERMINISTIC = False           # bawaan PyTorch; 6b menyetel True (lihat catatan di bawah)
# Bobot resmi Zero-DCE++ memuat ~6,5% bilangan denormal (|w| < 1,18e-38) yang di CPU x86 ~5x
# lebih lambat. Flush-denormal (FTZ/DAZ) menghapus efek ini tanpa mengubah keluaran (selisih 0
# pada frame uji). WAJIB sama pada langkah latensi klasifikasi. Satu blok pembanding tanpa
# flush tetap diukur untuk transparansi.
FLUSH_DENORMAL = True
PEMBANDING_TANPA_FLUSH = ["zerodce"]
PRESISI = "FP32"
BATCH = 1

import ctypes
import importlib.util
import json
import platform
import sys
import time
import copy
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(N_THREAD_CPU)
torch.set_num_interop_threads(1)
cv2.setNumThreads(N_THREAD_CPU)
torch.set_flush_denormal(FLUSH_DENORMAL)


def impor_skrip(nama, path):
    spec = importlib.util.spec_from_file_location(nama, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nama] = mod
    spec.loader.exec_module(mod)
    return mod


L6A = impor_skrip("langkah6a_clahe", SKRIP_6A)
L6B = impor_skrip("langkah6b_enhancement", SKRIP_6B)

# 6b menyetel mode deterministik saat diimpor (syarat reprodusibilitas DATASET). Untuk latensi
# dipakai perilaku bawaan PyTorch agar cuDNN memilih algoritma heuristik biasa; benchmark tetap
# False sesuai 3.10.2.2. Nilai keduanya dicatat di lingkungan.json.
torch.backends.cudnn.benchmark = CUDNN_BENCHMARK
torch.backends.cudnn.deterministic = CUDNN_DETERMINISTIC
torch.use_deterministic_algorithms(CUDNN_DETERMINISTIC)

W, H = L6B.W_FRAME, L6B.H_FRAME       # 440 x 370
DL = ["zerodce", "sci", "ruas"]
NAMA = {"clahe": "CLAHE", **{m: L6B.METODE[m]["nama"] for m in DL}}
GPU = torch.device("cuda") if torch.cuda.is_available() else None
CPU = torch.device("cpu")


# ---------------------------------------------------------------- frame masukan
def ambil_frame():
    """Frame verifikasi pertama 6b (deterministik). Sintetis bila tidak ada di disk."""
    df = pd.read_csv(L6B.MANIFEST)
    df["kode"] = df.subjek + "_" + df.sesi
    b = L6B.pilih_sampel(df).iloc[0]
    p = L6B.path_frame(b.kode, b.m)
    if p.exists():
        return L6B.baca(p), {"jenis": "asli", "path": str(p), "sample_id": b.sample_id}, b
    rng = np.random.default_rng(SEED_SINTETIS)
    bgr = rng.integers(0, 40, size=(H, W, 3), dtype=np.uint8)
    return bgr, {"jenis": "sintetis", "seed": SEED_SINTETIS,
                 "keterangan": f"frame utuh tidak ditemukan ({p}); derau gelap seragam 0-39"}, None


# ---------------------------------------------------------------- pengukuran
def ringkas(ms):
    q1, med, q3 = np.percentile(ms, [25, 50, 75])
    return dict(median_ms=med, q1_ms=q1, q3_ms=q3, min_ms=ms.min(), maks_ms=ms.max(), n=len(ms))


def ukur(fungsi, sinkron):
    """50 pemanasan + R pengulangan; kembalikan array waktu (ms)."""
    for _ in range(N_PEMANASAN):
        fungsi()
    if sinkron:
        torch.cuda.synchronize()
    t = np.empty(N_ULANG)
    for i in range(N_ULANG):
        if sinkron:
            torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        fungsi()
        if sinkron:
            torch.cuda.synchronize()
        t[i] = (time.perf_counter_ns() - t0) / 1e6
    return t


def hitung_flops(model, x):
    from fvcore.nn import FlopCountAnalysis
    try:
        with torch.no_grad():
            fa = FlopCountAnalysis(model, (x,))
            fa.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            total = fa.total()
            tak = dict(fa.unsupported_ops())
        return total / 1e9, tak, ""
    except Exception as e:                                   # jangan hentikan skrip
        return None, {}, f"fvcore gagal: {e!r}"


# ---------------------------------------------------------------- lingkungan
def nama_cpu():
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor()


def status_daya():
    class SPS(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                    ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
    try:
        s = SPS()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
        return {1: "charger terpasang", 0: "baterai"}.get(s.ACLineStatus, "tidak diketahui")
    except Exception:
        return "tidak diketahui"


# ---------------------------------------------------------------- utama
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    daya = status_daya()
    print(f"Daya: {daya} | thread CPU torch={torch.get_num_threads()}, "
          f"interop={torch.get_num_interop_threads()}, cv2={cv2.getNumThreads()} | GPU: "
          f"{torch.cuda.get_device_name(0) if GPU else '-'}")
    if daya != "charger terpasang":
        print("PERINGATAN: charger tidak terdeteksi - latensi bisa lebih lambat/tidak stabil.")

    bgr, sumber, baris = ambil_frame()
    print(f"Frame: {sumber}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x_cpu = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div(255.0).contiguous()
    x_gpu = x_cpu.to(GPU) if GPU else None

    # --- pemuatan model (fungsi 6b) + salinan CPU
    model = {}
    for m in DL:
        mg = L6B.muat_model(m)                                # di L6B.DEV (cuda bila ada)
        mc = copy.deepcopy(mg).to(CPU).eval()
        model[m] = {"cpu": mc, "gpu": mg if GPU else None}
        print(f"[{NAMA[m]}] {L6B.METODE[m]['info_kunci']}")

    # --- pemeriksaan kebenaran
    print("\nPemeriksaan kebenaran (bentuk, nilai hingga, kesamaan dengan crop 6b):")
    cek = {}
    clahe = cv2.createCLAHE(clipLimit=L6A.CLIP_LIMIT, tileGridSize=L6A.TILE_GRID)
    hasil_clahe = L6A.clahe_bgr(bgr, clahe)
    L6B.simpan(OUT / "pratinjau_clahe.png", hasil_clahe)
    frame_enh = {"clahe": hasil_clahe}
    for m in DL:
        with torch.inference_mode():
            yc = L6B.ambil_keluaran(m, model[m]["cpu"](x_cpu))
            yg = L6B.ambil_keluaran(m, model[m]["gpu"](x_gpu)) if GPU else None
            torch.set_flush_denormal(not FLUSH_DENORMAL)
            y_alt = L6B.ambil_keluaran(m, model[m]["cpu"](x_cpu))
            torch.set_flush_denormal(FLUSH_DENORMAL)
        for nama_p, y in (("cpu", yc), ("gpu", yg)):
            if y is None:
                continue
            if tuple(y.shape) != (1, 3, H, W) or not torch.isfinite(y).all():
                raise SystemExit(f"{NAMA[m]} ({nama_p}): keluaran {tuple(y.shape)}, "
                                 f"hingga={bool(torch.isfinite(y).all())} - pengukuran dihentikan.")
        selisih = float((yc - yg.cpu()).abs().max()) if GPU else None
        frame_enh[m] = L6B.enhance(m, model[m]["gpu"] or model[m]["cpu"],
                                   x_gpu if GPU else x_cpu)   # kuantisasi persis 6b
        L6B.simpan(OUT / f"pratinjau_{m}.png", frame_enh[m])
        # denormal dibaca dari pola bit (eksponen 0, mantisa != 0); perbandingan nilai tidak
        # dapat dipakai karena flush-denormal membuat CPU menganggap denormal = 0
        bit = torch.cat([p.flatten() for p in model[m]["cpu"].parameters()]).view(torch.int32)
        denormal = ((bit >> 23) & 0xFF == 0) & (bit & 0x7FFFFF != 0)
        cek[m] = {"bentuk": list(yc.shape), "hingga": True, "maks_selisih_cpu_gpu": selisih,
                  "maks_selisih_flush_vs_tanpa": float((yc - y_alt).abs().max()),
                  "persen_bobot_denormal": float(100 * denormal.float().mean())}

    # Bandingkan crop dari frame ini dengan crop 6b di disk (bukti pemuatan identik)
    if baris is not None:
        for m, f in frame_enh.items():
            p6b = L6B.path_crop(m, baris.kode, baris.m)
            if p6b.exists():
                c6b = cv2.imdecode(np.fromfile(str(p6b), np.uint8), cv2.IMREAD_COLOR)
                d = np.abs(L6B.potong(f, baris).astype(int) - c6b.astype(int))
                cek.setdefault(m, {})["crop_vs_6b"] = {"path": str(p6b), "maks_selisih": int(d.max()),
                                                       "persen_piksel_identik": float(100 * (d == 0).mean())}
    for m in ["clahe"] + DL:
        c = cek.get(m, {})
        v6b = c.get("crop_vs_6b")
        print(f"  {NAMA[m]:<11} bentuk {c.get('bentuk', [H, W, 3])}"
              + (f", selisih maks CPU-GPU {c['maks_selisih_cpu_gpu']:.2e}" if c.get("maks_selisih_cpu_gpu") is not None else "")
              + (f", flush vs tanpa {c['maks_selisih_flush_vs_tanpa']:.1e}, bobot denormal "
                 f"{c['persen_bobot_denormal']:.2f}%" if "persen_bobot_denormal" in c else "")
              + (f", crop vs 6b: selisih maks {v6b['maks_selisih']}, identik {v6b['persen_piksel_identik']:.2f}%"
                 if v6b else ", crop 6b tidak ditemukan"))

    # --- parameter dan FLOPs (CPU)
    print("\nParameter dan GFLOPs (fvcore, 1 MAC = 1 FLOP):")
    komp = [{"metode": "CLAHE", "parameter": "", "gflops": "",
             "catatan": "tanpa parameter terlatih; diwakili latensi"}]
    tak_dihitung = {}
    for m in DL:
        n_param = sum(p.numel() for p in model[m]["cpu"].parameters())
        gf, tak, galat = hitung_flops(model[m]["cpu"], x_cpu)
        tak_dihitung[m] = tak
        catatan = galat or ("operasi tidak dihitung fvcore: "
                            + (", ".join(f"{k} x{v}" for k, v in sorted(tak.items())) or "tidak ada"))
        komp.append({"metode": NAMA[m], "parameter": n_param,
                     "gflops": "" if gf is None else round(gf, 4), "catatan": catatan})
        print(f"  {NAMA[m]:<11} parameter {n_param:>8,}  GFLOPs {'-' if gf is None else f'{gf:.4f}'}  | {catatan}")
    pd.DataFrame(komp).to_csv(OUT / "kompleksitas_enhancement.csv", index=False)

    # --- latensi
    # (label, perangkat, fungsi, sinkron GPU, flush denormal)
    blok = [(NAMA["clahe"], "cpu", lambda: L6A.clahe_bgr(bgr, clahe), False, FLUSH_DENORMAL)]
    for m in DL:
        mc = model[m]["cpu"]
        blok.append((NAMA[m], "cpu", lambda mc=mc: mc(x_cpu), False, FLUSH_DENORMAL))
    if GPU:
        for m in DL:
            mg = model[m]["gpu"]
            blok.append((NAMA[m], "gpu", lambda mg=mg: mg(x_gpu), True, FLUSH_DENORMAL))
    for m in PEMBANDING_TANPA_FLUSH:
        mc = model[m]["cpu"]
        blok.append((f"{NAMA[m]} (tanpa flush-denormal)", "cpu", lambda mc=mc: mc(x_cpu), False, False))

    print(f"\nLatensi ({N_PEMANASAN} pemanasan, R = {N_ULANG}, jeda {JEDA_DETIK} dtk antar blok):")
    ringkasan, mentah = [], []
    for i, (label, dev, fungsi, sinkron, flush) in enumerate(blok):
        if i:
            time.sleep(JEDA_DETIK)
        torch.set_flush_denormal(flush)
        with torch.inference_mode():
            t = ukur(fungsi, sinkron)
        r = ringkas(t)
        ringkasan.append({"metode": label, "perangkat": dev.upper(), **r})
        mentah += [{"metode": label, "perangkat": dev.upper(), "ulang_ke": j + 1, "waktu_ms": v}
                   for j, v in enumerate(t)]
        print(f"  {label:<11} {dev.upper()}  median {r['median_ms']:8.3f} ms  "
              f"[Q1 {r['q1_ms']:.3f}, Q3 {r['q3_ms']:.3f}, min {r['min_ms']:.3f}, maks {r['maks_ms']:.3f}]",
              flush=True)
    torch.set_flush_denormal(FLUSH_DENORMAL)
    pd.DataFrame(ringkasan).to_csv(OUT / "ringkasan_latensi.csv", index=False, float_format="%.4f")
    pd.DataFrame(mentah).to_csv(OUT / "latensi_mentah.csv", index=False, float_format="%.4f")

    # --- lingkungan
    env = {
        "tanggal": datetime.now().isoformat(timespec="seconds"),
        "os": platform.platform(),
        "cpu": nama_cpu(),
        "cpu_logis": os.cpu_count(),
        "status_daya": daya,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "opencv": cv2.__version__,
        "gpu": torch.cuda.get_device_name(0) if GPU else None,
        "N_THREAD_CPU": N_THREAD_CPU,
        "thread_aktual": {"torch": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads(),
                          "cv2": cv2.getNumThreads(), "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
                          "MKL_NUM_THREADS": os.environ["MKL_NUM_THREADS"]},
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "flush_denormal_cpu": FLUSH_DENORMAL,
        "pembanding_tanpa_flush": [NAMA[m] for m in PEMBANDING_TANPA_FLUSH],
        "presisi": PRESISI,
        "ukuran_batch": BATCH,
        "ukuran_frame": {"lebar": W, "tinggi": H},
        "sumber_frame": sumber,
        "n_pemanasan": N_PEMANASAN,
        "n_ulang": N_ULANG,
        "jeda_antar_blok_detik": JEDA_DETIK,
        "timer": "time.perf_counter_ns",
        "mode": "model.eval() + torch.inference_mode()",
        "batas_ukur": {"CLAHE": "BGR->LAB, CLAHE kanal L, LAB->BGR (createCLAHE di luar timer); CPU saja",
                       "DL": "satu forward pass, tensor sudah di perangkat tujuan; "
                             "GPU: cuda.synchronize sebelum & sesudah tiap pengulangan"},
        "bobot": {NAMA[m]: {"path": str(L6B.METODE[m]["repo"] / L6B.METODE[m]["bobot"]),
                            "sha256": L6B.sha256(L6B.METODE[m]["repo"] / L6B.METODE[m]["bobot"]),
                            "pemuatan": L6B.METODE[m]["info_kunci"],
                            "keluaran_dipakai": L6B.METODE[m]["keluaran"]} for m in DL},
        "zerodce_scale_factor": model["zerodce"]["cpu"].scale_factor,
        "sci_indeks_keluaran": "(i, r)[1] = r",
        "ruas_indeks_keluaran": "u_list[-1] (indeks -1 dari 4 elemen = keluaran denoise NRM)",
        "clahe": {"ruang_warna": "CIELAB, kanal L", "clip_limit": L6A.CLIP_LIMIT,
                  "tile_grid": list(L6A.TILE_GRID), "urutan_kanal_masukan": "BGR (cv2.COLOR_BGR2LAB)"},
        "fvcore_operasi_tidak_dihitung": {NAMA[m]: tak_dihitung[m] for m in DL},
        "pemeriksaan_kebenaran": {NAMA[m]: v for m, v in cek.items()},
        "sumber_kode": {"6a": str(SKRIP_6A), "6b": str(SKRIP_6B)},
    }
    (OUT / "lingkungan.json").write_text(json.dumps(env, indent=2, ensure_ascii=False, default=str),
                                         encoding="utf-8")
    print(f"\nSelesai. Keluaran: {OUT}")


if __name__ == "__main__":
    main()
