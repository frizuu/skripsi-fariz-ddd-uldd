# -*- coding: utf-8 -*-
"""
Kompleksitas komputasi ARSITEKTUR KLASIFIKASI (RM2, Subbab 3.10.2.1-3.10.2.3) + total per konfigurasi

Mengukur kolom KLASIFIKASI Tabel 3.18/3.19: jumlah parameter, GFLOPs, latensi CPU (acuan) dan
latensi GPU (pendukung) untuk MobileNetV4-Conv-S, FastViT-T8, EfficientViT-M0, masing-masing
untuk masukan RGB (3 kanal) dan IR (1 kanal). Lalu digabung dengan keluaran Langkah 7
(enhancement) menjadi total 18 konfigurasi (Persamaan 3.11-3.14).

Protokol identik dengan langkah7_latensi_enhancement.py:
  potongan wajah 224x224 ternormalisasi, batch 1, FP32, model.eval(), torch.inference_mode(),
  50 pemanasan, R = 200 pengulangan -> median (+Q1, Q3, min, maks), time.perf_counter_ns(),
  4 thread CPU, flush-denormal aktif, cudnn.benchmark = False, torch.cuda.synchronize()
  sebelum & sesudah tiap pengulangan GPU, jeda 10 dtk antar blok.
  Yang diukur hanya satu forward pass pada tensor yang sudah ada di perangkat tujuan.

Bobot: terbaik.pt fold 0 hasil pelatihan (Drive), kondisi 'rgb_degradasi' untuk 3 kanal dan 'ir'
untuk 1 kanal. Kondisi RGB lain memakai arsitektur & ukuran masukan identik, jadi komputasinya
sama. FastViT-T8 direparameterisasi (timm.utils.reparameterize_model) sebelum diukur, sesuai
3.10.2.2; bentuk tanpa reparameterisasi ikut diukur sebagai pembanding. Arsitektur lain diukur
apa adanya (tanpa fusi BN), sesuai naskah.

Pemakaian (python dari UL-DD\\.venv):
  python latensi_klasifikasi.py
"""
import os

N_THREAD_CPU = 4                      # SAMA dengan Langkah 7
os.environ["OMP_NUM_THREADS"] = str(N_THREAD_CPU)
os.environ["MKL_NUM_THREADS"] = str(N_THREAD_CPU)

import copy
import ctypes
import hashlib
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from timm.utils import reparameterize_model

ULDD = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))
HASIL_DRIVE = Path(os.environ.get("ULDD_DRIVE", r"G:\My Drive\skripsi_uldd")) / "hasil"
HASIL_LOKAL = ULDD / "Train_Model" / "hasil_colab"          # prediksi_uji.csv (tanpa *.pt)
CROP = ULDD / "dataset_siap_latih" / "crop"
ENH = ULDD / "enhacement" / "hasil_latensi_enhancement"
OUT = Path(__file__).resolve().parent

N_PEMANASAN = 50
N_ULANG = 200
JEDA_DETIK = 10
FLUSH_DENORMAL = True
CUDNN_BENCHMARK = False
FOLD_BOBOT = 0
N_CEK_PREDIKSI = 16                    # sampel uji fold 0 untuk verifikasi pemuatan bobot
TOL_PROB = 2e-2                        # maks; asli = autocast FP16 di T4, di sini FP16 di GTX 1650
TOL_PROB_MEDIAN = 2e-3                 # median; salah muat bobot memberi selisih jauh lebih besar
UKURAN = 224

torch.set_num_threads(N_THREAD_CPU)
torch.set_num_interop_threads(1)
cv2.setNumThreads(N_THREAD_CPU)
torch.set_flush_denormal(FLUSH_DENORMAL)
torch.backends.cudnn.benchmark = CUDNN_BENCHMARK

ARSITEKTUR = {"mobilenetv4_conv_s": "MobileNetV4-Conv-S", "fastvit_t8": "FastViT-T8",
              "efficientvit_m0": "EfficientViT-M0"}
MASUKAN = {"rgb": ("rgb_degradasi", 3), "ir": ("ir", 1)}
MEAN = {3: (0.485, 0.456, 0.406), 1: (0.449,)}
STD = {3: (0.229, 0.224, 0.225), 1: (0.226,)}
KONDISI_K = [("ir", "IR", None), ("rgb_degradasi", "RGB tanpa pengolahan", None),
             ("rgb_clahe", "RGB + CLAHE", "CLAHE"), ("rgb_zerodce", "RGB + Zero-DCE++", "Zero-DCE++"),
             ("rgb_sci", "RGB + SCI", "SCI"), ("rgb_ruas", "RGB + RUAS", "RUAS")]
GPU = torch.device("cuda") if torch.cuda.is_available() else None
CPU = torch.device("cpu")


# ---------------------------------------------------------------- utilitas (sama dengan Langkah 7)
def ringkas(ms):
    q1, med, q3 = np.percentile(ms, [25, 50, 75])
    return dict(median_ms=med, q1_ms=q1, q3_ms=q3, min_ms=ms.min(), maks_ms=ms.max(), n=len(ms))


def ukur(fungsi, sinkron):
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
    except Exception as e:
        return None, {}, f"fvcore gagal: {e!r}"


def persen_denormal(model):
    bit = torch.cat([p.detach().flatten().float() for p in model.parameters()]).view(torch.int32)
    d = ((bit >> 23) & 0xFF == 0) & (bit & 0x7FFFFF != 0)
    return float(100 * d.float().mean())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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


# ---------------------------------------------------------------- model & masukan
def muat_model(ars, kondisi, kanal):
    p = HASIL_DRIVE / ars / kondisi / f"fold{FOLD_BOBOT}" / "terbaik.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if ck["in_chans"] != kanal or ck["kondisi"] != kondisi or ck["reparameterisasi"]:
        raise SystemExit(f"checkpoint tidak sesuai harapan: {p}")
    model = timm.create_model(ck["nama_timm"], pretrained=False, num_classes=2, in_chans=kanal)
    model.load_state_dict(ck["model"], strict=True)
    info = dict(path=str(p), sha256=sha256(p), nama_timm=ck["nama_timm"], epoch=ck["epoch"],
                in_chans=ck["in_chans"], kondisi=ck["kondisi"], fold=ck["fold"])
    return model.eval(), info


def baca_crop(kondisi, kode, m, kanal):
    p = CROP / kondisi / kode / f"{int(m):05d}.png"
    flag = cv2.IMREAD_GRAYSCALE if kanal == 1 else cv2.IMREAD_COLOR
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), flag)
    if kanal == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)        # urutan kanal = dekode pelatihan (RGB)
        x = torch.from_numpy(img).permute(2, 0, 1)
    else:
        x = torch.from_numpy(img).unsqueeze(0)
    return x


def normalisasi(x_u8, kanal):
    x = x_u8.float().div(255)
    mean = torch.tensor(MEAN[kanal]).view(1, -1, 1, 1)
    std = torch.tensor(STD[kanal]).view(1, -1, 1, 1)
    return (x - mean) / std


def cek_prediksi(model, ars, kondisi, kanal):
    """Bandingkan prob_drowsy model termuat dengan prediksi_uji.csv asli.

    Prediksi asli dihitung di GPU dengan autocast FP16, jadi pembandingan utama memakai presisi yang
    sama (FP16 di GPU). Selisih FP32 CPU ikut dicatat: selisih ~1e-2 itu efek presisi, bukan salah muat.
    """
    pu = pd.read_csv(HASIL_LOKAL / ars / kondisi / f"fold{FOLD_BOBOT}" / "prediksi_uji.csv")
    s = pu.sample(n=N_CEK_PREDIKSI, random_state=2026)
    x = normalisasi(torch.stack([baca_crop(kondisi, r.kode, r.m, kanal) for r in s.itertuples()]), kanal)
    asli = s.prob_drowsy.values
    with torch.inference_mode():
        p32 = torch.softmax(model(x), dim=1)[:, 1].numpy()
        if GPU:
            mg = copy.deepcopy(model).to(GPU)
            with torch.autocast("cuda", dtype=torch.float16):
                p16 = torch.softmax(mg(x.to(GPU)).float(), dim=1)[:, 1].cpu().numpy()
            del mg
        else:
            p16 = p32
    d16, d32 = np.abs(p16 - asli), np.abs(p32 - asli)
    return dict(n=N_CEK_PREDIKSI, presisi_acuan="FP16 autocast GPU" if GPU else "FP32 CPU",
                maks_selisih_prob=float(d16.max()), median_selisih_prob=float(np.median(d16)),
                maks_selisih_prob_fp32_cpu=float(d32.max()),
                pred_sama=int(((p16 >= 0.5).astype(int) == s.pred.values).sum()),
                lulus=bool(d16.max() <= TOL_PROB and np.median(d16) <= TOL_PROB_MEDIAN))


# ---------------------------------------------------------------- utama
def main():
    daya = status_daya()
    print(f"Daya: {daya} | thread torch={torch.get_num_threads()}, interop={torch.get_num_interop_threads()}"
          f" | GPU: {torch.cuda.get_device_name(0) if GPU else '-'}")
    if daya != "charger terpasang":
        print("PERINGATAN: charger tidak terdeteksi - latensi bisa lebih lambat/tidak stabil.")

    model, info, cek, komp = {}, {}, {}, []
    blok = []
    for ars, nama in ARSITEKTUR.items():
        for jenis, (kondisi, kanal) in MASUKAN.items():
            kunci = f"{ars}_{jenis}"
            m_latih, inf = muat_model(ars, kondisi, kanal)
            c = cek_prediksi(m_latih, ars, kondisi, kanal)
            print(f"[{nama} {jenis.upper()}] epoch {inf['epoch']} | cek prediksi ({c['presisi_acuan']}): "
                  f"selisih maks {c['maks_selisih_prob']:.2e}, median {c['median_selisih_prob']:.2e} "
                  f"(FP32 CPU maks {c['maks_selisih_prob_fp32_cpu']:.2e}), pred sama {c['pred_sama']}/{c['n']} -> "
                  f"{'LULUS' if c['lulus'] else 'GAGAL'}")
            if not c["lulus"]:
                raise SystemExit("pemuatan bobot tidak mereproduksi prediksi asli - pengukuran dihentikan")

            # masukan latensi: potongan nyata (A_A/00600) dari kondisi yang sama, sudah ternormalisasi
            x_cpu = normalisasi(baca_crop(kondisi, "A_A", 600, kanal).unsqueeze(0), kanal).contiguous()
            n_param_latih = sum(p.numel() for p in m_latih.parameters())

            varian = [("inferensi", m_latih)]
            if ars == "fastvit_t8":
                m_rep = reparameterize_model(m_latih).eval()
                with torch.inference_mode():
                    d = float((m_rep(x_cpu) - m_latih(x_cpu)).abs().max())
                c["maks_selisih_logit_reparam"] = d
                print(f"    reparameterisasi: selisih logit maks {d:.2e}")
                varian = [("inferensi", m_rep), ("tanpa_reparameterisasi", m_latih)]

            for bentuk, mc in varian:
                mc = mc.to(CPU).eval()
                mg = copy.deepcopy(mc).to(GPU).eval() if GPU else None
                x_gpu = x_cpu.to(GPU) if GPU else None
                with torch.inference_mode():
                    yc = mc(x_cpu)
                    yg = mg(x_gpu) if GPU else None
                if tuple(yc.shape) != (1, 2) or not torch.isfinite(yc).all():
                    raise SystemExit(f"keluaran tidak valid: {nama} {jenis} {bentuk}")
                n_param = sum(p.numel() for p in mc.parameters())
                gf, tak, galat = hitung_flops(mc, x_cpu)
                den = persen_denormal(mc)
                komp.append(dict(arsitektur=nama, masukan=jenis.upper(), kanal=kanal, bentuk=bentuk,
                                 parameter=n_param, parameter_saat_latih=n_param_latih,
                                 gflops=None if gf is None else round(gf, 4),
                                 persen_bobot_denormal=round(den, 4),
                                 catatan=galat or ("operasi tidak dihitung fvcore: " + (
                                     ", ".join(f"{k} x{v}" for k, v in sorted(tak.items())) or "tidak ada"))))
                cek.setdefault(kunci, c)[f"maks_selisih_cpu_gpu_{bentuk}"] = \
                    float((yc - yg.cpu()).abs().max()) if GPU else None
                print(f"    {bentuk:<22} parameter {n_param:>9,}  GFLOPs {gf:.4f}  denormal {den:.3f}%")
                label = nama if bentuk == "inferensi" else f"{nama} (tanpa reparameterisasi)"
                blok.append((label, jenis.upper(), "CPU", lambda mc=mc, x=x_cpu: mc(x), False))
                if GPU:
                    blok.append((label, jenis.upper(), "GPU", lambda mg=mg, x=x_gpu: mg(x), True))
            info[kunci] = inf
    pd.DataFrame(komp).to_csv(OUT / "kompleksitas_klasifikasi.csv", index=False)

    # --- latensi
    print(f"\nLatensi ({N_PEMANASAN} pemanasan, R = {N_ULANG}, jeda {JEDA_DETIK} dtk antar blok):")
    ringkasan, mentah = [], []
    for i, (label, jenis, dev, fungsi, sinkron) in enumerate(blok):
        if i:
            time.sleep(JEDA_DETIK)
        with torch.inference_mode():
            t = ukur(fungsi, sinkron)
        r = ringkas(t)
        ringkasan.append(dict(arsitektur=label, masukan=jenis, perangkat=dev, **r))
        mentah += [dict(arsitektur=label, masukan=jenis, perangkat=dev, ulang_ke=j + 1, waktu_ms=v)
                   for j, v in enumerate(t)]
        print(f"  {label:<40} {jenis:<3} {dev}  median {r['median_ms']:8.3f} ms  "
              f"[Q1 {r['q1_ms']:.3f}, Q3 {r['q3_ms']:.3f}, min {r['min_ms']:.3f}, maks {r['maks_ms']:.3f}]",
              flush=True)
    rk = pd.DataFrame(ringkasan)
    rk.to_csv(OUT / "ringkasan_latensi_klasifikasi.csv", index=False, float_format="%.4f")
    pd.DataFrame(mentah).to_csv(OUT / "latensi_mentah_klasifikasi.csv", index=False, float_format="%.4f")

    # --- total per konfigurasi (Persamaan 3.11-3.14; Tabel 3.18 & 3.19)
    enh_lat = pd.read_csv(ENH / "ringkasan_latensi.csv")
    enh_kom = pd.read_csv(ENH / "kompleksitas_enhancement.csv").set_index("metode")
    kom = pd.DataFrame(komp)
    kom = kom[kom.bentuk == "inferensi"].set_index(["arsitektur", "masukan"])
    rk_i = rk.set_index(["arsitektur", "masukan", "perangkat"])
    baris, k = [], 0
    for kondisi, nama_kond, metode in KONDISI_K:
        for nama in ARSITEKTUR.values():
            k += 1
            jenis = "IR" if kondisi == "ir" else "RGB"
            r = dict(kode=f"K{k:02d}", kondisi=nama_kond, arsitektur=nama)
            if metode is None:
                p_e, f_e, l_cpu_e, l_gpu_e, gpu_e_ket = 0, 0.0, 0.0, 0.0, ""
            else:
                p_e = None if metode == "CLAHE" else int(enh_kom.loc[metode, "parameter"])
                f_e = None if metode == "CLAHE" else float(enh_kom.loc[metode, "gflops"])
                l_cpu_e = float(enh_lat[(enh_lat.metode == metode) & (enh_lat.perangkat == "CPU")].median_ms.iloc[0])
                if metode == "CLAHE":
                    l_gpu_e, gpu_e_ket = l_cpu_e, "enhancement diukur di CPU"
                else:
                    l_gpu_e = float(enh_lat[(enh_lat.metode == metode) & (enh_lat.perangkat == "GPU")].median_ms.iloc[0])
                    gpu_e_ket = ""
            p_k = int(kom.loc[(nama, jenis), "parameter"])
            f_k = float(kom.loc[(nama, jenis), "gflops"])
            l_cpu_k = float(rk_i.loc[(nama, jenis, "CPU"), "median_ms"])
            l_gpu_k = float(rk_i.loc[(nama, jenis, "GPU"), "median_ms"]) if GPU else None
            r.update(parameter_enh=p_e, parameter_kls=p_k,
                     parameter_total=None if p_e is None else p_e + p_k,
                     gflops_enh=f_e, gflops_kls=round(f_k, 4),
                     gflops_total=None if f_e is None else round(f_e + f_k, 4),
                     latensi_cpu_enh_ms=l_cpu_e, latensi_cpu_kls_ms=l_cpu_k, latensi_cpu_total_ms=l_cpu_e + l_cpu_k,
                     latensi_gpu_enh_ms=l_gpu_e, latensi_gpu_kls_ms=l_gpu_k,
                     latensi_gpu_total_ms=None if l_gpu_k is None else l_gpu_e + l_gpu_k,
                     keterangan_gpu=gpu_e_ket)
            baris.append(r)
    tot = pd.DataFrame(baris)
    tot.to_csv(OUT / "kompleksitas_konfigurasi.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print("\nTotal per konfigurasi:")
    print(tot[["kode", "kondisi", "arsitektur", "parameter_total", "gflops_total",
               "latensi_cpu_total_ms", "latensi_gpu_total_ms"]].round(3).to_string(index=False))

    # --- lingkungan
    env = {
        "tanggal": datetime.now().isoformat(timespec="seconds"),
        "os": platform.platform(), "cpu": nama_cpu(), "cpu_logis": os.cpu_count(), "status_daya": daya,
        "python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "opencv": cv2.__version__,
        "gpu": torch.cuda.get_device_name(0) if GPU else None,
        "N_THREAD_CPU": N_THREAD_CPU,
        "thread_aktual": {"torch": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads(),
                          "cv2": cv2.getNumThreads(), "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
                          "MKL_NUM_THREADS": os.environ["MKL_NUM_THREADS"]},
        "cudnn_benchmark": torch.backends.cudnn.benchmark, "flush_denormal_cpu": FLUSH_DENORMAL,
        "presisi": "FP32", "ukuran_batch": 1, "ukuran_masukan": [UKURAN, UKURAN],
        "masukan_latensi": "potongan nyata A_A/00600.png dari kondisi bobot, ternormalisasi seperti pelatihan",
        "n_pemanasan": N_PEMANASAN, "n_ulang": N_ULANG, "jeda_antar_blok_detik": JEDA_DETIK,
        "timer": "time.perf_counter_ns", "mode": "model.eval() + torch.inference_mode()",
        "batas_ukur": "satu forward pass, tensor sudah di perangkat tujuan; GPU: cuda.synchronize sebelum & sesudah",
        "reparameterisasi": "FastViT-T8 saja (timm.utils.reparameterize_model); arsitektur lain tanpa fusi BN",
        "fvcore_konvensi": "1 MAC = 1 FLOP",
        "bobot": info, "pemeriksaan_kebenaran": cek,
        "sumber_enhancement": str(ENH),
    }
    (OUT / "lingkungan_klasifikasi.json").write_text(json.dumps(env, indent=2, ensure_ascii=False, default=str),
                                                     encoding="utf-8")
    print(f"\nSelesai. Keluaran: {OUT}")


if __name__ == "__main__":
    main()
