# -*- coding: utf-8 -*-
"""
LANGKAH 8c bagian 2 - Tes kode pelatihan UL-DD di Google Colab (GPU T4)

Dipanggil oleh notebook 00_persiapan_dan_uji.ipynb; notebook tidak berisi logika tes.
Setiap tes mengembalikan (nama, "LULUS"/"GAGAL", rincian). Semua keluaran tes ditulis ke
<DRIVE_ROOT>/hasil_uji/, tidak pernah ke <DRIVE_ROOT>/hasil/.

Fungsi publik
  cek_lingkungan(gpu_wajib)                versi paket, nvidia-smi, CPU, RAM, disk, sha256 modul; galat bila bukan T4
  checksum_acuan(dir_data, paksa)          buat_checksum_dasar + verifikasi tar di Drive bila acuan sudah ada
  periksa_semua_arsip(dir_data, dir_meta)  periksa_arsip x 6 -> meta/isi_arsip.json, tabel LULUS/GAGAL
  KonteksUji(drive_root, gpu_wajib)        path, data mini (30 baris pertama per kode), konfigurasi tes
  jalankan_semua(ktx)                      tes 01-12, tabel ringkas, hapus berkas .pt di hasil_uji/
  tampilkan_gambar(ktx)                    grid augmentasi IR & RGB (pemeriksaan visual)
  perbarui_penanda_lulus(dir_meta, hasil, ktx)   tulis/hapus meta/uji_kode_lulus.json
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import warnings
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pelatihan_uldd as P  # noqa: E402

LULUS, GAGAL = "LULUS", "GAGAL"
VERSI_TIMM = "1.0.30"
KONDISI_MINI = ("ir", "rgb_clahe")
N_PER_KODE = 30                 # data mini: 30 baris pertama per kode (+-870 sampel, 16 subjek)
NAMA_PENANDA = "uji_kode_lulus.json"
TOL_LOSS = 2e-3                 # derau numerik CUDA yang masih diterima (tes resume & reprodusibilitas)
TOL_METRIK = 0.02
KOLOM_LOG_SPEK = ["epoch", "lr_akhir", "loss_latih", "loss_val", "mcc_val", "ba_val", "f1_val", "durasi_s",
                  "tunggu_data_s", "citra_per_s", "vram_puncak_mib", "langkah_nonfinite", "suhu_gpu_maks"]
KUNCI_METRIK = ["mcc", "balanced_accuracy", "f1", "presisi", "recall", "spesifisitas", "akurasi", "pr_auc",
                "roc_auc", "confusion_matrix"]
KUNCI_SELESAI = ["epoch_terbaik", "mcc_val_terbaik", "early_stopping", "n_epoch", "durasi_s", "tunggu_data_total_s",
                 "gpu", "versi_paket", "sha256_modul", "sha256_tar"]
CROP_UJI = [(10, 17, 190, 200), (0, 0, 195, 205), (24, 36, 200, 188), (40, 3, 184, 221)]   # (i, j, h, w)


# ============================================================================ utilitas
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dev():
    return torch.device("cuda")


def _acak(n, c, dev):
    g = torch.Generator(device=dev).manual_seed(P.BENIH)
    return torch.rand(n, c, P.UKURAN, P.UKURAN, generator=g, device=dev)


def _citra_halus(n, c, dev):
    """Citra sintetis halus di [0, 1] (jumlah sinusoid), mirip gradien citra alami."""
    g = torch.Generator().manual_seed(P.BENIH)
    yy, xx = torch.meshgrid(torch.arange(P.UKURAN, dtype=torch.float32),
                            torch.arange(P.UKURAN, dtype=torch.float32), indexing="ij")
    out = torch.empty(n * c, P.UKURAN, P.UKURAN)
    for b in range(n * c):
        f = torch.rand(4, generator=g) * 3 + 0.5
        ph = torch.rand(2, generator=g) * 2 * np.pi
        out[b] = (0.5 + 0.25 * torch.sin(2 * np.pi * (f[0] * xx + f[1] * yy) / P.UKURAN + ph[0])
                  + 0.25 * torch.cos(2 * np.pi * (f[2] * xx - f[3] * yy) / P.UKURAN + ph[1]))
    return out.view(n, c, P.UKURAN, P.UKURAN).to(dev)


def _param(daftar, dev):
    """daftar: [(i, j, h, w, sudut_derajat, flip), ...] per sampel -> dict parameter augmentasi eksplisit."""
    a = np.asarray([d[:5] for d in daftar], np.float64)

    def t(k):
        return torch.tensor(a[:, k], dtype=torch.float64, device=dev)

    return dict(i=t(0), j=t(1), h=t(2), w=t(3), sudut=t(4),
                flip=torch.tensor([bool(d[5]) for d in daftar], device=dev))


def _mean_std(kanal, dev):
    mean, std = (P.MEAN_IR, P.STD_IR) if kanal == 1 else (P.MEAN_RGB, P.STD_RGB)
    return (torch.tensor(mean, device=dev).view(1, -1, 1, 1), torch.tensor(std, device=dev).view(1, -1, 1, 1))


def _cek_teks(cek):
    return "; ".join(f"{n}: {'ya' if v else 'TIDAK'}" for n, v in cek.items())


def _tabel(df):
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 90):
        print(df.to_string(index=False))


# ============================================================================ sel 4-6 notebook
def cek_lingkungan(gpu_wajib="T4"):
    """Tampilkan lingkungan; galat bila GPU bukan gpu_wajib atau timm bukan versi yang dipasang."""
    info = P.info_lingkungan()
    print("Versi paket:")
    for k in ("python", "torch", "torchvision", "timm", "numpy", "opencv", "pandas", "cuda_torch", "cudnn"):
        print(f"  {k:12} {info.get(k)}")
    r = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    print(r.stdout or r.stderr)
    vm = psutil.virtual_memory()
    du = shutil.disk_usage("/content" if Path("/content").exists() else "/")
    print(f"nproc {os.cpu_count()} | RAM total {vm.total / 2 ** 30:.1f} GB, tersedia {vm.available / 2 ** 30:.1f} GB | "
          f"disk total {du.total / 1e9:.0f} GB, kosong {du.free / 1e9:.0f} GB")
    kode = Path(P.__file__).resolve().parent
    for n in ("pelatihan_uldd.py", "monitor.py", "uji_pelatihan_uldd.py"):
        print(f"sha256 {n:24} {_sha(kode / n)}")
    P.cek_gpu(SimpleNamespace(gpu_wajib=gpu_wajib))
    if info.get("timm") != VERSI_TIMM:
        raise RuntimeError(f"timm terimpor versi {info.get('timm')}, harus {VERSI_TIMM}. "
                           f"Runtime > Restart session, lalu Run all lagi.")
    return info


def checksum_acuan(dir_data, paksa=False):
    """buat_checksum_dasar; bila acuan sudah ada (mis. dihitung dari tar asli di laptop), keenam tar di Drive
    diverifikasi terhadapnya. Kembalian: daftar arsip yang tidak cocok / tidak tercatat (kosong = aman)."""
    dir_data = Path(dir_data)
    sudah_ada = (dir_data / P.NAMA_CHECKSUM).is_file() and not paksa
    cs = P.buat_checksum_dasar(dir_data, paksa=paksa)
    if sudah_ada:
        print("[checksum] acuan sudah ada -> SHA-256 keenam tar di Drive dihitung dan dicocokkan ...")
    baris, masalah = [], []
    for n in sorted(f"{k}.tar" for k in P.KONDISI_SEMUA):
        r = dict(arsip=n, ukuran_byte=(dir_data / n).stat().st_size, sha256=cs.get(n))
        if r["sha256"] is None:
            r["cocok"] = "TIDAK TERCATAT"
            masalah.append(n)
        elif sudah_ada:
            sha = P.sha256_berkas(dir_data / n, print)
            r["cocok"] = "ya" if sha == r["sha256"] else f"TIDAK (Drive {sha[:16]}...)"
            if sha != r["sha256"]:
                masalah.append(n)
        else:
            r["cocok"] = "baru dihitung"
        baris.append(r)
    _tabel(pd.DataFrame(baris))
    print("\nCatatan: kolom ukuran_byte boleh dicocokkan dengan Properties > Size (byte) berkas yang sama di laptop. "
          "Ini opsional: kerusakan isi juga tertangkap oleh pemeriksaan struktur (sel berikutnya) dan oleh "
          "verifikasi SHA-256 setiap kali cache dibangun.")
    if masalah:
        print(f"\n!! Arsip tidak cocok dengan acuan / tidak tercatat: {masalah}. Unggah ulang arsip itu (atau, bila "
              f"acuannya yang salah, set PAKSA_CHECKSUM_BARU = True).")
    return masalah


def periksa_semua_arsip(dir_data, dir_meta):
    """periksa_arsip untuk keenam arsip -> meta/isi_arsip.json. Kembalian: nama arsip yang GAGAL."""
    meta = P.muat_meta(SimpleNamespace(dir_meta=Path(dir_meta)))
    hasil = [P.periksa_arsip(Path(dir_data) / f"{k}.tar", k, meta.manifest) for k in P.KONDISI_SEMUA]
    P.simpan_isi_arsip(hasil, dir_meta)
    _tabel(pd.DataFrame([dict(arsip=h["nama"], status=LULUS if h["lulus"] else GAGAL, n_png=h["n_png"],
                              awalan=h["awalan"], hilang=h["n_hilang"], ekstra=h["n_ekstra"], ganda=h["n_duplikat"],
                              sampel_ok=f"{sum(s['ok'] for s in h['sampel_dekode'])}/{len(h['sampel_dekode'])}",
                              masalah="; ".join(h["masalah"]) or "-") for h in hasil]))
    gagal = [h["nama"] for h in hasil if not h["lulus"]]
    if gagal:
        print(f"\n!! Buat ulang dan unggah ulang arsip berikut, lalu jalankan notebook ini lagi: {gagal}")
    return gagal


# ============================================================================ konteks tes
class KonteksUji:
    """Path, meta, data mini, dan konfigurasi tes. Semua keluaran tes di <drive_root>/hasil_uji/tes/."""

    def __init__(self, drive_root, gpu_wajib="T4", dir_lokal="/content/data_lokal_uji", dir_tmp="/content/uji_tmp"):
        self.root = Path(drive_root)
        self.gpu_wajib = gpu_wajib
        self.dir_data, self.dir_meta = self.root / "data", self.root / "meta"
        self.dir_uji = self.root / "hasil_uji"
        self.dir_tes = self.dir_uji / "tes"
        self.dir_lokal, self.dir_tmp = Path(dir_lokal), Path(dir_tmp)
        hasil_asli = self.root / "hasil"
        if self.dir_tes == hasil_asli or hasil_asli in self.dir_tes.parents:
            raise RuntimeError("keluaran tes tidak boleh berada di folder hasil/")
        self.meta = P.muat_meta(self.cfg())
        urut = self.meta.manifest.groupby("kode", sort=False).cumcount().to_numpy()
        self.subset = np.flatnonzero(urut < N_PER_KODE).astype(np.int64)
        self.vram = {}
        self.gambar = []
        self.status_resume = {}

    def cfg(self, nama="umum", **kw):
        kw.setdefault("hapus_tar_lokal", False)        # tar lokal disimpan agar cache mini cepat dibangun ulang
        return P.Konfigurasi(dir_data=self.dir_data, dir_meta=self.dir_meta, dir_hasil=self.dir_tes / nama,
                             dir_lokal=self.dir_lokal, gpu_wajib=self.gpu_wajib, **kw)

    def cfg_mini(self, nama, **kw):
        return self.cfg(nama, indeks_subset_uji=self.subset, **kw)

    def cache_mini(self, kondisi):
        return P.siapkan_kondisi(kondisi, self.cfg(), meta=self.meta, indeks_subset=self.subset)

    def bagian_mini(self, fold, bagian):
        return np.intersect1d(P.indeks_fold(self.meta, fold, (bagian,))[bagian], self.subset)

    def ringkasan(self):
        man = self.meta.manifest.iloc[self.subset]
        teks = [f"data mini: {len(self.subset)} sampel, {man.kode.nunique()} kode, {man.subjek.nunique()} subjek"]
        for b in P.BAGIAN:
            ix = self.bagian_mini(0, b)
            teks.append(f"fold 0 {b}: {len(ix)} (drowsy {int(self.meta.label[ix].sum())})")
        return "; ".join(teks)


# ============================================================================ kerangka tes
DAFTAR_TES = []


def tes(nama):
    """Bungkus fungsi tes (ktx) -> (ok, rincian) menjadi (nama, LULUS/GAGAL, rincian); galat = GAGAL."""
    def bungkus(f):
        def jalan(ktx):
            t0 = time.perf_counter()
            print(f"\n=== {nama}", flush=True)
            try:
                ok, rincian = f(ktx)
                status = LULUS if ok else GAGAL
            except Exception as e:
                traceback.print_exc(file=sys.stdout)
                status, rincian = GAGAL, f"{type(e).__name__}: {e}"
            finally:
                P.KAIT_UJI = None
                torch.cuda.empty_cache()
            rincian = f"{rincian} [{time.perf_counter() - t0:.0f} s]"
            print(f"--> {status}: {rincian}", flush=True)
            return nama, status, rincian
        jalan.nama = nama
        DAFTAR_TES.append(jalan)
        return jalan
    return bungkus


# ============================================================================ tes augmentasi
@tes("01 Augmentasi: identitas")
def tes_01(ktx):
    dev = _dev()
    x = _citra_halus(4, 3, dev)
    prm = _param([(0, 0, P.UKURAN, P.UKURAN, 0.0, False)] * 4, dev)
    y = P.terapkan_augmentasi(x, prm)
    d = (y - x).abs().max().item()
    grid, masker = P.grid_augmentasi(prm)
    pusat = (2 * torch.arange(P.UKURAN, device=dev, dtype=torch.float32) + 1) / P.UKURAN - 1
    galat_px = (grid[0, 0, :, 0] - pusat).abs().max().item() * P.UKURAN / 2
    return d < 1e-5 and bool(masker.all()), (f"selisih maks {d:.2e} (batas 1e-5); galat koordinat maks "
                                            f"{galat_px:.1e} piksel; masker penuh: {bool(masker.all())}")


@tes("02 Augmentasi: crop vs torchvision resized_crop")
def tes_02(ktx):
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.v2 import functional as TF
    dev = _dev()
    x = _acak(len(CROP_UJI), 3, dev)
    y = P.terapkan_augmentasi(x, _param([(i, j, h, w, 0.0, False) for i, j, h, w in CROP_UJI], dev))
    ref = torch.stack([TF.resized_crop(x[b], i, j, h, w, [P.UKURAN, P.UKURAN],
                                       interpolation=InterpolationMode.BILINEAR, antialias=False)
                       for b, (i, j, h, w) in enumerate(CROP_UJI)])
    d = (y - ref).abs()
    dm = d.max().item()
    return dm < 1e-3, (f"selisih maks {dm:.2e} (batas 1e-3), rerata {d.mean().item():.1e}; crop (i,j,h,w) "
                       f"{CROP_UJI}, termasuk crop yang menempel tepi citra")


@tes("03 Augmentasi: flip")
def tes_03(ktx):
    dev = _dev()
    x = _citra_halus(4, 3, dev)
    y = P.terapkan_augmentasi(x, _param([(0, 0, P.UKURAN, P.UKURAN, 0.0, True)] * 4, dev))
    ref = torch.flip(x, dims=[-1])
    d = (y - ref).abs().max().item()
    return d < 1e-5, (f"selisih maks terhadap torch.flip {d:.2e} (batas 1e-5, pembulatan float32); "
                      f"identik bit-per-bit: {torch.equal(y, ref)}")


@tes("04 Augmentasi: rotasi vs torchvision rotate")
def tes_04(ktx):
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.v2 import functional as TF
    dev = _dev()
    th = 7.0
    x = _acak(4, 3, dev)
    y = P.terapkan_augmentasi(x, _param([(0, 0, P.UKURAN, P.UKURAN, th, False)] * 4, dev))
    dalam = (slice(None), slice(None), slice(3, -3), slice(3, -3))
    mae = {}
    for s in (th, -th):
        ref = TF.rotate(x, s, interpolation=InterpolationMode.BILINEAR, fill=0)
        mae[s] = (y - ref)[dalam].abs().mean().item()
    pojok = torch.stack([y[..., :3, :3], y[..., :3, -3:], y[..., -3:, :3], y[..., -3:, -3:]])
    pojok_nol = bool((pojok == 0).all())
    if mae[-th] < mae[th]:
        return False, (f"arah rotasi terbalik: perbaiki tanda θ (MAE terhadap +{th}° {mae[th]:.4f}, "
                       f"terhadap −{th}° {mae[-th]:.4f})")
    return mae[th] < 0.01 and pojok_nol, (f"θ={th}°: MAE area dalam {mae[th]:.4f} (batas 0,01; terhadap arah "
                                          f"berlawanan {mae[-th]:.3f}); sudut kosong = 0 sebelum normalisasi: "
                                          f"{'ya' if pojok_nol else 'TIDAK'}")


def _simpan_grid(x8, aug, path, judul):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(16, 8.8))
    axs = fig.subplots(4, 8)
    for b in range(16):
        r, c = (b // 8) * 2, b % 8
        for rr, img in ((r, x8[b].float() / 255), (r + 1, aug[b])):
            a = axs[rr, c]
            im = img.clamp(0, 1).cpu().numpy()
            if im.shape[0] == 1:
                a.imshow(im[0], cmap="gray", vmin=0, vmax=1)
            else:
                a.imshow(im.transpose(1, 2, 0))
            a.set_xticks([])
            a.set_yticks([])
        axs[r, c].set_ylabel("asli" if c == 0 else "")
        axs[r + 1, c].set_ylabel("augmentasi" if c == 0 else "")
    fig.suptitle(judul)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)


@tes("05 Augmentasi: distribusi parameter & visual")
def tes_05(ktx):
    from torchvision.transforms import RandomResizedCrop
    dev = _dev()
    n = 10000
    g = torch.Generator(device=dev).manual_seed(P.BENIH)
    p = {k: v.cpu().numpy() for k, v in P.ambil_param_augmentasi(n, g, dev).items()}
    A = P.UKURAN ** 2
    skala, rasio = p["h"] * p["w"] / A, p["w"] / p["h"]
    torch.manual_seed(P.BENIH)
    tv = np.array([RandomResizedCrop.get_params(torch.zeros(1, P.UKURAN, P.UKURAN), [0.85, 1.0], [3 / 4, 4 / 3])
                   for _ in range(n)], np.float64)                       # (i, j, h, w)
    skala_tv = tv[:, 2] * tv[:, 3] / A
    cek = {
        "skala efektif di [0,85; 1] (toleransi pembulatan 0,005)": skala.min() >= 0.845 and skala.max() <= 1.0,
        "rasio w/h di [3/4; 4/3] (toleransi pembulatan 0,01)": rasio.min() >= 0.74 and rasio.max() <= 4 / 3 + 0.01,
        "crop di dalam citra": bool((p["i"] >= 0).all() and (p["j"] >= 0).all()
                                    and (p["i"] + p["h"] <= P.UKURAN).all() and (p["j"] + p["w"] <= P.UKURAN).all()),
        "θ di [−10°; 10°]": np.abs(p["sudut"]).max() <= P.SUDUT_MAKS,
        "proporsi flip 0,5 ± 0,02": abs(p["flip"].mean() - 0.5) <= 0.02,
        "rerata skala = torchvision ± 0,003": abs(skala.mean() - skala_tv.mean()) <= 0.003,
    }
    stat = (f"skala {skala.min():.3f}-{skala.max():.3f} (rerata {skala.mean():.4f}, torchvision "
            f"{skala_tv.mean():.4f}); θ {p['sudut'].min():.2f}..{p['sudut'].max():.2f}; flip {p['flip'].mean():.3f}")

    ktx.gambar = []
    for k in KONDISI_MINI:
        cache = ktx.cache_mini(k)
        arr = np.load(cache.path_npy, mmap_mode="r")
        pilih = np.sort(np.random.default_rng(P.BENIH).choice(ktx.subset, 16, replace=False))
        x8 = torch.from_numpy(np.ascontiguousarray(arr[pilih])).to(dev)
        aug = P.terapkan_augmentasi(x8.float() / 255,
                                    P.ambil_param_augmentasi(16, torch.Generator(device=dev).manual_seed(7), dev))
        z = P.praproses_latih(x8, torch.Generator(device=dev).manual_seed(7))
        mean, std = _mean_std(x8.shape[1], dev)
        d = (z * std + mean - aug).abs().max().item()
        cek[f"praproses_latih = augmentasi lalu normalisasi ({k})"] = d < 1e-5
        path = ktx.dir_uji / f"augmentasi_{k}.png"
        _simpan_grid(x8, aug, path, f"{k}: baris ganjil asli, baris genap hasil augmentasi (sebelum normalisasi)")
        ktx.gambar.append(path)
    return all(cek.values()), f"{_cek_teks(cek)}; {stat}; grid: {[str(g) for g in ktx.gambar]}"


# ============================================================================ tes model
@tes("06 Kesetaraan IR 1 kanal (in_chans=1 vs in_chans=3 + repeat)")
def tes_06(ktx):
    dev = _dev()
    x = (_acak(8, 1, dev) - P.MEAN_IR[0]) / P.STD_IR[0]
    ok, rinci = True, []
    for a in P.ARSITEKTUR:
        m1, h1 = P.buat_model(a, 1)
        m3, h3 = P.buat_model(a, 3)
        sd1, sd3 = m1.state_dict(), m3.state_dict()
        kepala_sama = h1 == h3 and all(torch.equal(sd1[k], sd3[k]) for k in P._kunci_kepala(m3))
        m1, m3 = m1.to(dev).eval(), m3.to(dev).eval()
        with torch.no_grad():
            d = (m1(x).float() - m3(x.repeat(1, 3, 1, 1)).float()).abs().max().item()
        ok &= kepala_sama and d < 1e-4
        rinci.append(f"{a}: selisih logit maks {d:.1e} (batas 1e-4), kepala identik {'ya' if kepala_sama else 'TIDAK'}")
        del m1, m3, sd1, sd3
        torch.cuda.empty_cache()
    return ok, "; ".join(rinci)


@tes("07 Model & puncak VRAM, batch 64 FP16 di T4")
def tes_07(ktx):
    dev = _dev()
    ok, rinci = True, []
    ktx.vram = {}
    for a in P.ARSITEKTUR:
        ktx.vram[a] = {}
        for c in (1, 3):
            model = opt = sched = scaler = x = y = None
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                model, _ = P.buat_model(a, c)
                model = model.to(dev).train()
                opt = P.buat_optimizer(model)
                scaler = torch.amp.GradScaler("cuda")
                sched = P.buat_scheduler(opt, 100)
                crit = torch.nn.CrossEntropyLoss(weight=torch.ones(2, device=dev))
                g = torch.Generator(device=dev).manual_seed(P.BENIH)
                x = torch.randint(0, 256, (P.BATCH_LATIH, c, P.UKURAN, P.UKURAN), generator=g, device=dev,
                                  dtype=torch.uint8)
                y = torch.randint(0, 2, (P.BATCH_LATIH,), generator=g, device=dev)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler.step\(\)`")
                    loss = [float(P._langkah_latih(model, opt, scaler, sched, crit, x, y, g)) for _ in range(3)]
                torch.cuda.synchronize()
                alloc = torch.cuda.max_memory_allocated() / 2 ** 20
                res = torch.cuda.max_memory_reserved() / 2 ** 20
                fin = all(np.isfinite(loss))
                ok &= fin
                ktx.vram[a][f"in_chans_{c}"] = dict(alloc_mib=round(alloc, 1), reserved_mib=round(res, 1))
                rinci.append(f"{a} in_chans={c}: {alloc:.0f}/{res:.0f} MiB (alloc/reserved)"
                             + ("" if fin else ", loss non-finite"))
            except torch.OutOfMemoryError:
                ok = False
                rinci.append(f"{a} in_chans={c}: OOM pada batch {P.BATCH_LATIH} (batch TIDAK boleh diturunkan; laporkan)")
            finally:
                model = opt = sched = scaler = x = y = None
                torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
    return ok, "; ".join(rinci) + f"; VRAM total {total:.0f} MiB"


# ============================================================================ tes cache
def _cocokkan_tar(path_npy, ktx, kondisi, cfg, n=20):
    """Bandingkan n baris acak cache mini dengan dekode independen langsung dari tar."""
    p_tar = cfg.dir_lokal / f"{kondisi}.tar"
    if not p_tar.exists():
        p_tar = ktx.dir_data / f"{kondisi}.tar"
    pilih = np.random.default_rng(P.BENIH + 8).choice(ktx.subset, n, replace=False)
    man = ktx.meta.manifest
    cari = {f"{man.kode.iat[i]}/{int(man.m.iat[i]):05d}.png": int(i) for i in pilih}
    arr = np.load(path_npy, mmap_mode="r")
    cocok = ditemukan = 0
    with tarfile.open(p_tar, "r") as tf:
        for m in tf:
            if not m.isfile():
                continue
            i = cari.get("/".join(m.name.split("/")[-2:]))
            if i is None:
                continue
            ditemukan += 1
            img = cv2.imdecode(np.frombuffer(tf.extractfile(m).read(), np.uint8), cv2.IMREAD_UNCHANGED)
            img = img[None] if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
            cocok += int(np.array_equal(arr[i], img))
            if ditemukan == len(cari):
                break
    return cocok, ditemukan


def _uji_checksum_rusak(ktx):
    """Salinan checksum dengan satu karakter diubah (folder sementara lokal) harus memicu ChecksumTidakCocok."""
    tmp = ktx.dir_tmp / "checksum_rusak"
    shutil.rmtree(tmp, ignore_errors=True)
    d_data = tmp / "data"
    d_data.mkdir(parents=True)
    asli = ktx.dir_data / P.NAMA_CHECKSUM
    teks_asli = asli.read_text(encoding="utf-8")
    baris = teks_asli.splitlines()
    for n, b in enumerate(baris):
        if b.split() and b.split()[-1] == "ir.tar":
            baris[n] = ("1" if b[0] == "0" else "0") + b[1:]
    (d_data / P.NAMA_CHECKSUM).write_text("\n".join(baris) + "\n", encoding="utf-8")
    (d_data / "ir.tar").symlink_to(ktx.dir_data / "ir.tar")
    cfg = P.Konfigurasi(dir_data=d_data, dir_meta=ktx.dir_meta, dir_hasil=ktx.dir_tes / "cache_rusak",
                        dir_lokal=tmp / "lokal", gpu_wajib=ktx.gpu_wajib)
    try:
        P.siapkan_kondisi("ir", cfg, meta=ktx.meta, indeks_subset=ktx.subset)
        return False, "tidak ada galat"
    except P.ChecksumTidakCocok as e:
        bersih = not any((tmp / "lokal" / n).exists() for n in ("ir.tar", "ir_uint8.npy", "ir_siap.json"))
        utuh = asli.read_text(encoding="utf-8") == teks_asli
        return bersih and utuh, (f"ChecksumTidakCocok ({str(e)[:70]}...); salinan lokal terhapus: "
                                 f"{'ya' if bersih else 'TIDAK'}; checksum asli utuh: {'ya' if utuh else 'TIDAK'}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@tes("08 Cache: isi = dekode independen, panggilan kedua dilewati, checksum rusak memicu galat")
def tes_08(ktx):
    cfg = ktx.cfg()
    cek, rinci = {}, []
    for k in KONDISI_MINI:
        P.hapus_cache(k, cfg, termasuk_tar=False)           # paksa dekode ulang (tar lokal tetap)
        r1 = P.siapkan_kondisi(k, cfg, meta=ktx.meta, indeks_subset=ktx.subset)
        t0 = time.perf_counter()
        r2 = P.siapkan_kondisi(k, cfg, meta=ktx.meta, indeks_subset=ktx.subset)
        dt = time.perf_counter() - t0
        cek[f"{k}: panggilan kedua dilewati"] = r2.dilewati and not r1.dilewati
        cocok, ditemukan = _cocokkan_tar(r1.path_npy, ktx, k, cfg)
        cek[f"{k}: 20 sampel = dekode independen dari tar"] = cocok == ditemukan == 20
        luar = np.setdiff1d(np.arange(len(ktx.meta.manifest)), ktx.subset)
        luar = np.random.default_rng(P.BENIH).choice(luar, 5, replace=False)
        cek[f"{k}: baris di luar data mini tidak tersentuh"] = int(np.load(r1.path_npy, mmap_mode="r")[np.sort(luar)].max()) == 0
        rinci.append(f"{k}: {cocok}/{ditemukan} cocok, dekode {r1.durasi.get('dekode_s')} s, panggilan kedua {dt:.1f} s")
    ok_rusak, teks_rusak = _uji_checksum_rusak(ktx)
    cek["checksum diubah 1 karakter -> galat"] = ok_rusak
    return all(cek.values()), f"{_cek_teks(cek)}; {'; '.join(rinci)}; {teks_rusak}"


# ============================================================================ tes alur penuh
def _periksa_status(p, harapan):
    if not p.is_file():
        return [f"{p.name} tidak ada"]
    df = pd.read_csv(p)
    m = []
    if list(df.columns) != P.KOLOM_STATUS:
        m.append(f"kolom status_proses.csv {list(df.columns)}")
    if len(df) != len(P.KONDISI_SEMUA) * len(P.FOLD_SEMUA):
        m.append(f"status_proses.csv {len(df)} baris")
    for (k, f), s in harapan.items():
        r = df[(df.kondisi == k) & (df.fold == f)]
        if len(r) != 1 or r.status.iloc[0] != s:
            m.append(f"status {k}/fold{f} = {r.status.tolist()}, harus {s}")
    return m


def _baris_status(p, k, f):
    df = pd.read_csv(p)
    return df[(df.kondisi == k) & (df.fold == f)].iloc[0].to_dict()


def _periksa_folder_proses(d, ktx, n_epoch, fold=0):
    m = []
    for n in ("log_epoch.csv", "terbaik.pt", "prediksi_validasi.csv", "prediksi_uji.csv", "metrik_uji.json",
              "selesai.json", "lingkungan.json", "monitor.csv"):
        if not (d / n).is_file():
            m.append(f"{n} tidak ada")
    for n in ("terakhir.pt", "galat.txt"):
        if (d / n).exists():
            m.append(f"{n} masih ada")
    if m:
        return m
    log = pd.read_csv(d / "log_epoch.csv")
    if list(log.columns[:len(KOLOM_LOG_SPEK)]) != KOLOM_LOG_SPEK:
        m.append(f"kolom log_epoch.csv {list(log.columns)}")
    if log.epoch.tolist() != list(range(1, n_epoch + 1)):
        m.append(f"epoch di log {log.epoch.tolist()}")
    man = ktx.meta.manifest
    pv = pd.read_csv(d / "prediksi_validasi.csv")
    if list(pv.columns) != P.KOLOM_PREDIKSI + ["epoch"]:
        m.append(f"kolom prediksi_validasi.csv {list(pv.columns)}")
    if len(pv) != len(ktx.bagian_mini(fold, "validasi")):
        m.append(f"prediksi_validasi.csv {len(pv)} baris")
    pu = pd.read_csv(d / "prediksi_uji.csv", dtype={"subjek": str, "kode": str})
    if list(pu.columns) != P.KOLOM_PREDIKSI:
        m.append(f"kolom prediksi_uji.csv {list(pu.columns)}")
    ix_uji = ktx.bagian_mini(fold, "uji")
    harap = set(zip(man.kode.iloc[ix_uji], man.m.iloc[ix_uji].astype(int)))
    if len(pu) != len(harap) or set(zip(pu.kode, pu.m.astype(int))) != harap:
        m.append("prediksi_uji.csv tidak sama dengan sampel uji fold ini")
    subj_uji = set(ktx.meta.folds.subjek[ktx.meta.folds[f"fold{fold}"] == "uji"])
    if not set(pu.subjek) <= subj_uji:
        m.append(f"prediksi_uji.csv memuat subjek non-uji {sorted(set(pu.subjek) - subj_uji)}")
    mt = json.loads((d / "metrik_uji.json").read_text(encoding="utf-8"))
    m += [f"metrik_uji.json tanpa {k}" for k in KUNCI_METRIK if k not in mt]
    sl = json.loads((d / "selesai.json").read_text(encoding="utf-8"))
    m += [f"selesai.json tanpa {k}" for k in KUNCI_SELESAI if k not in sl]
    if sl.get("n_epoch") != n_epoch or sl.get("maks_epoch_uji") != n_epoch or not sl.get("hash_subset_uji"):
        m.append(f"selesai.json n_epoch {sl.get('n_epoch')}, mode uji {sl.get('maks_epoch_uji')}/"
                 f"{sl.get('hash_subset_uji')}")
    tb = torch.load(d / "terbaik.pt", map_location="cpu", weights_only=False)
    if "model" not in tb or tb.get("epoch") != sl.get("epoch_terbaik"):
        m.append(f"terbaik.pt epoch {tb.get('epoch')} != epoch_terbaik {sl.get('epoch_terbaik')}")
    mon = pd.read_csv(d / "monitor.csv")
    if "gpu_suhu_c" not in mon.columns or len(mon) == 0:
        m.append("monitor.csv kosong / kolom salah")
    lk = json.loads((d / "lingkungan.json").read_text(encoding="utf-8"))
    m += [f"lingkungan.json tanpa {k}" for k in ("python", "torch", "torchvision", "timm", "numpy", "opencv", "gpu",
                                                  "driver_nvidia", "cpu_logis", "ram_total_gb") if k not in lk]
    return m


@tes("09 Alur penuh mini: 3 arsitektur x (ir, rgb_clahe), fold 0, maks_epoch_uji=2")
def tes_09(ktx):
    masalah, rinci = [], []
    for a in P.ARSITEKTUR:
        cfg = ktx.cfg_mini("alur", kondisi=KONDISI_MINI, fold=(0,), maks_epoch_uji=2)
        P.jalankan_arsitektur(a, cfg)
        for k in KONDISI_MINI:
            d = P._dir_proses(cfg, a, k, 0)
            masalah += [f"{a}/{k}: {x}" for x in _periksa_folder_proses(d, ktx, n_epoch=2)]
            if (d / "selesai.json").exists():
                sl = json.loads((d / "selesai.json").read_text(encoding="utf-8"))
                rinci.append(f"{a}/{k} MCC val {sl['mcc_val_terbaik']:.3f} uji {sl['mcc_uji']:.3f}")
        masalah += [f"{a}: {x}" for x in _periksa_status(cfg.dir_hasil / a / "status_proses.csv",
                                                         {(k, 0): "selesai" for k in KONDISI_MINI})]
    if masalah:
        return False, "; ".join(masalah[:10]) + (f" (+{len(masalah) - 10} lagi)" if len(masalah) > 10 else "")
    return True, "semua berkas terbentuk dengan kolom benar, terakhir.pt terhapus, prediksi_uji hanya subjek uji; " \
                 + "; ".join(rinci)


# ============================================================================ tes resume, reprodusibilitas, kunci
def _beda_log(a, b, kolom=("lr_akhir", "loss_latih", "loss_val", "mcc_val", "ba_val", "f1_val")):
    if a.epoch.tolist() != b.epoch.tolist():
        return False, f"epoch berbeda: {a.epoch.tolist()} vs {b.epoch.tolist()}"
    maks = {k: float(np.max(np.abs(a[k].to_numpy(float) - b[k].to_numpy(float)))) for k in kolom}
    tol = {k: 1e-12 if k == "lr_akhir" else TOL_LOSS if k.startswith("loss") else TOL_METRIK for k in kolom}
    ok = all(maks[k] <= tol[k] for k in kolom)
    if all(v == 0 for v in maks.values()):
        return ok, "identik"
    return ok, "selisih maks " + ", ".join(f"{k} {v:.1e}" for k, v in maks.items()) + \
        f" (toleransi loss {TOL_LOSS}, metrik {TOL_METRIK}, lr 0)"


@tes("10 Resume setelah sesi terputus di tengah epoch 2")
def tes_10(ktx):
    a, k = "mobilenetv4_conv_s", "ir"
    c_ref = ktx.cfg_mini("resume_acuan", kondisi=(k,), fold=(0,), maks_epoch_uji=2)
    c_put = ktx.cfg_mini("resume_putus", kondisi=(k,), fold=(0,), maks_epoch_uji=2)
    P.jalankan_proses(a, k, 0, c_ref, meta=ktx.meta)
    n_putus = max(1, (len(ktx.bagian_mini(0, "latih")) // P.BATCH_LATIH) // 2)

    def kait(epoch, langkah):
        if epoch == 2 and langkah == n_putus:
            raise P.InterupsiUji(f"tes: sesi terputus di epoch 2 langkah {n_putus}")

    P.KAIT_UJI = kait
    try:
        P.jalankan_proses(a, k, 0, c_put, meta=ktx.meta)
        return False, "interupsi tidak terjadi"
    except P.InterupsiUji:
        pass
    finally:
        P.KAIT_UJI = None
    d = P._dir_proses(c_put, a, k, 0)
    p_status = c_put.dir_hasil / a / "status_proses.csv"
    ep_ck = torch.load(d / "terakhir.pt", map_location="cpu", weights_only=False)["status"]["epoch"]
    ktx.status_resume["setelah_putus"] = _baris_status(p_status, k, 0)
    P.jalankan_proses(a, k, 0, c_put, meta=ktx.meta)
    ktx.status_resume["setelah_lanjut"] = _baris_status(p_status, k, 0)
    lk = json.loads((d / "lingkungan.json").read_text(encoding="utf-8"))
    ep_mulai = lk["riwayat_sesi"][-1]["epoch_mulai"]
    ok_log, teks = _beda_log(pd.read_csv(P._dir_proses(c_ref, a, k, 0) / "log_epoch.csv"),
                             pd.read_csv(d / "log_epoch.csv"))
    tanpa_galat = not (d / "galat.txt").exists()
    ok = ep_ck == 1 and ep_mulai == 2 and ok_log and tanpa_galat
    return ok, (f"terputus di epoch 2 langkah {n_putus}; terakhir.pt saat putus = epoch {ep_ck} (harus 1); "
                f"lanjut dari epoch {ep_mulai} (harus 2); tanpa galat.txt: {'ya' if tanpa_galat else 'TIDAK'}; "
                f"log_epoch.csv vs proses tanpa putus: {teks}")


@tes("11 Reprodusibilitas epoch 1 (dua proses dari awal)")
def tes_11(ktx):
    a, k = "efficientvit_m0", "rgb_clahe"
    log = []
    for n in ("repro_a", "repro_b"):
        c = ktx.cfg_mini(n, kondisi=(k,), fold=(0,), maks_epoch_uji=1)
        P.jalankan_proses(a, k, 0, c, meta=ktx.meta)
        log.append(pd.read_csv(P._dir_proses(c, a, k, 0) / "log_epoch.csv"))
    ok, teks = _beda_log(log[0], log[1], kolom=("loss_latih", "loss_val", "mcc_val"))
    return ok, (f"{a}/{k}: loss latih {log[0].loss_latih.iloc[0]:.5f} vs {log[1].loss_latih.iloc[0]:.5f}, "
                f"MCC val {log[0].mcc_val.iloc[0]:.4f} vs {log[1].mcc_val.iloc[0]:.4f}; {teks}")


@tes("12 Kunci & status (kunci ganda, paksa_kunci, proses gagal, status setelah resume)")
def tes_12(ktx):
    a = "mobilenetv4_conv_s"
    cek = {}
    # a) kunci menolak runner kedua; paksa_kunci melewati
    c = ktx.cfg_mini("kunci", kondisi=("ir",), fold=(0,), maks_epoch_uji=1, maks_proses=0)
    p_kunci = c.dir_hasil / a / "kunci.json"
    P.tulis_json(p_kunci, dict(id_sesi="sesi-lain-tes", gpu=P.nama_gpu(), heartbeat=P._sekarang(),
                               heartbeat_unix=time.time()))
    try:
        P.jalankan_arsitektur(a, c)
        cek["kunci menolak runner kedua"] = False
    except P.KunciAktif:
        cek["kunci menolak runner kedua"] = True
    c2 = ktx.cfg_mini("kunci", kondisi=("ir",), fold=(0,), maks_epoch_uji=1, maks_proses=0, paksa_kunci=True)
    P.jalankan_arsitektur(a, c2)
    cek["paksa_kunci=True melewati kunci"] = True
    cek["kunci dilepas setelah runner selesai"] = not p_kunci.exists()

    # b) proses gagal disengaja -> galat.txt, status gagal, runner berhenti (fold 1 tidak dimulai)
    c3 = ktx.cfg_mini("gagal", kondisi=("ir",), fold=(0, 1), maks_epoch_uji=1)

    def kait(epoch, langkah):
        if langkah == 2:
            raise RuntimeError("kegagalan disengaja (tes 12)")

    P.KAIT_UJI = kait
    try:
        P.jalankan_arsitektur(a, c3)
        berhenti = False
    except RuntimeError as e:
        berhenti = "disengaja" in str(e)
    finally:
        P.KAIT_UJI = None
    cek["runner berhenti setelah proses gagal (fold 1 tidak dimulai)"] = (
        berhenti and not P._dir_proses(c3, a, "ir", 1).exists())
    cek["galat.txt ditulis"] = (P._dir_proses(c3, a, "ir", 0) / "galat.txt").exists()
    cek["status_proses.csv setelah gagal (ir/0 gagal, ir/1 belum)"] = not _periksa_status(
        c3.dir_hasil / a / "status_proses.csv", {("ir", 0): "gagal", ("ir", 1): "belum"})
    cek["kunci dilepas setelah galat"] = not (c3.dir_hasil / a / "kunci.json").exists()

    # c) status setelah resume (dari tes 10)
    sr = ktx.status_resume
    if "setelah_lanjut" not in sr:
        cek["status setelah resume (butuh tes 10 berhasil)"] = False
    else:
        cek["status setelah putus = berjalan, epoch_terakhir 1"] = (
            sr["setelah_putus"]["status"] == "berjalan" and int(sr["setelah_putus"]["epoch_terakhir"]) == 1)
        cek["status setelah dilanjutkan = selesai"] = sr["setelah_lanjut"]["status"] == "selesai"
    return all(cek.values()), _cek_teks(cek)


# ============================================================================ runner tes & penanda
def bersihkan_pt(dir_uji):
    n = 0
    for p in list(Path(dir_uji).rglob("*.pt")) + list(Path(dir_uji).rglob("*.pt.tmp")):
        p.unlink(missing_ok=True)
        n += 1
    print(f"[bersih] {n} berkas .pt di {dir_uji} dihapus (log & CSV disimpan)")


def tampilkan_hasil(hasil):
    n_lulus = sum(s == LULUS for _, s, _ in hasil)
    print("\n" + "=" * 100 + f"\nHASIL TES: {n_lulus}/{len(hasil)} LULUS\n" + "=" * 100)
    for nama, status, rincian in hasil:
        print(f"{status:6} | {nama}\n       | {rincian}")
    print("=" * 100)


def jalankan_semua(ktx, pilih=None):
    """Jalankan tes 01-12 (atau nomor di `pilih`, mis. ("01", "09")) berurutan; kembalian daftar triple."""
    P.cek_gpu(SimpleNamespace(gpu_wajib=ktx.gpu_wajib))
    shutil.rmtree(ktx.dir_tes, ignore_errors=True)
    shutil.rmtree(ktx.dir_tmp, ignore_errors=True)
    ktx.dir_tes.mkdir(parents=True, exist_ok=True)
    print(ktx.ringkasan())
    hasil = [t(ktx) for t in DAFTAR_TES if pilih is None or t.nama[:2] in pilih]
    try:
        bersihkan_pt(ktx.dir_uji)
    except Exception as e:
        print(f"[bersih] gagal: {e!r}")
    tampilkan_hasil(hasil)
    return hasil


def tampilkan_gambar(ktx):
    try:
        from IPython.display import Image, display
    except ImportError:
        return
    for p in ktx.gambar:
        if Path(p).exists():
            print(p)
            display(Image(filename=str(p)))


def perbarui_penanda_lulus(dir_meta, hasil, ktx=None):
    """Tulis meta/uji_kode_lulus.json HANYA bila seluruh tes LULUS; selain itu hapus penanda lama."""
    p = Path(dir_meta) / NAMA_PENANDA
    lengkap = (hasil is not None and len(hasil) == len(DAFTAR_TES)
               and all(s == LULUS for _, s, _ in hasil))
    if not lengkap:
        if p.exists():
            p.unlink()
            print(f"[penanda] {p} lama DIHAPUS")
        print("[penanda] TIDAK ditulis: tidak semua tes lulus (atau tes tidak dijalankan). "
              "Notebook model akan menolak berjalan.")
        return None
    kode = Path(P.__file__).resolve().parent
    isi = dict(dibuat=P._sekarang(), sha256_pelatihan_uldd=P.sha256_modul(),
               sha256_monitor=_sha(kode / "monitor.py"), sha256_uji_pelatihan_uldd=_sha(kode / "uji_pelatihan_uldd.py"),
               gpu=P.nama_gpu(), versi_paket=P.versi_paket(),
               vram_puncak_mib=ktx.vram if ktx is not None else None,
               data_mini=ktx.ringkasan() if ktx is not None else None,
               hasil_tes=[dict(nama=n, status=s, rincian=r) for n, s, r in hasil])
    P.tulis_json(p, isi)
    print(f"[penanda] ditulis: {p}\n  sha256 pelatihan_uldd.py {isi['sha256_pelatihan_uldd']}\n"
          f"  sha256 monitor.py        {isi['sha256_monitor']}")
    return isi
