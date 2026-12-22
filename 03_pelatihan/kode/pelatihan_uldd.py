# -*- coding: utf-8 -*-
"""
LANGKAH 8c - Modul pelatihan bersama UL-DD (Google Colab, GPU T4)

Seluruh logika pelatihan 90 proses (3 arsitektur x 6 kondisi x 5 fold) ada di sini; notebook
hanya berisi konfigurasi dan pemanggilan fungsi, sehingga ketiga arsitektur dilatih dengan kode
yang identik. Tidak ada path yang ditulis langsung: semua masuk lewat `Konfigurasi`.

Fungsi publik
  Konfigurasi(...)                         objek konfigurasi (path, batas, GPU wajib, worker; mode tes notebook 00)
  num_workers_colab()                      min(4, jumlah CPU)
  buat_checksum_dasar(dir_data, paksa)     SHA-256 keenam tar di Drive -> checksum_sha256.txt (notebook 00)
  periksa_arsip(path_tar, kondisi, manifest)  struktur tar tanpa ekstrak + dekode 5 sampel (notebook 00)
  simpan_isi_arsip(daftar, dir_meta)       gabungkan hasil periksa_arsip -> meta/isi_arsip.json (notebook 00)
  siapkan_kondisi(kondisi, cfg, ...)       salin tar Drive -> lokal, verifikasi SHA-256, dekode ke cache uint8
  hapus_cache(kondisi, cfg)                hapus cache lokal satu kondisi
  muat_meta(cfg), indeks_fold(meta, fold)  manifest + pembagian fold (dari folds.csv, tidak membuat baru)
  ambil_param_augmentasi(...)              parameter acak RandomResizedCrop/flip/rotasi (GPU, tervektorisasi)
  grid_augmentasi(...), terapkan_augmentasi(...)   penerap transformasi dengan parameter eksplisit
  normalisasi(...), praproses_latih(...), praproses_eval(...)
  buat_model(arsitektur, in_chans)         timm, pralatih ImageNet, num_classes=2, benih 2026
  hitung_metrik(y, prob)                   MCC, BA, F1, presisi, recall, spesifisitas, akurasi, PR-AUC, ROC-AUC
  jalankan_proses(arsitektur, kondisi, fold, cfg)   satu proses latih + evaluasi uji (bisa dilanjutkan)
  jalankan_arsitektur(arsitektur, cfg)     runner 6 kondisi x 5 fold untuk satu arsitektur
  perbarui_status(arsitektur, cfg)         bangkitkan ulang status_proses.csv dari berkas per proses
  uji_singkat(arsitektur, cfg, ...)        ukur throughput & estimasi durasi/compute unit

Pemakaian (notebook):
    import pelatihan_uldd as P
    cfg = P.Konfigurasi(dir_data=DRIVE/"data", dir_meta=DRIVE/"meta", dir_hasil=DRIVE/"hasil",
                        dir_lokal=Path("/content/data_lokal"))
    P.uji_singkat("mobilenetv4_conv_s", cfg)
    P.jalankan_arsitektur("mobilenetv4_conv_s", cfg)
"""
import hashlib
import io
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import uuid
import warnings
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from monitor import PemantauPerangkat  # noqa: E402

# ============================================================================ spesifikasi tetap (Tabel 3.6)
ARSITEKTUR = {
    "mobilenetv4_conv_s": "mobilenetv4_conv_small.e2400_r224_in1k",
    "fastvit_t8": "fastvit_t8.apple_in1k",            # dilatih TANPA reparameterisasi
    "efficientvit_m0": "efficientvit_m0.r224_in1k",
}
KONDISI_SEMUA = ("ir", "rgb_degradasi", "rgb_clahe", "rgb_zerodce", "rgb_sci", "rgb_ruas")
FOLD_SEMUA = (0, 1, 2, 3, 4)
KANAL = {k: (1 if k == "ir" else 3) for k in KONDISI_SEMUA}   # IR 1 kanal, TIDAK direplikasi
N_SAMPEL = 34614                # jumlah baris manifest = jumlah PNG per arsip

UKURAN = 224
BENIH = 2026
BATCH_LATIH = 64
BATCH_EVAL = 256
LR = 3e-4
WEIGHT_DECAY = 0.05
EPOCH_MAKS = 30                 # juga horizon cosine, tidak bergantung pada early stopping
EPOCH_WARMUP = 1
KESABARAN = 5
AMBANG = 0.5                    # pada probabilitas softmax kelas drowsy (kelas 1)
MEAN_RGB, STD_RGB = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MEAN_IR, STD_IR = (0.449,), (0.226,)

SKALA_CROP = (0.85, 1.0)
RASIO_CROP = (3 / 4, 4 / 3)
P_FLIP = 0.5
SUDUT_MAKS = 10.0               # derajat, uniform +-10
PADDING_GRID = "zeros"

BATAS_NONFINITE = 0.05          # > 5% langkah dengan loss non-finite dalam satu epoch -> gagal
KUNCI_KEDALUWARSA_S = 20 * 60
TIMEOUT_LOADER_S = 300
CHUNK = 8 * 1024 * 1024
N_SAMPEL_DEKODE = 5             # periksa_arsip: jumlah anggota acak yang didekode (benih 2026)
NAMA_CHECKSUM = "checksum_sha256.txt"
NAMA_ISI_ARSIP = "isi_arsip.json"
PESAN_NOTEBOOK_00 = "Jalankan notebook 00_persiapan_dan_uji.ipynb lebih dulu (membuat {}), lalu ulangi."

BAGIAN = ("latih", "validasi", "uji")
KOLOM_LOG = ["epoch", "lr_akhir", "loss_latih", "loss_val", "mcc_val", "ba_val", "f1_val", "durasi_s",
             "tunggu_data_s", "citra_per_s", "vram_puncak_mib", "langkah_nonfinite", "suhu_gpu_maks",
             "acc_val", "langkah_dilewati_scaler"]
KOLOM_STATUS = ["kondisi", "fold", "status", "epoch_terakhir", "epoch_terbaik", "mcc_val_terbaik", "mcc_uji",
                "mulai", "selesai", "durasi_s", "gpu"]
KOLOM_PREDIKSI = ["subjek", "kode", "m", "label", "prob_drowsy", "pred", "kondisi", "arsitektur", "fold"]


# ============================================================================ galat khusus
class GPUTidakSesuai(RuntimeError):
    pass


class ChecksumTidakCocok(RuntimeError):
    pass


class CacheTidakValid(RuntimeError):
    pass


class PersiapanBelumAda(FileNotFoundError):
    """checksum_sha256.txt / isi_arsip.json belum dibuat oleh notebook 00."""


class KunciAktif(RuntimeError):
    pass


class ProsesGagal(RuntimeError):
    """Proses gagal (mis. loss non-finite); runner berhenti."""


class InterupsiUji(KeyboardInterrupt):
    """Dilempar HANYA oleh KAIT_UJI di tes notebook 00 untuk mensimulasikan sesi Colab yang terputus."""


# Kait tes: None selama pelatihan sungguhan. Tes notebook 00 mengisinya dengan fungsi (epoch, langkah)
# yang dipanggil setelah setiap langkah latih (mis. melempar InterupsiUji untuk tes resume).
KAIT_UJI = None


class ProsesDihentikan(RuntimeError):
    """Penjaga termal men-set harus_berhenti; terakhir.pt epoch terakhir sudah tersimpan."""


# ============================================================================ konfigurasi
def num_workers_colab():
    return min(4, os.cpu_count() or 1)


@dataclass
class Konfigurasi:
    dir_data: Path                      # Drive: <kondisi>.tar + checksum_sha256.txt
    dir_meta: Path                      # Drive: manifest_wajah.csv, folds.csv, isi_arsip.json
    dir_hasil: Path                     # Drive: <hasil>/<arsitektur>/<kondisi>/fold<k>/
    dir_lokal: Path                     # disk lokal cepat: tar sementara, cache .npy, berkas sementara
    kondisi: Sequence[str] = KONDISI_SEMUA
    fold: Sequence[int] = FOLD_SEMUA
    num_workers: int = field(default_factory=num_workers_colab)
    gpu_wajib: str = "T4"
    paksa_kunci: bool = False
    maks_jam: Optional[float] = None
    maks_proses: Optional[int] = None
    cu_per_jam: Optional[float] = None
    maks_epoch_uji: Optional[int] = None    # HANYA untuk tes notebook 00; batas 30 epoch & horizon cosine tetap
    indeks_subset_uji: Optional[Sequence[int]] = None   # HANYA untuk tes notebook 00: data mini (baris manifest)
    n_thread_dekode: Optional[int] = None
    hapus_tar_lokal: bool = True
    pakai_pemantau: bool = True
    id_sesi: Optional[str] = None       # bawaan: satu ID per runtime Colab (disimpan di dir_lokal)

    def __post_init__(self):
        for k in ("dir_data", "dir_meta", "dir_hasil", "dir_lokal"):
            setattr(self, k, Path(getattr(self, k)))
        self.kondisi = tuple(self.kondisi)
        self.fold = tuple(int(f) for f in self.fold)
        tak_dikenal = [k for k in self.kondisi if k not in KONDISI_SEMUA]
        if tak_dikenal:
            raise ValueError(f"kondisi tidak dikenal: {tak_dikenal}; pilihan {KONDISI_SEMUA}")
        if any(f not in FOLD_SEMUA for f in self.fold):
            raise ValueError(f"fold harus di antara {FOLD_SEMUA}")
        if self.maks_epoch_uji is not None:
            if isinstance(self.maks_epoch_uji, bool) or int(self.maks_epoch_uji) != self.maks_epoch_uji \
                    or not 1 <= self.maks_epoch_uji <= EPOCH_MAKS:
                raise ValueError(f"maks_epoch_uji harus None atau bilangan bulat 1..{EPOCH_MAKS}")
            self.maks_epoch_uji = int(self.maks_epoch_uji)
        if self.indeks_subset_uji is not None:
            self.indeks_subset_uji = np.unique(np.asarray(self.indeks_subset_uji, np.int64))
            if len(self.indeks_subset_uji) == 0:
                raise ValueError("indeks_subset_uji tidak boleh kosong")
        if not self.gpu_wajib:
            raise ValueError("gpu_wajib tidak boleh kosong (seluruh proses wajib memakai satu tipe GPU)")
        if self.id_sesi is None:
            # ID tetap selama runtime hidup (membuat ulang cfg tidak membuat kunci menolak diri sendiri);
            # runtime baru = disk lokal baru = ID baru
            p = self.dir_lokal / ".id_sesi"
            self.dir_lokal.mkdir(parents=True, exist_ok=True)
            if p.exists():
                self.id_sesi = p.read_text(encoding="utf-8").strip()
            if not self.id_sesi:
                self.id_sesi = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
                p.write_text(self.id_sesi, encoding="utf-8")

    @property
    def batas_epoch(self):
        return EPOCH_MAKS if self.maks_epoch_uji is None else min(EPOCH_MAKS, self.maks_epoch_uji)

    @property
    def mode_uji(self):
        """Tanda hasil tes, dicatat di checkpoint & selesai.json; semua None = hasil sungguhan."""
        return dict(maks_epoch_uji=self.maks_epoch_uji, hash_subset_uji=_hash_subset(self.indeks_subset_uji))

    @property
    def mode_tes(self):
        return any(v is not None for v in self.mode_uji.values())


# ============================================================================ utilitas
def _sekarang():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _cetak(*a):
    print(*a, flush=True)


def sha256_berkas(path, cetak_kemajuan=None):
    h = hashlib.sha256()
    total = os.path.getsize(path)
    selesai, terakhir = 0, time.perf_counter()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
            selesai += len(b)
            if cetak_kemajuan and time.perf_counter() - terakhir > 30:
                terakhir = time.perf_counter()
                cetak_kemajuan(f"    hash {100 * selesai / total:5.1f}%")
    return h.hexdigest()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _bersihkan_nan(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _bersihkan_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_bersihkan_nan(v) for v in o]
    return o


def tulis_atomik(path, data):
    """Tulis bytes/str ke <path>.tmp lalu os.replace (aman bila sesi putus di tengah)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data.encode("utf-8") if isinstance(data, str) else data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def tulis_json(path, obj):
    tulis_atomik(path, json.dumps(_bersihkan_nan(obj), indent=2, ensure_ascii=False, default=_json_default) + "\n")


def baca_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tulis_csv(path, df):
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    tulis_atomik(path, buf.getvalue())


def simpan_pt_atomik(obj, path, dir_lokal):
    """torch.save ke berkas sementara lokal -> salin ke <path>.tmp di Drive -> os.replace."""
    path = Path(path)
    lokal = Path(dir_lokal) / "tmp_ckpt" / f"{uuid.uuid4().hex}_{path.name}"
    lokal.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.save(obj, lokal)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        shutil.copyfile(lokal, tmp)
        os.replace(tmp, path)
    finally:
        lokal.unlink(missing_ok=True)


def _epoch_checkpoint(path):
    """Epoch yang tercatat di checkpoint; None bila berkas tidak ada atau tidak terbaca."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False).get("epoch") if Path(path).exists() else None
    except Exception:
        return None


def sha256_modul():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _nvsmi(q):
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
    except Exception:
        return None


def versi_paket():
    import timm
    import torchvision
    return dict(python=sys.version.split()[0], torch=torch.__version__, torchvision=torchvision.__version__,
                timm=timm.__version__, numpy=np.__version__, opencv=cv2.__version__, pandas=pd.__version__,
                cuda_torch=torch.version.cuda, cudnn=torch.backends.cudnn.version())


def info_lingkungan():
    d = versi_paket()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        d.update(gpu=p.name, vram_total_mib=round(p.total_memory / 2 ** 20, 1),
                 kapabilitas=f"{p.major}.{p.minor}")
    else:
        d.update(gpu=None)
    d.update(driver_nvidia=_nvsmi("driver_version"), cpu=platform.processor() or platform.machine(),
             cpu_logis=os.cpu_count(), cpu_fisik=psutil.cpu_count(logical=False),
             ram_total_gb=round(psutil.virtual_memory().total / 2 ** 30, 2), os=platform.platform())
    return d


def nama_gpu():
    return torch.cuda.get_device_name() if torch.cuda.is_available() else None


def cek_gpu(cfg):
    if not torch.cuda.is_available():
        raise GPUTidakSesuai(
            "CUDA tidak tersedia. Di Colab: menu Runtime > Change runtime type > Hardware accelerator "
            "= T4 GPU > Save, lalu jalankan ulang notebook dari atas.")
    nama = torch.cuda.get_device_name()
    if cfg.gpu_wajib not in nama:
        raise GPUTidakSesuai(
            f"GPU runtime ini '{nama}', sedangkan seluruh 90 proses wajib memakai '{cfg.gpu_wajib}' "
            f"(satu tipe GPU agar durasi & lingkungan sebanding). Di Colab: Runtime > Change runtime type > "
            f"pilih T4 GPU > Save; bila T4 tidak tersedia, tunggu dan coba lagi nanti. Tidak ada yang dijalankan.")
    return nama


# ============================================================================ meta & pembagian fold
@dataclass
class Meta:
    manifest: pd.DataFrame          # kolom subjek, kode, m, label; urutan baris = ID sampel
    folds: pd.DataFrame
    hash_manifest: str
    label: np.ndarray               # int64 [N]


def muat_meta(cfg):
    p_man = cfg.dir_meta / "manifest_wajah.csv"
    p_fold = cfg.dir_meta / "folds.csv"
    man = pd.read_csv(p_man, usecols=["subjek", "kode", "m", "label"],
                      dtype={"subjek": str, "kode": str, "m": np.int64, "label": np.int64})
    folds = pd.read_csv(p_fold, dtype={"subjek": str})
    hilang = [f"fold{k}" for k in FOLD_SEMUA if f"fold{k}" not in folds.columns]
    if hilang:
        raise ValueError(f"folds.csv tidak punya kolom {hilang}")
    if not set(np.unique(man.label)) <= {0, 1}:
        raise ValueError("label manifest harus 0/1")
    return Meta(man, folds, sha256_berkas(p_man), man.label.to_numpy(np.int64))


def indeks_fold(meta, fold, bagian=("latih", "validasi")):
    """Indeks baris manifest per bagian dari kolom fold<k> di folds.csv (berdasarkan subjek)."""
    kol = f"fold{fold}"
    peta = dict(zip(meta.folds.subjek, meta.folds[kol]))
    tanpa = sorted(set(meta.manifest.subjek) - set(peta))
    if tanpa:
        raise ValueError(f"subjek {tanpa} tidak ada di folds.csv")
    b = meta.manifest.subjek.map(peta).to_numpy()
    aneh = set(np.unique(b)) - set(BAGIAN)
    if aneh:
        raise ValueError(f"nilai {kol} tidak dikenal: {aneh}")
    hasil = {}
    for nama in bagian:
        idx = np.flatnonzero(b == nama).astype(np.int64)
        if len(idx) == 0:
            raise ValueError(f"fold {fold}: bagian '{nama}' kosong")
        hasil[nama] = idx
    return hasil


def bobot_kelas(label_latih):
    """w_c = N / (2 * N_c), dari data latih fold itu saja."""
    n = np.bincount(label_latih, minlength=2).astype(np.float64)
    if (n == 0).any():
        raise ValueError(f"data latih tidak memuat kedua kelas: {n.tolist()}")
    return torch.tensor(len(label_latih) / (2.0 * n), dtype=torch.float32)


# ============================================================================ integritas arsip (notebook 00)
def _parse_checksum(path):
    hasil = {}
    for baris in Path(path).read_text(encoding="utf-8").splitlines():
        if baris.strip():
            h, nama = baris.split(maxsplit=1)
            hasil[nama.strip().lstrip("*")] = h.lower()
    return hasil


def _jenis_kompresi(path):
    with open(path, "rb") as f:
        b = f.read(6)
    for awal, nama in ((b"\x1f\x8b", "gzip"), (b"BZh", "bzip2"), (b"\xfd7zXZ\x00", "xz")):
        if b.startswith(awal):
            return nama
    return None


def buat_checksum_dasar(dir_data, paksa=False, cetak=_cetak):
    """SHA-256 keenam <kondisi>.tar langsung dari Drive (potongan 8 MiB, satu arsip per waktu)
    -> <dir_data>/checksum_sha256.txt, format sha256sum ('<hash>  <nama>', UTF-8, LF).

    Berkas yang sudah ada TIDAK ditimpa kecuali paksa=True: berkas ini acuan setiap salinan Drive -> lokal.
    Kembalian: dict nama_tar -> sha256.
    """
    dir_data = Path(dir_data)
    p = dir_data / NAMA_CHECKSUM
    nama = sorted(f"{k}.tar" for k in KONDISI_SEMUA)
    if p.exists() and not paksa:
        ada = _parse_checksum(p)
        cetak(f"[checksum] {p} sudah ada, tidak ditimpa (paksa=True untuk membuat ulang)")
        kurang = [n for n in nama if n not in ada]
        if kurang:
            cetak(f"[checksum] PERINGATAN: {p.name} tidak memuat {kurang}")
        return ada
    hilang = [n for n in nama if not (dir_data / n).is_file()]
    if hilang:
        raise FileNotFoundError(f"arsip tidak ada di {dir_data}: {hilang}")
    hasil = {}
    for n in nama:
        ukuran = (dir_data / n).stat().st_size
        cetak(f"[checksum] {n} ({ukuran / 1e9:.2f} GB) ...")
        t0 = time.perf_counter()
        hasil[n] = sha256_berkas(dir_data / n, cetak)
        dt = time.perf_counter() - t0
        cetak(f"[checksum] {n}: {hasil[n]} ({dt:.0f}s, {ukuran / 1e6 / max(dt, 1e-9):.0f} MB/s)")
    tulis_atomik(p, "".join(f"{hasil[n]}  {n}\n" for n in nama))
    cetak(f"[checksum] ditulis: {p}")
    return hasil


def _kunci_manifest(manifest):
    """'<kode>/<m:05d>.png' per baris manifest (urutan baris = ID sampel)."""
    return [f"{k}/{int(m):05d}.png" for k, m in zip(manifest.kode, manifest.m)]


def periksa_arsip(path_tar, kondisi, manifest, cetak=_cetak):
    """Periksa struktur tar tanpa mengekstrak dan tanpa mendekode seluruh citra.

    Pemeriksaan: jumlah anggota .png (= 34.614), satu awalan path yang sama di depan '<kode>/<m:05d>.png'
    dengan pemisah '/', tepat satu anggota per baris manifest (hitung hilang/ekstra/ganda), dan dekode
    5 anggota acak (benih 2026): 224 x 224 uint8, IR 1 kanal, RGB 3 kanal.
    manifest: DataFrame (kolom kode, m) atau Meta. Kembalian: dict satu entri isi_arsip.json
    ('lulus' True hanya bila semua pemeriksaan lolos; 'masalah' berisi alasannya).
    """
    if kondisi not in KONDISI_SEMUA:
        raise ValueError(f"kondisi tidak dikenal: {kondisi}")
    path_tar = Path(path_tar)
    man = manifest.manifest if isinstance(manifest, Meta) else manifest
    kunci = _kunci_manifest(man)
    harap = set(kunci)
    kanal = KANAL[kondisi]
    t0 = time.perf_counter()
    cetak(f"[arsip] {path_tar.name}: periksa struktur ...")
    png, awalan_hitung, hit, ekstra = [], Counter(), Counter(), []
    n_non_png = n_bukan_berkas = n_backslash = 0
    sampel = []
    with tarfile.open(path_tar, "r:*") as tf:
        for m in tf:
            if not m.isfile():
                n_bukan_berkas += 1                     # mis. entri direktori
                continue
            if not m.name.endswith(".png"):
                n_non_png += 1
                continue
            png.append(m)
            if "\\" in m.name:
                n_backslash += 1
            bagian = m.name.split("/")
            if len(bagian) < 2:
                ekstra.append(m.name)
                continue
            k = "/".join(bagian[-2:])
            awalan_hitung[m.name[:-len(k)]] += 1
            if k in harap:
                hit[k] += 1
            else:
                ekstra.append(m.name)
        if png:
            rng = np.random.default_rng(BENIH)
            for i in sorted(rng.choice(len(png), size=min(N_SAMPEL_DEKODE, len(png)), replace=False).tolist()):
                m = png[i]
                img = cv2.imdecode(np.frombuffer(tf.extractfile(m).read(), np.uint8), cv2.IMREAD_UNCHANGED)
                if img is None:
                    sampel.append(dict(anggota=m.name, ok=False, galat="gagal didekode"))
                    continue
                kn = 1 if img.ndim == 2 else int(img.shape[2])
                ok = img.shape[:2] == (UKURAN, UKURAN) and img.dtype == np.uint8 and kn == kanal
                sampel.append(dict(anggota=m.name, shape=list(img.shape), dtype=str(img.dtype), kanal=kn,
                                   ok=bool(ok)))

    hilang = [k for k in kunci if hit[k] == 0]
    n_ganda = sum(1 for c in hit.values() if c > 1)
    buruk = [s["anggota"] for s in sampel if not s["ok"]]
    masalah = []
    if len(png) != N_SAMPEL:
        masalah.append(f"{len(png)} anggota .png, harus {N_SAMPEL}")
    if len(kunci) != N_SAMPEL:
        masalah.append(f"manifest {len(kunci)} baris, harus {N_SAMPEL}")
    if len(harap) != len(kunci):
        masalah.append("manifest memuat pasangan (kode, m) ganda")
    if len(awalan_hitung) != 1:
        masalah.append(f"{len(awalan_hitung)} awalan path berbeda: {list(awalan_hitung)[:5]}")
    if n_backslash:
        masalah.append(f"{n_backslash} anggota memakai pemisah '\\'")
    if hilang:
        masalah.append(f"{len(hilang)} baris manifest tanpa anggota, contoh {hilang[:3]}")
    if ekstra:
        masalah.append(f"{len(ekstra)} anggota ekstra, contoh {ekstra[:3]}")
    if n_ganda:
        masalah.append(f"{n_ganda} baris manifest punya lebih dari satu anggota")
    if buruk:
        masalah.append(f"sampel dekode tidak sesuai (harus {UKURAN}x{UKURAN} uint8, {kanal} kanal): {buruk}")

    hasil = dict(
        nama=path_tar.name, kondisi=kondisi, ukuran_byte=path_tar.stat().st_size, kompresi=_jenis_kompresi(path_tar),
        n_png=len(png), n_harap=N_SAMPEL, n_manifest=len(kunci),
        awalan=awalan_hitung.most_common(1)[0][0] if awalan_hitung else None,
        n_awalan_berbeda=len(awalan_hitung), n_pemisah_backslash=n_backslash, n_hilang=len(hilang),
        n_ekstra=len(ekstra), n_duplikat=n_ganda, n_non_png=n_non_png, n_bukan_berkas=n_bukan_berkas,
        contoh_hilang=hilang[:5], contoh_ekstra=ekstra[:5], contoh_anggota=[m.name for m in png[:3]],
        kanal=kanal, dtype="uint8", ukuran_citra=[UKURAN, UKURAN], benih_sampel=BENIH, sampel_dekode=sampel,
        lulus=not masalah, masalah=masalah, durasi_s=round(time.perf_counter() - t0, 1), diperiksa=_sekarang())
    cetak(f"[arsip] {path_tar.name}: {'LULUS' if not masalah else 'GAGAL'}; {len(png)} png, awalan "
          f"'{hasil['awalan']}', hilang {len(hilang)}, ekstra {len(ekstra)}, ganda {n_ganda}, sampel "
          f"{len(sampel) - len(buruk)}/{len(sampel)} ok ({hasil['durasi_s']:.0f}s)"
          + ("" if not masalah else "\n        " + "\n        ".join(masalah)))
    return hasil


def simpan_isi_arsip(daftar, dir_meta, cetak=_cetak):
    """Gabungkan hasil periksa_arsip ke <dir_meta>/isi_arsip.json (entri bernama sama diganti).

    Tiap entri diberi hash manifest saat disimpan; siapkan_kondisi menolak bila manifest berubah sesudahnya.
    """
    dir_meta = Path(dir_meta)
    p = dir_meta / NAMA_ISI_ARSIP
    entri = {a["nama"]: a for a in baca_json(p).get("arsip", [])} if p.exists() else {}
    hash_man = sha256_berkas(dir_meta / "manifest_wajah.csv")
    for a in daftar:
        entri[a["nama"]] = dict(a, hash_manifest=hash_man)
    isi = dict(diperbarui=_sekarang(), n_harap=N_SAMPEL, benih_sampel=BENIH,
               arsip=[entri[n] for n in sorted(entri)])
    tulis_json(p, isi)
    tidak_lulus = [n for n in sorted(entri) if not entri[n].get("lulus")]
    belum = [f"{k}.tar" for k in KONDISI_SEMUA if f"{k}.tar" not in entri]
    cetak(f"[arsip] ditulis: {p}; {len(entri)} arsip, tidak lulus: {tidak_lulus or '-'}, "
          f"belum diperiksa: {belum or '-'}")
    return isi


# ============================================================================ cache per kondisi
@dataclass
class CacheKondisi:
    kondisi: str
    path_npy: Path
    n: int
    kanal: int
    sha256_tar: str
    hash_manifest: str
    durasi: dict
    dilewati: bool
    indeks_subset: Optional[np.ndarray] = None      # None = seluruh baris manifest terisi


def baca_checksum(cfg):
    p = cfg.dir_data / NAMA_CHECKSUM
    if not p.is_file():
        raise PersiapanBelumAda(f"{p} tidak ditemukan. " + PESAN_NOTEBOOK_00.format(NAMA_CHECKSUM))
    return _parse_checksum(p)


def baca_isi_arsip(cfg):
    p = cfg.dir_meta / NAMA_ISI_ARSIP
    if not p.is_file():
        raise PersiapanBelumAda(f"{p} tidak ditemukan. " + PESAN_NOTEBOOK_00.format(NAMA_ISI_ARSIP))
    return {a["nama"]: a for a in baca_json(p)["arsip"]}


def _path_cache(kondisi, cfg):
    return (cfg.dir_lokal / f"{kondisi}_uint8.npy", cfg.dir_lokal / f"{kondisi}_siap.json",
            cfg.dir_lokal / f"{kondisi}.tar", cfg.dir_lokal / f"{kondisi}.tar.verifikasi.json")


def _hash_subset(idx):
    return None if idx is None else hashlib.sha256(np.asarray(idx, np.int64).tobytes()).hexdigest()


def _cache_cocok(p_npy, p_siap, harap):
    if not (p_npy.exists() and p_siap.exists()):
        return None
    try:
        s = baca_json(p_siap)
        if any(s.get(k) != v for k, v in harap.items()):
            return None
        arr = np.load(p_npy, mmap_mode="r")
        if arr.shape != (harap["n"], harap["kanal"], UKURAN, UKURAN) or arr.dtype != np.uint8:
            return None
        return s
    except Exception:
        return None


def _dekode_satu(data, idx, arr, kanal, nama):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    harap = (UKURAN, UKURAN) if kanal == 1 else (UKURAN, UKURAN, 3)
    if img is None:
        raise CacheTidakValid(f"{nama}: gagal didekode (PNG rusak?)")
    if img.dtype != np.uint8 or img.shape != harap:
        raise CacheTidakValid(f"{nama}: bentuk {img.shape} dtype {img.dtype}, harus {harap} uint8")
    if kanal == 1:
        arr[idx, 0] = img
    else:
        arr[idx] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    return idx


def _dekode_tar(p_tar, awalan, peta, kunci_semua, arr, kanal, n_thread):
    """peta: kunci -> baris manifest yang didekode; anggota manifest lain dilewati, di luar manifest = ekstra."""
    terisi = np.zeros(len(arr), np.int32)
    n_ekstra = n_lain = 0
    with tarfile.open(p_tar, "r:*") as tf, ThreadPoolExecutor(n_thread) as ex:
        tertunda = set()

        def tuntaskan(fs):
            for f in fs:
                terisi[f.result()] += 1                 # PNG rusak -> galat di sini

        for m in tf:                                    # baca byte di thread utama (tarfile tidak thread-safe)
            if not m.isfile():
                continue
            if "\\" in m.name or not m.name.startswith(awalan) or not m.name.endswith(".png"):
                n_lain += 1
                continue
            k = m.name[len(awalan):]
            idx = peta.get(k)
            if idx is None:
                n_ekstra += k not in kunci_semua
                continue
            data = tf.extractfile(m).read()
            tertunda.add(ex.submit(_dekode_satu, data, idx, arr, kanal, m.name))
            if len(tertunda) >= 8 * n_thread:
                selesai, tertunda = wait(tertunda, return_when=FIRST_COMPLETED)
                tuntaskan(selesai)
        tuntaskan(tertunda)
    return terisi, n_ekstra, n_lain


def siapkan_kondisi(kondisi, cfg, meta=None, indeks_subset=None, detak=None, cetak=_cetak):
    """Salin <kondisi>.tar Drive -> lokal, verifikasi SHA-256, dekode PNG ke <kondisi>_uint8.npy (N, C, 224, 224).

    Urutan baris cache = urutan baris manifest (indeks baris = ID sampel). indeks_subset (opsional, untuk tes):
    hanya baris itu yang didekode; baris lain tetap 0 dan cache semacam ini ditolak jalankan_proses.
    Dilewati bila penanda <kondisi>_siap.json yang cocok (sesi, tar, manifest, subset) sudah ada.
    """
    if kondisi not in KONDISI_SEMUA:
        raise ValueError(f"kondisi tidak dikenal: {kondisi}")
    detak = detak or (lambda: None)
    nama_tar = f"{kondisi}.tar"
    sha_harap = baca_checksum(cfg).get(nama_tar)              # keduanya dibuat notebook 00
    info = baca_isi_arsip(cfg).get(nama_tar)
    if sha_harap is None:
        raise PersiapanBelumAda(f"{nama_tar} tidak ada di {NAMA_CHECKSUM}. "
                                + PESAN_NOTEBOOK_00.format(f"{NAMA_CHECKSUM}, dengan paksa=True"))
    if info is None:
        raise PersiapanBelumAda(f"{nama_tar} tidak ada di {NAMA_ISI_ARSIP}. " + PESAN_NOTEBOOK_00.format(NAMA_ISI_ARSIP))
    if not info.get("lulus"):
        raise CacheTidakValid(f"{NAMA_ISI_ARSIP}: {nama_tar} TIDAK lulus pemeriksaan struktur: {info.get('masalah')}. "
                              f"Perbaiki/unggah ulang arsip lalu periksa ulang di notebook 00.")
    kanal = KANAL[kondisi]
    if int(info["kanal"]) != kanal:
        raise CacheTidakValid(f"{NAMA_ISI_ARSIP}: {nama_tar} kanal {info['kanal']}, harus {kanal}")
    meta = meta or muat_meta(cfg)
    if info.get("hash_manifest") not in (None, meta.hash_manifest):
        raise CacheTidakValid(f"manifest_wajah.csv berubah sejak {nama_tar} diperiksa; periksa ulang arsip "
                              f"di notebook 00")
    n = len(meta.manifest)
    if indeks_subset is not None:
        indeks_subset = np.unique(np.asarray(indeks_subset, np.int64))
        if len(indeks_subset) == 0 or indeks_subset[0] < 0 or indeks_subset[-1] >= n:
            raise ValueError(f"indeks_subset harus tidak kosong dan di dalam 0..{n - 1}")
    p_npy, p_siap, p_tar, p_verif = _path_cache(kondisi, cfg)
    cfg.dir_lokal.mkdir(parents=True, exist_ok=True)

    harap = dict(n=n, kanal=kanal, sha256_tar=sha_harap, hash_manifest=meta.hash_manifest,
                 hash_subset=_hash_subset(indeks_subset), id_sesi=cfg.id_sesi)
    s = _cache_cocok(p_npy, p_siap, harap)
    if s is not None:
        cetak(f"[cache] {kondisi}: siap (dibuat {s.get('dibuat')}), dilewati")
        return CacheKondisi(kondisi, p_npy, n, kanal, sha_harap, meta.hash_manifest, s.get("durasi", {}), True,
                            indeks_subset)

    durasi = {"salin_s": 0.0, "hash_s": 0.0, "dekode_s": 0.0, "validasi_s": 0.0}
    p_drive = cfg.dir_data / nama_tar
    ukuran = p_drive.stat().st_size
    if ukuran != int(info["ukuran_byte"]):
        raise ChecksumTidakCocok(f"{p_drive}: ukuran {ukuran} byte, {NAMA_ISI_ARSIP} mencatat {info['ukuran_byte']}. "
                                 f"Arsip di Drive berubah sejak diperiksa; periksa ulang di notebook 00.")

    # 1. salin (dilewati bila salinan lokal berukuran sama dan sudah terverifikasi)
    terverifikasi = False
    if p_tar.exists() and p_tar.stat().st_size == ukuran and p_verif.exists():
        try:
            v = baca_json(p_verif)
            st = p_tar.stat()
            terverifikasi = (v["sha256"] == sha_harap and v["ukuran"] == st.st_size
                             and v["mtime_ns"] == st.st_mtime_ns)
        except Exception:
            terverifikasi = False
    if not terverifikasi:
        p_verif.unlink(missing_ok=True)
        cetak(f"[cache] {kondisi}: salin {ukuran / 1e9:.2f} GB dari Drive ...")
        t0 = time.perf_counter()
        part = p_tar.with_name(p_tar.name + ".part")
        shutil.copyfile(p_drive, part)
        os.replace(part, p_tar)
        durasi["salin_s"] = time.perf_counter() - t0
        detak()

        # 2. verifikasi hash
        t0 = time.perf_counter()
        sha = sha256_berkas(p_tar, cetak)
        durasi["hash_s"] = time.perf_counter() - t0
        if sha != sha_harap:
            p_tar.unlink(missing_ok=True)
            raise ChecksumTidakCocok(
                f"SHA-256 salinan lokal {nama_tar} = {sha}, {NAMA_CHECKSUM} = {sha_harap}. Salinan lokal dihapus; "
                f"tidak ada yang dilatih. Jalankan lagi (salinan bisa rusak saat disalin); bila tetap berbeda, "
                f"arsip di Drive berubah sejak checksum dibuat.")
        st = p_tar.stat()
        tulis_json(p_verif, {"sha256": sha, "ukuran": st.st_size, "mtime_ns": st.st_mtime_ns})
        detak()
    else:
        cetak(f"[cache] {kondisi}: tar lokal sudah terverifikasi, salin & hash dilewati")

    # 3. dekode ke memmap
    p_siap.unlink(missing_ok=True)
    n_thread = cfg.n_thread_dekode or max(1, os.cpu_count() or 1)
    kunci = _kunci_manifest(meta.manifest)
    if len(set(kunci)) != n:
        raise CacheTidakValid("manifest memuat pasangan (kode, m) ganda")
    dipilih = np.ones(n, bool) if indeks_subset is None else np.isin(np.arange(n), indeks_subset)
    peta = {k: i for i, k in enumerate(kunci) if dipilih[i]}
    cetak(f"[cache] {kondisi}: dekode {len(peta)} PNG ({n_thread} thread) ...")
    t0 = time.perf_counter()
    arr = np.lib.format.open_memmap(p_npy, mode="w+", dtype=np.uint8, shape=(n, kanal, UKURAN, UKURAN))
    try:
        terisi, n_ekstra, n_lain = _dekode_tar(p_tar, info["awalan"], peta, set(kunci), arr, kanal, n_thread)
        arr.flush()
    except BaseException:
        del arr
        p_npy.unlink(missing_ok=True)
        raise
    del arr
    durasi["dekode_s"] = time.perf_counter() - t0
    detak()

    # 4. validasi: tiap baris terpilih terisi tepat sekali, baris lain tidak tersentuh
    t0 = time.perf_counter()
    kosong = int((terisi[dipilih] == 0).sum())
    ganda = int((terisi[dipilih] > 1).sum())
    liar = int((terisi[~dipilih] != 0).sum())
    if kosong or ganda or liar:
        p_npy.unlink(missing_ok=True)
        raise CacheTidakValid(f"{kondisi}: {kosong} baris manifest tidak terisi, {ganda} terisi > 1 kali, "
                              f"{liar} baris di luar subset terisi")
    if n_ekstra or n_lain:
        cetak(f"[cache] {kondisi}: PERINGATAN {n_ekstra} anggota tar di luar manifest, {n_lain} anggota lain "
              f"(diabaikan)")
    cek = np.load(p_npy, mmap_mode="r")
    if cek.shape != (n, kanal, UKURAN, UKURAN) or cek.dtype != np.uint8:
        raise CacheTidakValid(f"{p_npy}: bentuk {cek.shape} {cek.dtype}")
    del cek
    durasi["validasi_s"] = time.perf_counter() - t0
    durasi = {k: round(v, 2) for k, v in durasi.items()}
    tulis_json(p_siap, dict(harap, kondisi=kondisi, n_terisi=int(dipilih.sum()), ukuran_tar_byte=ukuran,
                            n_ekstra_tar=n_ekstra, n_lain_tar=n_lain, durasi=durasi, dibuat=_sekarang()))

    # 5. hemat disk
    if cfg.hapus_tar_lokal:
        p_tar.unlink(missing_ok=True)
        p_verif.unlink(missing_ok=True)
    cetak(f"[cache] {kondisi}: siap; salin {durasi['salin_s']:.0f}s, hash {durasi['hash_s']:.0f}s, "
          f"dekode {durasi['dekode_s']:.0f}s")
    return CacheKondisi(kondisi, p_npy, n, kanal, sha_harap, meta.hash_manifest, durasi, False, indeks_subset)


def hapus_cache(kondisi, cfg, termasuk_tar=True):
    p_npy, p_siap, p_tar, p_verif = _path_cache(kondisi, cfg)
    for p in (p_npy, p_siap) + ((p_tar, p_verif) if termasuk_tar else ()):
        p.unlink(missing_ok=True)


# ============================================================================ loader
class DatasetCache(Dataset):
    """Menerima satu array indeks batch -> (x uint8 [B,C,224,224], y int64, idx int64). Memmap dibuka malas."""

    def __init__(self, path_npy, label):
        self.path_npy = str(path_npy)
        self.label = np.asarray(label, np.int64)
        self._arr = None

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx_batch):
        if self._arr is None:
            self._arr = np.load(self.path_npy, mmap_mode="r")
        idx = np.sort(np.asarray(idx_batch, np.int64))      # baca memmap berurutan
        x = torch.from_numpy(np.ascontiguousarray(self._arr[idx]))
        return x, torch.from_numpy(self.label[idx]), torch.from_numpy(idx)

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_arr"] = None
        return d


def urutan_batch_latih(idx_latih, epoch, batch=BATCH_LATIH):
    """Urutan batch epoch ini dari default_rng([2026, epoch]); drop_last. Identik antarkondisi/arsitektur."""
    perm = np.random.default_rng([BENIH, epoch]).permutation(np.asarray(idx_latih, np.int64))
    n = len(perm) // batch
    return [perm[i * batch:(i + 1) * batch] for i in range(n)]


def urutan_batch_eval(idx, batch=BATCH_EVAL):
    idx = np.asarray(idx, np.int64)
    return [idx[i:i + batch] for i in range(0, len(idx), batch)]


class SamplerLatih(Sampler):
    """Daftar batch per epoch; set_epoch() dipanggil sebelum tiap epoch (indeks diambil di proses utama)."""

    def __init__(self, idx_latih, batch=BATCH_LATIH):
        self.idx = np.asarray(idx_latih, np.int64)
        self.batch = batch
        self.epoch = 1

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        return iter(urutan_batch_latih(self.idx, self.epoch, self.batch))

    def __len__(self):
        return len(self.idx) // self.batch


def _init_worker(_):
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


def buat_loader(dataset, sampler, cfg):
    nw = cfg.num_workers
    return DataLoader(dataset, batch_size=None, sampler=sampler, num_workers=nw, pin_memory=True,
                      persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None,
                      worker_init_fn=_init_worker if nw > 0 else None,
                      timeout=TIMEOUT_LOADER_S if nw > 0 else 0)


# ============================================================================ augmentasi GPU
def ambil_param_augmentasi(n, generator, device, ukuran=(UKURAN, UKURAN)):
    """Parameter acak per sampel (algoritme RandomResizedCrop torchvision, tervektorisasi).

    Kembalian: dict i, j, h, w (piksel, float64), sudut (derajat, float64), flip (bool).
    """
    H, W = ukuran
    area = float(H * W)
    kw = dict(generator=generator, device=device, dtype=torch.float64)
    s = SKALA_CROP[0] + (SKALA_CROP[1] - SKALA_CROP[0]) * torch.rand(n, 10, **kw)
    lo, hi = math.log(RASIO_CROP[0]), math.log(RASIO_CROP[1])
    r = torch.exp(lo + (hi - lo) * torch.rand(n, 10, **kw))
    w = torch.round(torch.sqrt(area * s * r))
    h = torch.round(torch.sqrt(area * s / r))
    ok = (w > 0) & (w <= W) & (h > 0) & (h <= H)
    ada = ok.any(1)
    pertama = ok.to(torch.uint8).argmax(1, keepdim=True)          # percobaan valid pertama
    w = torch.where(ada, w.gather(1, pertama).squeeze(1), torch.full_like(ada, W, dtype=torch.float64))
    h = torch.where(ada, h.gather(1, pertama).squeeze(1), torch.full_like(ada, H, dtype=torch.float64))
    i = torch.minimum(torch.floor(torch.rand(n, **kw) * (H - h + 1)), H - h)
    j = torch.minimum(torch.floor(torch.rand(n, **kw) * (W - w + 1)), W - w)
    sudut = (2 * torch.rand(n, **kw) - 1) * SUDUT_MAKS
    flip = torch.rand(n, **kw) < P_FLIP
    return dict(i=i, j=j, h=h, w=w, sudut=sudut, flip=flip)


def grid_augmentasi(param, ukuran=(UKURAN, UKURAN)):
    """Pemetaan koordinat keluaran -> sumber (crop-resize -> flip -> rotasi) dan masker isi-0.

    Untuk piksel keluaran p: q = R(theta) p; masker = |q_x| <= 1 dan |q_y| <= 1 (diperiksa sebelum flip);
    flip: q_x <- -q_x; sumber = (c_x + s_x q_x, c_y + s_y q_y), lalu dibatasi ke pusat piksel terluar area
    crop. Pembatasan ini sama dengan perilaku tepi resize torchvision (indeks sumber di-clamp ke dalam crop),
    sehingga tepi keluaran tidak mencampur piksel di luar crop atau padding 0.
    Kembalian: grid [B,H,W,2] (x, y ternormalisasi, align_corners=False), masker [B,1,H,W] float.
    """
    H, W = ukuran
    rad = torch.deg2rad(param["sudut"]).float()
    cos, sin, nol = torch.cos(rad), torch.sin(rad), torch.zeros_like(rad)
    theta = torch.stack([torch.stack([cos, -sin, nol], 1), torch.stack([sin, cos, nol], 1)], 1)
    q = F.affine_grid(theta, (len(rad), 1, H, W), align_corners=False)
    masker = (q.abs() <= 1).all(-1).unsqueeze(1).float()
    tanda = torch.where(param["flip"], -1.0, 1.0).float().to(q.device)
    h, w = param["h"].float(), param["w"].float()
    i, j = param["i"].float(), param["j"].float()
    cx, cy = (2 * j + w) / W - 1, (2 * i + h) / H - 1
    sx, sy = w / W, h / H
    gx = cx[:, None, None] + (sx * tanda)[:, None, None] * q[..., 0]
    gy = cy[:, None, None] + sy[:, None, None] * q[..., 1]
    x_lo, x_hi = (2 * j + 1) / W - 1, (2 * (j + w) - 1) / W - 1      # pusat piksel kolom pertama/terakhir crop
    y_lo, y_hi = (2 * i + 1) / H - 1, (2 * (i + h) - 1) / H - 1
    gx = torch.minimum(torch.maximum(gx, x_lo[:, None, None]), x_hi[:, None, None])
    gy = torch.minimum(torch.maximum(gy, y_lo[:, None, None]), y_hi[:, None, None])
    return torch.stack([gx, gy], -1), masker


def terapkan_augmentasi(x, param):
    """x float [B,C,H,W] (0..1) -> satu kali resampling bilinear + isi 0 di luar citra hasil crop."""
    grid, masker = grid_augmentasi(param, tuple(x.shape[-2:]))
    y = F.grid_sample(x, grid, mode="bilinear", padding_mode=PADDING_GRID, align_corners=False)
    return y * masker


_MS = {}


def normalisasi(x, kanal):
    kunci = (kanal, x.device)
    if kunci not in _MS:
        mean, std = (MEAN_IR, STD_IR) if kanal == 1 else (MEAN_RGB, STD_RGB)
        _MS[kunci] = (torch.tensor(mean, device=x.device).view(1, -1, 1, 1),
                      torch.tensor(std, device=x.device).view(1, -1, 1, 1))
    mean, std = _MS[kunci]
    return (x - mean) / std


def praproses_latih(x_u8, generator):
    x = x_u8.float().div_(255)
    p = ambil_param_augmentasi(x.shape[0], generator, x.device, tuple(x.shape[-2:]))
    return normalisasi(terapkan_augmentasi(x, p), x.shape[1])


def praproses_eval(x_u8):
    return normalisasi(x_u8.float().div_(255), x_u8.shape[1])


def generator_augmentasi(epoch, device):
    benih = int(np.random.SeedSequence([BENIH, int(epoch)]).generate_state(1, np.uint64)[0] >> np.uint64(1))
    return torch.Generator(device=device).manual_seed(benih)


# ============================================================================ model & optimasi
def set_benih(benih=BENIH):
    random.seed(benih)
    np.random.seed(benih)
    torch.manual_seed(benih)
    torch.cuda.manual_seed_all(benih)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _kunci_kepala(model):
    cls = model.pretrained_cfg.get("classifier")
    kunci = [k for k in model.state_dict() if k == cls or k.startswith(f"{cls}.")]
    if not kunci:
        raise RuntimeError(f"tensor kepala klasifikasi '{cls}' tidak ditemukan")
    return kunci


def buat_model(arsitektur, in_chans):
    """timm, pralatih ImageNet, num_classes=2. Kepala klasifikasi diinisialisasi identik antarkondisi.

    Dengan benih yang sama, stem in_chans=1 memakai bilangan acak lebih sedikit daripada in_chans=3 sehingga
    inisialisasi kepala berbeda; karena itu kepala disalin dari model referensi in_chans=3 (benih 2026).
    Kembalian: (model, sha256 kepala awal).
    """
    import timm
    nama = ARSITEKTUR[arsitektur]
    set_benih()
    ref = timm.create_model(nama, pretrained=False, num_classes=2, in_chans=3)
    kepala = {k: ref.state_dict()[k].clone() for k in _kunci_kepala(ref)}
    del ref
    set_benih()
    model = timm.create_model(nama, pretrained=True, num_classes=2, in_chans=in_chans)
    hasil = model.load_state_dict(kepala, strict=False)
    if hasil.unexpected_keys:
        raise RuntimeError(f"kepala referensi tidak cocok: {hasil.unexpected_keys}")
    h = hashlib.sha256()
    for k in sorted(kepala):
        h.update(kepala[k].detach().cpu().contiguous().numpy().tobytes())
    return model, h.hexdigest()


def buat_optimizer(model):
    """AdamW; bias dan parameter normalisasi (semua parameter <= 1 dimensi) tanpa weight decay.

    Sama untuk ketiga arsitektur: daftar model.no_weight_decay() timm sengaja TIDAK dipakai (Tabel 3.6).
    """
    from timm.optim import param_groups_weight_decay
    grup = param_groups_weight_decay(model, weight_decay=WEIGHT_DECAY, no_weight_decay_list=())
    return torch.optim.AdamW(grup, lr=LR)


class JadwalLR:
    """Faktor lr per iterasi: warm-up linear 1 epoch, lalu cosine ke 0 pada akhir epoch 30."""

    def __init__(self, langkah_per_epoch):
        self.warmup = EPOCH_WARMUP * langkah_per_epoch
        self.total = EPOCH_MAKS * langkah_per_epoch

    def __call__(self, t):
        if t < self.warmup:
            return (t + 1) / self.warmup
        u = min(1.0, (t - self.warmup) / max(1, self.total - self.warmup))
        return 0.5 * (1.0 + math.cos(math.pi * u))


def buat_scheduler(opt, langkah_per_epoch):
    return torch.optim.lr_scheduler.LambdaLR(opt, JadwalLR(langkah_per_epoch))


# ============================================================================ metrik
def _ap(y, p):
    """Average precision (definisi sklearn: sum (R_n - R_{n-1}) P_n, ambang = skor unik)."""
    o = np.argsort(-p, kind="mergesort")
    y, p = y[o], p[o]
    batas = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    tp = np.cumsum(y)[batas]
    fp = (batas + 1) - tp
    prec = tp / (tp + fp)
    rec = tp / max(1, y.sum())
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def _roc_auc(y, p):
    """ROC-AUC lewat statistik Mann-Whitney (peringkat rata-rata untuk skor seri)."""
    r = pd.Series(p).rank(method="average").to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def hitung_metrik(y, prob, ambang=AMBANG):
    y = np.asarray(y, np.int64)
    prob = np.asarray(prob, np.float64)
    pred = (prob >= ambang).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    def bagi(a, b):
        return a / b if b else 0.0

    rec, spes, pres = bagi(tp, tp + fn), bagi(tn, tn + fp), bagi(tp, tp + fp)
    pen = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    dua_kelas = 0 < y.sum() < len(y)
    ok = np.isfinite(prob).all() and dua_kelas
    return dict(mcc=bagi(tp * tn - fp * fn, pen), balanced_accuracy=(rec + spes) / 2,
                f1=bagi(2 * pres * rec, pres + rec), presisi=pres, recall=rec, spesifisitas=spes,
                akurasi=bagi(tp + tn, len(y)), pr_auc=_ap(y, prob) if ok else math.nan,
                roc_auc=_roc_auc(y, prob) if ok else math.nan,
                confusion_matrix={"tn": tn, "fp": fp, "fn": fn, "tp": tp},
                n=len(y), n_drowsy=int(y.sum()), ambang=ambang)


# ============================================================================ langkah latih & evaluasi
def _langkah_latih(model, opt, scaler, sched, crit, x_u8, y, gen):
    with torch.no_grad():
        xin = praproses_latih(x_u8, gen)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = crit(model(xin), y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    sched.step()
    return loss.detach()


def _jumlah_step_optimizer(opt):
    for st in opt.state.values():
        if "step" in st:
            return int(st["step"])
    return 0


def _latih_epoch(model, opt, scaler, sched, crit, loader, sampler, epoch, dev, pemantau=None,
                 maks_langkah=None):
    """Satu epoch; satu-satunya sinkronisasi GPU tiap 50 langkah (pengaman NaN) dan di akhir epoch."""
    model.train()
    sampler.set_epoch(epoch)
    gen = generator_augmentasi(epoch, dev)
    n_langkah = len(sampler) if maks_langkah is None else min(maks_langkah, len(sampler))
    loss_sum = torch.zeros((), device=dev)
    n_nf = torch.zeros((), device=dev, dtype=torch.int64)
    step_awal = _jumlah_step_optimizer(opt)
    tunggu, k, lr_akhir = 0.0, 0, math.nan
    torch.cuda.reset_peak_memory_stats()
    t_mulai = time.perf_counter()
    it = iter(loader)
    try:
        while k < n_langkah:
            if pemantau is not None and pemantau.harus_berhenti:
                raise ProsesDihentikan(pemantau.alasan_berhenti)
            t0 = time.perf_counter()
            x, y, _ = next(it)
            tunggu += time.perf_counter() - t0
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            lr_akhir = opt.param_groups[0]["lr"]
            loss = _langkah_latih(model, opt, scaler, sched, crit, x, y, gen)
            fin = torch.isfinite(loss)
            loss_sum += torch.where(fin, loss.float(), torch.zeros_like(loss, dtype=torch.float32))
            n_nf += (~fin).long()
            k += 1
            if KAIT_UJI is not None:                    # hanya diisi oleh tes notebook 00
                KAIT_UJI(epoch, k)
            if k % 50 == 0 and int(n_nf) > BATAS_NONFINITE * len(sampler):
                raise ProsesGagal(f"epoch {epoch}: loss non-finite pada {int(n_nf)} dari {k} langkah "
                                  f"(> {BATAS_NONFINITE:.0%} langkah per epoch)")
    finally:
        del it
    torch.cuda.synchronize()
    durasi = time.perf_counter() - t_mulai
    n_nf = int(n_nf)
    n_finite = k - n_nf
    return dict(n_langkah=k, loss=float(loss_sum) / n_finite if n_finite else math.nan, langkah_nonfinite=n_nf,
                langkah_dilewati_scaler=k - (_jumlah_step_optimizer(opt) - step_awal), durasi_s=durasi,
                tunggu_data_s=tunggu, citra_per_s=k * BATCH_LATIH / durasi if durasi > 0 else math.nan,
                lr_akhir=lr_akhir, vram_puncak_mib=torch.cuda.max_memory_allocated() / 2 ** 20)


def _evaluasi(model, loader, w_kelas, dev, maks_batch=None):
    """Forward FP16 tanpa augmentasi -> loss CE berbobot (rata-rata berbobot), prob drowsy, label, indeks."""
    model.eval()
    loss_sum = torch.zeros((), device=dev, dtype=torch.float64)
    w_sum = torch.zeros((), device=dev, dtype=torch.float64)
    probs, ys, idxs = [], [], []
    with torch.inference_mode():
        for b, (x, y, idx) in enumerate(loader):
            if maks_batch is not None and b >= maks_batch:
                break
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logit = model(praproses_eval(x))
            logit = logit.float()
            loss_sum += F.cross_entropy(logit, y, weight=w_kelas, reduction="sum").double()
            w_sum += w_kelas[y].sum().double()
            probs.append(torch.softmax(logit, 1)[:, 1])
            ys.append(y)
            idxs.append(idx)
    model.train()
    return dict(loss=float(loss_sum / w_sum), prob=torch.cat(probs).cpu().numpy().astype(np.float64),
                y=torch.cat(ys).cpu().numpy(), idx=torch.cat(idxs).numpy())


def _df_prediksi(meta, ev, kondisi, arsitektur, fold):
    m = meta.manifest.iloc[ev["idx"]]
    if not np.array_equal(m.label.to_numpy(), ev["y"]):
        raise RuntimeError("label loader tidak cocok dengan manifest")
    return pd.DataFrame(dict(subjek=m.subjek.to_numpy(), kode=m.kode.to_numpy(), m=m.m.to_numpy(),
                             label=ev["y"], prob_drowsy=ev["prob"], pred=(ev["prob"] >= AMBANG).astype(np.int64),
                             kondisi=kondisi, arsitektur=arsitektur, fold=fold))[KOLOM_PREDIKSI]


# ============================================================================ status & kunci
def _dir_proses(cfg, arsitektur, kondisi, fold):
    return cfg.dir_hasil / arsitektur / kondisi / f"fold{fold}"


def _baca_log(p):
    try:
        return pd.read_csv(p) if p.exists() else None
    except Exception:
        return None


def status_satu(d):
    """Status dari berkas per proses (sumber kebenaran): selesai.json > galat.txt > terakhir.pt/mulai > belum."""
    r = dict(status="belum", epoch_terakhir=None, epoch_terbaik=None, mcc_val_terbaik=None, mcc_uji=None,
             mulai=None, selesai=None, durasi_s=None, gpu=None)
    if (d / "lingkungan.json").exists():
        try:
            lk = baca_json(d / "lingkungan.json")
            r["mulai"] = lk["riwayat_sesi"][0]["mulai"]
            r["gpu"] = lk["riwayat_sesi"][-1].get("gpu")
        except Exception:
            pass
    log = _baca_log(d / "log_epoch.csv")
    if log is not None and len(log):
        r["epoch_terakhir"] = int(log.epoch.iloc[-1])
        b = int(log.mcc_val.to_numpy().argmax())
        r["epoch_terbaik"], r["mcc_val_terbaik"] = int(log.epoch.iloc[b]), float(log.mcc_val.iloc[b])
    if (d / "selesai.json").exists():
        s = baca_json(d / "selesai.json")
        r.update(status="selesai", epoch_terakhir=s.get("n_epoch"), epoch_terbaik=s.get("epoch_terbaik"),
                 mcc_val_terbaik=s.get("mcc_val_terbaik"), mcc_uji=s.get("mcc_uji"), selesai=s.get("waktu_selesai"),
                 durasi_s=s.get("durasi_s"), gpu=s.get("gpu"))
    elif (d / "galat.txt").exists():
        r["status"] = "gagal"
    elif (d / "terakhir.pt").exists() or r["mulai"] is not None:
        r["status"] = "berjalan"
    return r


def _sudah_selesai(d, cfg):
    """True bila selesai.json ada DAN dibuat dengan mode uji (maks_epoch_uji, subset) yang sama dengan cfg.

    Hasil tes tidak pernah dianggap hasil sungguhan, dan sebaliknya.
    """
    p = d / "selesai.json"
    if not p.exists():
        return False
    s = baca_json(p)
    _cek_mode_uji({k: s.get(k) for k in cfg.mode_uji}, cfg, p)
    return True


def _cek_mode_uji(tercatat, cfg, p):
    if tercatat != cfg.mode_uji:
        raise RuntimeError(f"{p} dibuat dengan mode uji {tercatat}, sedangkan cfg {cfg.mode_uji}. Hasil tes dan "
                           f"hasil sungguhan tidak boleh berbagi folder: pakai dir_hasil terpisah untuk tes.")


def perbarui_status(arsitektur, cfg):
    baris = [dict(kondisi=k, fold=f, **status_satu(_dir_proses(cfg, arsitektur, k, f)))
             for k in KONDISI_SEMUA for f in FOLD_SEMUA]
    df = pd.DataFrame(baris)[KOLOM_STATUS]
    tulis_csv(cfg.dir_hasil / arsitektur / "status_proses.csv", df)
    return df


class KunciArsitektur:
    """<hasil>/<arsitektur>/kunci.json: ID sesi + heartbeat; menolak bila sesi lain aktif < 20 menit."""

    def __init__(self, path, id_sesi, paksa=False):
        self.path, self.id_sesi, self.paksa = Path(path), id_sesi, paksa
        self._terakhir = 0.0

    def ambil(self):
        if self.path.exists():
            try:
                k = baca_json(self.path)
                umur = time.time() - float(k["heartbeat_unix"])
                if k.get("id_sesi") != self.id_sesi and umur < KUNCI_KEDALUWARSA_S and not self.paksa:
                    raise KunciAktif(
                        f"Notebook lain (sesi {k.get('id_sesi')}, GPU {k.get('gpu')}) masih aktif untuk arsitektur "
                        f"ini: heartbeat {umur / 60:.1f} menit lalu (< {KUNCI_KEDALUWARSA_S // 60} menit). Tutup sesi "
                        f"itu, atau tunggu, atau set cfg.paksa_kunci=True bila yakin sesi itu sudah mati.")
            except KunciAktif:
                raise
            except Exception:
                pass
        self.detak(paksa=True)
        return self

    def detak(self, paksa=False):
        if not paksa and time.time() - self._terakhir < 60:
            return
        if not paksa:
            try:
                pemilik = baca_json(self.path).get("id_sesi") if self.path.exists() else self.id_sesi
            except Exception:
                pemilik = self.id_sesi
            if pemilik != self.id_sesi:
                raise KunciAktif(f"kunci {self.path} diambil alih sesi {pemilik} (paksa_kunci); sesi ini berhenti "
                                 f"agar dua notebook tidak menulis folder hasil yang sama")
        self._terakhir = time.time()
        tulis_json(self.path, dict(id_sesi=self.id_sesi, gpu=nama_gpu(), heartbeat=_sekarang(),
                                   heartbeat_unix=self._terakhir))

    def lepas(self):
        try:
            if self.path.exists() and baca_json(self.path).get("id_sesi") == self.id_sesi:
                self.path.unlink()
        except Exception:
            pass


# ============================================================================ satu proses
class _MonitorProses:
    """PemantauPerangkat ke disk lokal; disalin ke Drive tiap epoch dan di akhir proses.

    Bila proses dilanjutkan di sesi baru, isi monitor.csv sesi sebelumnya dipertahankan di depan.
    Penjaga termal tidak menginterupsi thread utama; loop latih memeriksa `harus_berhenti` tiap iterasi.
    """

    def __init__(self, cfg, tujuan, nama):
        self.aktif = cfg.pakai_pemantau
        self.tujuan = Path(tujuan)
        self.lokal = cfg.dir_lokal / "monitor" / f"{nama}_{cfg.id_sesi}.csv"
        self.awal = self.tujuan.read_bytes() if self.aktif and self.tujuan.exists() else b""
        self.p = PemantauPerangkat(self.lokal, interupsi_main=False) if self.aktif else None

    def __enter__(self):
        if self.p:
            self.p.start()
        return self

    def salin(self):
        if not self.p or not self.lokal.exists():
            return
        try:
            isi = self.lokal.read_bytes()
            if self.awal:
                isi = self.awal.rstrip(b"\n") + b"\n" + isi.split(b"\n", 1)[-1]   # buang header bagian baru
            tulis_atomik(self.tujuan, isi)
        except Exception as e:
            _cetak(f"[monitor] gagal menyalin log: {e!r}")

    def __exit__(self, *exc):
        if self.p:
            self.p.set_fase("selesai")
            self.p.stop()
            self.salin()
        return False


def _tulis_lingkungan(d, cfg, epoch_mulai):
    p = d / "lingkungan.json"
    riwayat = []
    if p.exists():
        try:
            riwayat = baca_json(p).get("riwayat_sesi", [])
        except Exception:
            riwayat = []
    lk = info_lingkungan()
    riwayat.append(dict(id_sesi=cfg.id_sesi, mulai=_sekarang(), gpu=lk.get("gpu"), epoch_mulai=epoch_mulai,
                        sha256_modul=sha256_modul()))
    lk["riwayat_sesi"] = riwayat
    tulis_json(p, lk)
    return lk


def jalankan_proses(arsitektur, kondisi, fold, cfg, cache=None, meta=None, detak=None):
    """Latih satu (arsitektur, kondisi, fold); lanjutkan dari terakhir.pt bila ada; evaluasi uji di akhir.

    Kembalian: dict ringkas (status 'selesai' atau 'dilewati'). Galat -> galat.txt lalu exception diteruskan.
    """
    if arsitektur not in ARSITEKTUR:
        raise ValueError(f"arsitektur tidak dikenal: {arsitektur}; pilihan {list(ARSITEKTUR)}")
    d = _dir_proses(cfg, arsitektur, kondisi, fold)
    if _sudah_selesai(d, cfg):
        (d / "terakhir.pt").unlink(missing_ok=True)     # sisa sesi yang putus tepat setelah selesai.json
        return dict(status="dilewati", **baca_json(d / "selesai.json"))
    cek_gpu(cfg)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "galat.txt").exists():
        os.replace(d / "galat.txt", d / f"galat_sebelumnya_{datetime.now():%Y%m%d-%H%M%S}.txt")
    detak = detak or (lambda: None)
    if cfg.mode_tes:
        n_sub = None if cfg.indeks_subset_uji is None else len(cfg.indeks_subset_uji)
        _cetak(f"[{arsitektur}|{kondisi}|f{fold}] MODE TES: maks_epoch_uji={cfg.maks_epoch_uji}, data mini "
               f"{n_sub} baris (horizon cosine tetap {EPOCH_MAKS} epoch)")
    try:
        meta = meta or muat_meta(cfg)
        cache = cache or siapkan_kondisi(kondisi, cfg, meta=meta, indeks_subset=cfg.indeks_subset_uji, detak=detak)
        if cache.kondisi != kondisi or cache.hash_manifest != meta.hash_manifest:
            raise CacheTidakValid("cache tidak sesuai kondisi/manifest proses ini")
        if _hash_subset(cache.indeks_subset) != _hash_subset(cfg.indeks_subset_uji):
            raise CacheTidakValid("cache subset (indeks_subset) tidak sesuai cfg.indeks_subset_uji; cache subset "
                                  "tidak boleh dipakai untuk pelatihan sungguhan")
        with _MonitorProses(cfg, d / "monitor.csv", f"{arsitektur}_{kondisi}_fold{fold}") as mon:
            return _jalankan_proses_inti(arsitektur, kondisi, fold, cfg, cache, meta, d, mon, detak)
    except (ProsesDihentikan, KunciAktif, KeyboardInterrupt):
        _status_aman(arsitektur, cfg)
        raise
    except Exception as e:
        teks = (f"waktu: {_sekarang()}\nsesi: {cfg.id_sesi}\nproses: {arsitektur}/{kondisi}/fold{fold}\n"
                f"galat: {e!r}\n\n{traceback.format_exc()}")
        if isinstance(e, torch.OutOfMemoryError):
            teks = f"CUDA OOM pada batch {BATCH_LATIH}. JANGAN menurunkan ukuran batch; laporkan.\n\n" + teks
        tulis_atomik(d / "galat.txt", teks)
        _status_aman(arsitektur, cfg)
        raise


def _status_aman(arsitektur, cfg):
    try:
        perbarui_status(arsitektur, cfg)
    except Exception as e:
        _cetak(f"[status] gagal memperbarui status_proses.csv: {e!r}")


def _indeks_proses(meta, fold, bagian, cfg):
    """indeks_fold; pada tes data mini dibatasi ke cfg.indeks_subset_uji."""
    idx = indeks_fold(meta, fold, bagian)
    if cfg.indeks_subset_uji is None:
        return idx
    idx = {b: np.intersect1d(v, cfg.indeks_subset_uji) for b, v in idx.items()}
    kosong = [b for b, v in idx.items() if len(v) == 0]
    if kosong:
        raise ValueError(f"fold {fold}: bagian {kosong} kosong pada data mini")
    return idx


def _jalankan_proses_inti(arsitektur, kondisi, fold, cfg, cache, meta, d, mon, detak):
    dev = torch.device("cuda")
    tag = f"[{arsitektur}|{kondisi}|f{fold}]"
    kanal = KANAL[kondisi]
    pemantau = mon.p

    idx = _indeks_proses(meta, fold, ("latih", "validasi"), cfg)   # data uji belum disentuh
    y_latih = meta.label[idx["latih"]]
    w_kelas = bobot_kelas(y_latih)
    n_langkah = len(idx["latih"]) // BATCH_LATIH
    if n_langkah < 1:
        raise ValueError(f"data latih ({len(idx['latih'])}) kurang dari satu batch")

    model, hash_kepala = buat_model(arsitektur, kanal)
    model = model.to(dev)
    opt = buat_optimizer(model)
    scaler = torch.amp.GradScaler("cuda")
    sched = buat_scheduler(opt, n_langkah)
    crit = nn.CrossEntropyLoss(weight=w_kelas.to(dev))

    st = dict(epoch=0, mcc_terbaik=-math.inf, epoch_terbaik=None, kesabaran=0, log=[], durasi_s=0.0,
              tunggu_data_s=0.0, waktu_mulai=_sekarang(), sha256_modul=[sha256_modul()],
              sesi=[cfg.id_sesi])
    p_akhir = d / "terakhir.pt"
    p_terbaik = d / "terbaik.pt"
    buat_ulang_terbaik = False
    if p_akhir.exists():
        ck = torch.load(p_akhir, map_location="cpu", weights_only=False)
        if (ck["arsitektur"], ck["kondisi"], ck["fold"]) != (arsitektur, kondisi, fold):
            raise RuntimeError(f"{p_akhir} milik proses lain: {ck['arsitektur']}/{ck['kondisi']}/fold{ck['fold']}")
        if ck["sha256_tar"] != cache.sha256_tar:
            raise RuntimeError(f"{p_akhir} dibuat dari tar dengan SHA-256 berbeda")
        _cek_mode_uji({k: ck.get(k) for k in cfg.mode_uji}, cfg, p_akhir)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        sched.load_state_dict(ck["scheduler"])
        st = ck["status"]
        if sha256_modul() not in st["sha256_modul"]:
            _cetak(f"{tag} PERINGATAN: pelatihan_uldd.py berubah sejak proses ini dimulai; kedua hash dicatat")
            st["sha256_modul"].append(sha256_modul())
        st["sesi"].append(cfg.id_sesi)
        random.setstate(ck["rng"]["python"])
        np.random.set_state(ck["rng"]["numpy"])
        torch.set_rng_state(ck["rng"]["torch"])
        torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        del ck
        # terakhir.pt ditulis sebelum terbaik.pt; bila sesi putus di antaranya, bobot terbaik = bobot terakhir.pt
        ep_tb = _epoch_checkpoint(p_terbaik)
        if st["epoch_terbaik"] is not None and ep_tb != st["epoch_terbaik"]:
            if st["epoch_terbaik"] != st["epoch"]:
                raise ProsesGagal(f"terbaik.pt (epoch {ep_tb}) tidak cocok dengan terakhir.pt (epoch terbaik "
                                  f"{st['epoch_terbaik']}); bobot epoch terbaik tidak bisa dipulihkan")
            buat_ulang_terbaik = True
        tulis_csv(d / "log_epoch.csv", pd.DataFrame(st["log"], columns=KOLOM_LOG))
        _cetak(f"{tag} lanjut dari epoch {st['epoch'] + 1} (terbaik ep {st['epoch_terbaik']}, "
               f"MCC val {st['mcc_terbaik']:.4f}, kesabaran {st['kesabaran']})")
    lk = _tulis_lingkungan(d, cfg, st["epoch"] + 1)
    perbarui_status(arsitektur, cfg)

    ds = DatasetCache(cache.path_npy, meta.label)
    sampler = SamplerLatih(idx["latih"])
    loader_latih = buat_loader(ds, sampler, cfg)
    loader_val = buat_loader(ds, urutan_batch_eval(idx["validasi"]), cfg)
    w_dev = w_kelas.to(dev)
    if pemantau:
        pemantau.suhu_maks_reset()

    def simpan_terbaik(epoch, ev, mt):
        simpan_pt_atomik(dict(model=model.state_dict(), arsitektur=arsitektur, nama_timm=ARSITEKTUR[arsitektur],
                              in_chans=kanal, kondisi=kondisi, fold=fold, epoch=epoch, mcc_val=mt["mcc"],
                              metrik_val=mt, mean=MEAN_IR if kanal == 1 else MEAN_RGB,
                              std=STD_IR if kanal == 1 else STD_RGB, ukuran=UKURAN, ambang=AMBANG,
                              reparameterisasi=False, sha256_tar=cache.sha256_tar, sha256_modul=sha256_modul(),
                              **cfg.mode_uji), p_terbaik, cfg.dir_lokal)
        pv = _df_prediksi(meta, ev, kondisi, arsitektur, fold)
        pv["epoch"] = epoch
        tulis_csv(d / "prediksi_validasi.csv", pv)

    if buat_ulang_terbaik:
        _cetak(f"{tag} terbaik.pt epoch {st['epoch_terbaik']} belum tersimpan; dibuat ulang dari terakhir.pt")
        ev = _evaluasi(model, loader_val, w_dev, dev)
        simpan_terbaik(st["epoch_terbaik"], ev, hitung_metrik(ev["y"], ev["prob"]))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler.step\(\)`")
        while st["epoch"] < cfg.batas_epoch and st["kesabaran"] < KESABARAN:
            epoch = st["epoch"] + 1
            if pemantau:
                pemantau.set_fase(f"latih:{epoch}")
            t0 = time.perf_counter()
            r = _latih_epoch(model, opt, scaler, sched, crit, loader_latih, sampler, epoch, dev, pemantau)
            if r["langkah_nonfinite"] > BATAS_NONFINITE * r["n_langkah"] or r["langkah_nonfinite"] == r["n_langkah"]:
                raise ProsesGagal(f"epoch {epoch}: loss non-finite pada {r['langkah_nonfinite']} dari "
                                  f"{r['n_langkah']} langkah")
            if pemantau:
                pemantau.set_fase(f"val:{epoch}")
            ev = _evaluasi(model, loader_val, w_dev, dev)
            if not math.isfinite(ev["loss"]) or not np.isfinite(ev["prob"]).all():
                raise ProsesGagal(f"epoch {epoch}: loss/prob validasi non-finite (bobot model rusak)")
            mt = hitung_metrik(ev["y"], ev["prob"])
            terbaik = mt["mcc"] > st["mcc_terbaik"]          # seri -> epoch lebih awal dipertahankan
            if terbaik:
                st.update(mcc_terbaik=mt["mcc"], epoch_terbaik=epoch, kesabaran=0)
            else:
                st["kesabaran"] += 1
            durasi_ep = time.perf_counter() - t0
            suhu = pemantau.suhu_maks_reset() if pemantau else math.nan
            st["log"].append(dict(epoch=epoch, lr_akhir=r["lr_akhir"], loss_latih=r["loss"], loss_val=ev["loss"],
                                  mcc_val=mt["mcc"], ba_val=mt["balanced_accuracy"], f1_val=mt["f1"],
                                  durasi_s=round(durasi_ep, 2), tunggu_data_s=round(r["tunggu_data_s"], 2),
                                  citra_per_s=round(r["citra_per_s"], 1), vram_puncak_mib=round(r["vram_puncak_mib"], 1),
                                  langkah_nonfinite=r["langkah_nonfinite"], suhu_gpu_maks=suhu,
                                  acc_val=mt["akurasi"], langkah_dilewati_scaler=r["langkah_dilewati_scaler"]))
            st["epoch"] = epoch
            st["durasi_s"] += durasi_ep
            st["tunggu_data_s"] += r["tunggu_data_s"]
            simpan_pt_atomik(dict(model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                                  scheduler=sched.state_dict(), status=st, arsitektur=arsitektur, kondisi=kondisi,
                                  fold=fold, sha256_tar=cache.sha256_tar, **cfg.mode_uji,
                                  rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                                           torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())),
                             p_akhir, cfg.dir_lokal)
            if terbaik:
                simpan_terbaik(epoch, ev, mt)
            tulis_csv(d / "log_epoch.csv", pd.DataFrame(st["log"])[KOLOM_LOG])
            mon.salin()
            detak()
            perbarui_status(arsitektur, cfg)
            teks_suhu = "" if math.isnan(suhu) else f"{suhu:.0f}C "
            teks_sabar = "*terbaik" if terbaik else f"sabar {st['kesabaran']}"
            _cetak(f"{tag} ep {epoch:02d}/{cfg.batas_epoch} lr {r['lr_akhir']:.2e} loss {r['loss']:.4f}/{ev['loss']:.4f} "
                   f"MCC {mt['mcc']:.4f} BA {mt['balanced_accuracy']:.4f} F1 {mt['f1']:.4f} | {durasi_ep:.0f}s "
                   f"(tunggu {r['tunggu_data_s']:.0f}s) {r['citra_per_s']:.0f} img/s VRAM {r['vram_puncak_mib']:.0f}MiB "
                   f"{teks_suhu}{teks_sabar}")
            if pemantau and pemantau.harus_berhenti:     # terakhir.pt epoch ini sudah tersimpan
                raise ProsesDihentikan(pemantau.alasan_berhenti)
    del loader_latih, loader_val

    # ------------------------------------------------ evaluasi uji (pertama kali data uji dibaca)
    if pemantau:
        pemantau.set_fase("uji")
    if not p_terbaik.exists():
        raise ProsesGagal("terbaik.pt tidak ada setelah pelatihan")
    tb = torch.load(p_terbaik, map_location="cpu", weights_only=False)
    if tb["epoch"] != st["epoch_terbaik"]:
        raise RuntimeError(f"terbaik.pt epoch {tb['epoch']} != epoch terbaik {st['epoch_terbaik']}")
    model.load_state_dict(tb["model"])
    del tb
    t0 = time.perf_counter()
    idx_uji = _indeks_proses(meta, fold, ("uji",), cfg)["uji"]
    loader_uji = buat_loader(ds, urutan_batch_eval(idx_uji), cfg)
    ev = _evaluasi(model, loader_uji, w_dev, dev)
    del loader_uji
    mt = hitung_metrik(ev["y"], ev["prob"])
    mt["loss"] = ev["loss"]
    tulis_csv(d / "prediksi_uji.csv", _df_prediksi(meta, ev, kondisi, arsitektur, fold))
    tulis_json(d / "metrik_uji.json", dict(arsitektur=arsitektur, kondisi=kondisi, fold=fold,
                                           epoch_terbaik=st["epoch_terbaik"], **mt))
    durasi_uji = time.perf_counter() - t0
    log = st["log"]
    selesai = dict(
        arsitektur=arsitektur, nama_timm=ARSITEKTUR[arsitektur], kondisi=kondisi, fold=fold,
        epoch_terbaik=st["epoch_terbaik"], mcc_val_terbaik=st["mcc_terbaik"],
        early_stopping=st["kesabaran"] >= KESABARAN, n_epoch=st["epoch"], mcc_uji=mt["mcc"],
        **cfg.mode_uji,
        durasi_s=round(sum(x["durasi_s"] for x in log) + durasi_uji, 1),
        durasi_latih_s=round(sum(x["durasi_s"] for x in log), 1), durasi_uji_s=round(durasi_uji, 1),
        tunggu_data_total_s=round(st["tunggu_data_s"], 1),
        langkah_nonfinite_total=int(sum(x["langkah_nonfinite"] for x in log)),
        langkah_dilewati_scaler_total=int(sum(x["langkah_dilewati_scaler"] for x in log)),
        n_latih=len(idx["latih"]), n_validasi=len(idx["validasi"]), n_uji=len(idx_uji),
        bobot_kelas=w_kelas.tolist(), sha256_kepala_awal=hash_kepala, benih=BENIH,
        gpu=lk.get("gpu"), driver_nvidia=lk.get("driver_nvidia"), versi_paket=versi_paket(),
        sha256_modul=st["sha256_modul"][-1], sha256_modul_semua=st["sha256_modul"], sha256_tar=cache.sha256_tar,
        hash_manifest=meta.hash_manifest, sesi=st["sesi"], waktu_mulai=st["waktu_mulai"], waktu_selesai=_sekarang())
    tulis_json(d / "selesai.json", selesai)
    p_akhir.unlink(missing_ok=True)                 # terbaik.pt TIDAK dihapus (latensi RM2)
    perbarui_status(arsitektur, cfg)
    _cetak(f"{tag} SELESAI: epoch terbaik {st['epoch_terbaik']} (MCC val {st['mcc_terbaik']:.4f}), "
           f"MCC uji {mt['mcc']:.4f}, {selesai['durasi_s'] / 60:.1f} menit")
    return dict(status="selesai", **selesai)


# ============================================================================ runner per arsitektur
def jalankan_arsitektur(arsitektur, cfg):
    """6 kondisi x 5 fold (bisa dibatasi cfg.kondisi/cfg.fold), berhenti pada galat pertama."""
    cek_gpu(cfg)                                     # sebelum apa pun
    if arsitektur not in ARSITEKTUR:
        raise ValueError(f"arsitektur tidak dikenal: {arsitektur}; pilihan {list(ARSITEKTUR)}")
    kunci = KunciArsitektur(cfg.dir_hasil / arsitektur / "kunci.json", cfg.id_sesi, cfg.paksa_kunci).ambil()
    t0 = time.perf_counter()
    n_jalan, hasil = 0, []
    if cfg.mode_tes:
        _cetak(f"[runner] MODE TES: {cfg.mode_uji}; hasil di {cfg.dir_hasil} BUKAN hasil akhir")

    def batas_tercapai():
        if cfg.maks_proses is not None and n_jalan >= cfg.maks_proses:
            return f"maks_proses={cfg.maks_proses}"
        if cfg.maks_jam is not None and time.perf_counter() - t0 >= cfg.maks_jam * 3600:
            return f"maks_jam={cfg.maks_jam}"
        return None

    try:
        meta = muat_meta(cfg)
        perbarui_status(arsitektur, cfg)
        alasan = None
        for kondisi in [k for k in KONDISI_SEMUA if k in cfg.kondisi]:
            sisa = [f for f in FOLD_SEMUA if f in cfg.fold
                    and not _sudah_selesai(_dir_proses(cfg, arsitektur, kondisi, f), cfg)]
            if not sisa:
                continue
            alasan = batas_tercapai()
            if alasan:
                break
            for k in KONDISI_SEMUA:                  # hemat disk: hanya cache kondisi ini yang disimpan
                if k != kondisi:
                    hapus_cache(k, cfg, termasuk_tar=cfg.hapus_tar_lokal)
            cache = siapkan_kondisi(kondisi, cfg, meta=meta, indeks_subset=cfg.indeks_subset_uji, detak=kunci.detak)
            for f in sisa:
                alasan = batas_tercapai()
                if alasan:
                    break
                try:
                    hasil.append(jalankan_proses(arsitektur, kondisi, f, cfg, cache=cache, meta=meta,
                                                 detak=kunci.detak))
                except Exception as e:
                    _cetak(f"[runner] BERHENTI: {arsitektur}/{kondisi}/fold{f} gagal ({type(e).__name__}); "
                           f"proses berikutnya tidak dijalankan. Lihat galat.txt di folder proses.")
                    raise
                n_jalan += 1
            if alasan:
                break
        if alasan:
            _cetak(f"[runner] batas tercapai ({alasan}); tidak memulai proses baru")
    finally:
        kunci.lepas()
        status = perbarui_status(arsitektur, cfg)
    n = status.status.value_counts().to_dict()
    _cetak(f"[runner] {arsitektur}: {n_jalan} proses dijalankan sesi ini, {time.perf_counter() - t0:.0f}s; "
           f"status {n}")
    return status


# ============================================================================ uji singkat
class _PencatatRAM(threading.Thread):
    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.proses_maks = 0
        self.sistem_maks = 0
        self._stop = threading.Event()

    def run(self):
        p = psutil.Process()
        while not self._stop.is_set():
            try:
                rss = p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))
                self.proses_maks = max(self.proses_maks, rss)
                self.sistem_maks = max(self.sistem_maks, psutil.virtual_memory().used)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def berhenti(self):
        self._stop.set()
        self.join(timeout=5)


def _ukur_checkpoint(model, opt, cfg, d):
    """Durasi simpan terakhir.pt (lokal -> Drive, atomik), untuk estimasi per epoch."""
    t0 = time.perf_counter()
    p = d / "uji_ckpt.pt"
    simpan_pt_atomik(dict(model=model.state_dict(), optimizer=opt.state_dict()), p, cfg.dir_lokal)
    dt = time.perf_counter() - t0
    p.unlink(missing_ok=True)
    return dt


def uji_singkat(arsitektur, cfg, kondisi=("ir", "rgb_clahe"), fold=0, n_pemanasan=10, n_iter=60):
    """Ukur persiapan cache, throughput loader/komputasi/ujung-ke-ujung, VRAM, RAM; estimasi durasi & CU.

    Jalur kode sama dengan pelatihan, tetapi tidak menyentuh status/kunci. Data uji tidak dibaca.
    """
    cek_gpu(cfg)
    if arsitektur not in ARSITEKTUR:
        raise ValueError(f"arsitektur tidak dikenal: {arsitektur}")
    dev = torch.device("cuda")
    d = cfg.dir_hasil / arsitektur / "uji_singkat"
    d.mkdir(parents=True, exist_ok=True)
    meta = muat_meta(cfg)
    idx = indeks_fold(meta, fold, ("latih", "validasi"))
    hasil = []
    if n_pemanasan < 1 or n_iter < 1:
        raise ValueError("n_pemanasan dan n_iter harus >= 1")
    with _MonitorProses(cfg, d / f"monitor_{cfg.id_sesi}.csv", f"uji_singkat_{arsitektur}") as mon:
        pemantau = mon.p
        for k in kondisi:
            _cetak(f"\n== uji singkat {arsitektur} | {k} | fold {fold}")
            ram = _PencatatRAM()
            ram.start()
            r = dict(kondisi=k, kanal=KANAL[k])
            try:
                t0 = time.perf_counter()
                cache = siapkan_kondisi(k, cfg, meta=meta)
                r["persiapan_s_sekarang"] = round(time.perf_counter() - t0, 1)
                r.update({f"persiapan_{a}": v for a, v in cache.durasi.items()})
                r["persiapan_s"] = round(sum(cache.durasi.values()), 1)
                r["cache_dilewati"] = cache.dilewati
                ds = DatasetCache(cache.path_npy, meta.label)

                # 1. loader saja
                sampler = SamplerLatih(idx["latih"])
                n_batch = min(n_pemanasan + n_iter, len(sampler))
                if n_batch <= n_pemanasan:
                    raise ValueError(f"data latih hanya {len(sampler)} batch; kurangi n_pemanasan")
                loader = buat_loader(ds, sampler, cfg)
                it = iter(loader)
                for b in range(n_batch):
                    if b == n_pemanasan:
                        t0 = time.perf_counter()
                    next(it)
                r["thr_loader"] = (n_batch - n_pemanasan) * BATCH_LATIH / (time.perf_counter() - t0)
                del it, loader

                # 2. komputasi saja (batch uint8 sintetis di GPU)
                model, _ = buat_model(arsitektur, KANAL[k])
                model = model.to(dev).train()
                opt = buat_optimizer(model)
                scaler = torch.amp.GradScaler("cuda")
                sched = buat_scheduler(opt, len(sampler))
                crit = nn.CrossEntropyLoss(weight=bobot_kelas(meta.label[idx["latih"]]).to(dev))
                g = torch.Generator(device=dev).manual_seed(BENIH)
                x = torch.randint(0, 256, (BATCH_LATIH, KANAL[k], UKURAN, UKURAN), generator=g, device=dev,
                                  dtype=torch.uint8)
                y = torch.randint(0, 2, (BATCH_LATIH,), generator=g, device=dev)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler.step\(\)`")
                    for b in range(n_pemanasan + n_iter):
                        if b == n_pemanasan:
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                        _langkah_latih(model, opt, scaler, sched, crit, x, y, g)
                    torch.cuda.synchronize()
                    r["thr_komputasi"] = n_iter * BATCH_LATIH / (time.perf_counter() - t0)
                    del model, opt, scaler, sched, x, y
                    torch.cuda.empty_cache()                 # puncak VRAM langkah 3 tanpa sisa langkah 2

                    # 3. ujung-ke-ujung latih (+ VRAM batch 64)
                    model, _ = buat_model(arsitektur, KANAL[k])
                    model = model.to(dev).train()
                    opt = buat_optimizer(model)
                    scaler = torch.amp.GradScaler("cuda")
                    sched = buat_scheduler(opt, len(sampler))
                    loader = buat_loader(ds, sampler, cfg)
                    torch.cuda.reset_peak_memory_stats()
                    _latih_epoch(model, opt, scaler, sched, crit, loader, sampler, 1, dev, pemantau,
                                 maks_langkah=n_pemanasan)
                    rr = _latih_epoch(model, opt, scaler, sched, crit, loader, sampler, 2, dev, pemantau,
                                      maks_langkah=n_iter)
                    del loader
                r["thr_latih"] = rr["citra_per_s"]
                r["pct_tunggu_data"] = 100 * rr["tunggu_data_s"] / rr["durasi_s"]
                r["vram_alloc_puncak_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
                r["vram_reserved_puncak_mib"] = round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)
                r["vram_total_mib"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 20, 1)

                # 4. ujung-ke-ujung evaluasi validasi (pass kedua, worker sudah hangat)
                loader = buat_loader(ds, urutan_batch_eval(idx["validasi"]), cfg)
                w = bobot_kelas(meta.label[idx["latih"]]).to(dev)
                _evaluasi(model, loader, w, dev, maks_batch=2)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                ev = _evaluasi(model, loader, w, dev)
                r["thr_val"] = len(ev["y"]) / (time.perf_counter() - t0)
                del loader
                r["checkpoint_s"] = round(_ukur_checkpoint(model, opt, cfg, d), 2)
                del model, opt, scaler, sched
            except torch.OutOfMemoryError:
                _cetak(f"!! CUDA OOM pada batch {BATCH_LATIH} ({arsitektur}, {k}). JANGAN menurunkan ukuran batch: "
                       f"hentikan dan laporkan.")
                raise
            finally:
                ram.berhenti()
                torch.cuda.empty_cache()
            r["ram_proses_puncak_gb"] = round(ram.proses_maks / 2 ** 30, 2)
            r["ram_sistem_puncak_gb"] = round(ram.sistem_maks / 2 ** 30, 2)
            r["ram_total_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 2)
            r["hambatan"] = "loader" if r["thr_loader"] < 1.1 * r["thr_komputasi"] else "komputasi"
            r["efisiensi_vs_komputasi"] = r["thr_latih"] / r["thr_komputasi"]
            hasil.append(r)
            _cetak(f"   loader {r['thr_loader']:.0f} | komputasi {r['thr_komputasi']:.0f} | latih {r['thr_latih']:.0f} "
                   f"| val {r['thr_val']:.0f} img/s; VRAM {r['vram_alloc_puncak_mib']:.0f}/"
                   f"{r['vram_reserved_puncak_mib']:.0f} MiB; hambatan: {r['hambatan']}")

    est = _estimasi(hasil, meta, cfg)
    keluaran = dict(arsitektur=arsitektur, fold=fold, n_pemanasan=n_pemanasan, n_iter=n_iter,
                    num_workers=cfg.num_workers, waktu=_sekarang(), lingkungan=info_lingkungan(),
                    sha256_modul=sha256_modul(), hasil=hasil, estimasi=est)
    p = d / f"uji_singkat_{datetime.now():%Y%m%d-%H%M%S}.json"
    tulis_json(p, keluaran)

    pd.set_option("display.width", 200, "display.max_columns", 40)
    kol = ["kondisi", "persiapan_s", "thr_loader", "thr_komputasi", "thr_latih", "thr_val", "pct_tunggu_data",
           "vram_alloc_puncak_mib", "vram_reserved_puncak_mib", "ram_proses_puncak_gb", "ram_sistem_puncak_gb",
           "hambatan"]
    _cetak("\nThroughput (citra/detik):\n" + pd.DataFrame(hasil)[kol].round(1).to_string(index=False))
    _cetak("\nEstimasi 30 proses (" + arsitektur + "):\n" + pd.DataFrame(est["skenario"]).round(2).to_string(index=False))
    _cetak(f"\nDisimpan: {p}")
    return keluaran


def _estimasi(hasil, meta, cfg):
    """Detik/epoch = n_latih/thr_latih + n_val/thr_val (+ simpan checkpoint); 30 proses + persiapan 6 kondisi."""
    ir = [r for r in hasil if r["kanal"] == 1]
    rgb = [r for r in hasil if r["kanal"] == 3]
    if not ir or not rgb:
        return dict(catatan="perlu minimal satu kondisi IR dan satu RGB untuk estimasi", skenario=[])

    def rata(rs, k):
        return float(np.mean([r[k] for r in rs]))

    info = baca_isi_arsip(cfg)
    uk_ref = np.mean([info[f"{r['kondisi']}.tar"]["ukuran_byte"] for r in rgb])
    ukuran_fold = []
    for f in FOLD_SEMUA:
        ix = indeks_fold(meta, f, BAGIAN)
        ukuran_fold.append(dict(fold=f, latih=len(ix["latih"]) // BATCH_LATIH * BATCH_LATIH,
                                validasi=len(ix["validasi"]), uji=len(ix["uji"])))
    skenario = []
    for E in (20, 30):
        detik, persiapan, per_proses = 0.0, 0.0, []
        for k in KONDISI_SEMUA:
            rs = ir if KANAL[k] == 1 else rgb
            thr_l, thr_v, ck = rata(rs, "thr_latih"), rata(rs, "thr_val"), rata(rs, "checkpoint_s")
            prep = rata(rs, "persiapan_s")
            if KANAL[k] == 3:
                prep *= info[f"{k}.tar"]["ukuran_byte"] / uk_ref
            persiapan += prep
            for u in ukuran_fold:
                ep = u["latih"] / thr_l + u["validasi"] / thr_v + ck
                t = E * ep + u["uji"] / thr_v
                per_proses.append(t)
                detik += t
        jam = (detik + persiapan) / 3600
        skenario.append(dict(epoch=E, menit_per_proses_rata=np.mean(per_proses) / 60,
                             menit_per_proses_maks=np.max(per_proses) / 60, jam_persiapan=persiapan / 3600,
                             jam_total=jam, cu=jam * cfg.cu_per_jam if cfg.cu_per_jam else None))
    return dict(ukuran_fold=ukuran_fold, skenario=skenario,
                catatan="thr IR dipakai untuk kondisi ir, rata-rata thr RGB terukur untuk 5 kondisi RGB; persiapan "
                        "RGB diskalakan dengan ukuran tar. Tidak termasuk unduh bobot pralatih & overhead sesi.")
