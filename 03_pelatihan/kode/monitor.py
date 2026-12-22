# -*- coding: utf-8 -*-
"""
LANGKAH 8c - Pemantau perangkat + penjaga termal (salinan dari uji_coba_lokal/monitor.py, Langkah 8a)

Berjalan di Linux (Google Colab) maupun Windows. Perbedaan dari versi 8a:
  - suhu_maks_reset(): suhu GPU maksimum sejak panggilan sebelumnya (untuk log per epoch)
  - creationflags CREATE_NO_WINDOW hanya dipakai di Windows (di Linux 0)
  - psutil.cpu_freq() yang gagal (VM Linux) tidak membuang baris log

PemantauPerangkat berjalan di thread latar dan mencatat setiap INTERVAL_DETIK ke CSV:
  GPU (nvidia-smi): suhu, utilisasi, memori terpakai, daya, clock SM, alasan throttling
  CPU (psutil)    : utilisasi total, frekuensi, RAM terpakai

Penjaga termal (batas TIDAK boleh dinaikkan):
  suhu GPU >= SUHU_PERINGATAN                          -> catat peringatan
  suhu GPU >= SUHU_KRITIS selama >= DURASI_KRITIS_DETIK -> set harus_berhenti
  hw_thermal_slowdown aktif                             -> catat kejadian
  suhu GPU tak terbaca selama >= BATAS_TAK_TERBACA_DETIK -> set harus_berhenti
      (tanpa bacaan suhu, penjaga termal tidak bisa bekerja)

Loop pelatihan WAJIB memeriksa `pemantau.harus_berhenti` setiap iterasi.

Suhu CPU tidak dibaca: di Windows tidak andal tanpa hak admin. Pantau dengan HWiNFO64.
Catatan: di Windows, psutil.cpu_freq() sering hanya melaporkan frekuensi dasar, bukan
frekuensi aktual (turbo/throttle); di VM Linux (Colab) bisa None. Kolom frekuensi CPU indikatif saja.

Pemakaian:
    with PemantauPerangkat(path_csv) as pemantau:
        pemantau.set_fase("latih")
        for batch in loader:
            if pemantau.harus_berhenti:
                break
            ...
"""
import csv
import math
import subprocess
import _thread
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil

SUHU_PERINGATAN = 85.0          # derajat C
SUHU_KRITIS = 90.0              # derajat C
DURASI_KRITIS_DETIK = 10.0
BATAS_TAK_TERBACA_DETIK = 30.0
INTERVAL_DETIK = 2.0

FIELD_GPU = ["temperature.gpu", "utilization.gpu", "memory.used", "power.draw", "clocks.sm"]
KOLOM_GPU = ["gpu_suhu_c", "gpu_util_pct", "gpu_mem_mib", "gpu_daya_w", "gpu_clock_sm_mhz"]
ALASAN = ["hw_thermal_slowdown", "sw_thermal_slowdown", "hw_slowdown", "sw_power_cap"]
KOLOM_ALASAN = [f"thr_{a}" for a in ALASAN]
KOLOM = (["waktu", "t_detik", "fase"] + KOLOM_GPU + KOLOM_ALASAN
         + ["cpu_util_pct", "cpu_freq_mhz", "ram_pct", "catatan"])

NVSMI_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)   # Windows: tanpa jendela konsol; Linux: 0


def _nvsmi(fields, timeout=10):
    r = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}",
                        "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=timeout, creationflags=NVSMI_FLAGS)
    if r.returncode != 0:
        raise RuntimeError((r.stdout + r.stderr).strip())
    return [v.strip() for v in r.stdout.strip().splitlines()[0].split(",")]


def deteksi_prefiks_throttle():
    """Nama field berbeda antarversi driver; kembalikan prefiks yang didukung atau None."""
    for pref in ("clocks_event_reasons", "clocks_throttle_reasons"):
        try:
            _nvsmi([f"{pref}.{a}" for a in ALASAN])
            return pref
        except Exception:
            continue
    return None


def _angka(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan          # "[N/A]", "[Not Supported]"


def _aktif(v):
    v = (v or "").strip().lower()
    if v == "active":
        return 1
    if v == "not active":
        return 0
    return math.nan


class PemantauPerangkat:
    def __init__(self, path_csv, interval=INTERVAL_DETIK, cetak=print, interupsi_main=True):
        self.path_csv = Path(path_csv)
        self.interval = interval
        self.cetak = cetak
        self.interupsi_main = interupsi_main   # KeyboardInterrupt ke thread utama bila tertahan (mis. menunggu DataLoader)
        self.prefiks_throttle = deteksi_prefiks_throttle()
        self.fields = FIELD_GPU + ([f"{self.prefiks_throttle}.{a}" for a in ALASAN]
                                   if self.prefiks_throttle else [])
        self.fase = "mulai"
        self.kejadian = []                 # (waktu, fase, jenis, pesan)
        self._stop = threading.Event()
        self._berhenti = threading.Event()
        self.alasan_berhenti = None
        self._thread = None
        self._file = None
        self._t0 = None
        self._mulai_kritis = None
        self._terakhir_terbaca = None
        self._peringatan_aktif = False
        self._slowdown_aktif = False
        self._suhu_maks = math.nan

    # ---------------------------------------------------------------- API publik
    @property
    def harus_berhenti(self):
        return self._berhenti.is_set()

    def suhu_maks_reset(self):
        """Suhu GPU maksimum (C) sejak panggilan sebelumnya; NaN bila tak terbaca."""
        s, self._suhu_maks = self._suhu_maks, math.nan
        return s

    def set_fase(self, fase):
        self.fase = fase

    def start(self):
        self.path_csv.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path_csv, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(KOLOM)
        self._file.flush()
        psutil.cpu_percent(interval=None)       # panggilan pertama selalu 0; abaikan
        self._t0 = time.perf_counter()
        self._terakhir_terbaca = self._t0
        self._thread = threading.Thread(target=self._jalan, name="PemantauPerangkat", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval * 5 + 15)
        if self._file is not None and not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    # ---------------------------------------------------------------- internal
    def _set_berhenti(self):
        self._berhenti.set()
        if self.interupsi_main:
            _thread.interrupt_main()

    def _catat_kejadian(self, jenis, pesan):
        self.kejadian.append((datetime.now().isoformat(timespec="seconds"), self.fase, jenis, pesan))
        self.cetak(f"[pemantau] {jenis}: {pesan}")
        return f"{jenis}: {pesan}"

    def _baca_gpu(self):
        try:
            v = _nvsmi(self.fields)
        except Exception:
            return None
        gpu = dict(zip(KOLOM_GPU, (_angka(x) for x in v[:len(FIELD_GPU)])))
        alasan = v[len(FIELD_GPU):]
        for k, x in zip(KOLOM_ALASAN, alasan if alasan else [None] * len(ALASAN)):
            gpu[k] = _aktif(x)
        return gpu

    def _penjaga(self, gpu, sekarang):
        catatan = []
        suhu = gpu["gpu_suhu_c"] if gpu else math.nan

        if math.isnan(suhu):
            if sekarang - self._terakhir_terbaca >= BATAS_TAK_TERBACA_DETIK and not self.harus_berhenti:
                self.alasan_berhenti = f"suhu GPU tak terbaca >= {BATAS_TAK_TERBACA_DETIK:.0f} detik"
                catatan.append(self._catat_kejadian("BERHENTI", self.alasan_berhenti))
                self._set_berhenti()
            return catatan
        self._terakhir_terbaca = sekarang
        if not suhu <= self._suhu_maks:          # juga menimpa NaN
            self._suhu_maks = suhu

        if suhu >= SUHU_PERINGATAN and not self._peringatan_aktif:
            catatan.append(self._catat_kejadian("PERINGATAN", f"suhu GPU {suhu:.0f} C >= {SUHU_PERINGATAN:.0f} C"))
        self._peringatan_aktif = suhu >= SUHU_PERINGATAN

        if suhu >= SUHU_KRITIS:
            if self._mulai_kritis is None:
                self._mulai_kritis = sekarang
            lama = sekarang - self._mulai_kritis
            if lama >= DURASI_KRITIS_DETIK and not self.harus_berhenti:
                self.alasan_berhenti = (f"suhu GPU >= {SUHU_KRITIS:.0f} C selama {lama:.0f} detik "
                                        f"(terakhir {suhu:.0f} C)")
                catatan.append(self._catat_kejadian("BERHENTI", self.alasan_berhenti))
                self._set_berhenti()
        else:
            self._mulai_kritis = None

        slowdown = gpu.get("thr_hw_thermal_slowdown") == 1
        if slowdown and not self._slowdown_aktif:
            catatan.append(self._catat_kejadian("HW_THERMAL_SLOWDOWN", f"aktif pada suhu {suhu:.0f} C"))
        self._slowdown_aktif = slowdown
        return catatan

    def _jalan(self):
        berikut = time.perf_counter()
        while not self._stop.is_set():
            sekarang = time.perf_counter()
            try:
                gpu = self._baca_gpu()
                vm = psutil.virtual_memory()
                try:
                    freq = psutil.cpu_freq()        # VM Linux: bisa None atau galat
                except Exception:
                    freq = None
                catatan = self._penjaga(gpu, sekarang)
                baris = {"waktu": datetime.now().isoformat(timespec="seconds"),
                         "t_detik": round(sekarang - self._t0, 2), "fase": self.fase,
                         "cpu_util_pct": psutil.cpu_percent(interval=None),
                         "cpu_freq_mhz": freq.current if freq else math.nan,
                         "ram_pct": vm.percent, "catatan": " | ".join(catatan)}
                baris.update(gpu or {k: math.nan for k in KOLOM_GPU + KOLOM_ALASAN})
                self._writer.writerow([baris.get(k, math.nan) for k in KOLOM])
                self._file.flush()
            except Exception as e:     # pemantau tidak boleh mati diam-diam
                self.cetak(f"[pemantau] galat pembacaan: {e!r}")
            berikut += self.interval
            self._stop.wait(max(0.0, berikut - time.perf_counter()))
