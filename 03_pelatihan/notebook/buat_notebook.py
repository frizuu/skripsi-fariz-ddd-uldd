# -*- coding: utf-8 -*-
"""
LANGKAH 8c bagian 3 - Generator tiga notebook pelatihan (satu per arsitektur) dari SATU templat (nbformat)

Ketiga notebook hanya berbeda pada nilai ARSITEKTUR dan judul. Logika pelatihan, augmentasi, dan metrik
seluruhnya ada di kode/pelatihan_uldd.py; notebook hanya mengatur konfigurasi, memeriksa prasyarat,
memanggil fungsi, dan menampilkan ringkasan.

Setelah menulis, skrip memverifikasi (tanpa menjalankan apa pun):
  1. nbformat.validate untuk ketiga notebook
  2. ast.parse setiap sel kode (baris yang diawali ! atau % diabaikan)
  3. diff antarnotebook hanya pada ARSITEKTUR dan judul
  4. tidak ada logika pelatihan/augmentasi/metrik di notebook (pencarian kata kunci)
  5. tidak ada path Windows di notebook

Pemakaian:  python buat_notebook.py
"""
import ast
import json
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

DIR = Path(__file__).resolve().parent
MODUL = DIR.parent / "kode" / "pelatihan_uldd.py"
PH_ARS, PH_TIMM = "__ARSITEKTUR__", "__NAMA_TIMM__"
POLA_PATH_WINDOWS = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/](?!/)")
KATA_TERLARANG = ("backward", "optimizer", "AdamW", "GradScaler", "autocast", "grid_sample", "affine_grid",
                  "cross_entropy", "CrossEntropyLoss", "softmax", "create_model", "lr_scheduler", "matthews",
                  "roc_auc", "DataLoader")


def arsitektur_dari_modul():
    """Kunci registri -> nama timm, dibaca dari literal ARSITEKTUR di pelatihan_uldd.py (tanpa impor torch)."""
    for node in ast.parse(MODUL.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ARSITEKTUR" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("ARSITEKTUR tidak ditemukan di pelatihan_uldd.py")


# ============================================================================ templat
TEMPLAT = []


def md(teks):
    TEMPLAT.append(("markdown", teks.strip("\n")))


def kode(teks):
    TEMPLAT.append(("code", teks.strip("\n")))


# ---------------------------------------------------------------------------- sel 0: petunjuk
md(r"""
# Pelatihan __ARSITEKTUR__ (`__NAMA_TIMM__`)

Notebook ini menjalankan 30 proses (6 kondisi × 5 fold) untuk satu arsitektur. Seluruh logika pelatihan ada di
`kode/pelatihan_uldd.py`; notebook hanya berisi konfigurasi, pemeriksaan prasyarat, dan pemanggilan fungsi.

**Cara pakai**
1. *Runtime → Change runtime type →* **T4 GPU** → *Save*.
2. Isi **sel konfigurasi** (sel 1). Hanya sel itu yang diubah.
3. Jalankan dulu `MODE = "uji_singkat"` (*Runtime → Run all*). Runtime tidak dimatikan otomatis.
4. Baca angka *usage rate* (compute unit per jam) di panel **Resources** (*Runtime → View resources*), lalu isi
   `CU_PER_JAM`. Angka ini terlihat selama runtime terhubung, jadi boleh diisi sebelum uji singkat agar estimasi
   compute unit langsung muncul.
5. Baru jalankan `MODE = "penuh"` (*Run all*). Bila `MATIKAN_RUNTIME_DI_AKHIR = True`, runtime dimatikan sendiri
   setelah selesai, berhenti oleh `MAKS_JAM`, atau galat, setelah log tersimpan di
   `hasil/<arsitektur>/log_sesi_<waktu>.txt`.

**Melanjutkan setelah terputus:** cukup *Run all* lagi dengan `MODE = "penuh"`. Proses yang selesai dilewati,
proses yang terputus dilanjutkan dari `terakhir.pt` (epoch terakhir yang tuntas). Bila notebook menolak karena
*kunci masih aktif*, tunggu 20 menit, atau set `PAKSA_KUNCI = True` **hanya bila yakin** sesi lama sudah mati
(cek *Runtime → Manage sessions*).

> ⚠️ **Jangan membuka notebook arsitektur yang sama di dua tab/sesi sekaligus**: keduanya akan menulis folder hasil
> yang sama.
""")

# ---------------------------------------------------------------------------- sel 1: konfigurasi
kode(r'''
# ==================== KONFIGURASI: satu-satunya sel yang diubah ====================
ARSITEKTUR = "__ARSITEKTUR__"   # tetap, jangan diubah
MODE = "uji_singkat"               # "uji_singkat" atau "penuh"
GPU_WAJIB = "T4"
CU_PER_JAM = None                  # isi dari panel Resources, mis. 1.2
MAKS_JAM = None                    # batas jam untuk sesi ini; None = tanpa batas (proses yang sedang berjalan tetap diselesaikan)
KONDISI = None                     # None = keenam kondisi; mis. ["ir", "rgb_clahe"]
FOLD = None                        # None = fold 0–4; mis. [0, 1]
MATIKAN_RUNTIME_DI_AKHIR = True    # hanya berlaku untuk MODE "penuh"
PAKSA_KUNCI = False                # True HANYA bila yakin sesi lain untuk arsitektur ini sudah mati
DRIVE_ROOT = "/content/drive/MyDrive/skripsi_uldd"
# ==================== jangan diubah di bawah garis ini ====================
import shutil
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

WAKTU_MULAI = datetime.now().strftime("%Y%m%d-%H%M%S")
LOG_LOKAL = Path(f"/content/log_sesi_{ARSITEKTUR}_{WAKTU_MULAI}.txt")


class _Tee:
    """Semua keluaran sel juga ditulis ke LOG_LOKAL (disalin ke Drive oleh simpan_log)."""
    _tee_uldd = True

    def __init__(self, asli, berkas):
        self._asli, self._berkas = asli, berkas

    def write(self, s):
        self._berkas.write(s)
        self._berkas.flush()
        return self._asli.write(s)

    def flush(self):
        self._berkas.flush()
        self._asli.flush()

    def __getattr__(self, nama):
        return getattr(self._asli, nama)


_F_LOG = open(LOG_LOKAL, "a", encoding="utf-8")
for _nama in ("stdout", "stderr"):
    _s = getattr(sys, _nama)
    setattr(sys, _nama, _Tee(_s._asli if getattr(_s, "_tee_uldd", False) else _s, _F_LOG))

BERHENTI = None      # alasan berhenti; sel berikutnya dilewati bila terisi (sel 8 dan 9 tetap berjalan)


def catat_gagal(langkah, alasan):
    global BERHENTI
    BERHENTI = f"{langkah}: {alasan}"
    print(f"\n!! BERHENTI di {BERHENTI}")


def simpan_log(diam=False):
    """Salin log sesi ke hasil/<arsitektur>/ (uji singkat: hasil/<arsitektur>/uji_singkat/) di Drive."""
    try:
        sys.stdout.flush()
        if not Path(DRIVE_ROOT).is_dir():
            if not diam:
                print(f"Drive tidak terpasang; log hanya ada di {LOG_LOKAL}")
            return None
        folder = Path(DRIVE_ROOT) / "hasil" / ARSITEKTUR
        tujuan = (folder if MODE == "penuh" else folder / "uji_singkat") / f"log_sesi_{WAKTU_MULAI}.txt"
        tujuan.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(LOG_LOKAL, tujuan)
        if not diam:
            print(f"Log disalin ke {tujuan}")
        return tujuan
    except Exception:
        if not diam:
            traceback.print_exc()
        return None


def _angka_positif(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


if MODE not in ("uji_singkat", "penuh"):
    catat_gagal("1. Konfigurasi", f'MODE = {MODE!r} tidak dikenal; isi "uji_singkat" atau "penuh"')
elif MAKS_JAM is not None and not _angka_positif(MAKS_JAM):
    catat_gagal("1. Konfigurasi", f"MAKS_JAM = {MAKS_JAM!r}; isi None atau angka jam > 0")
elif CU_PER_JAM is not None and not _angka_positif(CU_PER_JAM):
    catat_gagal("1. Konfigurasi", f"CU_PER_JAM = {CU_PER_JAM!r}; isi None atau angka > 0")
else:
    print(f"{ARSITEKTUR} | MODE {MODE} | GPU wajib {GPU_WAJIB} | CU/jam {CU_PER_JAM} | maks jam {MAKS_JAM} | "
          f"kondisi {KONDISI or 'semua'} | fold {FOLD if FOLD is not None else 'semua'} | "
          f"matikan runtime di akhir {MATIKAN_RUNTIME_DI_AKHIR and MODE == 'penuh'}")
    print(f"Mulai {WAKTU_MULAI} (UTC); log lokal {LOG_LOKAL}")
''')

# ---------------------------------------------------------------------------- sel 2: drive
kode(r'''
# ---- 2. Mount Drive dan periksa berkas ----
if BERHENTI is None:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        ROOT = Path(DRIVE_ROOT)
        _KONDISI = ("ir", "rgb_degradasi", "rgb_clahe", "rgb_zerodce", "rgb_sci", "rgb_ruas")
        WAJIB = ([ROOT / "data" / f"{k}.tar" for k in _KONDISI] + [ROOT / "data" / "checksum_sha256.txt"]
                 + [ROOT / "meta" / n for n in ("manifest_wajah.csv", "folds.csv", "isi_arsip.json",
                                                "uji_kode_lulus.json")]
                 + [ROOT / "kode" / n for n in ("pelatihan_uldd.py", "monitor.py")])
        HILANG = [p for p in WAJIB if not p.is_file()]
        if HILANG:
            print("Berkas tidak ditemukan:")
            for p in HILANG:
                print("  -", p)
            dari_00 = [p.name for p in HILANG if p.name in ("checksum_sha256.txt", "isi_arsip.json",
                                                             "uji_kode_lulus.json")]
            catat_gagal("2. Drive", f"{len(HILANG)} berkas wajib tidak ada"
                        + (f"; {dari_00} dibuat oleh notebook 00: jalankan notebook 00 terlebih dahulu" if dari_00 else ""))
        else:
            (ROOT / "hasil").mkdir(exist_ok=True)
            print(f"Semua {len(WAJIB)} berkas wajib ada di {ROOT}; folder hasil: {ROOT / 'hasil'}")
    except Exception as e:
        traceback.print_exc()
        catat_gagal("2. Drive", repr(e))
else:
    print("dilewati:", BERHENTI)
''')

# ---------------------------------------------------------------------------- sel 3: lingkungan
kode(r'''
# ---- 3. Lingkungan: timm, versi paket, GPU, perbandingan dengan laptop ----
if BERHENTI is None:
    try:
        import os
        import platform
        import re
        import subprocess
        _r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm==1.0.30"],
                            capture_output=True, text=True)
        if _r.returncode != 0:
            print((_r.stdout + _r.stderr)[-3000:])
            raise RuntimeError("pip install timm==1.0.30 gagal")
        import cv2
        import numpy
        import pandas as pd
        import psutil
        import timm
        import torch
        import torchvision
        VERSI = {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
                 "timm": timm.__version__, "numpy": numpy.__version__, "opencv": cv2.__version__,
                 "pandas": pd.__version__, "psutil": psutil.__version__}
        for _k, _v in VERSI.items():
            print(f"  {_k:12} {_v}")
        print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
        _vm, _du = psutil.virtual_memory(), shutil.disk_usage("/content")
        print(f"nproc {os.cpu_count()} | RAM total {_vm.total / 2 ** 30:.1f} GB | disk /content kosong "
              f"{_du.free / 1e9:.0f} GB dari {_du.total / 1e9:.0f} GB")

        # versi laptop: hanya dicatat, tidak menghentikan notebook
        _p_lok = ROOT / "meta" / "lingkungan_lokal.txt"
        if not _p_lok.is_file():
            _p_lok = ROOT / "meta" / "requirements.txt"
        if _p_lok.is_file():
            _b = _p_lok.read_bytes()
            _teks = _b.decode("utf-16") if _b[:2] in (b"\xff\xfe", b"\xfe\xff") else _b.decode("utf-8-sig", "replace")
            LOKAL = {}
            for _baris in _teks.splitlines():
                _m = re.match(r"\s*([A-Za-z0-9_.\-]+)\s*(?:==|:|=)\s*(\S+)", _baris)
                if _m:
                    LOKAL[_m.group(1).lower().replace("_", "-")] = _m.group(2)
            _alias = {"opencv": ("opencv-python", "opencv-python-headless", "opencv-contrib-python", "opencv")}

            def _dasar(v):
                return ".".join(str(v).split("+")[0].split(".")[:3])

            _baris_v = []
            for _k, _v in VERSI.items():
                _lok = next((LOKAL[a] for a in _alias.get(_k, (_k,)) if a in LOKAL), None)
                _baris_v.append(dict(paket=_k, colab=_v, laptop=_lok if _lok else "-",
                                     sama="-" if _lok is None else ("ya" if _dasar(_lok) == _dasar(_v) else "BEDA")))
            print(f"\nPerbandingan dengan laptop ({_p_lok.name}; hanya dicatat):")
            print(pd.DataFrame(_baris_v).to_string(index=False))
        else:
            print("meta/lingkungan_lokal.txt (atau requirements.txt) tidak ada; perbandingan versi dilewati.")

        GPU = torch.cuda.get_device_name() if torch.cuda.is_available() else "TIDAK ADA GPU"
        if GPU_WAJIB not in GPU:
            catat_gagal("3. Lingkungan", f"GPU runtime '{GPU}', harus {GPU_WAJIB}. Runtime → Change runtime type → "
                                         f"{GPU_WAJIB} GPU → Save, lalu Run all lagi.")
        elif timm.__version__ != "1.0.30":
            catat_gagal("3. Lingkungan", f"timm terimpor {timm.__version__}, harus 1.0.30. Runtime → Restart session, "
                                         f"lalu Run all lagi.")
        else:
            print(f"GPU: {GPU}")
    except Exception as e:
        traceback.print_exc()
        catat_gagal("3. Lingkungan", repr(e))
else:
    print("dilewati:", BERHENTI)
''')

# ---------------------------------------------------------------------------- sel 4: impor modul
kode(r'''
# ---- 4. Impor modul + pengaman uji kode (meta/uji_kode_lulus.json dari notebook 00) ----
if BERHENTI is None:
    try:
        import hashlib
        import importlib
        import json
        shutil.rmtree("/content/kode", ignore_errors=True)
        shutil.copytree(ROOT / "kode", "/content/kode")
        if "/content/kode" not in sys.path:
            sys.path.insert(0, "/content/kode")
        import monitor
        import pelatihan_uldd as P
        for _m in (monitor, P):                 # bila sel diulang setelah kode diganti
            importlib.reload(_m)
        SHA_MODUL = P.sha256_modul()
        SHA_MONITOR = hashlib.sha256(Path("/content/kode/monitor.py").read_bytes()).hexdigest()
        print(f"sha256 pelatihan_uldd.py {SHA_MODUL}\nsha256 monitor.py        {SHA_MONITOR}")

        _alasan = []
        _p_lulus = ROOT / "meta" / "uji_kode_lulus.json"
        if not _p_lulus.is_file():
            _alasan.append("meta/uji_kode_lulus.json tidak ada")
        else:
            LULUS = json.loads(_p_lulus.read_text(encoding="utf-8"))
            if LULUS.get("sha256_pelatihan_uldd") != SHA_MODUL:
                _alasan.append("sha256 pelatihan_uldd.py tidak sama dengan penanda lulus (modul berubah sejak diuji)")
            if LULUS.get("sha256_monitor") != SHA_MONITOR:
                _alasan.append("sha256 monitor.py tidak sama dengan penanda lulus (modul berubah sejak diuji)")
        for _p in (ROOT / "data" / "checksum_sha256.txt", ROOT / "meta" / "isi_arsip.json"):
            if not _p.is_file():
                _alasan.append(f"{_p.name} tidak ada")
        if _alasan:
            for _a in _alasan:
                print("  -", _a)
            catat_gagal("4. Impor modul", "jalankan notebook 00 terlebih dahulu")
        elif ARSITEKTUR not in P.ARSITEKTUR:
            catat_gagal("4. Impor modul", f"ARSITEKTUR {ARSITEKTUR!r} tidak dikenal; pilihan {list(P.ARSITEKTUR)}")
        else:
            print(f"Penanda lulus cocok: dibuat {LULUS.get('dibuat')}, GPU {LULUS.get('gpu')}, "
                  f"{sum(h['status'] == 'LULUS' for h in LULUS.get('hasil_tes', []))} tes lulus")
            cfg = P.Konfigurasi(
                dir_data=ROOT / "data", dir_meta=ROOT / "meta", dir_hasil=ROOT / "hasil",
                dir_lokal=Path("/content/data_lokal"),
                kondisi=P.KONDISI_SEMUA if KONDISI is None else ([KONDISI] if isinstance(KONDISI, str) else KONDISI),
                fold=P.FOLD_SEMUA if FOLD is None else ([FOLD] if isinstance(FOLD, int) else FOLD),
                gpu_wajib=GPU_WAJIB, paksa_kunci=PAKSA_KUNCI, maks_jam=MAKS_JAM, cu_per_jam=CU_PER_JAM)
            print(f"Konfigurasi: kondisi {cfg.kondisi}, fold {cfg.fold}, num_workers {cfg.num_workers}, "
                  f"maks_jam {cfg.maks_jam}, cu_per_jam {cfg.cu_per_jam}, sesi {cfg.id_sesi}")
    except Exception as e:
        traceback.print_exc()
        catat_gagal("4. Impor modul", repr(e))
else:
    print("dilewati:", BERHENTI)
''')

# ---------------------------------------------------------------------------- sel 5: metadata
kode(r'''
# ---- 5. Metadata: ukuran latih/validasi/uji per fold (dari folds.csv) ----
if BERHENTI is None:
    try:
        META = P.muat_meta(cfg)
        _baris = []
        for _f in P.FOLD_SEMUA:
            _ix = P.indeks_fold(META, _f, P.BAGIAN)
            _r = {"fold": _f}
            for _b in P.BAGIAN:
                _y = META.label[_ix[_b]]
                _r[_b] = len(_y)
                _r[f"{_b}_non_drowsy"] = int((_y == 0).sum())
                _r[f"{_b}_drowsy"] = int((_y == 1).sum())
            _baris.append(_r)
        print(f"manifest: {len(META.manifest)} sampel, {META.manifest.subjek.nunique()} subjek")
        print(pd.DataFrame(_baris).to_string(index=False))
    except Exception as e:
        traceback.print_exc()
        catat_gagal("5. Metadata", repr(e))
else:
    print("dilewati:", BERHENTI)
''')

# ---------------------------------------------------------------------------- sel 6: uji singkat
kode(r'''
# ---- 6. MODE "uji_singkat": throughput, VRAM, RAM, hambatan, estimasi waktu & compute unit ----
if BERHENTI is None and MODE == "uji_singkat":
    try:
        UJI = P.uji_singkat(ARSITEKTUR, cfg)
        _df = pd.DataFrame(UJI["hasil"])
        _kol = ["kondisi", "persiapan_s", "thr_loader", "thr_komputasi", "thr_latih", "thr_val", "pct_tunggu_data",
                "vram_alloc_puncak_mib", "vram_reserved_puncak_mib", "ram_proses_puncak_gb", "ram_sistem_puncak_gb",
                "hambatan"]
        print(f"\n===== RINGKASAN UJI SINGKAT {ARSITEKTUR} (throughput dalam citra/detik) =====")
        print(_df[[k for k in _kol if k in _df]].round(1).to_string(index=False))
        _sk = UJI["estimasi"].get("skenario") or []
        if _sk:
            print("\nEstimasi 30 proses + persiapan 6 kondisi:")
            print(pd.DataFrame(_sk).round(2).to_string(index=False))
        if CU_PER_JAM is None:
            print("\nCU_PER_JAM belum diisi: kolom compute unit kosong. Baca usage rate di panel Resources, isi "
                  "CU_PER_JAM, atau kirim tabel ini ke asisten untuk dihitung.")
    except Exception as e:
        traceback.print_exc()
        catat_gagal("6. Uji singkat", repr(e))
    finally:
        simpan_log()
    print("\nPENGINGAT: pada uji singkat runtime TIDAK dimatikan otomatis. Setelah selesai membaca hasil: "
          "Runtime → Disconnect and delete runtime, agar compute unit tidak terus terpakai.")
elif MODE == "uji_singkat":
    print("dilewati:", BERHENTI)
else:
    print("dilewati (MODE = penuh)")
''')

# ---------------------------------------------------------------------------- sel 7: penuh
kode(r'''
# ---- 7. MODE "penuh": 6 kondisi x 5 fold (atau sesuai KONDISI/FOLD), satu baris per epoch ----
STATUS = None
if BERHENTI is None and MODE == "penuh":
    _henti_log = threading.Event()

    def _log_berkala():                         # log juga disalin ke Drive tiap 10 menit
        while not _henti_log.wait(600):
            simpan_log(diam=True)

    threading.Thread(target=_log_berkala, daemon=True).start()
    try:
        STATUS = P.jalankan_arsitektur(ARSITEKTUR, cfg)
    except Exception as e:
        traceback.print_exc()
        catat_gagal("7. Pelatihan", f"{type(e).__name__}: {e}")
    finally:
        _henti_log.set()
        simpan_log()
elif MODE == "penuh":
    print("dilewati:", BERHENTI)
else:
    print("dilewati (MODE = uji_singkat)")
''')

# ---------------------------------------------------------------------------- sel 8: ringkasan
kode(r'''
# ---- 8. Ringkasan status (hanya pemantauan) ----
try:
    if "P" in globals() and "cfg" in globals():
        _p_st = cfg.dir_hasil / ARSITEKTUR / "status_proses.csv"
        if _p_st.is_file():
            _st = pd.read_csv(_p_st)
            print(f"Status {ARSITEKTUR}: " + ", ".join(f"{k} {v}" for k, v in _st.status.value_counts().items()))
            print(_st.pivot(index="kondisi", columns="fold", values="status").reindex(list(P.KONDISI_SEMUA))
                  .to_string())
            _sel = _st[_st.status == "selesai"]
            if len(_sel):
                _ring = (_sel.groupby("kondisi").mcc_uji.agg(n_selesai="count", median_mcc_uji="median")
                         .reindex(list(P.KONDISI_SEMUA)).dropna(how="all"))
                print("\nMedian MCC uji per kondisi (proses selesai):")
                print(_ring.round(4).to_string())
            print("\nCatatan: angka ini hanya untuk pemantauan. Analisis statistik dilakukan di langkah berikutnya.")
        else:
            print(f"{_p_st} belum ada (belum ada proses MODE penuh untuk arsitektur ini).")
    else:
        print("Modul/konfigurasi belum siap; ringkasan dilewati.")
except Exception:
    traceback.print_exc()
''')

# ---------------------------------------------------------------------------- sel 9: matikan runtime
kode(r'''
# ---- 9. Simpan log, lalu matikan runtime (MODE penuh; tetap dijalankan walaupun sel 7 galat) ----
print("\n" + "=" * 70)
print("SELESAI tanpa galat" if BERHENTI is None else f"BERHENTI: {BERHENTI}")
simpan_log()
if MODE == "penuh" and MATIKAN_RUNTIME_DI_AKHIR:
    try:
        from google.colab import drive, runtime
        try:
            drive.flush_and_unmount()           # pastikan semua tulisan ke Drive tersinkron
        except Exception:
            traceback.print_exc()
        print("Runtime dimatikan.")
        runtime.unassign()
    except Exception:
        traceback.print_exc()
else:
    print("Runtime TIDAK dimatikan otomatis. Setelah selesai: Runtime → Disconnect and delete runtime.")
''')


# ============================================================================ tulis & verifikasi
def buat(ars, nama_timm):
    sel = []
    for n, (jenis, teks) in enumerate(TEMPLAT):
        teks = teks.replace(PH_ARS, ars).replace(PH_TIMM, nama_timm)
        c = new_markdown_cell(teks) if jenis == "markdown" else new_code_cell(teks)
        c["id"] = f"sel-{n:02d}"                    # id tetap: ketiga notebook identik selain ARSITEKTUR/judul
        sel.append(c)
    return new_notebook(cells=sel, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    })


def periksa(path):
    masalah = []
    nb = nbformat.read(str(path), as_version=4)
    nbformat.validate(nb)
    for n, sel in enumerate(nb.cells):
        if sel.cell_type != "code":
            continue
        sumber = "\n".join(b for b in sel.source.splitlines() if not b.lstrip().startswith(("!", "%")))
        try:
            ast.parse(sumber)
        except SyntaxError as e:
            masalah.append(f"{path.name} sel {n}: SyntaxError {e}")
        for kata in KATA_TERLARANG:
            if kata in sel.source:
                masalah.append(f"{path.name} sel {n}: kata kunci logika '{kata}'")
    for n, sel in enumerate(nb.cells):
        for i, baris in enumerate(sel.source.splitlines(), 1):
            if POLA_PATH_WINDOWS.search(baris):
                masalah.append(f"{path.name} sel {n} baris {i}: path Windows: {baris.strip()}")
    return nb, masalah


def dinormalkan(path, ars, nama_timm):
    teks = path.read_text(encoding="utf-8")
    # nama timm diganti lebih dulu: ia memuat kunci registri (mis. mobilenetv4_conv_s ⊂ mobilenetv4_conv_small...)
    return json.loads(teks.replace(nama_timm, PH_TIMM).replace(ars, PH_ARS))


def main():
    arsitektur = arsitektur_dari_modul()
    paths, masalah = {}, []
    for ars, nama_timm in arsitektur.items():
        p = DIR / f"latih_{ars}.ipynb"
        nbformat.write(buat(ars, nama_timm), str(p))
        paths[ars] = (p, nama_timm)
        nb, m = periksa(p)
        masalah += m
        print(f"ditulis: {p.name} ({len(nb.cells)} sel)")
    print(f"[periksa] nbformat.validate + ast.parse: {'OK' if not masalah else 'ADA MASALAH'}")

    norm = {a: dinormalkan(p, a, t) for a, (p, t) in paths.items()}
    acuan = next(iter(norm))
    for a, isi in norm.items():
        if isi != norm[acuan]:
            masalah.append(f"latih_{a}.ipynb berbeda dari latih_{acuan}.ipynb selain pada ARSITEKTUR/judul")
    print(f"[periksa] diff antarnotebook hanya ARSITEKTUR & judul: "
          f"{'OK' if not any('berbeda dari' in x for x in masalah) else 'TIDAK'}")
    print(f"[periksa] tanpa logika pelatihan/augmentasi/metrik: "
          f"{'OK' if not any('kata kunci' in x for x in masalah) else 'TIDAK'}")
    print(f"[periksa] tanpa path Windows: {'OK' if not any('path Windows' in x for x in masalah) else 'TIDAK'}")
    for x in masalah:
        print("  !!", x)
    return 1 if masalah else 0


if __name__ == "__main__":
    sys.exit(main())
