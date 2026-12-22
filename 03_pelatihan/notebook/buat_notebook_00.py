# -*- coding: utf-8 -*-
"""
LANGKAH 8c bagian 2 - Generator notebook 00_persiapan_dan_uji.ipynb (nbformat)

Notebook hanya berisi konfigurasi dan pemanggilan fungsi dari pelatihan_uldd.py dan uji_pelatihan_uldd.py.
Setelah menulis notebook, skrip memverifikasi (tanpa menjalankan apa pun):
  1. nbformat.validate
  2. ast.parse setiap sel kode (baris yang diawali ! atau % diabaikan)
  3. tidak ada path Windows di notebook maupun di modul kode/

Pemakaian:  python buat_notebook_00.py
"""
import ast
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

DIR = Path(__file__).resolve().parent
KELUARAN = DIR / "00_persiapan_dan_uji.ipynb"
DIR_KODE = DIR.parent / "kode"
POLA_PATH_WINDOWS = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/](?!/)|\\\\[A-Za-z]")

SEL = []


def md(teks):
    SEL.append(new_markdown_cell(teks.strip("\n")))


def kode(teks):
    SEL.append(new_code_cell(teks.strip("\n")))


# ------------------------------------------------------------------------------------------- 1. petunjuk
md("""
# 00 · Persiapan dan uji kode (Langkah 8c)

**Cara menjalankan**
1. *Runtime → Change runtime type →* **T4 GPU** → *Save*.
2. *Runtime → Run all*. Izinkan akses Google Drive saat diminta.
3. Notebook ini **cukup dijalankan sekali** sebelum pelatihan. **Jalankan ulang** bila `pelatihan_uldd.py`
   (atau `monitor.py` / `uji_pelatihan_uldd.py`) diubah: notebook model menolak berjalan bila hash modul tidak cocok
   dengan `meta/uji_kode_lulus.json`.

Yang dikerjakan: (1) checksum acuan arsip, (2) pemeriksaan struktur keenam arsip, (3) tes kode pelatihan dengan
data mini (30 baris pertama per kode). Perkiraan < 1 jam T4 (±1–2 compute unit).

Setiap sel aman untuk *Run all*: bila satu langkah gagal, langkah berikutnya dilewati, tetapi sel terakhir tetap
menyimpan log ke `hasil_uji/log_00_<waktu>.txt` di Drive lalu mematikan runtime (bila diaktifkan).

**Bila ada yang GAGAL**, kirim ke asisten: tabel *HASIL TES* (sel 7) dan isi `hasil_uji/log_00_<waktu>.txt`.
""")

# ------------------------------------------------------------------------------------------- 2. konfigurasi
kode('''
# ---- Konfigurasi ----
DRIVE_ROOT = "/content/drive/MyDrive/skripsi_uldd"
GPU_WAJIB = "T4"
PAKSA_CHECKSUM_BARU = False        # True: hitung ulang checksum_sha256.txt dari tar di Drive (MENIMPA acuan)
MATIKAN_RUNTIME_DI_AKHIR = True    # matikan runtime setelah log tersimpan (hemat compute unit)

# ---- Log: semua keluaran juga ditulis ke berkas lokal, disalin ke Drive di sel terakhir ----
import sys
import traceback
from datetime import datetime
from pathlib import Path

WAKTU_MULAI = datetime.now().strftime("%Y%m%d-%H%M%S")
LOG_LOKAL = Path(f"/content/log_00_{WAKTU_MULAI}.txt")


class _Tee:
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

BERHENTI = None      # alasan berhenti; sel berikutnya dilewati bila terisi (sel terakhir tetap berjalan)


def catat_gagal(langkah, alasan):
    global BERHENTI
    BERHENTI = f"{langkah}: {alasan}"
    print(f"\\n!! BERHENTI di {BERHENTI}")


print(f"Mulai {WAKTU_MULAI}; log lokal {LOG_LOKAL}")
''')

# ------------------------------------------------------------------------------------------- 3. drive
kode('''
# ---- 3. Mount Drive dan periksa berkas ----
if BERHENTI is None:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        ROOT = Path(DRIVE_ROOT)
        KONDISI = ("ir", "rgb_degradasi", "rgb_clahe", "rgb_zerodce", "rgb_sci", "rgb_ruas")
        WAJIB = ([ROOT / "data" / f"{k}.tar" for k in KONDISI]
                 + [ROOT / "meta" / n for n in ("manifest_wajah.csv", "folds.csv")]
                 + [ROOT / "kode" / n for n in ("pelatihan_uldd.py", "uji_pelatihan_uldd.py", "monitor.py")])
        HILANG = [str(p) for p in WAJIB if not p.is_file()]
        if HILANG:
            print("Berkas tidak ditemukan:")
            for p in HILANG:
                print("  -", p)
            catat_gagal("3. Drive", f"{len(HILANG)} berkas wajib tidak ada")
        else:
            print(f"Semua {len(WAJIB)} berkas wajib ada di {ROOT}")
    except Exception as e:
        traceback.print_exc()
        catat_gagal("3. Drive", repr(e))
else:
    print("dilewati:", BERHENTI)
''')

# ------------------------------------------------------------------------------------------- 4. lingkungan
kode('''
# ---- 4. Lingkungan: timm, versi paket, GPU, salin & impor modul ----
if BERHENTI is None:
    try:
        import importlib
        import shutil
        import subprocess
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm==1.0.30"],
                           capture_output=True, text=True)
        print((r.stdout + r.stderr)[-3000:])
        if r.returncode != 0:
            raise RuntimeError("pip install timm==1.0.30 gagal")
        shutil.rmtree("/content/kode", ignore_errors=True)
        shutil.copytree(ROOT / "kode", "/content/kode")
        if "/content/kode" not in sys.path:
            sys.path.insert(0, "/content/kode")
        import monitor
        import pelatihan_uldd as P
        import uji_pelatihan_uldd as U
        for _m in (monitor, P, U):          # bila sel diulang setelah kode diganti
            importlib.reload(_m)
        U.cek_lingkungan(GPU_WAJIB)         # galat bila GPU bukan T4
    except Exception as e:
        traceback.print_exc()
        catat_gagal("4. Lingkungan", repr(e))
else:
    print("dilewati:", BERHENTI)
''')

# ------------------------------------------------------------------------------------------- 5. checksum
md("""
### Checksum acuan
`checksum_sha256.txt` **tidak ditimpa** bila sudah ada (kecuali `PAKSA_CHECKSUM_BARU = True`). Bila sudah ada
(mis. dihitung dari tar asli di laptop), keenam tar di Drive dihitung ulang dan dicocokkan dengannya.

Kolom `ukuran_byte` boleh dicocokkan dengan *Properties → Size* berkas yang sama di laptop. Ini **opsional**:
kerusakan isi juga tertangkap di sel berikutnya dan saat cache dibangun.
""")
kode('''
# ---- 5. Checksum acuan ----
if BERHENTI is None:
    try:
        TIDAK_COCOK = U.checksum_acuan(ROOT / "data", paksa=PAKSA_CHECKSUM_BARU)
        if TIDAK_COCOK:
            catat_gagal("5. Checksum", f"arsip tidak cocok / tidak tercatat: {TIDAK_COCOK}")
    except Exception as e:
        traceback.print_exc()
        catat_gagal("5. Checksum", repr(e))
else:
    print("dilewati:", BERHENTI)
''')

# ------------------------------------------------------------------------------------------- 6. arsip
kode('''
# ---- 6. Struktur arsip -> meta/isi_arsip.json ----
if BERHENTI is None:
    try:
        ARSIP_GAGAL = U.periksa_semua_arsip(ROOT / "data", ROOT / "meta")
        if ARSIP_GAGAL:
            catat_gagal("6. Struktur arsip", f"buat ulang & unggah ulang: {ARSIP_GAGAL}")
    except Exception as e:
        traceback.print_exc()
        catat_gagal("6. Struktur arsip", repr(e))
else:
    print("dilewati:", BERHENTI)
''')

# ------------------------------------------------------------------------------------------- 7. tes
md("""
### Tes kode
Tes 01–12 berjalan berurutan dengan data mini; keluaran di `hasil_uji/tes/` (bukan `hasil/`). Periksa juga
**grid augmentasi** di bawah tabel: hasil augmentasi tidak boleh mengubah warna atau kecerahan (hanya crop, flip,
rotasi; sudut kosong hitam).
""")
kode('''
# ---- 7. Tes kode ----
HASIL_TES, KTX = None, None
if BERHENTI is None:
    try:
        KTX = U.KonteksUji(ROOT, gpu_wajib=GPU_WAJIB)
        HASIL_TES = U.jalankan_semua(KTX)
        U.tampilkan_gambar(KTX)
        if any(s != U.LULUS for _, s, _ in HASIL_TES):
            catat_gagal("7. Tes kode", "ada tes GAGAL (lihat tabel HASIL TES)")
    except Exception as e:
        traceback.print_exc()
        catat_gagal("7. Tes kode", repr(e))
else:
    print("dilewati:", BERHENTI)
''')

# ------------------------------------------------------------------------------------------- 8. penanda
kode('''
# ---- 8. Penanda lulus: ditulis HANYA bila semua tes lulus; selain itu penanda lama dihapus ----
try:
    if "U" in globals() and "ROOT" in globals():
        U.perbarui_penanda_lulus(ROOT / "meta", HASIL_TES, KTX)
    else:
        print("Modul belum terimpor; penanda tidak diubah.")
except Exception as e:
    traceback.print_exc()
    catat_gagal("8. Penanda", repr(e))
''')

# ------------------------------------------------------------------------------------------- 9. selesai
kode('''
# ---- 9. Simpan log ke Drive, lalu matikan runtime (selalu dijalankan) ----
print("\\n" + "=" * 70)
print("SELESAI: semua langkah lulus" if BERHENTI is None else f"BERHENTI: {BERHENTI}")
try:
    sys.stdout.flush()
    if Path(DRIVE_ROOT).is_dir():
        import shutil
        _tujuan = Path(DRIVE_ROOT) / "hasil_uji" / LOG_LOKAL.name
        _tujuan.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(LOG_LOKAL, _tujuan)
        print(f"Log disalin ke {_tujuan}")
    else:
        print(f"Drive tidak terpasang; log hanya ada di {LOG_LOKAL}")
except Exception:
    traceback.print_exc()
finally:
    if MATIKAN_RUNTIME_DI_AKHIR:
        try:
            from google.colab import drive, runtime
            try:
                drive.flush_and_unmount()       # pastikan semua tulisan ke Drive tersinkron
            except Exception:
                traceback.print_exc()
            print("Runtime dimatikan.")
            runtime.unassign()
        except Exception:
            traceback.print_exc()
''')


# ------------------------------------------------------------------------------------------- tulis & verifikasi
def tulis():
    nb = new_notebook(cells=SEL, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4", "name": KELUARAN.name},
    })
    nbformat.write(nb, str(KELUARAN))
    return nb


def periksa():
    masalah = []
    nb = nbformat.read(str(KELUARAN), as_version=4)
    nbformat.validate(nb)
    print(f"[periksa] nbformat.validate: OK ({len(nb.cells)} sel)")
    for n, sel in enumerate(nb.cells, 1):
        if sel.cell_type != "code":
            continue
        sumber = "\n".join(b for b in sel.source.splitlines() if not b.lstrip().startswith(("!", "%")))
        try:
            ast.parse(sumber)
        except SyntaxError as e:
            masalah.append(f"sel {n}: SyntaxError {e}")
    print(f"[periksa] ast.parse sel kode: {'OK' if not masalah else masalah}")
    teks = {KELUARAN.name: "\n".join(s.source for s in nb.cells)}
    for p in sorted(DIR_KODE.glob("*.py")):
        teks[p.name] = p.read_text(encoding="utf-8")
    for nama, isi in teks.items():
        for i, baris in enumerate(isi.splitlines(), 1):
            if POLA_PATH_WINDOWS.search(baris):
                masalah.append(f"path Windows di {nama}:{i}: {baris.strip()}")
    print(f"[periksa] path Windows: {'tidak ada' if not any('path Windows' in m for m in masalah) else 'ADA'}")
    return masalah


if __name__ == "__main__":
    tulis()
    print(f"ditulis: {KELUARAN.name}")
    m = periksa()
    for x in m:
        print("  !!", x)
    sys.exit(1 if m else 0)
