# PERUBAHAN.md — catatan perubahan terhadap berkas asli

Repo ini disusun dari salinan berkas di `D:\Kuliah\Semester 7\Skripsi` (folder asli tidak diubah). Sesuai aturan kerja, perubahan pada berkas salinan **hanya** berupa (a) path, (b) komentar/docstring/dokumentasi, atau (c) berkas baru. Tidak ada logika yang menghasilkan angka skripsi yang diubah.

- Berkas disalin: **120**. Identik byte per byte dengan aslinya: **96**. Diubah: **24** (18 berkas kode, 2 dokumen, 4 notebook; rinciannya di bawah).
- Nomor baris pada tabel di bawah adalah nomor baris **berkas asli**.
- Variabel lingkungan baru (semuanya punya nilai bawaan = path asli, sehingga perilaku bawaan di laptop penulis sama persis):
  - `ULDD_ROOT` — akar data UL-DD, bawaan `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD`
  - `ULDD_DRIVE` — folder Google Drive proyek, bawaan `G:\My Drive\skripsi_uldd`

## 1. Berkas yang sengaja dibiarkan identik byte per byte

`03_pelatihan/kode/pelatihan_uldd.py`, `uji_pelatihan_uldd.py`, dan `monitor.py` tidak diubah sama sekali, termasuk komentar "Tabel 3.6" di `pelatihan_uldd.py` (baris 70 dan 1046; pada naskah akhir = Tabel 3.8). Modul ini menghitung SHA-256 dirinya sendiri (baris 326) dan nilainya diperiksa oleh penanda lulus 12 tes serta dicatat di setiap proses. SHA-256 berkas di repo `c4d0a4613d4602f2ea653593a4c667927c3da8d9791fc7697f1993bf9887ca69` sama dengan `sha256_modul` di `lingkungan.json` ke-90 proses.

## 2. Perubahan pada berkas kode (.py / .R)

| Berkas | Baris | Sebelum | Sesudah | Jenis | Alasan |
|---|---|---|---|---|---|
| `01_praproses/Labeling.py` | 2 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `01_praproses/Labeling.py` | 7 | `ROOT = Path(__file__).resolve().parent.parent  # ...\Dataset\UL-DD` | `ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent` | path | Akar data UL-DD dari ULDD_ROOT; default = lokasi asli, karena skrip kini tidak lagi berada di dalam folder UL-DD |
| `01_praproses/Labeling.py` | 11 | `Pers. 2.13` | `Pers. 2.12` | komentar | Nomor persamaan disesuaikan dengan naskah terbaru (n_m = m*f_v/f_s adalah Pers. 2.12) |
| `01_praproses/crop-wajah.py` | 3 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `01_praproses/crop-wajah.py` | 9 | `ROOT = Path(__file__).resolve().parent.parent  # ...\Dataset\UL-DD` | `ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent` | path | Akar data UL-DD dari ULDD_ROOT; default = lokasi asli, karena skrip kini tidak lagi berada di dalam folder UL-DD |
| `01_praproses/crop-wajah.py` | 15, 41 | `Pers. 2.14` | `Pers. 2.13` | komentar | Nomor persamaan disesuaikan dengan naskah terbaru (margin delta adalah Pers. 2.13) |
| `01_praproses/fold.py` | 1 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `01_praproses/fold.py` | 6 | `ROOT = Path(__file__).resolve().parent.parent  # ...\Dataset\UL-DD` | `ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent` | path | Akar data UL-DD dari ULDD_ROOT; default = lokasi asli, karena skrip kini tidak lagi berada di dalam folder UL-DD |
| `01_praproses/pengecekaninventaris.py` | 2 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `01_praproses/pengecekaninventaris.py` | 8 | `ROOT = Path(__file__).resolve().parent.parent  # ...\Dataset\UL-DD` | `ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent` | path | Akar data UL-DD dari ULDD_ROOT; default = lokasi asli, karena skrip kini tidak lagi berada di dalam folder UL-DD |
| `01_praproses/simulasiIluminasi.py` | 4 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `01_praproses/simulasiIluminasi.py` | 10 | `ROOT = Path(__file__).resolve().parent.parent` | `ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent` | path | Akar data UL-DD dari ULDD_ROOT; default = lokasi asli, karena skrip kini tidak lagi berada di dalam folder UL-DD |
| `02_enhancement/CLAHE.py` | 26 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `02_enhancement/CLAHE.py` | 32 | `MANIFEST = Path(r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\4.Hasil-DeteksiWajah\manifest_wajah.csv")<br>DATA = Path(r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\dataset_siap_latih")<br>OUT = Path(r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\enhacement\hasil")` | `ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))<br>MANIFEST = ROOT / "4.Hasil-DeteksiWajah" / "manifest_wajah.csv"<br>DATA = ROOT / "dataset_siap_latih"<br>OUT = ROOT / "enhacement" / "hasil"` | path | Path absolut diganti ROOT dari ULDD_ROOT (default = path asli; objek Path yang dihasilkan identik) |
| `02_enhancement/CLAHE.py` | 3, 36, 37 | `Tabel 3.4` | `Tabel 3.6` | komentar | Nomor tabel disesuaikan dengan naskah terbaru (konfigurasi enhancement = Tabel 3.6) |
| `02_enhancement/langkah6b_enhancement.py` | 61 | `ROOT = Path(r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD")` | `ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))` | path | Path absolut diganti ULDD_ROOT (default = path asli, sehingga str(repo) di kunci konfigurasi tetap sama) |
| `02_enhancement/langkah6b_enhancement.py` | 3 | `(Subbab 3.6, Tabel 3.4)` | `(Subbab 3.6, Tabel 3.6)` | komentar | Nomor tabel disesuaikan dengan naskah terbaru |
| `02_enhancement/langkah6b_enhancement.py` | 14 | `Konfigurasi terkunci (Tabel 3.4)` | `Konfigurasi terkunci (Tabel 3.6)` | komentar | Nomor tabel disesuaikan dengan naskah terbaru |
| `02_enhancement/langkah6b_enhancement.py` | 196 | `# scale_factor = 1 (Tabel 3.4)` | `# scale_factor = 1 (Tabel 3.6)` | komentar | Nomor tabel disesuaikan dengan naskah terbaru |
| `02_enhancement/langkah7_latensi_enhancement.py` | 37 | `ROOT = Path(r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD")<br>SKRIP_6A = Path(r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\enhacement\CLAHE.py")<br>SKRIP_6B = Path(r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\enhacement\langkah6b_enhancement.py")<br>OUT = Path(r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\enhacement\hasil_latensi_enhancement")` | `ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))<br>SKRIP_6A = Path(__file__).resolve().parent / "CLAHE.py"                    # semula path absolut ke salinan di UL-DD\enhacement<br>SKRIP_6B = Path(__file__).resolve().parent / "langkah6b_enhancement.py"    # semula path absolut ke salinan di UL-DD\enhacement<br>OUT = ROOT / "enhacement" / "hasil_latensi_enhancement"` | path | ROOT dan OUT dari ULDD_ROOT (default = path asli); skrip 6a/6b diimpor dari folder repo yang sama (isi logika identik) |
| `04_analisis/langkah9/audit_hasil.py` | 13 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `04_analisis/langkah9/audit_hasil.py` | 22 | `ULDD = Path(r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD")` | `ULDD = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))` | path | Path absolut diganti ULDD_ROOT (default = path asli) |
| `04_analisis/langkah9/audit_hasil.py` | 24 | `HASIL_DRIVE = Path(r"G:\My Drive\skripsi_uldd\hasil")<br>CHECKSUM = [Path(r"G:\My Drive\skripsi_uldd\data\checksum_sha256.txt"),` | `DRIVE = Path(os.environ.get("ULDD_DRIVE", r"G:\My Drive\skripsi_uldd"))   # semula G:\My Drive\skripsi_uldd ditulis langsung<br>HASIL_DRIVE = DRIVE / "hasil"<br>CHECKSUM = [DRIVE / "data" / "checksum_sha256.txt",` | path | Path Google Drive diganti ULDD_DRIVE (default = path asli; objek Path identik) |
| `04_analisis/langkah9/audit_hasil.py` | 31 | `Urutan Tabel 3.5 naskah Bab 3` | `Urutan Tabel 3.7 naskah Bab 3` | komentar | Nomor tabel disesuaikan dengan naskah terbaru (daftar konfigurasi = Tabel 3.7) |
| `04_analisis/kompleksitas_klasifikasi/latensi_klasifikasi.py` | 48 | `ULDD = Path(r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD")` | `ULDD = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))` | path | Path absolut diganti ULDD_ROOT (default = path asli) |
| `04_analisis/kompleksitas_klasifikasi/latensi_klasifikasi.py` | 49 | `HASIL_DRIVE = Path(r"G:\My Drive\skripsi_uldd\hasil")` | `HASIL_DRIVE = Path(os.environ.get("ULDD_DRIVE", r"G:\My Drive\skripsi_uldd")) / "hasil"` | path | Path Google Drive diganti ULDD_DRIVE (default = path asli) |
| `04_analisis/kompleksitas_klasifikasi/latensi_klasifikasi.py` | 5 | `Tabel 3.15/3.16` | `Tabel 3.18/3.19` | komentar | Nomor tabel disesuaikan dengan naskah terbaru |
| `04_analisis/kompleksitas_klasifikasi/latensi_klasifikasi.py` | 297 | `Tabel 3.15 & 3.16` | `Tabel 3.18 & 3.19` | komentar | Nomor tabel disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_friedman.py` | 18 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `04_analisis/uji_statistik/statistik_friedman.py` | 31 | `UL_DD = DIR.parents[2]` | `UL_DD = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula DIR.parents[2]` | path | Akar UL-DD dari ULDD_ROOT (default = path asli), karena skrip tidak lagi berada di UL-DD\Train_Model\analisis |
| `04_analisis/uji_statistik/statistik_friedman.py` | 5 | `RM3  : kelompok setara K, peringkat gabungan (urut latensi CPU total), optimal Pareto.` | `RM3  : kelompok setara K, peringkat gabungan (urut latensi CPU total), optimal Pareto.<br>       Skor gabungan S (Pers. 3.33-3.34) dan peringkat Tabel 6.28 dihitung oleh<br>       04_analisis/peringkat_gabungan/peringkat_gabungan.py (berkas baru di repo).` | komentar | Penunjuk ke skrip peringkat gabungan yang baru |
| `04_analisis/uji_statistik/statistik_friedman.py` | 12 | `    ..\\..\\..\\.venv\\Scripts\\python.exe statistik_friedman.py` | `    python statistik_friedman.py      (atur ULDD_ROOT bila data tidak berada di path bawaan)` | komentar | Contoh pemakaian disesuaikan dengan lokasi di repo |
| `04_analisis/uji_statistik/statistik_friedman.py` | 56 | `Koreksi Holm sesuai Persamaan 3.22` | `Koreksi Holm sesuai Persamaan 3.30` | komentar | Nomor persamaan disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_friedman.py` | 92 | `"""Persamaan 3.17-3.19.` | `"""Persamaan 3.25-3.27.` | komentar | Nomor persamaan disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_friedman.py` | 96 | `3 * n * (k + 1)  # Pers. 3.18` | `3 * n * (k + 1)  # Pers. 3.26` | komentar | Nomor persamaan disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_friedman.py` | 107 | `# Pers. 3.19` | `# Pers. 3.27` | komentar | Nomor persamaan disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_friedman.py` | 113 | `"""Persamaan 3.20-3.21.` | `"""Persamaan 3.28-3.29.` | komentar | Nomor persamaan disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_friedman.py` | 138 | `"""Pers. 3.25: j optimal` | `"""Pers. 3.35: j optimal` | komentar | Nomor persamaan disesuaikan dengan naskah terbaru (optimal Pareto = Pers. 3.35) |
| `04_analisis/uji_statistik/statistik_friedman.py` | 248 | `Friedman + Kendall W (Tabel 3.21)` | `Friedman + Kendall W (Tabel 3.24)` | komentar | Nomor tabel disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_friedman.py` | 255 | `# ---- j* (Pers. 3.23);` | `# ---- j* (Pers. 3.31);` | komentar | Nomor persamaan disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_friedman.py` | 260 | `Holm (Tabel 3.22) ----` | `Holm (Tabel 3.25) ----` | komentar | Nomor tabel disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_friedman.py` | 274 | `(subbab 3.11.5, Tabel 3.23) ----` | `(subbab 3.11.5, Tabel 3.28) ----` | komentar | Nomor tabel disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_art.R` | 7 | `-> Tabel 3.19` | `-> Tabel 3.22` | komentar | Nomor tabel disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_art.R` | 8 | `-> Tabel 3.20 (baris atas)` | `-> Tabel 3.23 (baris atas)` | komentar | Nomor tabel disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_art.R` | 9 | `-> Tabel 3.20 (baris per kondisi)` | `-> Tabel 3.23 (baris per kondisi)` | komentar | Nomor tabel disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/statistik_art.R` | 42 | `  file.path(DIR, "..", "..", "..", "..", "..", "Dokumen", "data_bab4", "mcc_matriks_subjek.csv")` | `  file.path(Sys.getenv("ULDD_ROOT", "D:/Kuliah/Semester 7/Skripsi/Dataset/UL-DD"), "..", "..",<br>            "Dokumen", "data_bab4", "mcc_matriks_subjek.csv")  # semula DIR + 5 x ".."` | path | Masukan bawaan dihitung dari ULDD_ROOT (default menunjuk berkas yang sama), karena skrip tidak lagi berada 5 tingkat di bawah folder Skripsi |
| `05_uji_klip_video/pilih_klip.py` | 29 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `05_uji_klip_video/pilih_klip.py` | 33 | `ROOT = Path(__file__).resolve().parent.parent` | `ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent` | path | Akar data UL-DD dari ULDD_ROOT; default = lokasi asli, karena skrip kini tidak lagi berada di dalam folder UL-DD |
| `05_uji_klip_video/praproses_video.py` | 25 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `05_uji_klip_video/praproses_video.py` | 30 | `ROOT = Path(__file__).resolve().parent.parent` | `ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent` | path | Akar data UL-DD dari ULDD_ROOT; default = lokasi asli, karena skrip kini tidak lagi berada di dalam folder UL-DD |
| `05_uji_klip_video/praproses_video.py` | 31 | `OUT = ROOT / "hasil_uji_video_13subjek"` | `OUT = ROOT / "hasil_uji_video_13subjek"<br>REPO = Path(__file__).resolve().parents[1]   # akar repo: skrip langkah sebelumnya diimpor dari repo` | path | Menambah akar repo untuk impor skrip langkah sebelumnya |
| `05_uji_klip_video/praproses_video.py` | 42 | `ROOT / "Preprocessing" / "crop-wajah.py"` | `REPO / "01_praproses" / "crop-wajah.py"` | path | Impor dari lokasi baru di repo (isi identik) |
| `05_uji_klip_video/praproses_video.py` | 43 | `ROOT / "Preprocessing" / "simulasiIluminasi.py"` | `REPO / "01_praproses" / "simulasiIluminasi.py"` | path | Impor dari lokasi baru di repo |
| `05_uji_klip_video/praproses_video.py` | 44 | `ROOT / "Preprocessing" / "Labeling.py"` | `REPO / "01_praproses" / "Labeling.py"` | path | Impor dari lokasi baru di repo |
| `05_uji_klip_video/praproses_video.py` | 45 | `ROOT / "enhacement" / "CLAHE.py"` | `REPO / "02_enhancement" / "CLAHE.py"` | path | Impor dari lokasi baru di repo |
| `05_uji_klip_video/praproses_video.py` | 46 | `ROOT / "Train_Model" / "colab" / "kode" / "pelatihan_uldd.py"` | `REPO / "03_pelatihan" / "kode" / "pelatihan_uldd.py"` | path | Impor dari lokasi baru di repo (berkas identik byte per byte) |
| `05_uji_klip_video/inferensi_video.py` | 14 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `05_uji_klip_video/inferensi_video.py` | 26 | `DIR_CKPT = Path(r"G:\My Drive\skripsi_uldd\hasil") / ARSITEKTUR` | `DIR_CKPT = Path(os.environ.get("ULDD_DRIVE", r"G:\My Drive\skripsi_uldd")) / "hasil" / ARSITEKTUR` | path | Path Google Drive diganti ULDD_DRIVE (default = path asli) |
| `05_uji_klip_video/analisis_video.py` | 29 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `05_uji_klip_video/analisis_video.py` | 35 | `OUT = Path(__file__).resolve().parent` | `OUT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD")) / "hasil_uji_video_13subjek"  # semula Path(__file__).resolve().parent` | path | Folder data uji video dari ULDD_ROOT (default = folder asli), karena skrip tidak lagi berada di folder data |
| `05_uji_klip_video/analisis_video.py` | 22 | `wilcoxon_berpasangan (Pers. 3.20-3.21)` | `wilcoxon_berpasangan (Pers. 3.28-3.29)` | komentar | Nomor persamaan disesuaikan dengan naskah terbaru |
| `05_uji_klip_video/cek_regresi_fase4.py` | 14 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `05_uji_klip_video/cek_regresi_fase4.py` | 19 | `OUT = Path(__file__).resolve().parent` | `OUT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD")) / "hasil_uji_video_13subjek"  # semula Path(__file__).resolve().parent` | path | Folder data uji video dari ULDD_ROOT (default = folder asli) |
| `05_uji_klip_video/ringkasan_video.py` | 10 | `from pathlib import Path` | `import os<br>from pathlib import Path` | path | Menambah `import os` untuk membaca variabel lingkungan path |
| `05_uji_klip_video/ringkasan_video.py` | 14 | `OUT = Path(__file__).resolve().parent` | `OUT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD")) / "hasil_uji_video_13subjek"  # semula Path(__file__).resolve().parent` | path | Folder data uji video dari ULDD_ROOT (default = folder asli) |

### Rujukan nomor tabel/persamaan yang sengaja TIDAK diubah

Teks berikut berada di dalam string yang dicetak ke berkas keluaran atau nama kolom/berkas (kode, bukan komentar), sehingga dibiarkan agar keluaran tetap identik dengan yang dilaporkan:

| Berkas | Baris | Teks | Padanan di naskah akhir |
|---|---|---|---|
| `04_analisis/uji_statistik/statistik_friedman.py` | 315 | `(Pers. 3.18 tanpa koreksi kembar …`, kunci JSON `chi2_pers_3_18_tanpa_koreksi_kembar` | Pers. 3.26 |
| `04_analisis/uji_statistik/statistik_friedman.py` | 318, 326, 341 | `Tabel 3.21 …`, `Tabel 3.22 …`, `Tabel 3.23 …` | Tabel 3.24, 3.25, 3.28 |
| `04_analisis/uji_statistik/statistik_friedman.py, statistik_art.R` | – | nama berkas `tabel_3_18_…` s.d. `tabel_3_23_…` | Tabel 3.21–3.25, 3.28 |
| `04_analisis/uji_statistik/statistik_art.R` | 161, 177, 179, 181 | `Tabel 3.18`, `Tabel 3.19 …`, `Tabel 3.20a/b …` | Tabel 3.21, 3.22, 3.23 |
| `02_enhancement/langkah6b_enhancement.py` | 382 | `Konfigurasi (Tabel 3.4, dikunci sebelum dijalankan)` | Tabel 3.6 |
| `05_uji_klip_video/analisis_video.py` | 114 | `… Pers. 3.20-3.21 skripsi` | Pers. 3.28–3.29 |
| `03_pelatihan/kode/pelatihan_uldd.py` | 70, 1046 | `Tabel 3.6` (komentar; lihat bagian 1) | Tabel 3.8 |

### Dampak perubahan path terhadap perilaku

- Dengan variabel lingkungan tidak diatur, semua path data/Drive bernilai sama dengan aslinya (objek `Path` identik).
- Skrip yang semula menemukan data relatif terhadap letaknya sendiri (`Path(__file__).parent.parent`, `DIR.parents[2]`, `file.path(DIR, ".." ×5)`, `OUT = Path(__file__).parent` di uji video) kini membaca `ULDD_ROOT`, karena skrip tidak lagi berada di dalam folder UL-DD.
- Impor antarskrip (`praproses_video.py` → langkah 2, 4, 5, 6a, 8; `langkah7` → 6a, 6b) kini menunjuk salinan di repo. Isi logika salinan tersebut sama; `langkah7` mencatat path ini di `lingkungan.json` (`sumber_kode`), sehingga nilainya akan berupa path repo.
- Keluaran yang semula ditulis ke "folder skrip ini" (`04_analisis/langkah9/`, `kompleksitas_klasifikasi/`, `uji_statistik/keluaran/`) tetap ditulis ke folder skrip, yang kini berada di dalam repo (diabaikan oleh `.gitignore`). Salinan keluaran yang dipakai di naskah ada di `hasil/`.
- Tidak diubah (dicatat di README): `pengecekaninventaris.py` dan `Labeling.py` menulis ke `hasil_langkah1/` dan `hasil_langkah2/`, sedangkan skrip berikutnya membaca `1.Pengecekan-Dataset/` dan `2.Hasil-Labeling/` (folder diganti nama secara manual saat penelitian).
- **Uji fungsional (22 Des 2026):** `statistik_friedman.py` dijalankan dari repo dengan path bawaan → kedelapan berkas keluaran (termasuk dua PNG) identik byte per byte dengan keluaran asli. `statistik_art.R` → enam berkas identik; `lingkungan_r.txt` hanya berbeda pada nomor build Windows (26200 vs 26100).

## 3. Perubahan pada dokumen (.md)

| Berkas | Baris | Sebelum | Sesudah | Alasan |
|---|---|---|---|---|
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 1 | `# Uji Statistik RM3 (subbab 3.11): cara pakai` | # Uji Statistik RM3 (subbab 3.11): cara pakai<br><br>> **Catatan repo.** Nomor tabel/persamaan di bawah sudah disesuaikan dengan naskah akhir. Nama berkas keluaran<br>> (`tabel_3_18_…` s.d. `tabel_3_23_…`) masih mengikuti penomoran draf lama dan sengaja tidak diubah, karena<br>> nama itu ditulis oleh kode. Padanannya: 3_18→Tabel 3.21/6.21, 3_19→3.22/6.22, 3_20→3.23/6.23, 3_21→3.24/6.24,<br>> 3_22→3.25/6.25, 3_23→3.28 (lihat juga `04_analisis/peringkat_gabungan/` untuk Tabel 6.26–6.28).<br>> Salinan seluruh keluaran yang dipakai di naskah ada di `hasil/bab6/uji_statistik/`. | Menambah catatan padanan nomor tabel |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 8 | `\| 3.18, 3.19, 3.20 \|` | `\| 3.21, 3.22, 3.23 \|` | Nomor tabel disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 9 | `\| 3.21, 3.22, 3.23, gambar \|` | `\| 3.24, 3.25, 3.28, Gambar 6.6–6.7 \|` | Nomor tabel/gambar disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 12 | - `D:\Kuliah\Semester 7\Skripsi\Dokumen\data_bab4\mcc_matriks_subjek.csv`: MCC per subjek, 13 subjek × 18 konfigurasi<br>- `UL-DD\Train_Model\analisis\kompleksitas_klasifikasi\kompleksitas_konfigurasi.csv`: latensi CPU total (khusus skrip Python) | - `<ULDD_ROOT>\..\..\Dokumen\data_bab4\mcc_matriks_subjek.csv`: MCC per subjek, 13 subjek × 18 konfigurasi<br>  (salinan: `hasil/bab6/deskriptif/mcc_matriks_subjek.csv`)<br>- `<ULDD_ROOT>\Train_Model\analisis\kompleksitas_klasifikasi\kompleksitas_konfigurasi.csv`: latensi CPU total (khusus skrip Python)<br>  (salinan: `hasil/bab6/kompleksitas_klasifikasi/kompleksitas_konfigurasi.csv`)<br><br>`ULDD_ROOT` bawaan = `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD`. Masukan lain dapat diberikan lewat argumen<br>(`statistik_art.R <mcc.csv>`, `statistik_friedman.py --mcc … --kompleksitas … --keluaran …`). | Path absolut diganti penjelasan ULDD_ROOT dan lokasi salinan di repo |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 45 | `cd "D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\Train_Model\analisis\uji_statistik"` | `cd 04_analisis\uji_statistik` | Path disesuaikan dengan struktur repo |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 54 | `..\..\..\.venv\Scripts\python.exe statistik_friedman.py` | `python statistik_friedman.py` | Perintah disesuaikan dengan struktur repo |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 73 | \| Bab 4.6 \|<br>\| `tabel_3_18_art_anova.csv` \| F, df1, df2, p, keputusan H3a/H3b/H3c \| Tabel 3.18 \| | \| Bab 6 \|<br>\| `tabel_3_18_art_anova.csv` \| F, df1, df2, p, keputusan H3a/H3b/H3c \| Tabel 3.21 / 6.21 \| | Rujukan bab/tabel disesuaikan dengan naskah terbaru |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 75 | `p Holm \| Tabel 3.19 \|` | `p Holm \| Tabel 3.22 / 6.22 \|` | Nomor tabel disesuaikan |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 76 | `(per kondisi) \| Tabel 3.20 \|` | `(per kondisi) \| Tabel 3.23 / 6.23 \|` | Nomor tabel disesuaikan |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 79 | `peringkat gabungan siap salin \| Bab 4.6 \|` | `peringkat gabungan siap salin \| Bab 6 \|` | Rujukan bab disesuaikan |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 80 | `rerata peringkat MCC \| Tabel 3.21 \|` | `rerata peringkat MCC \| Tabel 3.24 / 6.24 \|` | Nomor tabel disesuaikan |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 81 | `anggota 𝒦 \| Tabel 3.21 \|` | `anggota 𝒦 \| Tabel 3.24–3.25 / 6.24–6.25 \|` | Nomor tabel disesuaikan |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 82 | `(eksak/normal) \| Tabel 3.22 \|` | `(eksak/normal) \| Tabel 3.25 / 6.25 \|` | Nomor tabel disesuaikan |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 83 | `optimal Pareto \| Tabel 3.23 \|` | optimal Pareto \| urutan latensi (bukan skor S); Tabel 6.28 dihasilkan `peringkat_gabungan.py` \| | Menjelaskan bahwa berkas ini belum memuat skor S |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 84 | `(300 dpi) \| Bab 4.4 (RM1) \|` | `(300 dpi) \| Gambar 6.6 \|` | Rujukan gambar disesuaikan |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 85 | `(300 dpi) \| Bab 4.6 / Bab 5 \|` | `(300 dpi) \| Gambar 6.7 \|` | Rujukan gambar disesuaikan |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 88 | Setelah keduanya selesai, berikan isi folder `keluaran/` (terutama kedua berkas `ringkasan_*.txt`) agar §8 di<br>`Data_Bab4_Bab5_untuk_Claude.md` bisa diisi. | Kedua berkas `ringkasan_*.txt` memuat angka siap salin (koma desimal) untuk Bab 6. | Menghapus catatan kerja internal yang tidak relevan bagi pembaca repo |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 104 | `dibandingkan dengan Persamaan 3.18.` | `dibandingkan dengan Persamaan 3.26.` | Nomor persamaan disesuaikan |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 105 | `rerata peringkat terkecil (Pers. 3.23).` | `rerata peringkat terkecil (Pers. 3.31).` | Nomor persamaan disesuaikan |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 111 | `  berdasarkan rerata peringkat.` |   berdasarkan rerata peringkat. (Urutan ini adalah urutan sementara `statistik_friedman.py`. Peringkat akhir menurut<br>  skor S, Pers. 3.33–3.34, dihitung oleh `04_analisis/peringkat_gabungan/peringkat_gabungan.py`.) | Penunjuk ke skrip peringkat gabungan |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | 112 | `Catatan: Persamaan 3.25<br>  di naskah menulis ∧ pada bagian "salah satunya tegas". Seharusnya ∨: (M̃ᵢ > M̃ⱼ ∨ Tᵢ < Tⱼ).` | `Sesuai Persamaan 3.35<br>  naskah akhir: (M̃ᵢ ≥ M̃ⱼ ∧ Tᵢ ≤ Tⱼ) ∧ (M̃ᵢ > M̃ⱼ ∨ Tᵢ < Tⱼ).` | Catatan kesalahan Pers. 3.25 di draf lama sudah tidak berlaku; naskah akhir (Pers. 3.35) sudah memakai ∨ |
| `05_uji_klip_video/DOKUMENTASI_RUN.md` | 5 | `interpretasi dan kesimpulan tidak dimuat di sini.` | interpretasi dan kesimpulan tidak dimuat di sini.<br><br>> **Catatan repo.** Dokumen ini adalah catatan run asli (9 Nov 2026) dan isinya tidak diubah. Di repo ini:<br>> skrip berada di `05_uji_klip_video/`; folder run dibaca dari `<ULDD_ROOT>\hasil_uji_video_13subjek\`<br>> (bawaan `ULDD_ROOT` = root proyek di bawah); checkpoint dibaca dari `<ULDD_DRIVE>\hasil\…` (bawaan<br>> `G:\My Drive\skripsi_uldd`); salinan berkas hasil ringkas ada di `hasil/bab6/uji_klip_video/`; perintah<br>> `..\.venv\Scripts\python.exe <skrip>` cukup diganti `python 05_uji_klip_video/<skrip>`. Rujukan "Pers. 3.20–3.21"<br>> pada dokumen ini = Pers. 3.28–3.29 pada naskah akhir. | Menambah catatan lokasi di repo; isi catatan run tidak diubah |

## 4. Notebook (`03_pelatihan/notebook/*.ipynb`)

Sumber: versi di Google Drive yang benar-benar dijalankan (`MODE = "penuh"`), bukan templat lokal hasil `buat_notebook.py` (templat berisi `MODE = "uji_singkat"` dan satu baris komentar `# ==== jangan diubah di bawah garis ini ====` yang di versi Drive tidak ada). **Kode sel tidak diubah.** Yang dihapus hanya output/metadata:

| Berkas | Ukuran awal | Ukuran akhir | Output gambar dihapus | Output widget dihapus | `executionInfo.user` dihapus |
|---|---|---|---|---|---|
| `00_persiapan_dan_uji.ipynb` | 2,519,445 B | 41,527 B | 2 | 6 | 7 sel |
| `latih_efficientvit_m0.ipynb` | 96,417 B | 85,006 B | 0 | 2 | 9 sel |
| `latih_fastvit_t8.ipynb` | 92,970 B | 81,461 B | 0 | 2 | 9 sel |
| `latih_mobilenetv4_conv_s.ipynb` | 102,084 B | 90,901 B | 0 | 2 | 9 sel |

- Output gambar: dua grid pratinjau augmentasi (2,4 MB) di `00_persiapan_dan_uji.ipynb`; berkas aslinya tetap di Drive (`hasil_uji/augmentasi_*.png`).
- Output widget: bilah kemajuan unduhan bobot pralatih HuggingFace (tidak dapat ditampilkan tanpa runtime), beserta `metadata.widgets` dan `referenced_widgets`.
- `executionInfo.user`: nama tampilan dan **ID akun Google** pada setiap sel (privasi). `timestamp`, `elapsed`, dan `status` dipertahankan.
- Seluruh output teks (versi paket, hasil 12 tes, log epoch, status 30 proses) dipertahankan.

## 5. Berkas kebutuhan

- `requirements-lokal.txt` ← `Dataset\requirements.txt` (pip freeze, UTF-16 LE) diubah ke UTF-8 dan diurutkan. Perubahan isi:
  - **ditambah** `scikit-learn==1.7.2` dan `scipy==1.15.3` — dipakai `fold.py`, `audit_hasil.py`, `uji_kecerahan.py`, `statistik_friedman.py`, dan lain-lain; terpasang di `.venv` dengan versi tersebut dan tercantum di Tabel 6.1, tetapi belum ada saat pip freeze dibuat (10 Okt 2026);
  - **dihapus** `panda==0.3.1` — paket PyPI lain yang tidak dipakai kode mana pun (kemungkinan salah ketik saat memasang `pandas`).
  - **ditambah sebagai komentar** (bukan baris paket): `nbformat` untuk `buat_notebook*.py` dan `pyarrow` (opsional) untuk `audit_hasil.py`; keduanya tidak ada di pip freeze.
- `requirements-colab.txt` (baru) — versi dari `lingkungan.json` ke-90 proses dan output sel "Versi paket" (sama dengan Tabel 6.1).
- `requirements-R.txt` (baru) — versi R dan paket dari Tabel 6.1 / `lingkungan_r.txt`.

## 6. Berkas baru

- `04_analisis/peringkat_gabungan/peringkat_gabungan.py` — Fungsi `normalisasi()` dan `peringkat_gabungan()` Algoritme 14 (Pers. 3.31–3.35), uji kepekaan w = 0,3/0,5/0,7
- `04_analisis/peringkat_gabungan/cek_tabel_6_28.py` — Mencocokkan keluaran `peringkat_gabungan.py` dengan Tabel 6.26–6.28 naskah
- `README.md, PERUBAHAN.md, DAFTAR_FILE_DRIVE.md, LAMPIRAN_KODE.md, CITATION.cff, .gitignore` — Dokumentasi repo
- `LICENSE` — MIT License untuk kode milik penulis (tidak mencakup dataset, repo pihak ketiga, dan bobot pralatih)
- `.gitattributes` — `* -text`: git tidak mengubah akhir baris, sehingga setiap berkas (dan SHA-256 `pelatihan_uldd.py`) identik di semua platform
- `requirements-lokal.txt, requirements-colab.txt, requirements-R.txt` — Lihat bagian 5
- `hasil/` — Salinan keluaran ringkas (CSV/TXT/JSON/PNG grafik) yang dirujuk Bab 6 dan Lampiran; isinya identik dengan berkas asli, kecuali `hasil/bab6/peringkat_gabungan/` yang merupakan keluaran baru `peringkat_gabungan.py` (Tabel 6.26–6.28)
- `03_pelatihan/log/` — Salinan log sesi Colab (dari Drive), identik dengan aslinya

### Catatan peringkat gabungan

`peringkat_gabungan.py` menghitung r_M dari median MCC presisi penuh (Pers. 3.9 dan 3.33). Draf naskah per 22 Des 2026 menormalisasi median yang sudah dibulatkan 3 desimal, sehingga 11 nilai r_M dan 6 nilai S pada Tabel 6.26/6.28 berbeda 0,001–0,002 (peringkat, anggota 𝒦, r_T, Pareto, dan urutan pada w = 0,3/0,5/0,7 tidak berubah). Atas keputusan penulis, kode memakai presisi penuh dan naskah yang disesuaikan; daftar nilai lama → baru ada di docstring `cek_tabel_6_28.py`, yang kini memakai nilai akhir sebagai acuan (183/183 pemeriksaan cocok).

## 7. Peta salinan (asal → tujuan)

| Tujuan di repo | Asal | Status |
|---|---|---|
| `00_cek_model/checkmodel.py` | `checkmodel.py` | identik |
| `01_praproses/pengecekaninventaris.py` | `Dataset\UL-DD\Preprocessing\pengecekaninventaris.py` | diubah (lihat di atas) |
| `01_praproses/Labeling.py` | `Dataset\UL-DD\Preprocessing\Labeling.py` | diubah (lihat di atas) |
| `01_praproses/fold.py` | `Dataset\UL-DD\Preprocessing\fold.py` | diubah (lihat di atas) |
| `01_praproses/crop-wajah.py` | `Dataset\UL-DD\Preprocessing\crop-wajah.py` | diubah (lihat di atas) |
| `01_praproses/simulasiIluminasi.py` | `Dataset\UL-DD\Preprocessing\simulasiIluminasi.py` | diubah (lihat di atas) |
| `02_enhancement/CLAHE.py` | `Dataset\UL-DD\enhacement\CLAHE.py` | diubah (lihat di atas) |
| `02_enhancement/langkah6b_enhancement.py` | `Dataset\UL-DD\enhacement\langkah6b_enhancement.py` | diubah (lihat di atas) |
| `02_enhancement/langkah7_latensi_enhancement.py` | `Dataset\UL-DD\enhacement\langkah7_latensi_enhancement.py` | diubah (lihat di atas) |
| `03_pelatihan/kode/pelatihan_uldd.py` | `Dataset\UL-DD\Train_Model\colab\kode\pelatihan_uldd.py` | identik |
| `03_pelatihan/kode/uji_pelatihan_uldd.py` | `Dataset\UL-DD\Train_Model\colab\kode\uji_pelatihan_uldd.py` | identik |
| `03_pelatihan/kode/monitor.py` | `Dataset\UL-DD\Train_Model\colab\kode\monitor.py` | identik |
| `03_pelatihan/notebook/00_persiapan_dan_uji.ipynb` | `G:\My Drive\skripsi_uldd\notebook\00_persiapan_dan_uji.ipynb` | diubah (lihat di atas) |
| `03_pelatihan/notebook/latih_mobilenetv4_conv_s.ipynb` | `G:\My Drive\skripsi_uldd\notebook\latih_mobilenetv4_conv_s.ipynb` | diubah (lihat di atas) |
| `03_pelatihan/notebook/latih_fastvit_t8.ipynb` | `G:\My Drive\skripsi_uldd\notebook\latih_fastvit_t8.ipynb` | diubah (lihat di atas) |
| `03_pelatihan/notebook/latih_efficientvit_m0.ipynb` | `G:\My Drive\skripsi_uldd\notebook\latih_efficientvit_m0.ipynb` | diubah (lihat di atas) |
| `03_pelatihan/notebook/buat_notebook.py` | `Dataset\UL-DD\Train_Model\colab\notebook\buat_notebook.py` | identik |
| `03_pelatihan/notebook/buat_notebook_00.py` | `Dataset\UL-DD\Train_Model\colab\notebook\buat_notebook_00.py` | identik |
| `03_pelatihan/meta/checksum_sha256.txt` | `Dataset\UL-DD\Train_Model\colab\meta\checksum_sha256.txt` | identik |
| `03_pelatihan/meta/isi_arsip.json` | `Dataset\UL-DD\Train_Model\colab\meta\isi_arsip.json` | identik |
| `03_pelatihan/log/mobilenetv4_conv_s/log_sesi_20261011-104335.txt` | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\log_sesi_20261011-104335.txt` | identik |
| `03_pelatihan/log/mobilenetv4_conv_s/uji_singkat/log_sesi_20261011-101841.txt` | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\uji_singkat\log_sesi_20261011-101841.txt` | identik |
| `03_pelatihan/log/fastvit_t8/log_sesi_20261011-104322.txt` | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\log_sesi_20261011-104322.txt` | identik |
| `03_pelatihan/log/fastvit_t8/uji_singkat/log_sesi_20261011-101844.txt` | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\uji_singkat\log_sesi_20261011-101844.txt` | identik |
| `03_pelatihan/log/efficientvit_m0/log_sesi_20261011-134522.txt` | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\log_sesi_20261011-134522.txt` | identik |
| `03_pelatihan/log/efficientvit_m0/uji_singkat/log_sesi_20261011-102810.txt` | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\uji_singkat\log_sesi_20261011-102810.txt` | identik |
| `03_pelatihan/log/log_00_20261011-095613.txt` | `G:\My Drive\skripsi_uldd\hasil_uji\log_00_20261011-095613.txt` | identik |
| `04_analisis/langkah9/audit_hasil.py` | `Dataset\UL-DD\Train_Model\analisis\langkah9\audit_hasil.py` | diubah (lihat di atas) |
| `04_analisis/langkah9/confusion_matrix.py` | `Dataset\UL-DD\Train_Model\analisis\langkah9\confusion_matrix.py` | identik |
| `04_analisis/langkah9/uji_kecerahan.py` | `Dataset\UL-DD\Train_Model\analisis\langkah9\uji_kecerahan.py` | identik |
| `04_analisis/deskriptif/deskriptif.py` | `Dokumen\data_bab4\deskriptif.py` | identik |
| `04_analisis/kompleksitas_klasifikasi/latensi_klasifikasi.py` | `Dataset\UL-DD\Train_Model\analisis\kompleksitas_klasifikasi\latensi_klasifikasi.py` | diubah (lihat di atas) |
| `04_analisis/uji_statistik/statistik_art.R` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\statistik_art.R` | diubah (lihat di atas) |
| `04_analisis/uji_statistik/pasang_paket.R` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\pasang_paket.R` | identik |
| `04_analisis/uji_statistik/statistik_friedman.py` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\statistik_friedman.py` | diubah (lihat di atas) |
| `04_analisis/uji_statistik/CARA_PAKAI.md` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\CARA_PAKAI.md` | diubah (lihat di atas) |
| `05_uji_klip_video/analisis_video.py` | `Dataset\UL-DD\hasil_uji_video_13subjek\analisis_video.py` | diubah (lihat di atas) |
| `05_uji_klip_video/cek_regresi_fase4.py` | `Dataset\UL-DD\hasil_uji_video_13subjek\cek_regresi_fase4.py` | diubah (lihat di atas) |
| `05_uji_klip_video/inferensi_video.py` | `Dataset\UL-DD\hasil_uji_video_13subjek\inferensi_video.py` | diubah (lihat di atas) |
| `05_uji_klip_video/pilih_klip.py` | `Dataset\UL-DD\hasil_uji_video_13subjek\pilih_klip.py` | diubah (lihat di atas) |
| `05_uji_klip_video/praproses_video.py` | `Dataset\UL-DD\hasil_uji_video_13subjek\praproses_video.py` | diubah (lihat di atas) |
| `05_uji_klip_video/ringkasan_video.py` | `Dataset\UL-DD\hasil_uji_video_13subjek\ringkasan_video.py` | diubah (lihat di atas) |
| `05_uji_klip_video/video_tiga_panel.py` | `Dataset\UL-DD\hasil_uji_video_13subjek\video_tiga_panel.py` | identik |
| `05_uji_klip_video/visualisasi_analisis.py` | `Dataset\UL-DD\hasil_uji_video_13subjek\visualisasi_analisis.py` | identik |
| `05_uji_klip_video/visualisasi_video.py` | `Dataset\UL-DD\hasil_uji_video_13subjek\visualisasi_video.py` | identik |
| `05_uji_klip_video/DOKUMENTASI_RUN.md` | `Dataset\UL-DD\hasil_uji_video_13subjek\DOKUMENTASI_RUN.md` | diubah (lihat di atas) |
| `hasil/lampiran/A_mcc_per_subjek.csv` | `Dokumen\Lampiran\data\A_mcc_per_subjek.csv` | identik |
| `hasil/lampiran/B_ba_per_subjek.csv` | `Dokumen\Lampiran\data\B_ba_per_subjek.csv` | identik |
| `hasil/lampiran/B_prauc_per_subjek.csv` | `Dokumen\Lampiran\data\B_prauc_per_subjek.csv` | identik |
| `hasil/lampiran/C_mcc_per_fold.csv` | `Dokumen\Lampiran\data\C_mcc_per_fold.csv` | identik |
| `hasil/lampiran/D_kecerahan_sesi_label.csv` | `Dokumen\Lampiran\data\D_kecerahan_sesi_label.csv` | identik |
| `hasil/lampiran/E1_mcc_video_per_subjek.csv` | `Dokumen\Lampiran\data\E1_mcc_video_per_subjek.csv` | identik |
| `hasil/lampiran/G_log_epoch_gabungan.csv` | `Dokumen\Lampiran\data\G_log_epoch_gabungan.csv` | identik |
| `hasil/bab6/deskriptif/mcc_matriks_subjek.csv` | `Dokumen\data_bab4\mcc_matriks_subjek.csv` | identik |
| `hasil/bab6/deskriptif/metrik_per_subjek.csv` | `Dokumen\data_bab4\metrik_per_subjek.csv` | identik |
| `hasil/bab6/deskriptif/ringkasan_deskriptif.csv` | `Dokumen\data_bab4\ringkasan_deskriptif.csv` | identik |
| `hasil/bab6/enhancement/laporan_clahe.txt` | `Dataset\UL-DD\enhacement\hasil\laporan_clahe.txt` | identik |
| `hasil/bab6/enhancement/laporan_zerodce.txt` | `Dataset\UL-DD\enhacement\hasil\laporan_zerodce.txt` | identik |
| `hasil/bab6/enhancement/laporan_sci.txt` | `Dataset\UL-DD\enhacement\hasil\laporan_sci.txt` | identik |
| `hasil/bab6/enhancement/laporan_ruas.txt` | `Dataset\UL-DD\enhacement\hasil\laporan_ruas.txt` | identik |
| `hasil/bab6/enhancement/latensi/kompleksitas_enhancement.csv` | `Dataset\UL-DD\enhacement\hasil_latensi_enhancement\kompleksitas_enhancement.csv` | identik |
| `hasil/bab6/enhancement/latensi/ringkasan_latensi.csv` | `Dataset\UL-DD\enhacement\hasil_latensi_enhancement\ringkasan_latensi.csv` | identik |
| `hasil/bab6/enhancement/latensi/latensi_mentah.csv` | `Dataset\UL-DD\enhacement\hasil_latensi_enhancement\latensi_mentah.csv` | identik |
| `hasil/bab6/enhancement/latensi/lingkungan.json` | `Dataset\UL-DD\enhacement\hasil_latensi_enhancement\lingkungan.json` | identik |
| `hasil/bab6/kompleksitas_klasifikasi/kompleksitas_klasifikasi.csv` | `Dataset\UL-DD\Train_Model\analisis\kompleksitas_klasifikasi\kompleksitas_klasifikasi.csv` | identik |
| `hasil/bab6/kompleksitas_klasifikasi/kompleksitas_konfigurasi.csv` | `Dataset\UL-DD\Train_Model\analisis\kompleksitas_klasifikasi\kompleksitas_konfigurasi.csv` | identik |
| `hasil/bab6/kompleksitas_klasifikasi/ringkasan_latensi_klasifikasi.csv` | `Dataset\UL-DD\Train_Model\analisis\kompleksitas_klasifikasi\ringkasan_latensi_klasifikasi.csv` | identik |
| `hasil/bab6/kompleksitas_klasifikasi/latensi_mentah_klasifikasi.csv` | `Dataset\UL-DD\Train_Model\analisis\kompleksitas_klasifikasi\latensi_mentah_klasifikasi.csv` | identik |
| `hasil/bab6/kompleksitas_klasifikasi/lingkungan_klasifikasi.json` | `Dataset\UL-DD\Train_Model\analisis\kompleksitas_klasifikasi\lingkungan_klasifikasi.json` | identik |
| `hasil/bab6/kompleksitas_klasifikasi/konsol_latensi_klasifikasi.txt` | `Dataset\UL-DD\Train_Model\analisis\kompleksitas_klasifikasi\konsol_latensi_klasifikasi.txt` | identik |
| `hasil/bab6/uji_statistik/friedman_ringkasan.json` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\friedman_ringkasan.json` | identik |
| `hasil/bab6/uji_statistik/gambar_diagram_kotak_mcc.png` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\gambar_diagram_kotak_mcc.png` | identik |
| `hasil/bab6/uji_statistik/gambar_pareto_mcc_latensi.png` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\gambar_pareto_mcc_latensi.png` | identik |
| `hasil/bab6/uji_statistik/lingkungan_python.json` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\lingkungan_python.json` | identik |
| `hasil/bab6/uji_statistik/lingkungan_r.txt` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\lingkungan_r.txt` | identik |
| `hasil/bab6/uji_statistik/mcc_panjang.csv` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\mcc_panjang.csv` | identik |
| `hasil/bab6/uji_statistik/pemeriksaan_penyelarasan_art.txt` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\pemeriksaan_penyelarasan_art.txt` | identik |
| `hasil/bab6/uji_statistik/ringkasan_art.txt` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\ringkasan_art.txt` | identik |
| `hasil/bab6/uji_statistik/ringkasan_friedman_wilcoxon.txt` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\ringkasan_friedman_wilcoxon.txt` | identik |
| `hasil/bab6/uji_statistik/tabel_3_18_art_anova.csv` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\tabel_3_18_art_anova.csv` | identik |
| `hasil/bab6/uji_statistik/tabel_3_19_artc_kondisi.csv` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\tabel_3_19_artc_kondisi.csv` | identik |
| `hasil/bab6/uji_statistik/tabel_3_20_artc_arsitektur.csv` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\tabel_3_20_artc_arsitektur.csv` | identik |
| `hasil/bab6/uji_statistik/tabel_3_21_rerata_peringkat_friedman.csv` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\tabel_3_21_rerata_peringkat_friedman.csv` | identik |
| `hasil/bab6/uji_statistik/tabel_3_22_wilcoxon_jstar.csv` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\tabel_3_22_wilcoxon_jstar.csv` | identik |
| `hasil/bab6/uji_statistik/tabel_3_23_peringkat_gabungan.csv` | `Dataset\UL-DD\Train_Model\analisis\uji_statistik\keluaran\tabel_3_23_peringkat_gabungan.csv` | identik |
| `hasil/bab6/langkah9/audit_laporan.txt` | `Dataset\UL-DD\Train_Model\analisis\langkah9\audit_laporan.txt` | identik |
| `hasil/bab6/langkah9/audit_konsol.txt` | `Dataset\UL-DD\Train_Model\analisis\langkah9\audit_konsol.txt` | identik |
| `hasil/bab6/langkah9/audit_status.json` | `Dataset\UL-DD\Train_Model\analisis\langkah9\audit_status.json` | identik |
| `hasil/bab6/langkah9/audit_kolaps_subjek.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\audit_kolaps_subjek.csv` | identik |
| `hasil/bab6/langkah9/confusion_matrix_gabungan.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\confusion_matrix_gabungan.csv` | identik |
| `hasil/bab6/langkah9/confusion_matrix_per_subjek.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\confusion_matrix_per_subjek.csv` | identik |
| `hasil/bab6/langkah9/ringkasan_pelatihan.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\ringkasan_pelatihan.csv` | identik |
| `hasil/bab6/langkah9/ringkasan_pelatihan_agregat.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\ringkasan_pelatihan_agregat.csv` | identik |
| `hasil/bab6/langkah9/uji_kecerahan_ringkasan.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\uji_kecerahan_ringkasan.csv` | identik |
| `hasil/bab6/langkah9/uji_kecerahan_rinci.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\uji_kecerahan_rinci.csv` | identik |
| `hasil/bab6/langkah9/uji_kecerahan_konsol.txt` | `Dataset\UL-DD\Train_Model\analisis\langkah9\uji_kecerahan_konsol.txt` | identik |
| `hasil/bab6/langkah9/baseline_kecerahan_mcc_per_subjek.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\baseline_kecerahan_mcc_per_subjek.csv` | identik |
| `hasil/bab6/langkah9/cnn_mcc_per_subjek.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\cnn_mcc_per_subjek.csv` | identik |
| `hasil/bab6/langkah9/dalam_sesi_auc.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\dalam_sesi_auc.csv` | identik |
| `hasil/bab6/langkah9/dalam_sesi_auc_ringkasan.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\dalam_sesi_auc_ringkasan.csv` | identik |
| `hasil/bab6/langkah9/korelasi_prob_kecerahan.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\korelasi_prob_kecerahan.csv` | identik |
| `hasil/bab6/langkah9/korelasi_prob_kecerahan_ringkasan.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\korelasi_prob_kecerahan_ringkasan.csv` | identik |
| `hasil/bab6/langkah9/tumpang_tindih_sesi_label.csv` | `Dataset\UL-DD\Train_Model\analisis\langkah9\tumpang_tindih_sesi_label.csv` | identik |
| `hasil/bab6/uji_klip_video/analisis/ci_bootstrap_mcc.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\analisis\ci_bootstrap_mcc.csv` | identik |
| `hasil/bab6/uji_klip_video/analisis/konsistensi_cv.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\analisis\konsistensi_cv.csv` | identik |
| `hasil/bab6/uji_klip_video/analisis/metrik_frame_jalur.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\analisis\metrik_frame_jalur.csv` | identik |
| `hasil/bab6/uji_klip_video/analisis/metrik_frame_subjek.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\analisis\metrik_frame_subjek.csv` | identik |
| `hasil/bab6/uji_klip_video/analisis/ringkasan_analisis.txt` | `Dataset\UL-DD\hasil_uji_video_13subjek\analisis\ringkasan_analisis.txt` | identik |
| `hasil/bab6/uji_klip_video/analisis/ringkasan_klip.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\analisis\ringkasan_klip.csv` | identik |
| `hasil/bab6/uji_klip_video/analisis/spearman_cv_video.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\analisis\spearman_cv_video.csv` | identik |
| `hasil/bab6/uji_klip_video/analisis/stabilitas_temporal.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\analisis\stabilitas_temporal.csv` | identik |
| `hasil/bab6/uji_klip_video/analisis/uji_berpasangan_video.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\analisis\uji_berpasangan_video.csv` | identik |
| `hasil/bab6/uji_klip_video/klip_uji.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\klip_uji.csv` | identik |
| `hasil/bab6/uji_klip_video/kelayakan_subjek.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\kelayakan_subjek.csv` | identik |
| `hasil/bab6/uji_klip_video/ringkasan_klip.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\ringkasan_klip.csv` | identik |
| `hasil/bab6/uji_klip_video/prediksi_per_frame.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\prediksi_per_frame.csv` | identik |
| `hasil/bab6/uji_klip_video/validasi_praproses.txt` | `Dataset\UL-DD\hasil_uji_video_13subjek\validasi_praproses.txt` | identik |
| `hasil/bab6/uji_klip_video/validasi_praproses_rinci.csv` | `Dataset\UL-DD\hasil_uji_video_13subjek\validasi_praproses_rinci.csv` | identik |
| `hasil/bab6/uji_klip_video/log_uji_video.txt` | `Dataset\UL-DD\hasil_uji_video_13subjek\log_uji_video.txt` | identik |
| `hasil/bab6/uji_klip_video/validasi_tiga_panel.txt` | `Dataset\UL-DD\hasil_uji_video_13subjek\video_tiga_panel\validasi_tiga_panel.txt` | identik |
