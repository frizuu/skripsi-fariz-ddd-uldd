# DAFTAR_FILE_DRIVE.md — berkas besar yang diunggah terpisah ke Google Drive

Berkas di bawah tidak dimasukkan ke repo GitHub (ukuran besar, bobot model, atau turunan dataset). Daftar ini disusun dari folder Google Drive proyek (`G:\My Drive\skripsi_uldd`) dan folder lokal pada 22 Des 2026. Tautan folder publik: **[TAUTAN GOOGLE DRIVE — diisi kemudian]**.

Usulan susunan folder unggahan:

```
skripsi-ddd-lowlight-uldd_berkas-besar/
  1_bobot_model/          90 x terbaik.pt  (struktur <arsitektur>/<kondisi>/fold<k>/terbaik.pt dipertahankan)
  2_hasil_pelatihan/      hasil per proses (CSV/JSON) — disarankan satu berkas .zip
  3_prediksi_analisis/    prediksi_gabungan.csv.gz dan berkas analisis besar
  4_notebook_asli/        notebook Colab lengkap dengan output (opsional)
  (arsip .tar TIDAK diunggah publik — lihat bagian 5)
```

Setelah diunggah, gunakan `ULDD_DRIVE` untuk menunjuk folder yang berisi `hasil/<arsitektur>/<kondisi>/fold<k>/terbaik.pt`.

## 1. Bobot model hasil pelatihan — 90 berkas, 976,9 MB

Checkpoint epoch terbaik (MCC validasi) setiap proses. Dipakai oleh `latensi_klasifikasi.py` (fold 0), `inferensi_video.py` (K01 dan K07), dan `audit_hasil.py`.

| Kode | Arsitektur | Kondisi | Fold | Path asli | Ukuran |
|---|---|---|---|---|---|
| K01 | mobilenetv4_conv_s | ir | 0 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\ir\fold0\terbaik.pt` | 10,2 MB |
| K01 | mobilenetv4_conv_s | ir | 1 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\ir\fold1\terbaik.pt` | 10,2 MB |
| K01 | mobilenetv4_conv_s | ir | 2 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\ir\fold2\terbaik.pt` | 10,2 MB |
| K01 | mobilenetv4_conv_s | ir | 3 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\ir\fold3\terbaik.pt` | 10,2 MB |
| K01 | mobilenetv4_conv_s | ir | 4 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\ir\fold4\terbaik.pt` | 10,2 MB |
| K02 | fastvit_t8 | ir | 0 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\ir\fold0\terbaik.pt` | 13,3 MB |
| K02 | fastvit_t8 | ir | 1 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\ir\fold1\terbaik.pt` | 13,3 MB |
| K02 | fastvit_t8 | ir | 2 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\ir\fold2\terbaik.pt` | 13,3 MB |
| K02 | fastvit_t8 | ir | 3 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\ir\fold3\terbaik.pt` | 13,3 MB |
| K02 | fastvit_t8 | ir | 4 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\ir\fold4\terbaik.pt` | 13,3 MB |
| K03 | efficientvit_m0 | ir | 0 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\ir\fold0\terbaik.pt` | 9,0 MB |
| K03 | efficientvit_m0 | ir | 1 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\ir\fold1\terbaik.pt` | 9,0 MB |
| K03 | efficientvit_m0 | ir | 2 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\ir\fold2\terbaik.pt` | 9,0 MB |
| K03 | efficientvit_m0 | ir | 3 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\ir\fold3\terbaik.pt` | 9,0 MB |
| K03 | efficientvit_m0 | ir | 4 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\ir\fold4\terbaik.pt` | 9,0 MB |
| K04 | mobilenetv4_conv_s | rgb_degradasi | 0 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_degradasi\fold0\terbaik.pt` | 10,2 MB |
| K04 | mobilenetv4_conv_s | rgb_degradasi | 1 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_degradasi\fold1\terbaik.pt` | 10,2 MB |
| K04 | mobilenetv4_conv_s | rgb_degradasi | 2 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_degradasi\fold2\terbaik.pt` | 10,2 MB |
| K04 | mobilenetv4_conv_s | rgb_degradasi | 3 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_degradasi\fold3\terbaik.pt` | 10,2 MB |
| K04 | mobilenetv4_conv_s | rgb_degradasi | 4 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_degradasi\fold4\terbaik.pt` | 10,2 MB |
| K05 | fastvit_t8 | rgb_degradasi | 0 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_degradasi\fold0\terbaik.pt` | 13,3 MB |
| K05 | fastvit_t8 | rgb_degradasi | 1 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_degradasi\fold1\terbaik.pt` | 13,3 MB |
| K05 | fastvit_t8 | rgb_degradasi | 2 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_degradasi\fold2\terbaik.pt` | 13,3 MB |
| K05 | fastvit_t8 | rgb_degradasi | 3 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_degradasi\fold3\terbaik.pt` | 13,3 MB |
| K05 | fastvit_t8 | rgb_degradasi | 4 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_degradasi\fold4\terbaik.pt` | 13,3 MB |
| K06 | efficientvit_m0 | rgb_degradasi | 0 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_degradasi\fold0\terbaik.pt` | 9,0 MB |
| K06 | efficientvit_m0 | rgb_degradasi | 1 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_degradasi\fold1\terbaik.pt` | 9,0 MB |
| K06 | efficientvit_m0 | rgb_degradasi | 2 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_degradasi\fold2\terbaik.pt` | 9,0 MB |
| K06 | efficientvit_m0 | rgb_degradasi | 3 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_degradasi\fold3\terbaik.pt` | 9,0 MB |
| K06 | efficientvit_m0 | rgb_degradasi | 4 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_degradasi\fold4\terbaik.pt` | 9,0 MB |
| K07 | mobilenetv4_conv_s | rgb_clahe | 0 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_clahe\fold0\terbaik.pt` | 10,2 MB |
| K07 | mobilenetv4_conv_s | rgb_clahe | 1 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_clahe\fold1\terbaik.pt` | 10,2 MB |
| K07 | mobilenetv4_conv_s | rgb_clahe | 2 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_clahe\fold2\terbaik.pt` | 10,2 MB |
| K07 | mobilenetv4_conv_s | rgb_clahe | 3 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_clahe\fold3\terbaik.pt` | 10,2 MB |
| K07 | mobilenetv4_conv_s | rgb_clahe | 4 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_clahe\fold4\terbaik.pt` | 10,2 MB |
| K08 | fastvit_t8 | rgb_clahe | 0 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_clahe\fold0\terbaik.pt` | 13,3 MB |
| K08 | fastvit_t8 | rgb_clahe | 1 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_clahe\fold1\terbaik.pt` | 13,3 MB |
| K08 | fastvit_t8 | rgb_clahe | 2 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_clahe\fold2\terbaik.pt` | 13,3 MB |
| K08 | fastvit_t8 | rgb_clahe | 3 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_clahe\fold3\terbaik.pt` | 13,3 MB |
| K08 | fastvit_t8 | rgb_clahe | 4 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_clahe\fold4\terbaik.pt` | 13,3 MB |
| K09 | efficientvit_m0 | rgb_clahe | 0 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_clahe\fold0\terbaik.pt` | 9,0 MB |
| K09 | efficientvit_m0 | rgb_clahe | 1 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_clahe\fold1\terbaik.pt` | 9,0 MB |
| K09 | efficientvit_m0 | rgb_clahe | 2 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_clahe\fold2\terbaik.pt` | 9,0 MB |
| K09 | efficientvit_m0 | rgb_clahe | 3 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_clahe\fold3\terbaik.pt` | 9,0 MB |
| K09 | efficientvit_m0 | rgb_clahe | 4 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_clahe\fold4\terbaik.pt` | 9,0 MB |
| K10 | mobilenetv4_conv_s | rgb_zerodce | 0 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_zerodce\fold0\terbaik.pt` | 10,2 MB |
| K10 | mobilenetv4_conv_s | rgb_zerodce | 1 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_zerodce\fold1\terbaik.pt` | 10,2 MB |
| K10 | mobilenetv4_conv_s | rgb_zerodce | 2 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_zerodce\fold2\terbaik.pt` | 10,2 MB |
| K10 | mobilenetv4_conv_s | rgb_zerodce | 3 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_zerodce\fold3\terbaik.pt` | 10,2 MB |
| K10 | mobilenetv4_conv_s | rgb_zerodce | 4 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_zerodce\fold4\terbaik.pt` | 10,2 MB |
| K11 | fastvit_t8 | rgb_zerodce | 0 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_zerodce\fold0\terbaik.pt` | 13,3 MB |
| K11 | fastvit_t8 | rgb_zerodce | 1 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_zerodce\fold1\terbaik.pt` | 13,3 MB |
| K11 | fastvit_t8 | rgb_zerodce | 2 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_zerodce\fold2\terbaik.pt` | 13,3 MB |
| K11 | fastvit_t8 | rgb_zerodce | 3 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_zerodce\fold3\terbaik.pt` | 13,3 MB |
| K11 | fastvit_t8 | rgb_zerodce | 4 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_zerodce\fold4\terbaik.pt` | 13,3 MB |
| K12 | efficientvit_m0 | rgb_zerodce | 0 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_zerodce\fold0\terbaik.pt` | 9,0 MB |
| K12 | efficientvit_m0 | rgb_zerodce | 1 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_zerodce\fold1\terbaik.pt` | 9,0 MB |
| K12 | efficientvit_m0 | rgb_zerodce | 2 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_zerodce\fold2\terbaik.pt` | 9,0 MB |
| K12 | efficientvit_m0 | rgb_zerodce | 3 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_zerodce\fold3\terbaik.pt` | 9,0 MB |
| K12 | efficientvit_m0 | rgb_zerodce | 4 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_zerodce\fold4\terbaik.pt` | 9,0 MB |
| K13 | mobilenetv4_conv_s | rgb_sci | 0 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_sci\fold0\terbaik.pt` | 10,2 MB |
| K13 | mobilenetv4_conv_s | rgb_sci | 1 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_sci\fold1\terbaik.pt` | 10,2 MB |
| K13 | mobilenetv4_conv_s | rgb_sci | 2 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_sci\fold2\terbaik.pt` | 10,2 MB |
| K13 | mobilenetv4_conv_s | rgb_sci | 3 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_sci\fold3\terbaik.pt` | 10,2 MB |
| K13 | mobilenetv4_conv_s | rgb_sci | 4 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_sci\fold4\terbaik.pt` | 10,2 MB |
| K14 | fastvit_t8 | rgb_sci | 0 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_sci\fold0\terbaik.pt` | 13,3 MB |
| K14 | fastvit_t8 | rgb_sci | 1 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_sci\fold1\terbaik.pt` | 13,3 MB |
| K14 | fastvit_t8 | rgb_sci | 2 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_sci\fold2\terbaik.pt` | 13,3 MB |
| K14 | fastvit_t8 | rgb_sci | 3 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_sci\fold3\terbaik.pt` | 13,3 MB |
| K14 | fastvit_t8 | rgb_sci | 4 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_sci\fold4\terbaik.pt` | 13,3 MB |
| K15 | efficientvit_m0 | rgb_sci | 0 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_sci\fold0\terbaik.pt` | 9,0 MB |
| K15 | efficientvit_m0 | rgb_sci | 1 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_sci\fold1\terbaik.pt` | 9,0 MB |
| K15 | efficientvit_m0 | rgb_sci | 2 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_sci\fold2\terbaik.pt` | 9,0 MB |
| K15 | efficientvit_m0 | rgb_sci | 3 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_sci\fold3\terbaik.pt` | 9,0 MB |
| K15 | efficientvit_m0 | rgb_sci | 4 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_sci\fold4\terbaik.pt` | 9,0 MB |
| K16 | mobilenetv4_conv_s | rgb_ruas | 0 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_ruas\fold0\terbaik.pt` | 10,2 MB |
| K16 | mobilenetv4_conv_s | rgb_ruas | 1 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_ruas\fold1\terbaik.pt` | 10,2 MB |
| K16 | mobilenetv4_conv_s | rgb_ruas | 2 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_ruas\fold2\terbaik.pt` | 10,2 MB |
| K16 | mobilenetv4_conv_s | rgb_ruas | 3 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_ruas\fold3\terbaik.pt` | 10,2 MB |
| K16 | mobilenetv4_conv_s | rgb_ruas | 4 | `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\rgb_ruas\fold4\terbaik.pt` | 10,2 MB |
| K17 | fastvit_t8 | rgb_ruas | 0 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_ruas\fold0\terbaik.pt` | 13,3 MB |
| K17 | fastvit_t8 | rgb_ruas | 1 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_ruas\fold1\terbaik.pt` | 13,3 MB |
| K17 | fastvit_t8 | rgb_ruas | 2 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_ruas\fold2\terbaik.pt` | 13,3 MB |
| K17 | fastvit_t8 | rgb_ruas | 3 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_ruas\fold3\terbaik.pt` | 13,3 MB |
| K17 | fastvit_t8 | rgb_ruas | 4 | `G:\My Drive\skripsi_uldd\hasil\fastvit_t8\rgb_ruas\fold4\terbaik.pt` | 13,3 MB |
| K18 | efficientvit_m0 | rgb_ruas | 0 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_ruas\fold0\terbaik.pt` | 9,0 MB |
| K18 | efficientvit_m0 | rgb_ruas | 1 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_ruas\fold1\terbaik.pt` | 9,0 MB |
| K18 | efficientvit_m0 | rgb_ruas | 2 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_ruas\fold2\terbaik.pt` | 9,0 MB |
| K18 | efficientvit_m0 | rgb_ruas | 3 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_ruas\fold3\terbaik.pt` | 9,0 MB |
| K18 | efficientvit_m0 | rgb_ruas | 4 | `G:\My Drive\skripsi_uldd\hasil\efficientvit_m0\rgb_ruas\fold4\terbaik.pt` | 9,0 MB |

Ringkasan: efficientvit_m0 30 berkas 270,7 MB; fastvit_t8 30 berkas 400,3 MB; mobilenetv4_conv_s 30 berkas 305,9 MB.

## 2. Hasil per proses pelatihan — 645 berkas, 76,8 MB

Folder `G:\My Drive\skripsi_uldd\hasil\` tanpa `*.pt`. Salinan lokalnya (dipakai `audit_hasil.py`) ada di `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\Train_Model\hasil_colab\` (76,8 MB). Disarankan diunggah sebagai satu `.zip`.

| Jenis berkas (per proses kecuali disebut lain) | Jumlah | Total ukuran |
|---|---|---|
| `prediksi_uji.csv` | 90 | 37,7 MB |
| `prediksi_validasi.csv` | 90 | 36,4 MB |
| `monitor.csv` | 90 | 2,0 MB |
| log_sesi_*.txt (log sesi Colab; juga sudah ada di repo: 03_pelatihan/log/) | 6 | 0,2 MB |
| `log_epoch.csv` | 90 | 0,2 MB |
| `selesai.json` | 90 | 0,1 MB |
| `lingkungan.json` | 90 | 0,1 MB |
| `metrik_uji.json` | 90 | 0,1 MB |
| `monitor_20261011-102030-f3ed04.csv` | 1 | 0,0 MB |
| `monitor_20261011-102930-8f6d10.csv` | 1 | 0,0 MB |
| `monitor_20261011-102033-62783b.csv` | 1 | 0,0 MB |
| `status_proses.csv` | 3 | 0,0 MB |
| `uji_singkat_*.json` | 3 | 0,0 MB |

## 3. Prediksi dan berkas analisis besar (lokal)

| Berkas | Path asli | Ukuran | Keterangan |
|---|---|---|---|
| `prediksi_gabungan.csv.gz` | `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\Train_Model\analisis\langkah9\prediksi_gabungan.csv.gz` | 7,6 MB | Prediksi out-of-fold 18 × 34.614 = 623.052 baris (keluaran `audit_hasil.py`); masukan `deskriptif.py`, `confusion_matrix.py`, `uji_kecerahan.py` |
| `baseline_kecerahan_prediksi.csv` | `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\Train_Model\analisis\langkah9\baseline_kecerahan_prediksi.csv` | 21,7 MB | Prediksi model kecerahan saja (`uji_kecerahan.py`) |
| `fitur_kecerahan.csv` | `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\Train_Model\analisis\langkah9\fitur_kecerahan.csv` | 16,9 MB | Fitur kecerahan per potongan wajah (`uji_kecerahan.py`) |
| `folds.csv` | `G:\My Drive\skripsi_uldd\meta\folds.csv` | 0,0 MB | Pembagian subjek per fold |
| `isi_arsip.json` | `G:\My Drive\skripsi_uldd\meta\isi_arsip.json` | 0,0 MB | Isi arsip versi Colab |
| `manifest_wajah.csv` | `G:\My Drive\skripsi_uldd\meta\manifest_wajah.csv` | 12,2 MB | Manifest 34.614 sampel (kotak wajah, label) — turunan label UL-DD |
| `requirements.txt` | `G:\My Drive\skripsi_uldd\meta\requirements.txt` | 0,0 MB | pip freeze lokal (UTF-16) |
| `uji_kode_lulus.json` | `G:\My Drive\skripsi_uldd\meta\uji_kode_lulus.json` | 0,0 MB | Penanda lulus 12 tes |

## 4. Notebook asli dan keluaran uji kode (opsional) — 89 berkas, 4,9 MB

Notebook di repo sudah dibersihkan dari gambar, widget, dan identitas akun (lihat PERUBAHAN.md bagian 4). Versi asli berikut masih memuat **nama tampilan dan ID akun Google** pada metadata sel; hapus dulu bila akan dibagikan.

| Berkas | Path asli | Ukuran |
|---|---|---|
| `log_00_20261011-095613.txt` | `G:\My Drive\skripsi_uldd\hasil_uji\log_00_20261011-095613.txt` | 0,0 MB |
| `latih_fastvit_t8.ipynb` | `G:\My Drive\skripsi_uldd\notebook\latih_fastvit_t8.ipynb` | 0,1 MB |
| `latih_efficientvit_m0.ipynb` | `G:\My Drive\skripsi_uldd\notebook\latih_efficientvit_m0.ipynb` | 0,1 MB |
| `latih_mobilenetv4_conv_s.ipynb` | `G:\My Drive\skripsi_uldd\notebook\latih_mobilenetv4_conv_s.ipynb` | 0,1 MB |
| `augmentasi_ir.png` | `G:\My Drive\skripsi_uldd\hasil_uji\augmentasi_ir.png` | 0,5 MB |
| `augmentasi_rgb_clahe.png` | `G:\My Drive\skripsi_uldd\hasil_uji\augmentasi_rgb_clahe.png` | 1,3 MB |
| `00_persiapan_dan_uji.ipynb` | `G:\My Drive\skripsi_uldd\notebook\00_persiapan_dan_uji.ipynb` | 2,5 MB |
| `hasil_uji\tes\*` (82 berkas CSV/JSON keluaran 12 tes) | `G:\My Drive\skripsi_uldd\hasil_uji\tes\` | 0,2 MB |

## 5. Arsip data latih `.tar` — 7 berkas, 22.306,5 MB

> **Jangan dibagikan secara publik.** Arsip berisi potongan wajah subjek UL-DD (turunan dataset). Membagikannya sama dengan mendistribusikan ulang dataset, yang hanya dapat diakses atas permintaan kepada pengembangnya. Simpan secara privat atau berikan hanya kepada penguji/pembimbing atas permintaan dan sesuai ketentuan UL-DD. Arsip dapat dibuat ulang dari dataset dengan langkah 1–6b; checksum di bawah memungkinkan verifikasi.

| Berkas | Path asli (Drive) | Ukuran | SHA-256 (`checksum_sha256.txt`) |
|---|---|---|---|
| `checksum_sha256.txt` | `G:\My Drive\skripsi_uldd\data\checksum_sha256.txt` | 0,0 MB | `–` |
| `ir.tar` | `G:\My Drive\skripsi_uldd\data\ir.tar` | 874,8 MB | `8bae5565cbb2baba8b5cd99db0e5c78d31891da35ddfc92f72d21fa1a4d5c915` |
| `rgb_bersih.tar` | `G:\My Drive\skripsi_uldd\data\rgb_bersih.tar` | 2.425,9 MB | `–` |
| `rgb_clahe.tar` | `G:\My Drive\skripsi_uldd\data\rgb_clahe.tar` | 3.334,9 MB | `e4e3df636b48e55923baaf2d65bd436a0320997fae09a20832439ec3fe6877fe` |
| `rgb_degradasi.tar` | `G:\My Drive\skripsi_uldd\data\rgb_degradasi.tar` | 2.901,8 MB | `23cafa5705d39c395c41304dfec256bdbc3cd595de3153773738fc9fa1898c5d` |
| `rgb_ruas.tar` | `G:\My Drive\skripsi_uldd\data\rgb_ruas.tar` | 4.135,4 MB | `7bf6b5449f600221684138f0c611c6960292511a5513dc80bae55bcab197e4b4` |
| `rgb_sci.tar` | `G:\My Drive\skripsi_uldd\data\rgb_sci.tar` | 4.266,9 MB | `61c1322fd47eab4b7ce11e1ead3f36dae7dcce6762c412ea8ae7c2e95f08ccb1` |
| `rgb_zerodce.tar` | `G:\My Drive\skripsi_uldd\data\rgb_zerodce.tar` | 4.366,8 MB | `4798c3f915aeeba66d41f828ae0dec66d62164586ad0c08a4cb5a697afaae039` |

Salinan arsip di komputer lokal ada di `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\dataset_siap_latih\crop\*.tar`. `rgb_bersih.tar` (RGB sebelum degradasi) tidak dipakai oleh 18 konfigurasi dan tidak tercantum di checksum pelatihan.

## 6. Tidak diunggah

- Video dan potongan wajah hasil uji klip video (`D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\hasil_uji_video_13subjek\video\`, `video_tiga_panel\`, `gambar\`; total ±995 MB): berisi wajah subjek UL-DD.
- Dataset UL-DD asli (`Video_Data`, `CSV_Files`, `Extracted_Features`) dan seluruh `dataset_siap_latih\`.
- Pratinjau enhancement (`enhacement\hasil_latensi_enhancement\pratinjau_*.png`) dan pratinjau deteksi wajah: berisi wajah subjek.
