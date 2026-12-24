# DAFTAR_FILE_DRIVE.md — berkas besar yang diunggah terpisah ke Google Drive

Berkas di bawah tidak dimasukkan ke repo GitHub karena ukurannya besar. Tautan folder publik: <https://drive.google.com/drive/folders/1_t6rL4IgSmXIBIpzVbcyfMLOjT5g4Ot_?usp=sharing>. Daftar diperbarui pada 24 Des 2026.

Semua berkas diunggah apa adanya, tanpa `.zip`, `.gz`, atau arsip lain, sehingga dapat dibuka atau diunduh satu per satu dari Google Drive.

## Susunan folder

```
Skripsi-ddd-lowlight-uldd_berkas-besar/
  hasil/                              bobot dan hasil 90 proses pelatihan (bagian 1)
    <arsitektur>/                     mobilenetv4_conv_s | fastvit_t8 | efficientvit_m0
      <kondisi>/                      ir | rgb_degradasi | rgb_clahe | rgb_zerodce | rgb_sci | rgb_ruas
        fold<k>/                      k = 0..4
          terbaik.pt                  bobot model
          prediksi_uji.csv            prediksi pada subjek uji
          prediksi_validasi.csv       prediksi pada subjek validasi
          metrik_uji.json             metrik pada subjek uji
          log_epoch.csv               loss dan metrik per epoch
          monitor.csv                 pemakaian GPU, CPU, dan RAM selama pelatihan
          selesai.json                ringkasan proses yang selesai
          lingkungan.json             versi pustaka dan perangkat
      uji_singkat/                    uji singkat sebelum pelatihan penuh
      status_proses.csv
      log_sesi_*.txt
  analisis/                           prediksi gabungan dan data analisis kecerahan (bagian 2)
  meta/                               pembagian fold dan catatan lingkungan (bagian 3)
  uji_kode/                           keluaran 12 tes kode pelatihan, opsional (bagian 4)
```

| Folder | Isi | Jumlah berkas | Ukuran |
|---|---|---|---|
| `hasil/` | Bobot model dan hasil per proses pelatihan | 735 | 1.053,7 MB |
| `analisis/` | Prediksi gabungan dan data analisis kecerahan | 3 | 80,2 MB |
| `meta/` | Pembagian fold dan catatan lingkungan | 3 | < 0,1 MB |
| `uji_kode/` | Keluaran tes kode pelatihan (opsional) | 82 | 0,2 MB |

**Yang perlu dibuka sesuai kebutuhan:**

- Melihat angka hasil: `metrik_uji.json` dan `prediksi_uji.csv` di `hasil/`. Bobot tidak perlu diunduh.
- Menjalankan model: `terbaik.pt` di `hasil/`. Berkas ini adalah checkpoint PyTorch dan tidak memiliki pratinjau di Google Drive.
- Mengulang analisis: `analisis/prediksi_gabungan.csv` (lihat catatan di bagian 2).

**Pemakaian dengan kode repo:** arahkan variabel lingkungan `ULDD_DRIVE` ke folder `Skripsi-ddd-lowlight-uldd_berkas-besar`. Skrip mencari bobot di `<ULDD_DRIVE>/hasil/<arsitektur>/<kondisi>/fold<k>/terbaik.pt`, jadi nama folder `hasil` dan susunan di dalamnya tidak boleh diubah.

## 1. `hasil/` — bobot dan hasil 90 proses pelatihan (735 berkas, 1.053,7 MB)

Bobot (976,9 MB, 90 berkas) dan hasil per proses (76,8 MB, 645 berkas) berada di folder yang sama karena berasal dari proses pelatihan yang sama. `terbaik.pt` adalah checkpoint epoch dengan MCC validasi terbaik; dipakai oleh `latensi_klasifikasi.py` (fold 0) dan `inferensi_video.py` (K01 dan K07). Hasil per proses dipakai oleh `audit_hasil.py`.

Setiap folder konfigurasi berisi `fold0/` sampai `fold4/`, masing-masing dengan 8 berkas pada susunan di atas.

| Kode | Arsitektur | Kondisi | Folder | Bobot (per fold) | Hasil (5 fold) | Total |
|---|---|---|---|---|---|---|
| K01 | mobilenetv4_conv_s | ir | `hasil/mobilenetv4_conv_s/ir/` | 5 × 10,2 MB | 4,1 MB | 55,0 MB |
| K02 | fastvit_t8 | ir | `hasil/fastvit_t8/ir/` | 5 × 13,3 MB | 3,6 MB | 70,3 MB |
| K03 | efficientvit_m0 | ir | `hasil/efficientvit_m0/ir/` | 5 × 9,0 MB | 3,9 MB | 49,0 MB |
| K04 | mobilenetv4_conv_s | rgb_degradasi | `hasil/mobilenetv4_conv_s/rgb_degradasi/` | 5 × 10,2 MB | 4,8 MB | 55,8 MB |
| K05 | fastvit_t8 | rgb_degradasi | `hasil/fastvit_t8/rgb_degradasi/` | 5 × 13,3 MB | 4,3 MB | 71,0 MB |
| K06 | efficientvit_m0 | rgb_degradasi | `hasil/efficientvit_m0/rgb_degradasi/` | 5 × 9,0 MB | 4,6 MB | 49,7 MB |
| K07 | mobilenetv4_conv_s | rgb_clahe | `hasil/mobilenetv4_conv_s/rgb_clahe/` | 5 × 10,2 MB | 4,5 MB | 55,5 MB |
| K08 | fastvit_t8 | rgb_clahe | `hasil/fastvit_t8/rgb_clahe/` | 5 × 13,3 MB | 4,2 MB | 70,9 MB |
| K09 | efficientvit_m0 | rgb_clahe | `hasil/efficientvit_m0/rgb_clahe/` | 5 × 9,0 MB | 4,3 MB | 49,4 MB |
| K10 | mobilenetv4_conv_s | rgb_zerodce | `hasil/mobilenetv4_conv_s/rgb_zerodce/` | 5 × 10,2 MB | 4,6 MB | 55,6 MB |
| K11 | fastvit_t8 | rgb_zerodce | `hasil/fastvit_t8/rgb_zerodce/` | 5 × 13,3 MB | 4,2 MB | 71,0 MB |
| K12 | efficientvit_m0 | rgb_zerodce | `hasil/efficientvit_m0/rgb_zerodce/` | 5 × 9,0 MB | 4,4 MB | 49,5 MB |
| K13 | mobilenetv4_conv_s | rgb_sci | `hasil/mobilenetv4_conv_s/rgb_sci/` | 5 × 10,2 MB | 4,4 MB | 55,4 MB |
| K14 | fastvit_t8 | rgb_sci | `hasil/fastvit_t8/rgb_sci/` | 5 × 13,3 MB | 3,9 MB | 70,6 MB |
| K15 | efficientvit_m0 | rgb_sci | `hasil/efficientvit_m0/rgb_sci/` | 5 × 9,0 MB | 4,2 MB | 49,3 MB |
| K16 | mobilenetv4_conv_s | rgb_ruas | `hasil/mobilenetv4_conv_s/rgb_ruas/` | 5 × 10,2 MB | 4,4 MB | 55,4 MB |
| K17 | fastvit_t8 | rgb_ruas | `hasil/fastvit_t8/rgb_ruas/` | 5 × 13,3 MB | 4,0 MB | 70,8 MB |
| K18 | efficientvit_m0 | rgb_ruas | `hasil/efficientvit_m0/rgb_ruas/` | 5 × 9,0 MB | 4,2 MB | 49,3 MB |

Selain itu ada 15 berkas di luar folder fold (0,3 MB): `status_proses.csv` (3), `log_sesi_*.txt` (3), dan isi `uji_singkat/` (9). Log sesi juga ada di repo pada `03_pelatihan/log/`.

Salinan lokal hasil per proses tanpa bobot: `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\Train_Model\hasil_colab\`.

## 2. `analisis/` — prediksi gabungan dan data analisis kecerahan (3 berkas, 80,2 MB)

Path asal: `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\Train_Model\analisis\langkah9\`.

| Berkas di Drive | Berkas asal | Ukuran | Keterangan |
|---|---|---|---|
| `prediksi_gabungan.csv` | `prediksi_gabungan.csv.gz` (diekstrak) | 41,6 MB | Prediksi out-of-fold 18 × 34.614 = 623.052 baris, keluaran `audit_hasil.py` |
| `baseline_kecerahan_prediksi.csv` | sama | 21,7 MB | Prediksi model kecerahan saja, keluaran `uji_kecerahan.py` |
| `fitur_kecerahan.csv` | sama | 16,9 MB | Fitur kecerahan per potongan wajah, keluaran `uji_kecerahan.py` |

> **Catatan:** `deskriptif.py` membaca nama `prediksi_gabungan.csv.gz`. Untuk menjalankannya dari berkas Drive, kompres dulu salinan yang sudah diunduh dengan `gzip -k prediksi_gabungan.csv` (Git Bash atau Linux). Bila `audit_hasil.py` dijalankan, berkas `.csv.gz` dibuat otomatis (atau `.parquet` jika pyarrow terpasang).

## 3. `meta/` — pembagian fold dan catatan lingkungan (3 berkas)

Path asal: `G:\My Drive\skripsi_uldd\meta\`.

| Berkas | Ukuran | Keterangan |
|---|---|---|
| `folds.csv` | 0,8 KB | Pembagian subjek per fold |
| `requirements.txt` | 1,9 KB | `pip freeze` lingkungan lokal (UTF-16) |
| `uji_kode_lulus.json` | 6,3 KB | Penanda lulus 12 tes kode pelatihan |

`isi_arsip.json` tidak diunggah ulang karena sudah ada di repo (`03_pelatihan/meta/`).

## 4. `uji_kode/` — keluaran tes kode pelatihan, opsional (82 berkas, 0,2 MB)

Isi folder `G:\My Drive\skripsi_uldd\hasil_uji\tes\` (CSV, JSON, dan TXT). Hanya subfolder `tes` yang diunggah; gambar di `hasil_uji\` memuat wajah subjek (lihat bagian 5). Log tes ada di repo: `03_pelatihan/log/log_00_20261011-095613.txt`.

## 5. Tidak diunggah ke folder publik

Berkas berikut memuat data subjek UL-DD atau identitas akun. Dataset UL-DD hanya dapat diakses atas permintaan kepada pengembangnya, jadi turunannya tidak dibagikan ulang.

| Berkas | Lokasi | Alasan |
|---|---|---|
| Arsip data latih `*.tar` (22,3 GB) | `G:\My Drive\skripsi_uldd\data\` | Potongan wajah subjek |
| `augmentasi_ir.png`, `augmentasi_rgb_clahe.png` | `G:\My Drive\skripsi_uldd\hasil_uji\` | Menampilkan wajah subjek |
| `00_persiapan_dan_uji.ipynb` versi asli | `G:\My Drive\skripsi_uldd\notebook\` | Memuat gambar keluaran serta nama dan ID akun Google. Versi bersih ada di repo: `03_pelatihan/notebook/` |
| `latih_*.ipynb` versi asli (3 berkas) | `G:\My Drive\skripsi_uldd\notebook\` | Memuat nama dan ID akun Google. Versi bersih ada di repo: `03_pelatihan/notebook/` |
| `manifest_wajah.csv` (12,2 MB) | `G:\My Drive\skripsi_uldd\meta\` | Skor KSS dan kotak wajah per sampel, turunan label UL-DD. Dapat dibuat ulang dengan langkah 1–4 di README |
| Video dan gambar uji klip video (±995 MB) | `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\hasil_uji_video_13subjek\` (`video\`, `video_tiga_panel\`, `gambar\`) | Menampilkan wajah subjek |
| Pratinjau enhancement dan deteksi wajah | antara lain `enhacement\hasil_latensi_enhancement\pratinjau_*.png` | Menampilkan wajah subjek |
| Dataset UL-DD asli dan `dataset_siap_latih\` | `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\` | Milik pengembang dataset |

### Checksum arsip data latih

Arsip dapat dibuat ulang dari dataset dengan langkah 1–6b di README. Checksum berikut disediakan untuk verifikasi.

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

Salinan lokal arsip: `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD\dataset_siap_latih\crop\*.tar`. `rgb_bersih.tar` (RGB sebelum degradasi) tidak dipakai oleh 18 konfigurasi dan tidak tercantum di checksum pelatihan.
