# Perbandingan Modalitas Citra dan Metode Enhancement pada Deteksi Kantuk Pengemudi Berbasis Model Lightweight

Kode program skripsi S1 untuk 18 konfigurasi (6 kondisi citra × 3 arsitektur lightweight) pada dataset UL-DD:
praproses, simulasi iluminasi rendah, low-light enhancement, pelatihan, pengukuran kompleksitas, uji statistik,
peringkat gabungan, dan uji pada klip video.

| | |
|---|---|
| Penulis | Fariz Ubaidillah |
| NIM | 235150307111033 |
| Dosen pembimbing | Prof. Dr.Eng. Fitri Utaminingrum, S.T., M.T. |
| Program studi | Teknik Komputer, Departemen Teknik Informatika |
| Institusi | Fakultas Ilmu Komputer (FILKOM), Universitas Brawijaya, Malang |
| Tahun | 2026 |
| Repositori | https://github.com/frizuu/skripsi-fariz-ddd-uldd |
| Versi yang sesuai naskah | tag `v1.0-skripsi` |

## Ringkasan penelitian

Sistem deteksi kantuk pengemudi berbasis kamera perlu tetap andal pada kondisi pencahayaan rendah. Namun, penelitian terdahulu memberikan rekomendasi yang bertentangan antara penggunaan citra inframerah (IR) dan citra RGB yang ditingkatkan kualitasnya, serta memilih metode peningkatan citra (enhancement) berdasarkan metrik kualitas citra, bukan kinerja deteksi kantuk. Penelitian ini membandingkan kinerja klasifikasi dan kompleksitas komputasi kombinasi kondisi citra dan arsitektur lightweight, serta menyusun peringkat gabungan berdasarkan uji statistik. Penelitian menggunakan rancangan faktorial 6 × 3 pada dataset UL-DD yang memuat rekaman wajah IR dan RGB tersinkronisasi, dengan iluminasi rendah disimulasikan pada citra RGB menggunakan model derau Poisson-Gaussian. Faktor pertama terdiri atas enam kondisi citra, yaitu IR, RGB tanpa pengolahan, serta RGB yang ditingkatkan dengan CLAHE, Zero-DCE++, SCI, dan RUAS, sedangkan faktor kedua terdiri atas MobileNetV4-Conv-S, FastViT-T8, dan EfficientViT-M0. Kedelapan belas konfigurasi dievaluasi melalui validasi silang subject-independent dengan Matthews Correlation Coefficient (MCC) per subjek sebagai metrik utama, dan latensi inferensinya diukur. Perbedaan kinerja diuji menggunakan Aligned Rank Transform ANOVA, uji Friedman, dan uji Wilcoxon. Konfigurasi yang setara secara statistik diurutkan menurut skor gabungan median MCC dan latensi ternormalisasi. Kinerja klasifikasi berada pada tingkat rendah hingga sedang, dan citra IR memberikan kinerja tertinggi, dengan median MCC terbaik sebesar 0,423 pada IR dan EfficientViT-M0. IR berbeda signifikan dari seluruh kondisi RGB, keempat metode enhancement tidak berbeda signifikan dari RGB tanpa pengolahan, dan pengaruh arsitektur tidak signifikan. Latensi terutama ditentukan oleh enhancement, dan enam konfigurasi Zero-DCE++ serta RUAS tidak mampu memproses 30 frame per detik pada CPU. Dengan demikian, pemilihan modalitas lebih menentukan kinerja daripada pemilihan metode enhancement maupun arsitektur. Konfigurasi yang direkomendasikan adalah IR dengan EfficientViT-M0 untuk kinerja tertinggi dan IR dengan MobileNetV4-Conv-S untuk keseimbangan kinerja dan latensi terbaik. Temuan ini berlaku pada satu rentang degradasi tersimulasi dengan citra IR yang tidak didegradasi, dan sebagian keunggulan IR berpotensi berasal dari perbedaan kondisi perekaman antarsesi.

## Kode konfigurasi K01–K18

| Kondisi citra (nama folder) | MobileNetV4-Conv-S | FastViT-T8 | EfficientViT-M0 |
|---|---|---|---|
| IR (`ir`) | K01 | K02 | K03 |
| RGB tanpa pengolahan (`rgb_degradasi`) | K04 | K05 | K06 |
| RGB + CLAHE (`rgb_clahe`) | K07 | K08 | K09 |
| RGB + Zero-DCE++ (`rgb_zerodce`) | K10 | K11 | K12 |
| RGB + SCI (`rgb_sci`) | K13 | K14 | K15 |
| RGB + RUAS (`rgb_ruas`) | K16 | K17 | K18 |

Nama model timm: `mobilenetv4_conv_small.e2400_r224_in1k`, `fastvit_t8.apple_in1k`, `efficientvit_m0.r224_in1k`
(bobot pralatih ImageNet-1k, diunduh otomatis oleh timm). "RGB tanpa pengolahan" adalah citra RGB yang sudah
didegradasi (simulasi iluminasi rendah) tanpa enhancement.

## Struktur repositori

```
00_cek_model/            Langkah 0   cek pemuatan ketiga model timm
01_praproses/            Langkah 1–5 inventaris, pelabelan, fold, potong wajah, simulasi iluminasi rendah
02_enhancement/          Langkah 6a, 6b, 7  CLAHE; Zero-DCE++/SCI/RUAS; latensi & kompleksitas enhancement
03_pelatihan/            Langkah 8   modul pelatihan (kode/), notebook Colab (notebook/), checksum arsip (meta/), log sesi (log/)
04_analisis/             Langkah 9–11
  langkah9/                audit 90 proses, confusion matrix, uji jalan pintas kecerahan
  deskriptif/              metrik per subjek (MCC, BA, PR-AUC, ROC-AUC)
  kompleksitas_klasifikasi/ latensi & kompleksitas arsitektur + total per konfigurasi
  uji_statistik/           ART ANOVA + ART-C (R), Friedman + Wilcoxon + Pareto (Python)
  peringkat_gabungan/      normalisasi, skor S, peringkat gabungan, uji kepekaan bobot
05_uji_klip_video/       Langkah 12  simulasi penerapan pada klip video (analisis tambahan)
hasil/                   Salinan keluaran ringkas yang dirujuk Bab 6 dan Lampiran
  lampiran/                CSV Lampiran (MCC/BA/PR-AUC per subjek, MCC per fold, dll.)
  bab6/                    keluaran setiap langkah (lihat bagian "Hasil" di bawah)
PERUBAHAN.md             catatan setiap perubahan terhadap berkas asli
DAFTAR_FILE_DRIVE.md     daftar berkas besar (bobot, arsip, prediksi) di Google Drive
requirements-*.txt       kebutuhan lingkungan lokal, Colab, dan R
```

## Persiapan

### 1. Dataset UL-DD (tidak didistribusikan ulang)

Repo ini **tidak** memuat video, label, potongan wajah, maupun arsip turunan UL-DD. Dataset adalah milik
pengembangnya:

> M. Bodaghi, M. Hosseini, R. Gottumukkala, dkk. *UL-DD: A Multimodal Drowsiness Dataset Using Video, Biometric,
> and Behavioral Data*. arXiv:2507.13403, 2025.

Menurut bagian *Usage notes* makalah tersebut, versi asli dataset dapat diakses atas permintaan kepada
pengembangnya (penulis korespondensi). Penelitian ini memakai video IR dan ZED 2 kiri (16 subjek, 29 sesi) serta
label KSS (`Labels.csv`). Kode bawaan dataset (folder `Codes`) juga milik pengembang dan tidak disertakan.

Letakkan dataset di satu folder, lalu arahkan variabel lingkungan `ULDD_ROOT` ke folder itu. Bila tidak diatur,
skrip memakai path asli penulis `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD`. Susunan yang dipakai skrip:

```
<ULDD_ROOT>/
  Video_Data/...<S>/<S>_IR_<A|D>.mp4, <S>_L3D_<A|D>.mp4   dicari rekursif (rglob)
  .../Labels.csv                                       dicari rekursif
  yunet.onnx                                           detektor wajah (lihat Pihak ketiga)
  Zero-DCE_extension/  sci/  RUAS/                     repo resmi pihak ketiga (lihat Pihak ketiga)
  -- dibuat oleh skrip --
  hasil_langkah1/ -> ganti nama menjadi 1.Pengecekan-Dataset/   (lihat catatan langkah 1–2)
  hasil_langkah2/ -> ganti nama menjadi 2.Hasil-Labeling/
  3.Hasil-Fold/  4.Hasil-DeteksiWajah/  5.Simulasi-Iluminasi/hasil/
  dataset_siap_latih/frame_penuh/<kondisi>/<S_Sesi>/<m>.png
  dataset_siap_latih/crop/<kondisi>/<S_Sesi>/<m>.png
  enhacement/hasil/  enhacement/hasil_latensi_enhancement/      (nama folder data dipertahankan apa adanya)
  Train_Model/hasil_colab/<arsitektur>/<kondisi>/fold<k>/       salinan lokal hasil Colab (tanpa *.pt)
  hasil_uji_video_13subjek/                                    data dan keluaran uji klip video
```

Variabel lingkungan kedua, `ULDD_DRIVE` (bawaan `G:\My Drive\skripsi_uldd`), menunjuk folder Google Drive yang
berisi `hasil/<arsitektur>/<kondisi>/fold<k>/terbaik.pt` (dipakai langkah 9A, 10, dan 12) dan `data/*.tar`.

### 2. Pihak ketiga (tidak disertakan; unduh dari sumber resmi)

| Komponen | Repositori resmi | Komit yang dipakai | Berkas bobot (letak di `ULDD_ROOT`) | SHA-256 bobot |
|---|---|---|---|---|
| Zero-DCE++ | https://github.com/Li-Chongyi/Zero-DCE_extension | `09f202b690f82da939b8e6ec8535960ae97ad8bd` | `Zero-DCE_extension/Zero-DCE++/snapshots_Zero_DCE++/Epoch99.pth` | `ca8855b90df9a80fa4195a831f33d3476b1964f787eb70602797c773067f3b84` |
| SCI | https://github.com/vis-opt-group/SCI | `f6f88fd73cd614dbeee17d61a0dbde3678b7e183` | `sci/SCI/CVPR/weights/medium.pt` | `4ff1e7e66e8f18114f790e5085ca4c936f0858e329e7ad1cb65b8aa09a9c6916` |
| RUAS | https://github.com/KarelZhang/RUAS | `f621bb19ceffbe27b2d9625bb806bc7cc60aea7b` | `RUAS/ckpt/lol.pt` | `f45a881a9b836fff4a3172481f28c9eb4d91bc4df54ec064092f39ce40abcdcd` |
| YuNet (detektor wajah) | https://github.com/opencv/opencv_zoo (`models/face_detection_yunet`, versi 2023mar) | – | `yunet.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |

Komit dan SHA-256 di atas dicatat otomatis oleh `langkah6b_enhancement.py` (lihat
`hasil/bab6/enhancement/laporan_*.txt`). Ketiga metode enhancement dipakai hanya untuk inferensi dengan bobot
resmi, tanpa pelatihan ulang; `langkah6b_enhancement.py` memuat `model.py` dari masing-masing repo.

### 3. Lingkungan perangkat lunak

```
# ambil versi yang sesuai naskah
git clone https://github.com/frizuu/skripsi-fariz-ddd-uldd.git
cd skripsi-fariz-ddd-uldd && git checkout v1.0-skripsi
# lokal (Windows, Python 3.10.0)
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements-lokal.txt --extra-index-url https://download.pytorch.org/whl/cu126
# R (untuk ART ANOVA)
Rscript 04_analisis/uji_statistik/pasang_paket.R
```

Pelatihan berjalan di Google Colab; versi paketnya dicatat di `requirements-colab.txt`.

## Urutan eksekusi

Semua perintah dijalankan dari akar repo. "Lokal" = laptop penulis (CPU/GPU pada bagian Lingkungan);
"Colab" = Google Colab dengan GPU Tesla T4. Rujukan Bab 5 = subbab/Algoritme pada naskah.

| Langkah | Perintah | Lingk. | Masukan utama | Keluaran utama | Bab 5 |
|---|---|---|---|---|---|
| 0 | `python 00_cek_model/checkmodel.py` | lokal | bobot pralatih timm | jumlah parameter ketiga model (layar) | – |
| 1 | `python 01_praproses/pengecekaninventaris.py` | lokal | video, `Labels.csv` | `hasil_langkah1/inventaris.csv`, `labels_mentah.txt` | 5.2.1 / Alg. 1 |
| 2 | `python 01_praproses/Labeling.py` | lokal | `hasil_langkah1/inventaris.csv`, `Labels.csv` | `hasil_langkah2/manifest_label.csv`, `laporan_label.txt` | 5.2.1 / Alg. 1 |
| 3 | `python 01_praproses/fold.py` | lokal | `2.Hasil-Labeling/manifest_label.csv` | `3.Hasil-Fold/folds.csv`, `laporan_fold.txt` | 5.2.2 / Alg. 2 |
| 4 | `python 01_praproses/crop-wajah.py [kode_sesi ...]` | lokal | manifest label, video, `yunet.onnx` | `dataset_siap_latih/{frame_penuh,crop}/rgb_bersih`, `crop/ir`, `4.Hasil-DeteksiWajah/manifest_wajah.csv` | 5.2.3 / Alg. 3 |
| 5 | `python 01_praproses/simulasiIluminasi.py kalibrasi`, lalu `... penuh` | lokal | `frame_penuh/rgb_bersih`, manifest wajah | `frame_penuh/rgb_degradasi`, `crop/rgb_degradasi`, `5.Simulasi-Iluminasi/hasil/` | 5.2.4 / Alg. 4 |
| 6a | `python 02_enhancement/CLAHE.py [kode_sesi ...]` | lokal | `frame_penuh/rgb_degradasi` | `crop/rgb_clahe`, `enhacement/hasil/laporan_clahe.txt` | 5.2.5 / Alg. 5 |
| 6b | `python 02_enhancement/langkah6b_enhancement.py semua verifikasi`, lalu `... semua penuh` | lokal (GPU) | `frame_penuh/rgb_degradasi`, repo & bobot pihak ketiga | `crop/rgb_{zerodce,sci,ruas}`, `enhacement/hasil/laporan_*.txt` | 5.2.6 / Alg. 6 |
| 7 | `python 02_enhancement/langkah7_latensi_enhancement.py` | lokal (CPU+GPU) | satu frame terdegradasi, skrip 6a/6b | `enhacement/hasil_latensi_enhancement/` | 5.2.11 / Alg. 13 |
| 8 | Arsipkan `dataset_siap_latih/crop/<kondisi>/` menjadi `<kondisi>.tar`, unggah ke `MyDrive/skripsi_uldd/data/` bersama `meta/` dan `kode/`; jalankan `03_pelatihan/notebook/00_persiapan_dan_uji.ipynb` (checksum, pemeriksaan arsip, 12 tes), lalu `latih_mobilenetv4_conv_s.ipynb`, `latih_fastvit_t8.ipynb`, `latih_efficientvit_m0.ipynb` | Colab (T4) | arsip `.tar`, `manifest_wajah.csv`, `folds.csv` | `hasil/<arsitektur>/<kondisi>/fold<k>/` (`terbaik.pt`, `prediksi_uji.csv`, `metrik_uji.json`, `log_epoch.csv`, …) | 5.2.7–5.2.9 / Alg. 7–11 |
| 9A | `python 04_analisis/langkah9/audit_hasil.py` | lokal | `Train_Model/hasil_colab/` (salinan lokal hasil Colab tanpa `*.pt`), Drive, manifest, folds | `audit_laporan.txt`, `prediksi_gabungan.csv.gz`, `ringkasan_pelatihan*.csv` | 5.2.10 |
| 9 | `python 04_analisis/deskriptif/deskriptif.py 04_analisis/langkah9 <folder_keluaran>`; `python 04_analisis/langkah9/confusion_matrix.py` | lokal | `prediksi_gabungan.csv.gz` | `metrik_per_subjek.csv`, `mcc_matriks_subjek.csv`, `ringkasan_deskriptif.csv`; `confusion_matrix_*.csv` | 5.2.10 / Alg. 12 |
| 9B | `python 04_analisis/langkah9/uji_kecerahan.py` | lokal | potongan wajah, prediksi gabungan | `uji_kecerahan_*.csv`, `dalam_sesi_auc*.csv` | 6.5.1 (tambahan) |
| 10 | `python 04_analisis/kompleksitas_klasifikasi/latensi_klasifikasi.py` | lokal (CPU+GPU) | `terbaik.pt` fold 0, keluaran langkah 7 | `kompleksitas_klasifikasi.csv`, `kompleksitas_konfigurasi.csv` | 5.2.11 / Alg. 13 |
| 11 | `Rscript 04_analisis/uji_statistik/statistik_art.R`; `python 04_analisis/uji_statistik/statistik_friedman.py`; `python 04_analisis/peringkat_gabungan/peringkat_gabungan.py` | lokal | `mcc_matriks_subjek.csv`, `kompleksitas_konfigurasi.csv` | `keluaran/` (ART, Friedman, Wilcoxon, Pareto); Tabel 6.26–6.28 | 5.2.12 / Alg. 14–15 |
| 12 | `python 05_uji_klip_video/pilih_klip.py` → `praproses_video.py validasi` → `inferensi_video.py` → `cek_regresi_fase4.py` → `ringkasan_video.py` → `analisis_video.py` → `visualisasi_video.py` → `visualisasi_analisis.py` (opsional `video_tiga_panel.py`) | lokal (GPU) | video, folds, `terbaik.pt` K01/K07 | `hasil_uji_video_13subjek/` (prediksi per frame, analisis) | 5.2.13 (tambahan) |

Catatan:
- **Langkah 1–2:** `pengecekaninventaris.py` dan `Labeling.py` menulis ke `hasil_langkah1/` dan `hasil_langkah2/`,
  sedangkan langkah berikutnya membaca `1.Pengecekan-Dataset/` dan `2.Hasil-Labeling/`. Folder tersebut diganti nama
  secara manual saat penelitian; setelah langkah 2 lakukan hal yang sama (kode tidak diubah agar identik dengan yang dipakai).
- **Langkah 8:** repo ini tidak memuat skrip pembuat arsip. Setiap arsip berisi `<kondisi>/<S_Sesi>/<m>.png`
  (34.614 PNG); struktur dan SHA-256-nya diperiksa oleh `pelatihan_uldd.periksa_arsip()` dan
  `03_pelatihan/meta/checksum_sha256.txt`. Notebook pelatihan menolak berjalan tanpa penanda lulus 12 tes
  (`uji_pelatihan_uldd.py`). Notebook di repo adalah versi yang dijalankan (`MODE = "penuh"`); `buat_notebook.py`
  dan `buat_notebook_00.py` membangkitkan templatnya (`MODE = "uji_singkat"`).
- **Langkah 9:** jalankan `audit_hasil.py` lebih dulu; `uji_kecerahan.py` dan `confusion_matrix.py` membaca keluarannya.
  Keluaran langkah 9A, 9B, 10, dan 11 ditulis ke folder skrip masing-masing di repo (diabaikan git); salinan
  keluaran yang dipakai naskah ada di `hasil/`.
- **Langkah 11 dapat dijalankan langsung dari repo** tanpa dataset:
  `python 04_analisis/peringkat_gabungan/peringkat_gabungan.py` membaca `hasil/bab6/`, dan
  `python 04_analisis/peringkat_gabungan/cek_tabel_6_28.py` mencocokkan hasilnya dengan Tabel 6.26–6.28.
  `statistik_friedman.py --mcc hasil/bab6/deskriptif/mcc_matriks_subjek.csv --kompleksitas
  hasil/bab6/kompleksitas_klasifikasi/kompleksitas_konfigurasi.csv --keluaran <folder>` dan
  `Rscript 04_analisis/uji_statistik/statistik_art.R hasil/bab6/deskriptif/mcc_matriks_subjek.csv` juga dapat dijalankan.
- Langkah 8a (uji coba pelatihan di laptop) gagal karena RAM sistem habis dan tidak disertakan.

## Hasil (`hasil/`)

| Folder | Isi | Rujukan naskah |
|---|---|---|
| `hasil/lampiran/` | MCC, BA, PR-AUC per subjek; MCC per fold; kecerahan per sesi; MCC video per subjek; log epoch gabungan | Lampiran |
| `hasil/bab6/deskriptif/` | `mcc_matriks_subjek.csv` (13 × 18), `metrik_per_subjek.csv`, `ringkasan_deskriptif.csv` | Tabel 6.9–6.16 |
| `hasil/bab6/enhancement/` | laporan CLAHE/Zero-DCE++/SCI/RUAS, latensi & kompleksitas enhancement | Tabel 6.17 |
| `hasil/bab6/kompleksitas_klasifikasi/` | kompleksitas arsitektur dan total per konfigurasi, latensi mentah | Tabel 6.18–6.20 |
| `hasil/bab6/uji_statistik/` | ART ANOVA, ART-C, Friedman, Wilcoxon, diagram kotak, diagram Pareto | Tabel 6.21–6.25, Gambar 6.6–6.7 |
| `hasil/bab6/peringkat_gabungan/` | normalisasi benefit/cost, skor S, peringkat gabungan, kepekaan bobot | Tabel 6.26–6.28 |
| `hasil/bab6/langkah9/` | audit 90 proses, confusion matrix, uji jalan pintas kecerahan | 6.1, Tabel 6.30–6.31 |
| `hasil/bab6/uji_klip_video/` | klip uji, validasi praproses, prediksi per frame, analisis video | Tabel 6.32–6.39 |

## Lingkungan pengukuran (Tabel 6.1)

| Tahap | Perangkat keras | Perangkat lunak |
|---|---|---|
| Praproses, simulasi degradasi, enhancement, pengukuran kompleksitas (CPU & GPU), analisis | Laptop Intel Core i5-10300H @ 2,50 GHz (8 thread logis; latensi CPU diukur dengan 4 thread), NVIDIA GeForce GTX 1650, RAM 16 GB, Windows 11 (build 26100), terhubung ke catu daya | Python 3.10.0; PyTorch 2.14.1+cu126 (CUDA 12.6, cuDNN 9.10.2); timm 1.0.30; OpenCV 5.0.0; scikit-learn 1.7.2; fvcore 0.1.5 |
| Pelatihan 90 proses | Google Colab, NVIDIA Tesla T4 (driver 580.82.07) untuk seluruh proses | Python 3.13.15; PyTorch 2.11.0+cu130; torchvision 0.26.0; timm 1.0.30; NumPy 2.1.3; OpenCV 4.14.0; pandas 2.2.3 |
| Uji statistik | Laptop yang sama | R 4.6.1 (ARTool 0.11.2, emmeans 2.0.4, lme4 2.0-6, car 3.1-5, pbkrtest 0.5.5); Python 3.10.0 dengan SciPy 1.15.3 |

## Catatan reproduksibilitas

- **Benih acak 2026** dipakai untuk pembagian fold, pengambilan sampel, dan pelatihan. Benih degradasi setiap frame
  diturunkan dari SHA-256 (subjek, sesi, indeks m), sehingga tidak bergantung pada urutan pemrosesan.
- **Pembagian data:** `StratifiedGroupKFold` dengan K = 5 dan subjek sebagai grup; setiap subjek menjadi data uji
  tepat satu kali. Subjek validasi (±20% subjek latih, minimal dua subjek dua kelas) dipilih di dalam setiap fold.
  Metrik per subjek dan uji statistik memakai 13 subjek yang memiliki dua kelas.
- **Pelatihan:** SHA-256 `03_pelatihan/kode/pelatihan_uldd.py` di repo
  (`c4d0a4613d4602f2ea653593a4c667927c3da8d9791fc7697f1993bf9887ca69`) sama dengan yang tercatat pada ke-90 proses;
  berkas ini sengaja tidak diubah sedikit pun. Hasil pelatihan ulang di GPU/versi pustaka lain dapat sedikit berbeda
  walaupun benih sama.
- **Latensi bergantung pada platform** (CPU, GPU, jumlah thread, versi pustaka, mode daya). Angka latensi di naskah
  berlaku untuk perangkat pada tabel Lingkungan; pada perangkat lain yang dapat dibandingkan adalah urutan relatifnya.
- **Peringkat gabungan** dihitung dengan presisi penuh (Pers. 3.9, 3.33–3.34) dari keluaran yang sudah ada.
- **Path:** semua path data memakai `ULDD_ROOT`/`ULDD_DRIVE` dengan nilai bawaan = path asli penulis. Rincian setiap
  perubahan terhadap berkas asli ada di [PERUBAHAN.md](PERUBAHAN.md).

## File besar (Google Drive)

Bobot ke-90 model (`terbaik.pt`, ±977 MB), hasil per proses pelatihan, dan prediksi gabungan tidak dimasukkan ke
repo. Tautan folder: <https://drive.google.com/drive/folders/1_t6rL4IgSmXIBIpzVbcyfMLOjT5g4Ot_?usp=sharing>. Daftar berkas, path asli, dan ukurannya ada di
[DAFTAR_FILE_DRIVE.md](DAFTAR_FILE_DRIVE.md).

## Lisensi dan sitasi

Kode milik penulis di repo ini dilisensikan dengan [MIT License](LICENSE). Lisensi tersebut **tidak** mencakup
dataset UL-DD, repositori pihak ketiga (Zero-DCE++, SCI, RUAS, YuNet), maupun bobot pralatih timm; semuanya tunduk
pada lisensi/ketentuan masing-masing pemiliknya. Untuk sitasi, lihat [CITATION.cff](CITATION.cff).
