# Uji video UL-DD — perluasan ke 13 subjek

Dokumen ini menjelaskan keseluruhan run uji video 13 subjek: tujuan, apa yang berubah dari run 5 subjek,
langkah per fase, pemeriksaan yang dijalankan, dan letak setiap angka. Dokumen ini hanya deskriptif;
interpretasi dan kesimpulan tidak dimuat di sini.

> **Catatan repo.** Dokumen ini adalah catatan run asli (9 Nov 2026) dan isinya tidak diubah. Di repo ini:
> skrip berada di `05_uji_klip_video/`; folder run dibaca dari `<ULDD_ROOT>\hasil_uji_video_13subjek\`
> (bawaan `ULDD_ROOT` = root proyek di bawah); checkpoint dibaca dari `<ULDD_DRIVE>\hasil\…` (bawaan
> `G:\My Drive\skripsi_uldd`); salinan berkas hasil ringkas ada di `hasil/bab6/uji_klip_video/`; perintah
> `..\.venv\Scripts\python.exe <skrip>` cukup diganti `python 05_uji_klip_video/<skrip>`. Rujukan "Pers. 3.20–3.21"
> pada dokumen ini = Pers. 3.28–3.29 pada naskah akhir.

- Root proyek: `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD` (= `UL`)
- Folder run: `UL\hasil_uji_video_13subjek\`
- Arsip pembanding (tidak diubah): `UL\hasil_uji_video\` (5 subjek: K, D, A, J, G; 10 klip)
- Tanggal run: 2026-11-09
- Log lengkap: `log_uji_video.txt`

## 1. Latar belakang dan keputusan

Uji video menguji model hasil pelatihan (MobileNetV4-Conv-S; jalur RGB + CLAHE = K07 dan IR = K01) pada
potongan video kontinu, bukan hanya pada frame sampel pelatihan (0,5 fps). Run pertama memilih **satu
subjek per fold** (urutan abjad pertama), sehingga hanya 5 subjek yang diuji.

> **Keputusan pengguna (2026-11-09):** perluasan ke seluruh subjek layak karena aturan
> satu-subjek-per-fold tidak memiliki dasar yang kuat.

Semua parameter pipeline lain **tetap sama** dengan run 5 subjek (lihat `UL\hasil_uji_video\audit_fase0.md`):
degradasi Poisson-Gaussian dan skema benihnya, CLAHE (kanal L, clip limit 2,0, tile 8×8), YuNet
(skor 0,7, NMS 0,3, margin 0,2, retry upscale 2× untuk IR), resize 224 `INTER_LINEAR`, normalisasi,
ambang 0,5, pembagian fold, dan checkpoint.

## 2. Isi folder

| File | Fase | Isi |
|---|---|---|
| `pilih_klip.py` | 2 | Salinan; aturan 1 diganti, tambah kelayakan dan pemeriksaan regresi |
| `praproses_video.py` | 3 | Salinan; hanya `OUT` diganti |
| `inferensi_video.py` | 4 | Salinan apa adanya (`OUT` diambil dari `praproses_video`) |
| `cek_regresi_fase4.py` | 4 | Baru; pemeriksaan regresi terhadap prediksi arsip |
| `ringkasan_video.py` | 5 | Salinan apa adanya (`OUT` = folder skrip) |
| `analisis_video.py` | 5 | Baru; metrik, bootstrap, stabilitas, konsistensi CV, uji berpasangan |
| `visualisasi_video.py` | 6 | Salinan; hanya nama montase diganti |
| `kelayakan_subjek.csv` | 2 | Kelayakan 19 subjek A–S |
| `klip_uji.csv` | 2 | 26 klip terpilih |
| `validasi_praproses.txt`, `validasi_praproses_rinci.csv` | 3 | Validasi training-serving skew |
| `prediksi_per_frame.csv` | 4 | 3.120 prediksi frame |
| `ringkasan_klip.csv` | 5 | Ringkasan per klip × jalur (juga disalin ke `analisis\`) |
| `analisis\*.csv`, `analisis\ringkasan_analisis.txt` | 5 | Tabel analisis |
| `gambar\`, `video\` | 6 | Visualisasi (belum dijalankan) |

Lingkungan: `UL\.venv` — Python 3.10.0, torch 2.14.1+cu126, timm 1.0.30, OpenCV 5.0.0, numpy 2.2.6,
pandas 2.3.3, scipy 1.15.3, matplotlib 3.10.9; GPU NVIDIA GeForce GTX 1650. Tidak ada paket baru yang dipasang.

Urutan menjalankan ulang (dari folder ini):

```
..\.venv\Scripts\python.exe pilih_klip.py
..\.venv\Scripts\python.exe praproses_video.py validasi
..\.venv\Scripts\python.exe inferensi_video.py
..\.venv\Scripts\python.exe cek_regresi_fase4.py
..\.venv\Scripts\python.exe ringkasan_video.py
..\.venv\Scripts\python.exe analisis_video.py
..\.venv\Scripts\python.exe visualisasi_video.py
```

## 3. Fase 2 — pemilihan klip

**Aturan** (tanpa membaca file prediksi apa pun):

1. *(baru)* Ambil **semua** subjek uji di setiap fold yang memiliki sesi A dan D serta jendela alert
   (KSS ≤ 6) dan drowsy (KSS ≥ 7). Pemilihan "pertama menurut abjad" dan cabang fallback "ambil alert saja" dihapus.
2. Klip alert: jendela KSS ≤ 6 di sesi A dengan KSS terendah; klip drowsy: jendela KSS ≥ 7 di sesi D
   dengan KSS tertinggi; seri → jendela paling awal (cadangan: sesi lain dengan aturan yang sama).
3. Hanya jendela 240 s yang utuh di kedua video.
4. Klip 30 s di tengah jendela: [240(j−1) + 105, 240(j−1) + 135) s.
5. IR dan RGB memakai rentang waktu yang sama (60 fps, `frame = round(t·fps)`, tanpa offset).

**Kelayakan** (`kelayakan_subjek.csv`):

| Status | Subjek | Alasan |
|---|---|---|
| Layak (13) | A, D, E, G, H, J, K, N, O, P, Q, R, S | — |
| Tidak layak | B, I, M | tidak ada video (folder kosong; tidak ada di `folds.csv`) |
| Tidak layak | C, F, L | tidak ada sesi D sehingga tidak ada jendela drowsy |

**Klip terpilih** (26 klip = 13 subjek × alert/drowsy):

| Fold | Subjek | Alert (sesi A) | Drowsy (sesi D) |
|---|---|---|---|
| 0 | K | j1, KSS 3, 105–135 s | j7, KSS 8, 1545–1575 s |
| 0 | N | j1, KSS 3, 105–135 s | j1, KSS 8, 105–135 s |
| 1 | D | j1, KSS 3, 105–135 s | j8, KSS 9, 1785–1815 s |
| 1 | P | j1, KSS 1, 105–135 s | j7, KSS 9, 1545–1575 s |
| 1 | Q | j1, KSS 1, 105–135 s | j10, KSS 9, 2265–2295 s |
| 2 | A | j1, KSS 4, 105–135 s | j5, KSS 8, 1065–1095 s |
| 2 | E | j1, KSS 2, 105–135 s | j9, KSS 9, 2025–2055 s |
| 2 | H | j1, KSS 2, 105–135 s | j9, KSS 9, 2025–2055 s |
| 2 | R | j2, KSS 1, 345–375 s | j8, KSS 9, 1785–1815 s |
| 3 | J | j1, KSS 3, 105–135 s | j7, KSS 9, 1545–1575 s |
| 3 | O | j1, KSS 1, 105–135 s | j8, KSS 8, 1785–1815 s |
| 4 | G | j8, KSS 4, 1785–1815 s | j4, KSS 7, 825–855 s |
| 4 | S | j1, KSS 1, 105–135 s | j9, KSS 9, 2025–2055 s |

Catatan: klip drowsy N berada di jendela 1 sesi D (KSS 8 muncul di j1, j9, j10; seri → paling awal).
Jendela j10 Q utuh karena video tepat 2400 s. Cabang cadangan sesi (aturan 2) tidak pernah terpakai.

**Pemeriksaan regresi:** 10 baris klip K, D, A, J, G identik di semua kolom dengan
`UL\hasil_uji_video\klip_uji.csv`.

## 4. Fase 3 — validasi pra-pemrosesan (training-serving skew)

Untuk setiap klip, frame yang stempel waktunya juga sampel pelatihan (t kelipatan 2 s dan ada di
`4.Hasil-DeteksiWajah\manifest_wajah.csv`) diproses ulang dengan `praproses_frame` lalu dibandingkan dengan
cache pelatihan `dataset_siap_latih\crop\` pada level potongan uint8 224×224. Normalisasi memakai
`praproses_eval` pelatihan, jadi potongan uint8 yang identik berarti tensor masukan model juga identik.

| Pemeriksaan | RGB | IR |
|---|---|---|
| Frame (26 sesi × 15) | 390 | 390 |
| Kotak wajah = manifest | 390/390 | 390/390 |
| Metode deteksi IR = manifest | — | 390/390 (semua `normal`) |
| Selisih piksel maks `rgb_degradasi` | 0 | — |
| Selisih piksel maks `rgb_clahe` | 0 | — |
| Selisih piksel maks `ir` | — | 0 |

Hasil: **LULUS**. Frame video di luar kelipatan 2 s memakai benih degradasi
SHA-256(`2026|subjek|sesi|t=<t:.3f>`), sama dengan run 5 subjek.

## 5. Fase 4 — inferensi

- 2 fps (60 frame per klip), fp32 tanpa autocast, `torch.no_grad()`, batch 16, benih 2026,
  `cudnn.deterministic=True`, ambang 0,5.
- Setiap klip hanya diprediksi oleh checkpoint dari fold yang menempatkan subjeknya di data uji
  (`3.Hasil-Fold\folds.csv`). Checkpoint dibaca dari
  `G:\My Drive\skripsi_uldd\hasil\mobilenetv4_conv_s\{ir,rgb_clahe}\fold{0-4}\terbaik.pt`; metadata
  (arsitektur, kondisi, fold, in_chans, mean/std, ukuran) dicek sebelum dipakai.
- Frame RGB tanpa wajah tidak diprediksi (prob NaN). Pada run ini jumlahnya 0.

| Fold | Subjek | Epoch rgb_clahe | Epoch ir |
|---|---|---|---|
| 0 | K, N | 12 | 10 |
| 1 | D, P, Q | 2 | 17 |
| 2 | A, E, H, R | 5 | 7 |
| 3 | J, O | 2 | 8 |
| 4 | G, S | 1 | 5 |

Keluaran: `prediksi_per_frame.csv` berisi 3.120 baris (1.560 per jalur).

**Pemeriksaan 1 — Colab FP16 vs fp32 lokal** (frame pada stempel waktu pelatihan, dibandingkan dengan
`prediksi_uji.csv` Colab):

| Jalur | Frame | \|Δprob\| maks | \|Δprob\| rerata | Prediksi sama |
|---|---|---|---|---|
| ir | 390 | 2,98e-02 | 2,05e-03 | 387/390 |
| rgb_clahe | 390 | 2,81e-02 | 2,29e-03 | 388/390 |

Lima frame yang prediksinya berbeda semuanya punya prob 0,48–0,51 di kedua versi: N_D_j1 ir t = 112 dan
132 s, P_D_j7 ir t = 1560 s, Q_D_j10 rgb_clahe t = 2268 s, R_A_j2 rgb_clahe t = 350 s. Karena masukan
identik (Fase 3), selisih ini berasal dari FP16 autocast dan perbedaan GPU atau versi torch.

**Pemeriksaan 2 — regresi 10 klip lama** (`cek_regresi_fase4.py`, terhadap
`UL\hasil_uji_video\prediksi_per_frame.csv`, toleransi |Δprob| ≤ 1e-5): 1.200/1.200 baris cocok,
|Δprob| maks 0 (identik), prediksi sama 600/600 per jalur, status deteksi sama 600/600 per jalur.
Hasil: **LULUS**.

## 6. Fase 5 — ringkasan dan analisis

Semua tabel ada di `analisis\`. Positif = drowsy. Metode:

| Tabel | Metode |
|---|---|
| `ringkasan_klip.csv` | Keputusan klip = rerata `prob_drowsy` frame ≥ 0,5 |
| `metrik_frame_jalur.csv` | Confusion matrix seluruh frame per jalur; akurasi, MCC, sensitivitas, spesifisitas, presisi, F1, balanced accuracy |
| `metrik_frame_subjek.csv` | Idem per subjek × jalur (120 frame: 60 alert + 60 drowsy). MCC = 0 bila penyebut 0 (`mcc_penyebut_nol`); presisi NaN bila TP+FP = 0 (`presisi_tak_terdefinisi`) |
| `ci_bootstrap_mcc.csv` | Cluster bootstrap: resample 13 subjek dengan pengembalian, frame subjek terpilih digabung, MCC dihitung ulang; 10.000 iterasi, benih 2026, persentil 2,5/97,5. Resample yang sama dipakai untuk kedua jalur sehingga selisihnya berpasangan |
| `stabilitas_temporal.csv` | Jumlah pergantian kelas prediksi antar-frame berurutan per klip × jalur (maks 59 per klip), plus baris TOTAL dan RERATA per jalur |
| `konsistensi_cv.csv`, `spearman_cv_video.csv` | MCC video per subjek vs MCC validasi silang per subjek (`Train_Model\analisis\uji_statistik\keluaran\mcc_panjang.csv`, MNV4; K01 = IR, K07 = CLAHE). Spearman ρ, p asimtotik (distribusi t, scipy) dan p permutasi (10.000, benih 2026) |
| `uji_berpasangan_video.csv` | Wilcoxon signed-rank pada d = MCC IR − MCC RGB+CLAHE per subjek (n = 13). Mengikuti `statistik_friedman.wilcoxon_berpasangan` (Pers. 3.20–3.21): selisih nol dikeluarkan, peringkat rata-rata untuk kembar. p eksak (scipy) bila tanpa kembar; bila ada kembar, p eksak dari enumerasi 2ⁿ tanda atas midrank; p normal tetap dilaporkan. Rank-biserial r_rb = (T+ − T−)/(T+ + T−). Hodges-Lehmann = median rerata Walsh (d_i + d_j)/2, i ≤ j. Eksploratif, satu perbandingan, tanpa Holm |
| `ringkasan_analisis.txt` | Semua angka utama + perbandingan 5 vs 13 subjek |

### 6.1 Metrik frame per jalur

| Jalur | n | TP | TN | FP | FN | Akurasi | MCC | Sens. | Spes. | Presisi | F1 | BA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RGB+CLAHE | 1560 | 313 | 645 | 135 | 467 | 0,6141 | 0,2522 | 0,4013 | 0,8269 | 0,6987 | 0,5098 | 0,6141 |
| IR | 1560 | 409 | 711 | 69 | 371 | 0,7179 | 0,4728 | 0,5244 | 0,9115 | 0,8556 | 0,6502 | 0,7179 |

### 6.2 CI 95% MCC (cluster bootstrap subjek)

| Besaran | Estimasi titik | CI 95% | SE bootstrap |
|---|---|---|---|
| MCC RGB+CLAHE | 0,2522 | [0,1000; 0,4111] | 0,0806 |
| MCC IR | 0,4728 | [0,2726; 0,6621] | 0,0992 |
| Selisih MCC (IR − RGB+CLAHE) | 0,2206 | [−0,0633; 0,5087] | 0,1464 |

Tidak ada iterasi bootstrap dengan penyebut MCC nol.

### 6.3 Klip

| Jalur | Klip benar | Alert benar | Drowsy benar |
|---|---|---|---|
| RGB+CLAHE | 16/26 (0,6154) | 11/13 | 5/13 |
| IR | 19/26 (0,7308) | 13/13 | 6/13 |

### 6.4 MCC per subjek dan konsistensi dengan validasi silang

| Subjek | Fold | MCC CV K07 | MCC video RGB+CLAHE | MCC CV K01 | MCC video IR |
|---|---|---|---|---|---|
| A | 2 | 0,5748 | 0,8597 | 0,4811 | 0,6939 |
| D | 1 | −0,1874 | −0,1397 | 0,5454 | 0,9045 |
| E | 2 | 0,3706 | 0,2584 | 0,7967 | 0,9501 |
| G | 4 | 0,3264 | 0,6083 | 0,4068 | 0,4720 |
| H | 2 | 0,3826 | 0,3488 | 0,2064 | 0,1230 |
| J | 3 | 0,1491 | 0,1601 | 0,1280 | 0,0000* |
| K | 0 | −0,0071 | 0,1564 | 0,3516 | 0,7501 |
| N | 0 | 0,3589 | −0,2268 | 0,6577 | 0,8745 |
| O | 3 | 0,2341 | 0,0534 | 0,3557 | 0,0000* |
| P | 1 | 0,2806 | 0,2673 | 0,3263 | 0,3922 |
| Q | 1 | 0,0427 | 0,0195 | 0,6102 | 0,8307 |
| R | 2 | 0,0194 | 0,4438 | −0,1026 | 0,1601 |
| S | 4 | 0,2475 | 0,5501 | −0,0534 | −0,0834 |

\* Penyebut MCC nol: semua 120 frame diprediksi alert, sehingga MCC ditetapkan 0.

| Jalur | ρ Spearman (n = 13) | p asimtotik (t) | p permutasi |
|---|---|---|---|
| RGB+CLAHE (K07) | 0,4615 | 0,1124 | 0,1130 |
| IR (K01) | 0,8473 | 0,0003 | 0,0006 |

### 6.5 Uji berpasangan MCC per subjek (IR − RGB+CLAHE, eksploratif)

| n | Selisih nol | Kembar | Median selisih | Hodges-Lehmann | T+ | T− | p eksak | p normal | r_rb |
|---|---|---|---|---|---|---|---|---|---|
| 13 | 0 | tidak ada | −0,0534 | 0,2287 | 56 | 35 | 0,4973 | 0,4631 | 0,2308 |

Median selisih dan Hodges-Lehmann berbeda tanda karena sebarannya: 7 selisih negatif berukuran kecil
(|d| ≤ 0,63) dan 6 selisih positif berukuran besar (0,12–1,10).

### 6.6 Stabilitas temporal

| Jalur | Total pergantian | Rerata per klip | Median | Maks (klip) | Klip tanpa pergantian |
|---|---|---|---|---|---|
| RGB+CLAHE | 366 | 14,08 | 16 | 34 (H_D_j9) | 3/26 |
| IR | 189 | 7,27 | 5 | 29 (S_A_j1) | 10/26 |

### 6.7 Perbandingan 5 subjek (lama) vs 13 subjek (baru)

Subset 5 subjek pada run baru identik dengan arsip lama.

| Besaran | Jalur | 5 subjek (lama) | 13 subjek (baru) |
|---|---|---|---|
| Subjek / klip / frame | keduanya | 5 / 10 / 600 | 13 / 26 / 1560 |
| MCC frame | RGB+CLAHE | 0,3213 | 0,2522 |
| MCC frame | IR | 0,5865 | 0,4728 |
| Akurasi klip | RGB+CLAHE | 7/10 = 0,7000 | 16/26 = 0,6154 |
| Akurasi klip | IR | 8/10 = 0,8000 | 19/26 = 0,7308 |
| Total pergantian kelas | RGB+CLAHE | 142 | 366 |
| Total pergantian kelas | IR | 62 | 189 |
| Rerata pergantian per klip | RGB+CLAHE | 14,20 | 14,08 |
| Rerata pergantian per klip | IR | 6,20 | 7,27 |

Total pergantian bergantung pada jumlah klip (10 vs 26), jadi rerata per klip ikut dicantumkan.

## 7. Fase 6 — visualisasi

Gaya mengikuti `visualisasi_video.py` lama: matplotlib Agg, font DejaVu Sans karena Carlito tidak
terpasang. Palet #2a78d6 (RGB + CLAHE) dan #eb6834 (IR) lolos validator palet dataviz (ΔE CVD 24,7). Pada
scatter, kedua jalur juga dibedakan lewat bentuk penanda (lingkaran vs persegi).

| Keluaran | Skrip | Isi |
|---|---|---|
| `gambar\prob_<klip>.png` (26) | `visualisasi_video.py` | prob_drowsy vs waktu, kedua jalur, garis ambang 0,5 |
| `gambar\scatter_mcc_cv_vs_video.png` | `visualisasi_analisis.py` | MCC CV (x) vs MCC video (y) per subjek, garis y = x, label subjek, ρ di legenda |
| `gambar\mcc_per_subjek.png` | `visualisasi_analisis.py` | Batang berpasangan RGB + CLAHE vs IR per subjek, garis MCC = 0, penanda 0\* untuk penyebut nol |
| `video\<klip>.mp4` (26) | `visualisasi_video.py` | Frame RGB + CLAHE dan IR berdampingan, kotak wajah, prob/prediksi, label, garis waktu |
| `video\montase_uji_video_13subjek.mp4` | `visualisasi_video.py` | Kartu pembuka + kartu per subjek + 26 klip |

Video: codec mp4v (openh264 tidak tersedia), 30 fps, setiap frame sampel ditahan 15 frame (durasi = waktu
nyata). Setiap klip 900 frame = 30 s. Montase 24.690 frame = 823 s
(120 frame pembuka + 13 × 90 frame kartu subjek + 26 × 900 frame klip).

Sebelum render, sisa ruang D: 42 GB (perkiraan ±0,53 GB). Hasilnya `video\` berukuran 514 MB: klip
8,8–11,8 MB, montase 270 MB. Frame tampilan dibangkitkan ulang dengan `praproses_frame`, dan status
deteksinya dicek sama dengan `prediksi_per_frame.csv`. Video dan plot probabilitas subjek lama identik
byte dengan arsip `hasil_uji_video\`.

## 8. Catatan metodologis dan penyimpangan

- Penyimpangan yang diwarisi dari run 5 subjek (audit Fase 0): evaluasi pelatihan memakai FP16 autocast,
  sedangkan uji video memakai fp32; IR saat pelatihan hanya diproses bila RGB lolos deteksi; fallback IR
  berupa crop tengah persegi.
- Logika deteksi IR (retry upscale dan fallback) disalin dari `crop-wajah.py:97-108`, karena logika itu
  ada di dalam `proses_sesi()` dan tidak bisa diimpor. Validasi Fase 3 membuktikan hasilnya identik.
- Frame dalam satu klip saling berkorelasi (2 fps, satu label KSS per klip). Karena itu CI memakai subjek
  sebagai unit resample, dan uji berpasangan memakai MCC per subjek (n = 13), bukan frame.
- Docstring `inferensi_video.py` dan `ringkasan_video.py` masih menyebut `hasil_uji_video/`, karena
  salinan hanya diubah sebatas yang ditentukan. Kodenya menulis ke folder ini.
- `analisis_video.py` dijalankan dua kali. Run kedua hanya memperbaiki kolom `n_frame_diprediksi` pada
  baris RERATA `stabilitas_temporal.csv` (sebelumnya berisi total); angka lainnya tidak berubah. Log
  memuat kedua entri.
- `spearman_cv_video.csv` adalah tambahan di luar daftar tabel, agar hasil korelasi tidak dicampur
  dengan tabel per subjek di `konsistensi_cv.csv`.

## 9. Tambahan — video tiga panel tahapan pra-pemrosesan RGB (2026-11-16)

Di luar Fase 2–6. Tujuannya memperlihatkan citra jalur RGB + CLAHE (K07) pada setiap tahap. Tidak ada
parameter baru, checkpoint tidak dibaca, dan keluaran fase lain tidak diubah.

| Keluaran | Isi |
|---|---|
| `video_tiga_panel.py` | Skrip; citra dibangkitkan oleh `praproses_video.praproses_frame` dengan benih `benih_video` yang sama |
| `video_tiga_panel\<klip>.mp4` (26) | Panel 1 RGB bersih + kotak YuNet, panel 2 setelah degradasi Poisson-Gaussian, panel 3 degradasi + CLAHE; baris bawah potongan 224×224 ketiga tahap, rerata intensitas, parameter degradasi (k, a, σ_r) per frame |
| `video_tiga_panel\validasi_tiga_panel.txt`, `validasi_tiga_panel_rinci.csv` | Pemeriksaan terhadap cache pelatihan |
| `video_tiga_panel\pratinjau_K_A_j1.png`, `pratinjau_K_D_j7.png` | Cuplikan satu frame |

Format video sama dengan Fase 6: mp4v, 30 fps, setiap frame sampel ditahan 15 frame (900 frame = 30 s per
klip), kanvas 1368×734. Total 431 MB.

**Pemeriksaan** (semua lulus):

| Pemeriksaan | Hasil |
|---|---|
| Status deteksi RGB = `prediksi_per_frame.csv` (semua frame 2 fps) | 1560/1560 |
| Indeks frame dan kotak wajah = `manifest_wajah.csv` (stempel waktu pelatihan) | 390/390 |
| Frame utuh bersih vs `dataset_siap_latih\frame_penuh\rgb_bersih` | 390/390 identik, selisih maks 0 |
| Frame utuh degradasi vs `frame_penuh\rgb_degradasi` | 390/390 identik, selisih maks 0 |
| Potongan bersih / degradasi / CLAHE vs `crop\rgb_bersih`, `crop\rgb_degradasi`, `crop\rgb_clahe` | 390/390 identik, selisih maks 0 |

Rerata intensitas frame utuh (0–255, 1560 frame): bersih 57,4; degradasi 12,7; degradasi + CLAHE 28,1.

**Lingkungan render:** VM Linux pada laptop (Python 3.10.12, OpenCV 5.0.0, numpy 2.2.6; versi OpenCV dan
numpy sama dengan `.venv`). Torch tidak terpasang di VM, padahal `praproses_video.py` mengimpor
`pelatihan_uldd.py` yang mengimpor torch. Karena itu dipakai stub torch di luar folder proyek, hanya agar
impor berhasil. Skrip ini tidak memanggil fungsi torch apa pun, dan kesamaan piksel dengan cache pelatihan
di atas menunjukkan hasilnya tidak terpengaruh. Di Windows skrip dijalankan langsung:
`..\.venv\Scripts\python.exe video_tiga_panel.py` (atau dengan nama klip sebagai argumen).
Path video di `klip_uji.csv` (Windows) dipetakan relatif ke root UL-DD bila path aslinya tidak ada.

Render dilakukan bertahap (beberapa klip per run). `validasi_tiga_panel_rinci.csv` digabung antar-run, dan
ringkasan beserta catatan log ditulis setelah 26 klip lengkap. Log juga memuat satu entri uji coba awal
(klip K_A_j1 saja) dari versi skrip sebelum perbaikan label teks; angka pemeriksaannya sama.
