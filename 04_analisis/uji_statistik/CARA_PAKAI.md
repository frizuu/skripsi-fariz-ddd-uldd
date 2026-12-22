# Uji Statistik RM3 (subbab 3.11): cara pakai

> **Catatan repo.** Nomor tabel/persamaan di bawah sudah disesuaikan dengan naskah akhir. Nama berkas keluaran
> (`tabel_3_18_…` s.d. `tabel_3_23_…`) masih mengikuti penomoran draf lama dan sengaja tidak diubah, karena
> nama itu ditulis oleh kode. Padanannya: 3_18→Tabel 3.21/6.21, 3_19→3.22/6.22, 3_20→3.23/6.23, 3_21→3.24/6.24,
> 3_22→3.25/6.25, 3_23→3.28 (lihat juga `04_analisis/peringkat_gabungan/` untuk Tabel 6.26–6.28).
> Salinan seluruh keluaran yang dipakai di naskah ada di `hasil/bab6/uji_statistik/`.

Folder ini berisi dua skrip yang **saling bebas**, jadi boleh dijalankan dengan urutan apa saja. Keduanya hanya membaca
dua berkas ringkasan dan menulis hasil ke `keluaran/`. Tidak ada data proyek yang diubah.

| Skrip | Bahasa | Menjawab | Tabel naskah |
|---|---|---|---|
| `statistik_art.R` | R (ARTool) | H3a efek kondisi citra, H3b efek arsitektur, H3c interaksi, plus ART-C dengan koreksi Holm | 3.21, 3.22, 3.23 |
| `statistik_friedman.py` | Python | H3d Friedman + Kendall W, Wilcoxon j* vs 17 konfigurasi (Holm), kelompok setara 𝒦, peringkat gabungan, Pareto, diagram kotak MCC | 3.24, 3.25, 3.28, Gambar 6.6–6.7 |

**Masukan** (sudah ada, tidak perlu disiapkan):
- `<ULDD_ROOT>\..\..\Dokumen\data_bab4\mcc_matriks_subjek.csv`: MCC per subjek, 13 subjek × 18 konfigurasi
  (salinan: `hasil/bab6/deskriptif/mcc_matriks_subjek.csv`)
- `<ULDD_ROOT>\Train_Model\analisis\kompleksitas_klasifikasi\kompleksitas_konfigurasi.csv`: latensi CPU total (khusus skrip Python)
  (salinan: `hasil/bab6/kompleksitas_klasifikasi/kompleksitas_konfigurasi.csv`)

`ULDD_ROOT` bawaan = `D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD`. Masukan lain dapat diberikan lewat argumen
(`statistik_art.R <mcc.csv>`, `statistik_friedman.py --mcc … --kompleksitas … --keluaran …`).

---

## 1. Kebutuhan perangkat lunak

### Python (sudah terpasang, tidak perlu memasang apa pun)
Skrip memakai venv proyek `UL-DD\.venv`:

| Paket | Versi di venv |
|---|---|
| Python | 3.10.0 |
| numpy | 2.2.6 |
| pandas | 2.3.3 |
| scipy | 1.15.3 |
| matplotlib | 3.10.9 |

### R (belum terpasang, perlu dipasang sekali)
| Komponen | Versi | Keterangan |
|---|---|---|
| R untuk Windows | **≥ 4.2** (pakai rilis terbaru di CRAN) | https://cloud.r-project.org/bin/windows/base/. RStudio dan Rtools tidak wajib. |
| ARTool | terbaru | ART ANOVA dan ART-C (Elkin et al., 2021) |
| emmeans | terbaru | Mesin uji kontras ART-C |
| lme4 | terbaru | Model campuran `(1 \| subjek)` |
| car | terbaru | Tabel F tipe III |
| pbkrtest | terbaru | df Kenward-Roger. **Wajib**: skrip berhenti bila paket ini belum ada |

---

## 2. Langkah menjalankan (PowerShell)

```powershell
cd 04_analisis\uji_statistik

# (a) Sekali saja, setelah R terpasang. Ganti 4.x.y dengan versi R Anda.
& "C:\Program Files\R\R-4.x.y\bin\Rscript.exe" pasang_paket.R

# (b) ART ANOVA + ART-C (H3a–H3c)
& "C:\Program Files\R\R-4.x.y\bin\Rscript.exe" statistik_art.R

# (c) Friedman, Wilcoxon, peringkat gabungan, Pareto, diagram kotak (H3d + RM3)
python statistik_friedman.py
```

Untuk mencari path Rscript: `Get-ChildItem "C:\Program Files\R" -Recurse -Filter Rscript.exe`.
Kedua skrip selesai dalam hitungan detik. Hasilnya juga dicetak ke layar.

**Alternatif bila tidak ingin memasang R di laptop:** buka Colab, pilih *Runtime → Change runtime type → R*, lalu
unggah `statistik_art.R`, `pasang_paket.R`, dan `mcc_matriks_subjek.csv`. Setelah itu jalankan di satu sel:
```r
system("Rscript pasang_paket.R"); system("Rscript statistik_art.R mcc_matriks_subjek.csv")
```
Unduh folder `keluaran/` dari panel berkas Colab.

---

## 3. Keluaran (`keluaran/`)

| Berkas | Isi | Dipakai untuk |
|---|---|---|
| `ringkasan_art.txt` | Ringkasan ART siap salin (koma desimal) | Bab 6 |
| `tabel_3_18_art_anova.csv` | F, df1, df2, p, keputusan H3a/H3b/H3c | Tabel 3.21 / 6.21 |
| `tabel_3_19_artc_kondisi.csv` | 15 pasangan kondisi: median Δ MCC, t, df, p, p Holm | Tabel 3.22 / 6.22 |
| `tabel_3_20_artc_arsitektur.csv` | 3 pasangan (seluruh kondisi) + 18 pasangan (per kondisi) | Tabel 3.23 / 6.23 |
| `pemeriksaan_penyelarasan_art.txt` | Pemeriksaan kebenaran ART: jumlah kolom dan F respons selaras harus ≈ 0 | Lampiran / validitas |
| `mcc_panjang.csv`, `lingkungan_r.txt` | Data format panjang dan versi R/paket | Reproduksibilitas |
| `ringkasan_friedman_wilcoxon.txt` | Ringkasan Friedman, Wilcoxon, peringkat gabungan siap salin | Bab 6 |
| `tabel_3_21_rerata_peringkat_friedman.csv` | Matriks 6 × 3 rerata peringkat MCC | Tabel 3.24 / 6.24 |
| `friedman_ringkasan.json` | χ²F, df, p, W Kendall, j*, anggota 𝒦 | Tabel 3.24–3.25 / 6.24–6.25 |
| `tabel_3_22_wilcoxon_jstar.csv` | Median Δ, T, r_rb, p, p Holm, metode (eksak/normal) | Tabel 3.25 / 6.25 |
| `tabel_3_23_peringkat_gabungan.csv` | Peringkat 1–18, anggota 𝒦, latensi, optimal Pareto | urutan latensi (bukan skor S); Tabel 6.28 dihasilkan `peringkat_gabungan.py` |
| `gambar_diagram_kotak_mcc.png` | Diagram kotak MCC per subjek, 18 konfigurasi (300 dpi) | Gambar 6.6 |
| `gambar_pareto_mcc_latensi.png` | Median MCC vs latensi CPU total, batas Pareto (300 dpi) | Gambar 6.7 |
| `lingkungan_python.json` | Versi paket Python | Reproduksibilitas |

Kedua berkas `ringkasan_*.txt` memuat angka siap salin (koma desimal) untuk Bab 6.

---

## 4. Keputusan metodologis yang dikodekan (sesuai Bab 3 v3)

- **α = 0,05**, unit analisis MCC per subjek, n = 13 (subjek dua kelas).
- **ART:** `mcc ~ kondisi * arsitektur + (1 | subjek)`. F tipe III dengan df Kenward-Roger. Kontras ART-C memakai
  `adjust = "none"`, lalu Holm diterapkan sendiri per keluarga: m = 15 (kondisi), m = 3 (arsitektur), m = 18
  (arsitektur di dalam tiap kondisi, diambil dari 153 kontras sel). Semua kontras tetap dihitung. Kolom
  `dilaporkan_menurut_rencana` = TRUE hanya bila efek induknya signifikan, sesuai Bab 3.
- **Median selisih MCC** dihitung dari MCC asli dengan arah kiri − kanan sesuai label kontras. Untuk efek utama,
  MCC per subjek dirata-rata dulu terhadap faktor lain. Nilai t dan df berasal dari ART-C (skala peringkat), jadi
  estimasinya tidak dalam satuan MCC.
- **Friedman:** peringkat 1 = MCC tertinggi, nilai kembar memakai peringkat rata-rata. χ²F dari scipy (terkoreksi
  kembar) juga dibandingkan dengan Persamaan 3.26. W = χ²F / (n(k − 1)).
- **j\*** = rerata peringkat terkecil (Pers. 3.31). Bila seri, dipilih median MCC tertinggi, dan seri itu dicatat di
  ringkasan.
- **Wilcoxon:** dua sisi, selisih nol dibuang, uji eksak bila tanpa nilai kembar dan pendekatan normal (tanpa koreksi
  kontinuitas) bila ada. T = min(T⁺, T⁻), r_rb = (T⁺ − T⁻)/(T⁺ + T⁻), Holm m = 17.
- **𝒦:** bila Friedman signifikan, 𝒦 = {j\*} ∪ {j : p_Holm ≥ 0,05}. Bila tidak signifikan, 𝒦 = seluruh 18 konfigurasi.
  Di dalam 𝒦 diurutkan berdasarkan latensi CPU total (seri dipecah dengan rerata peringkat). Di luar 𝒦 diurutkan
  berdasarkan rerata peringkat. (Urutan ini adalah urutan sementara `statistik_friedman.py`. Peringkat akhir menurut
  skor S, Pers. 3.33–3.34, dihitung oleh `04_analisis/peringkat_gabungan/peringkat_gabungan.py`.)
- **Pareto:** j optimal bila tidak ada i dengan M̃ᵢ ≥ M̃ⱼ dan Tᵢ ≤ Tⱼ yang salah satunya tegas. Sesuai Persamaan 3.35
  naskah akhir: (M̃ᵢ ≥ M̃ⱼ ∧ Tᵢ ≤ Tⱼ) ∧ (M̃ᵢ > M̃ⱼ ∨ Tᵢ < Tⱼ).
