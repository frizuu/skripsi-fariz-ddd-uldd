# Uji statistik RM3 bagian faktorial (subbab 3.11.2): H3a, H3b, H3c.
#
# ART ANOVA (Wobbrock et al.; ART-C Elkin et al., 2021) pada MCC per subjek,
# rancangan within-subject 6 kondisi citra x 3 arsitektur, subjek sebagai faktor acak:
#   mcc ~ kondisi * arsitektur + (1 | subjek)
# Uji kontras lanjutan ART-C dengan koreksi Holm:
#   - antarkondisi citra: 15 pasangan (m = 15)            -> Tabel 3.22
#   - antararsitektur, seluruh kondisi: 3 pasangan (m = 3) -> Tabel 3.23 (baris atas)
#   - antararsitektur di dalam tiap kondisi: 18 pasangan (m = 18) -> Tabel 3.23 (baris per kondisi)
# Semua kontras dihitung; kolom `dilaporkan_menurut_rencana` menandai mana yang dipakai
# menurut Bab 3 (hanya bila efek yang bersangkutan signifikan).
#
# Hanya membaca mcc_matriks_subjek.csv; keluaran ditulis ke folder `keluaran/` di samping skrip.
#
# Pemakaian (dari folder skrip ini, PowerShell):
#   & "C:\Program Files\R\R-4.x.y\bin\Rscript.exe" statistik_art.R
# atau dengan path masukan lain:
#   & "...\Rscript.exe" statistik_art.R "D:\path\mcc_matriks_subjek.csv"

for (pkg in c("ARTool", "emmeans", "lme4", "car", "pbkrtest")) {
  if (!requireNamespace(pkg, quietly = TRUE))
    stop("Paket R '", pkg, "' belum terpasang. Jalankan pasang_paket.R terlebih dahulu.")
}
if (getRversion() < "4.2.0") stop("Butuh R >= 4.2 (UTF-8 bawaan di Windows).")
suppressPackageStartupMessages({
  library(ARTool)
  library(emmeans)
})
# df Kenward-Roger untuk F (car::Anova) dan kontras (emmeans) pada model lmer.
emm_options(lmer.df = "kenward-roger")

ALPHA <- 0.05

lokasi_skrip <- function() {
  a <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f) == 1) dirname(normalizePath(f)) else getwd()
}
DIR <- lokasi_skrip()
argumen <- commandArgs(trailingOnly = TRUE)
MASUKAN <- if (length(argumen) >= 1) argumen[1] else
  file.path(Sys.getenv("ULDD_ROOT", "D:/Kuliah/Semester 7/Skripsi/Dataset/UL-DD"), "..", "..",
            "Dokumen", "data_bab4", "mcc_matriks_subjek.csv")  # semula DIR + 5 x ".."
KELUARAN <- file.path(DIR, "keluaran")
dir.create(KELUARAN, showWarnings = FALSE, recursive = TRUE)

# ---- Data: matriks 13 subjek x 18 konfigurasi -> format panjang ----
KOND <- c("IR", "RGB", "CLAHE", "ZeroDCE", "SCI", "RUAS")
KOND_NAMA <- c(IR = "IR", RGB = "RGB tanpa pengolahan", CLAHE = "RGB + CLAHE",
               ZeroDCE = "RGB + Zero-DCE++", SCI = "RGB + SCI", RUAS = "RGB + RUAS")
ARS <- c("MNV4", "FastViT", "EffViT")
ARS_NAMA <- c(MNV4 = "MobileNetV4-Conv-S", FastViT = "FastViT-T8", EffViT = "EfficientViT-M0")

lebar <- read.csv(normalizePath(MASUKAN), check.names = FALSE, stringsAsFactors = FALSE)
kode <- sprintf("K%02d", 1:18)
stopifnot(all(kode %in% names(lebar)), "subjek" %in% names(lebar))
panjang <- do.call(rbind, lapply(1:18, function(i) data.frame(
  subjek = lebar$subjek, kode = kode[i],
  kondisi = KOND[(i - 1) %/% 3 + 1], arsitektur = ARS[(i - 1) %% 3 + 1],
  mcc = lebar[[kode[i]]], stringsAsFactors = FALSE)))
stopifnot(!anyNA(panjang$mcc))
panjang$subjek <- factor(panjang$subjek)
panjang$kondisi <- factor(panjang$kondisi, levels = KOND)
panjang$arsitektur <- factor(panjang$arsitektur, levels = ARS)
n_subjek <- nlevels(panjang$subjek)
stopifnot(nrow(panjang) == n_subjek * 18, all(table(panjang$subjek) == 18))
write.csv(panjang, file.path(KELUARAN, "mcc_panjang.csv"), row.names = FALSE)

# ---- ART ANOVA ----
m <- art(mcc ~ kondisi * arsitektur + (1 | subjek), data = panjang)

# Pemeriksaan kebenaran ART (Wobbrock et al., 2011): jumlah kolom respons yang diselaraskan ~ 0,
# dan F ANOVA pada respons yang diselaraskan untuk efek selain efek target ~ 0.
capture.output(summary(m), file = file.path(KELUARAN, "pemeriksaan_penyelarasan_art.txt"))

a <- as.data.frame(anova(m))
kol_p <- grep("^Pr", names(a), value = TRUE)[1]
if (!all(c("Term", "F", "Df", "Df.res") %in% names(a)) || is.na(kol_p))
  stop("Kolom tabel ANOVA tidak dikenali: ", paste(names(a), collapse = ", "))
a$Term <- as.character(a$Term)
a$hipotesis <- c(kondisi = "3a", arsitektur = "3b", `kondisi:arsitektur` = "3c")[as.character(a$Term)]
a$keputusan <- ifelse(a[[kol_p]] < ALPHA, "Tolak H0", "Gagal tolak H0")
write.csv(a, file.path(KELUARAN, "tabel_3_18_art_anova.csv"), row.names = FALSE)
p_efek <- setNames(a[[kol_p]], as.character(a$Term))

# ---- Bantuan ----
bersih <- function(s) trimws(gsub("[()]", "", s))
pisah_kontras <- function(lbl) {             # "A - B" -> c("A", "B")
  bagian <- strsplit(as.character(lbl), " - ", fixed = TRUE)[[1]]
  stopifnot(length(bagian) == 2)
  bersih(bagian)
}
pisah_sel <- function(sel) {                 # "IR MNV4" / "IR,MNV4" -> c("IR", "MNV4")
  bagian <- strsplit(sel, "[ ,]+")[[1]]
  stopifnot(length(bagian) == 2)
  bagian
}
# Rerata MCC per subjek per level (dirata-rata terhadap faktor lain), untuk median selisih MCC.
rerata_subjek <- function(faktor) tapply(panjang$mcc, list(panjang$subjek, panjang[[faktor]]), mean)
lengkapi <- function(df, m_holm) {
  df$p_holm <- p.adjust(df$p.value, method = "holm")
  stopifnot(nrow(df) == m_holm)
  df$keputusan <- ifelse(df$p_holm < ALPHA, "Berbeda signifikan", "Tidak berbeda signifikan")
  df
}

# ---- ART-C antarkondisi citra (15 pasangan, Holm m = 15) ----
ck <- as.data.frame(art.con(m, "kondisi", adjust = "none"))
rs <- rerata_subjek("kondisi")
ck$kiri <- sapply(ck$contrast, function(x) pisah_kontras(x)[1])
ck$kanan <- sapply(ck$contrast, function(x) pisah_kontras(x)[2])
ck$kelompok <- ifelse(ck$kiri == "IR" | ck$kanan == "IR", "Modalitas",
                      ifelse(ck$kiri == "RGB" | ck$kanan == "RGB", "Efek enhancement", "Antarmetode enhancement"))
ck$pasangan <- paste(KOND_NAMA[ck$kiri], "–", KOND_NAMA[ck$kanan])
ck$median_selisih_mcc <- mapply(function(x, y) median(rs[, x] - rs[, y]), ck$kiri, ck$kanan)
ck <- lengkapi(ck, 15)
ck$dilaporkan_menurut_rencana <- p_efek[["kondisi"]] < ALPHA
ck <- ck[order(match(ck$kelompok, c("Modalitas", "Efek enhancement", "Antarmetode enhancement"))), ]
write.csv(ck, file.path(KELUARAN, "tabel_3_19_artc_kondisi.csv"), row.names = FALSE)

# ---- ART-C antararsitektur, seluruh kondisi (3 pasangan, Holm m = 3) ----
ca <- as.data.frame(art.con(m, "arsitektur", adjust = "none"))
rs <- rerata_subjek("arsitektur")
ca$kiri <- sapply(ca$contrast, function(x) pisah_kontras(x)[1])
ca$kanan <- sapply(ca$contrast, function(x) pisah_kontras(x)[2])
ca$lingkup <- "Seluruh kondisi citra"
ca$pasangan <- paste(ARS_NAMA[ca$kiri], "–", ARS_NAMA[ca$kanan])
ca$median_selisih_mcc <- mapply(function(x, y) median(rs[, x] - rs[, y]), ca$kiri, ca$kanan)
ca <- lengkapi(ca, 3)
ca$dilaporkan_menurut_rencana <- p_efek[["arsitektur"]] < ALPHA

# ---- ART-C antararsitektur di dalam tiap kondisi (18 pasangan dari 153, Holm m = 18) ----
ci <- as.data.frame(art.con(m, "kondisi:arsitektur", adjust = "none"))
sel <- lapply(as.character(ci$contrast), function(x) lapply(pisah_kontras(x), pisah_sel))
sama <- sapply(sel, function(s) s[[1]][1] == s[[2]][1])
ci <- ci[sama, ]
sel <- sel[sama]
ci$kondisi <- sapply(sel, function(s) s[[1]][1])
ci$kiri <- sapply(sel, function(s) s[[1]][2])
ci$kanan <- sapply(sel, function(s) s[[2]][2])
ci$lingkup <- KOND_NAMA[ci$kondisi]
ci$pasangan <- paste(ARS_NAMA[ci$kiri], "–", ARS_NAMA[ci$kanan])
ci$median_selisih_mcc <- mapply(function(k, x, y) {
  vx <- panjang$mcc[panjang$kondisi == k & panjang$arsitektur == x]
  vy <- panjang$mcc[panjang$kondisi == k & panjang$arsitektur == y]
  sx <- panjang$subjek[panjang$kondisi == k & panjang$arsitektur == x]
  sy <- panjang$subjek[panjang$kondisi == k & panjang$arsitektur == y]
  median(vx[order(sx)] - vy[order(sy)])
}, ci$kondisi, ci$kiri, ci$kanan)
ci <- lengkapi(ci, 18)
ci$dilaporkan_menurut_rencana <- p_efek[["kondisi:arsitektur"]] < ALPHA
ci <- ci[order(match(ci$kondisi, KOND)), ]

kolom <- c("lingkup", "pasangan", "median_selisih_mcc", "estimate", "SE", "df", "t.ratio",
           "p.value", "p_holm", "keputusan", "dilaporkan_menurut_rencana")
write.csv(rbind(ca[, kolom], ci[, kolom]), file.path(KELUARAN, "tabel_3_20_artc_arsitektur.csv"), row.names = FALSE)

# ---- Ringkasan siap salin (koma desimal) ----
koma <- function(x, d = 3) gsub("-", "−", gsub(".", ",", formatC(x, format = "f", digits = d), fixed = TRUE))
koma_p <- function(p) ifelse(p < 0.001, "< 0,001", koma(p, 3))
L <- c(sprintf("ART ANOVA mcc ~ kondisi * arsitektur + (1|subjek); n = %d subjek; α = 0,05", n_subjek),
       strrep("=", 72), "Tabel 3.18")
for (i in seq_len(nrow(a))) {
  L <- c(L, sprintf("  %-20s H%s  F = %s; df1 = %s; df2 = %s; p = %s -> %s",
                    a$Term[i], a$hipotesis[i], koma(a$F[i], 3), a$Df[i], koma(a$Df.res[i], 1),
                    koma_p(a[[kol_p]][i]), a$keputusan[i]))
}
tulis_kontras <- function(df, judul, kol_lingkup) {
  out <- c("", judul)
  for (i in seq_len(nrow(df))) {
    out <- c(out, sprintf("  %-24s %-42s med Δ = %7s; t = %7s; df = %6s; p Holm = %8s  %s",
                          df[[kol_lingkup]][i], df$pasangan[i], koma(df$median_selisih_mcc[i]),
                          koma(df$t.ratio[i], 3), koma(df$df[i], 1), koma_p(df$p_holm[i]),
                          ifelse(df$p_holm[i] < ALPHA, "*", "")))
  }
  out
}
L <- c(L, tulis_kontras(ck, sprintf("Tabel 3.19 ART-C antarkondisi (Holm m = 15)%s",
                                    ifelse(p_efek[["kondisi"]] < ALPHA, "", " [H3a tidak signifikan: hanya pelengkap]")), "kelompok"))
L <- c(L, tulis_kontras(ca, sprintf("Tabel 3.20a ART-C antararsitektur, seluruh kondisi (Holm m = 3)%s",
                                    ifelse(p_efek[["arsitektur"]] < ALPHA, "", " [H3b tidak signifikan: hanya pelengkap]")), "lingkup"))
L <- c(L, tulis_kontras(ci, sprintf("Tabel 3.20b ART-C antararsitektur di dalam kondisi (Holm m = 18)%s",
                                    ifelse(p_efek[["kondisi:arsitektur"]] < ALPHA, "", " [H3c tidak signifikan: hanya pelengkap]")), "lingkup"))
L <- c(L, "", "  * = berbeda signifikan setelah koreksi Holm",
       "  med Δ = median selisih MCC per subjek (kiri − kanan); t dan df dari ART-C (skala peringkat, df Kenward-Roger)")
con <- file(file.path(KELUARAN, "ringkasan_art.txt"), open = "w", encoding = "UTF-8")
writeLines(L, con)
close(con)
writeLines(capture.output(sessionInfo()), file.path(KELUARAN, "lingkungan_r.txt"))
cat(L, sep = "\n")
cat("\nKeluaran ditulis ke", normalizePath(KELUARAN), "\n")
