# Pasang paket R yang dibutuhkan statistik_art.R (cukup sekali).
#   & "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" pasang_paket.R
#
# C:\Program Files\R\...\library tidak bisa ditulisi tanpa hak admin, dan di Rscript (non-interaktif)
# R tidak menawarkan membuat library pribadi. Karena itu library pribadi (R_LIBS_USER, biasanya
# %LOCALAPPDATA%\R\win-library\<versi>) dibuat di sini. Sesi R berikutnya otomatis memakainya.
lib_pribadi <- strsplit(Sys.getenv("R_LIBS_USER"), .Platform$path.sep)[[1]][1]
dir.create(lib_pribadi, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(lib_pribadi, .libPaths()))
cat("Library pribadi:", normalizePath(lib_pribadi), "\n")

paket <- c("ARTool", "emmeans", "lme4", "car", "pbkrtest")
perlu <- paket[!vapply(paket, requireNamespace, logical(1), quietly = TRUE)]
if (length(perlu)) install.packages(perlu, lib = lib_pribadi, repos = "https://cloud.r-project.org", type = "binary")
for (p in paket) cat(sprintf("%-9s %s\n", p,
                             if (requireNamespace(p, quietly = TRUE)) as.character(packageVersion(p)) else "GAGAL"))
