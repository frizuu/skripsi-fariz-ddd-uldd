# -*- coding: utf-8 -*-
"""
FASE 5 - Analisis uji video 13 subjek (angka saja, tanpa interpretasi).

Positif = drowsy (label 1). Frame RGB tanpa wajah (prob NaN) tidak ikut dihitung.

  1. ringkasan_klip.csv        : salinan keluaran ringkasan_video.py (keputusan klip = rerata prob >= 0,5)
  2. metrik_frame_jalur.csv    : confusion matrix + metrik per jalur (frame digabung)
  3. metrik_frame_subjek.csv   : idem per subjek x jalur. MCC = 0 bila penyebut 0 (ditandai);
                                 presisi = NaN bila TP+FP = 0 (ditandai)
  4. ci_bootstrap_mcc.csv      : cluster bootstrap subjek (resample 13 subjek dengan pengembalian, frame
                                 subjek terpilih digabung), 10.000 iterasi, benih 2026, persentil 2,5/97,5.
                                 Resample yang sama untuk kedua jalur -> selisih MCC berpasangan.
  5. stabilitas_temporal.csv   : jumlah pergantian kelas prediksi antar-frame berurutan per klip x jalur
                                 (baris TOTAL dan RERATA per jalur)
  6. konsistensi_cv.csv        : MCC video per subjek vs MCC validasi silang (mcc_panjang.csv, MNV4;
                                 K01 = IR, K07 = CLAHE); spearman_cv_video.csv: rho dan p per jalur
  7. uji_berpasangan_video.csv : Wilcoxon signed-rank MCC per subjek (IR - RGB+CLAHE), rank-biserial
                                 berpasangan, Hodges-Lehmann. Eksploratif, satu perbandingan (tanpa Holm).
  8. ringkasan_analisis.txt    : semua angka utama + perbandingan 5 subjek (lama) vs 13 subjek (baru)

Wilcoxon mengikuti statistik_friedman.wilcoxon_berpasangan (Pers. 3.28-3.29): selisih nol dikeluarkan
(zero_method 'wilcox'), peringkat |d| dengan rata-rata untuk kembar. p eksak: tanpa kembar = scipy exact;
dengan kembar = distribusi permutasi eksak atas 2^n tanda pada midrank (p normal tetap dilaporkan).
"""
import itertools
import shutil
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD")) / "hasil_uji_video_13subjek"  # semula Path(__file__).resolve().parent
ANALISIS = OUT / "analisis"
LAMA = OUT.parent / "hasil_uji_video"                      # arsip 5 subjek, baca-saja
MCC_CV = OUT.parent / "Train_Model" / "analisis" / "uji_statistik" / "keluaran" / "mcc_panjang.csv"
KODE_CV = {"ir": "K01", "rgb_clahe": "K07"}
NAMA = {"rgb_clahe": "RGB+CLAHE", "ir": "IR"}
JALUR = ["rgb_clahe", "ir"]
N_BOOT, BENIH = 10_000, 2026


def log(teks):
    with open(OUT / "log_uji_video.txt", "a", encoding="utf-8") as f:
        f.write(teks + "\n")
    print(teks, flush=True)


# ============================================================================ metrik
def hitung(y, p):
    y, p = np.asarray(y, int), np.asarray(p, int)
    return dict(TP=int(((y == 1) & (p == 1)).sum()), TN=int(((y == 0) & (p == 0)).sum()),
                FP=int(((y == 0) & (p == 1)).sum()), FN=int(((y == 1) & (p == 0)).sum()))


def mcc_dari(tp, tn, fp, fn):
    """Bisa vektor. MCC = 0 bila penyebut 0."""
    tp, tn, fp, fn = (np.asarray(v, float) for v in (tp, tn, fp, fn))
    pen = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(pen > 0, (tp * tn - fp * fn) / np.where(pen > 0, pen, 1), 0.0)


def metrik(c):
    tp, tn, fp, fn = c["TP"], c["TN"], c["FP"], c["FN"]
    n = tp + tn + fp + fn
    bagi = lambda a, b: a / b if b > 0 else np.nan  # noqa: E731
    sens, spes = bagi(tp, tp + fn), bagi(tn, tn + fp)
    return dict(n=n, **c, akurasi=bagi(tp + tn, n), mcc=float(mcc_dari(tp, tn, fp, fn)),
                sensitivitas=sens, spesifisitas=spes, presisi=bagi(tp, tp + fp), f1=bagi(2 * tp, 2 * tp + fp + fn),
                balanced_accuracy=(sens + spes) / 2,
                mcc_penyebut_nol=bool((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) == 0),
                presisi_tak_terdefinisi=bool(tp + fp == 0))


def pergantian(df):
    """Jumlah pergantian kelas prediksi antar-frame berurutan (frame tanpa prediksi dilewati)."""
    baris = []
    for (klip_id, jalur), g in df.groupby(["klip_id", "jalur"], sort=False):
        p = g.sort_values("timestamp_s").prediksi.dropna().astype(int).to_numpy()
        baris.append(dict(klip_id=klip_id, subjek=g.subjek.iloc[0], sesi=g.sesi.iloc[0], label=int(g.label.iloc[0]),
                          jalur=jalur, n_frame_diprediksi=len(p), n_pergantian=int((np.diff(p) != 0).sum())))
    return pd.DataFrame(baris)


# ============================================================================ statistik
def wilcoxon_eksak(d):
    d = np.asarray(d, float)
    nz = d[d != 0]
    n_eff = len(nz)
    rk = stats.rankdata(np.abs(nz))
    t_plus, t_minus = float(rk[nz > 0].sum()), float(rk[nz < 0].sum())
    ada_kembar = len(np.unique(np.abs(nz))) < n_eff
    # distribusi eksak T+ di bawah H0: semua 2^n kombinasi tanda pada peringkat (midrank bila kembar)
    tanda = np.array(list(itertools.product((0, 1), repeat=n_eff)), float)
    dist = tanda @ rk
    pusat = rk.sum() / 2
    p_permutasi = float(np.mean(np.abs(dist - pusat) >= abs(t_plus - pusat) - 1e-9))
    if ada_kembar:
        p_eksak, metode = p_permutasi, "eksak permutasi 2^n tanda atas midrank (ada kembar)"
    else:
        p_eksak = float(stats.wilcoxon(nz, alternative="two-sided", method="exact").pvalue)
        metode = "eksak (scipy, tanpa kembar)"
    p_normal = float(stats.wilcoxon(nz, alternative="two-sided", method="approx").pvalue)
    walsh = [(d[i] + d[j]) / 2 for i in range(len(d)) for j in range(i, len(d))]
    return dict(n_subjek=len(d), n_nol=int((d == 0).sum()), n_efektif=n_eff, ada_kembar=ada_kembar,
                n_kelompok_kembar=int(sum(c > 1 for c in pd.Series(np.abs(nz)).value_counts())),
                median_selisih=float(np.median(d)), T_plus=t_plus, T_minus=t_minus, T=min(t_plus, t_minus),
                p_eksak=p_eksak, metode_p=metode, p_permutasi_eksak=p_permutasi, p_normal=p_normal,
                r_rb=(t_plus - t_minus) / (t_plus + t_minus) if n_eff else np.nan,
                hodges_lehmann=float(np.median(walsh)), n_rerata_walsh=len(walsh),
                penanganan_nol="selisih nol dikeluarkan (zero_method='wilcox', Pers. 3.20-3.21 skripsi)",
                penanganan_kembar="peringkat rata-rata (midrank); p eksak dari enumerasi semua tanda")


def bootstrap(hitungan_subjek):
    """hitungan_subjek: {jalur: array [n_subjek, 4] (TP, TN, FP, FN)}, urutan subjek sama."""
    n = next(iter(hitungan_subjek.values())).shape[0]
    rng = np.random.default_rng(BENIH)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    bobot = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)
    mcc, nol = {}, {}
    for j, c in hitungan_subjek.items():
        s = bobot @ c
        mcc[j] = mcc_dari(*s.T)
        nol[j] = int((np.prod(np.stack([s[:, 0] + s[:, 2], s[:, 0] + s[:, 3], s[:, 1] + s[:, 2],
                                         s[:, 1] + s[:, 3]]), 0) == 0).sum())
    return mcc, nol


# ============================================================================ utama
def main():
    ANALISIS.mkdir(exist_ok=True)
    df = pd.read_csv(OUT / "prediksi_per_frame.csv")
    klip = pd.read_csv(OUT / "klip_uji.csv")
    fold = klip.groupby("subjek").fold_uji.first()
    subjek = sorted(df.subjek.unique())
    dp = df.dropna(subset=["prediksi"])

    # 1. ringkasan klip
    shutil.copyfile(OUT / "ringkasan_klip.csv", ANALISIS / "ringkasan_klip.csv")
    rk = pd.read_csv(ANALISIS / "ringkasan_klip.csv")

    # 2. metrik per jalur
    mj = pd.DataFrame([dict(jalur=j, **metrik(hitung(g.label, g.prediksi))) for j, g in dp.groupby("jalur")])
    mj = mj.set_index("jalur").loc[JALUR].reset_index()
    mj.to_csv(ANALISIS / "metrik_frame_jalur.csv", index=False)

    # 3. metrik per subjek x jalur
    ms = pd.DataFrame([dict(subjek=s, fold_uji=int(fold[s]), jalur=j, **metrik(hitung(g.label, g.prediksi)))
                       for (s, j), g in dp.groupby(["subjek", "jalur"])])
    ms = ms.sort_values(["subjek", "jalur"], key=lambda x: x.map({"rgb_clahe": 0, "ir": 1}) if x.name == "jalur" else x)
    ms.to_csv(ANALISIS / "metrik_frame_subjek.csv", index=False)

    # 4. bootstrap
    hs = {j: ms[ms.jalur == j].set_index("subjek").loc[subjek, ["TP", "TN", "FP", "FN"]].to_numpy(float) for j in JALUR}
    mcc_b, nol_b = bootstrap(hs)
    titik = mj.set_index("jalur").mcc
    besaran = [(f"MCC {NAMA[j]}", j, titik[j], mcc_b[j], nol_b[j]) for j in JALUR]
    besaran.append(("selisih MCC (IR - RGB+CLAHE)", "ir - rgb_clahe", titik["ir"] - titik["rgb_clahe"],
                    mcc_b["ir"] - mcc_b["rgb_clahe"], max(nol_b.values())))
    ci = pd.DataFrame([dict(besaran=b, jalur=j, estimasi_titik=t, rerata_bootstrap=v.mean(), se_bootstrap=v.std(ddof=1),
                            ci95_bawah=np.percentile(v, 2.5), ci95_atas=np.percentile(v, 97.5),
                            n_iterasi=N_BOOT, n_subjek=len(subjek), unit_resample="subjek", benih=BENIH,
                            metode="persentil", n_iterasi_mcc_penyebut_nol=nl)
                       for b, j, t, v, nl in besaran])
    ci.to_csv(ANALISIS / "ci_bootstrap_mcc.csv", index=False)

    # 5. stabilitas temporal
    st = pergantian(df)
    ringkas = [dict(klip_id=lbl, jalur=j, n_frame_diprediksi=fn(g.n_frame_diprediksi),
                    n_pergantian=fn(g.n_pergantian)) for j, g in st.groupby("jalur")
               for lbl, fn in (("TOTAL", lambda x: int(x.sum())), ("RERATA", lambda x: round(x.mean(), 4)))]
    st_out = pd.concat([st, pd.DataFrame(ringkas)], ignore_index=True)
    st_out.to_csv(ANALISIS / "stabilitas_temporal.csv", index=False)

    # 6. konsistensi CV
    cv = pd.read_csv(MCC_CV)
    cv = cv[(cv.arsitektur == "MNV4") & cv.kode.isin(KODE_CV.values())]
    kons = []
    for j in JALUR:
        c = cv[cv.kode == KODE_CV[j]].set_index("subjek")
        v = ms[ms.jalur == j].set_index("subjek")
        for s in subjek:
            kons.append(dict(subjek=s, fold_uji=int(fold[s]), jalur=j, kode_cv=KODE_CV[j],
                             kondisi_cv=c.loc[s, "kondisi"], mcc_cv=c.loc[s, "mcc"], mcc_video=v.loc[s, "mcc"],
                             selisih_video_min_cv=v.loc[s, "mcc"] - c.loc[s, "mcc"],
                             mcc_video_penyebut_nol=v.loc[s, "mcc_penyebut_nol"]))
    kons = pd.DataFrame(kons)
    kons.to_csv(ANALISIS / "konsistensi_cv.csv", index=False)
    sp = []
    for j, g in kons.groupby("jalur", sort=False):
        r = stats.spearmanr(g.mcc_cv, g.mcc_video)
        perm = stats.permutation_test((g.mcc_cv.to_numpy(),),
                                      lambda x: stats.spearmanr(x, g.mcc_video).statistic,
                                      permutation_type="pairings", n_resamples=N_BOOT, alternative="two-sided",
                                      rng=np.random.default_rng(BENIH))
        sp.append(dict(jalur=j, kode_cv=KODE_CV[j], n=len(g), rho=r.statistic, p_asimtotik_t=r.pvalue,
                       p_permutasi=perm.pvalue, n_permutasi=N_BOOT, benih=BENIH))
    sp = pd.DataFrame(sp)
    sp.to_csv(ANALISIS / "spearman_cv_video.csv", index=False)

    # 7. uji berpasangan
    v = ms.pivot(index="subjek", columns="jalur", values="mcc").loc[subjek]
    w = wilcoxon_eksak(v.ir - v.rgb_clahe)
    ub = pd.DataFrame([dict(perbandingan="IR - RGB+CLAHE", besaran="MCC frame per subjek", **w,
                            koreksi_ganda="tidak ada (satu perbandingan)", status="eksploratif")])
    ub.to_csv(ANALISIS / "uji_berpasangan_video.csv", index=False)

    # 8. pembanding 5 subjek (arsip lama)
    df5 = pd.read_csv(LAMA / "prediksi_per_frame.csv")
    rk5 = pd.read_csv(LAMA / "ringkasan_klip.csv")
    st5 = pergantian(df5)
    subset_sama = df[df.klip_id.isin(df5.klip_id)][df5.columns].reset_index(drop=True).sort_values(
        ["klip_id", "jalur", "timestamp_s"]).reset_index(drop=True).equals(
        df5.sort_values(["klip_id", "jalur", "timestamp_s"]).reset_index(drop=True))

    def bandingkan(dfx, rkx, stx):
        hasil = {}
        for j in JALUR:
            g = dfx[dfx.jalur == j].dropna(subset=["prediksi"])
            r, s = rkx[rkx.jalur == j], stx[stx.jalur == j]
            hasil[j] = dict(subjek=dfx.subjek.nunique(), klip=len(r), frame=len(g),
                            mcc=float(metrik(hitung(g.label, g.prediksi))["mcc"]),
                            klip_benar=int(r.benar.sum()), akurasi_klip=r.benar.mean(),
                            pergantian_total=int(s.n_pergantian.sum()), pergantian_rerata=s.n_pergantian.mean())
        return hasil

    b5, b13 = bandingkan(df5, rk5, st5), bandingkan(df, rk, st)

    # ---------------------------------------------------------------- ringkasan_analisis.txt
    f = lambda x, d=4: "NaN" if pd.isna(x) else f"{x:.{d}f}"  # noqa: E731
    L = ["RINGKASAN ANALISIS UJI VIDEO 13 SUBJEK", "=" * 78, time.strftime("%Y-%m-%d %H:%M:%S"),
         f"Data: {len(df)} baris prediksi, {df.klip_id.nunique()} klip, {len(subjek)} subjek ({', '.join(subjek)}), "
         f"{len(dp)} frame diprediksi, frame RGB tanpa wajah {int(df.prediksi.isna().sum())}",
         "Positif = drowsy (label 1). Ambang 0,5. MobileNetV4-Conv-S, checkpoint fold uji subjek.", ""]
    L += ["[2] Metrik frame per jalur (metrik_frame_jalur.csv)",
          f"  {'jalur':<10} {'n':>5} {'TP':>4} {'TN':>4} {'FP':>4} {'FN':>4} {'akurasi':>8} {'MCC':>8} "
          f"{'sens':>7} {'spes':>7} {'presisi':>8} {'F1':>7} {'BA':>7}"]
    for _, r in mj.iterrows():
        L.append(f"  {r.jalur:<10} {r.n:>5} {r.TP:>4} {r.TN:>4} {r.FP:>4} {r.FN:>4} {f(r.akurasi):>8} {f(r.mcc):>8} "
                 f"{f(r.sensitivitas):>7} {f(r.spesifisitas):>7} {f(r.presisi):>8} {f(r.f1):>7} {f(r.balanced_accuracy):>7}")
    L += ["", f"[4] CI 95% MCC, cluster bootstrap subjek ({N_BOOT} iterasi, benih {BENIH}, persentil) (ci_bootstrap_mcc.csv)"]
    for _, r in ci.iterrows():
        L.append(f"  {r.besaran:<30} titik {f(r.estimasi_titik):>8} | CI95 [{f(r.ci95_bawah)}, {f(r.ci95_atas)}] "
                 f"| SE {f(r.se_bootstrap)} | iterasi penyebut MCC nol: {r.n_iterasi_mcc_penyebut_nol}")
    L += ["", "[1] Klip (ringkasan_klip.csv; keputusan klip = rerata prob >= 0,5)"]
    for j in JALUR:
        r = rk[rk.jalur == j]
        L.append(f"  {j:<10} benar {int(r.benar.sum())}/{len(r)} = {f(r.benar.mean())} | alert benar "
                 f"{int(r[r.label == 0].benar.sum())}/{int((r.label == 0).sum())} | drowsy benar "
                 f"{int(r[r.label == 1].benar.sum())}/{int((r.label == 1).sum())}")
    L += ["", "[3] Metrik frame per subjek (metrik_frame_subjek.csv)",
          f"  {'subjek':<6} {'fold':>4} | {'MCC RGB+CLAHE':>13} {'akurasi':>8} | {'MCC IR':>8} {'akurasi':>8} | penyebut MCC nol"]
    for s in subjek:
        a, b = (ms[(ms.subjek == s) & (ms.jalur == j)].iloc[0] for j in JALUR)
        tanda = ", ".join(NAMA[x.jalur] for x in (a, b) if x.mcc_penyebut_nol) or "-"
        L.append(f"  {s:<6} {fold[s]:>4} | {f(a.mcc):>13} {f(a.akurasi):>8} | {f(b.mcc):>8} {f(b.akurasi):>8} | {tanda}")
    for j in JALUR:
        x = ms[ms.jalur == j].mcc
        L.append(f"  {j:<10} MCC per subjek: median {f(x.median())}, rerata {f(x.mean())}, min {f(x.min())}, "
                 f"maks {f(x.max())}, penyebut nol {int(ms[ms.jalur == j].mcc_penyebut_nol.sum())} subjek")
    L += ["", "[5] Stabilitas temporal: pergantian kelas antar-frame berurutan (stabilitas_temporal.csv)"]
    for j in JALUR:
        s = st[st.jalur == j]
        L.append(f"  {j:<10} total {int(s.n_pergantian.sum())} | rerata per klip {f(s.n_pergantian.mean(), 2)} | "
                 f"median {f(s.n_pergantian.median(), 1)} | maks {int(s.n_pergantian.max())} "
                 f"({', '.join(s[s.n_pergantian == s.n_pergantian.max()].klip_id)}) | klip tanpa pergantian "
                 f"{int((s.n_pergantian == 0).sum())}/{len(s)}")
    L += ["", "[6] Konsistensi dengan validasi silang (konsistensi_cv.csv, spearman_cv_video.csv)",
          f"  {'subjek':<6} | {'CV K07':>8} {'video':>8} | {'CV K01':>8} {'video':>8}"]
    for s in subjek:
        a = kons[(kons.subjek == s) & (kons.jalur == "rgb_clahe")].iloc[0]
        b = kons[(kons.subjek == s) & (kons.jalur == "ir")].iloc[0]
        L.append(f"  {s:<6} | {f(a.mcc_cv):>8} {f(a.mcc_video):>8} | {f(b.mcc_cv):>8} {f(b.mcc_video):>8}")
    for _, r in sp.iterrows():
        L.append(f"  Spearman {r.jalur:<10} ({r.kode_cv}, n = {r.n}): rho {f(r.rho)} | p (t, asimtotik) "
                 f"{f(r.p_asimtotik_t)} | p (permutasi {r.n_permutasi}, benih {r.benih}) {f(r.p_permutasi)}")
    L += ["", "[7] Uji berpasangan MCC per subjek IR - RGB+CLAHE (uji_berpasangan_video.csv; eksploratif, tanpa Holm)",
          f"  n subjek {w['n_subjek']}, selisih nol {w['n_nol']}, n efektif {w['n_efektif']}, "
          f"kelompok kembar |d| {w['n_kelompok_kembar']}",
          f"  median selisih {f(w['median_selisih'])} | Hodges-Lehmann {f(w['hodges_lehmann'])} "
          f"({w['n_rerata_walsh']} rerata Walsh)",
          f"  T+ {w['T_plus']:g}, T- {w['T_minus']:g}, T {w['T']:g} | p {f(w['p_eksak'])} [{w['metode_p']}] "
          f"| p normal {f(w['p_normal'])} | r_rb {f(w['r_rb'])}",
          f"  Nol: {w['penanganan_nol']}", f"  Kembar: {w['penanganan_kembar']}"]
    L += ["", "[8] Perbandingan 5 subjek (lama, hasil_uji_video/) vs 13 subjek (baru)",
          f"  Subset 5 subjek pada run baru identik dengan arsip lama: {'ya' if subset_sama else 'TIDAK'}",
          f"  {'besaran':<34} {'5 subjek (lama)':>16} {'13 subjek (baru)':>17}"]
    for j in JALUR:
        isi = [("subjek / klip / frame", lambda x: "{subjek} / {klip} / {frame}".format(**x)),
               ("MCC frame", lambda x: f(x["mcc"])),
               ("akurasi klip", lambda x: "{}/{} = {}".format(x["klip_benar"], x["klip"], f(x["akurasi_klip"]))),
               ("total pergantian kelas", lambda x: str(x["pergantian_total"])),
               ("rerata pergantian per klip", lambda x: f(x["pergantian_rerata"], 2))]
        L += [f"  {nama + ' ' + j:<34} {fmt(b5[j]):>16} {fmt(b13[j]):>17}" for nama, fmt in isi]
    teks = "\n".join(L)
    (ANALISIS / "ringkasan_analisis.txt").write_text(teks + "\n", encoding="utf-8")
    print(teks)

    log(f"\n{'=' * 70}\nFASE 5 - ringkasan dan analisis ({time.strftime('%Y-%m-%d %H:%M:%S')})\n"
        f"ringkasan_video.py -> ringkasan_klip.csv (disalin ke analisis/); analisis_video.py -> analisis/\n"
        + "\n".join(f"  MCC frame {NAMA[r.jalur]}: {r.estimasi_titik:.4f}, CI95 bootstrap subjek "
                    f"[{r.ci95_bawah:.4f}, {r.ci95_atas:.4f}]" if r.besaran.startswith("MCC") else
                    f"  {r.besaran}: {r.estimasi_titik:.4f}, CI95 [{r.ci95_bawah:.4f}, {r.ci95_atas:.4f}]"
                    for _, r in ci.iterrows())
        + f"\n  Klip benar: " + ", ".join(f"{NAMA[j]} {b13[j]['klip_benar']}/{b13[j]['klip']}" for j in JALUR)
        + f"\n  Pergantian kelas total: " + ", ".join(f"{NAMA[j]} {b13[j]['pergantian_total']}" for j in JALUR)
        + "\n" + "\n".join(f"  Spearman CV vs video {NAMA[r.jalur]}: rho {r.rho:.4f}, p {r.p_asimtotik_t:.4f}"
                           for _, r in sp.iterrows())
        + f"\n  Wilcoxon IR - RGB+CLAHE: T+ {w['T_plus']:g}, T- {w['T_minus']:g}, p {w['p_eksak']:.4f} "
          f"({w['metode_p']}), r_rb {w['r_rb']:.4f}, HL {w['hodges_lehmann']:.4f}")


if __name__ == "__main__":
    main()
