"""Langkah 9 bagian B: uji jalan pintas kecerahan.

B1 fitur fotometrik global (rerata, simpangan baku, p10, p90 luminans) per sampel x kondisi.
B2 model kecerahan saja (StandardScaler + LogisticRegression berbobot kelas), skema 5 fold yang sama.
B3 pembanding CNN dari prediksi_gabungan (keluaran audit_hasil.py).
B4 diagnostik EKSPLORATIF: tumpang tindih sesi-label, AUC di dalam sesi D, korelasi prob-kecerahan.
B5 grafik.

Hanya membaca dataset; PNG dibaca berurutan (tanpa multiprocessing). Jalankan audit_hasil.py dulu.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from audit_hasil import ARSITEKTUR, FOLDS, KODE_K, KONDISI, KUNCI, MANIFEST, N_FOLD, N_SAMPEL, ULDD  # noqa: E402

CROP = ULDD / "dataset_siap_latih" / "crop"
KELUARAN = Path(__file__).resolve().parent
FITUR = ["rerata", "simpangan_baku", "p10", "p90"]
AMBANG = 0.5            # pred = 1 bila prob >= ambang, sama dengan konvensi CNN (audit butir 5)
SESI_BINER = {"A": 0, "D": 1}

NAMA_KONDISI = {"ir": "IR", "rgb_degradasi": "RGB tanpa pengolahan", "rgb_clahe": "RGB + CLAHE",
                "rgb_zerodce": "RGB + Zero-DCE++", "rgb_sci": "RGB + SCI", "rgb_ruas": "RGB + RUAS"}
NAMA_ARS = {"mobilenetv4_conv_s": "MobileNetV4-Conv-S", "fastvit_t8": "FastViT-T8",
            "efficientvit_m0": "EfficientViT-M0"}
# Slot kategorikal palet acuan (biru, oranye, aqua) + abu-abu netral untuk model kecerahan.
WARNA_SESI = {"A": "#2a78d6", "D": "#eb6834"}
WARNA_MODEL = {"kecerahan": "#8a8984", "mobilenetv4_conv_s": "#2a78d6", "fastvit_t8": "#eb6834",
               "efficientvit_m0": "#1baf7a"}
TINTA, TINTA_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def log(pesan):
    print(f"[{time.strftime('%H:%M:%S')}] {pesan}", flush=True)


# ============================================================================ metrik (aturan Bab 3)
def mcc(y, pred):
    """MCC Persamaan 3.7; bila penyebut nol (satu kelas diprediksi) MCC = 0."""
    y, pred = np.asarray(y), np.asarray(pred)
    tp = float(((pred == 1) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    pen = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / pen if pen else 0.0


def auc_aman(y, skor):
    y = np.asarray(y)
    return roc_auc_score(y, skor) if 0 < y.sum() < len(y) else np.nan


def per_subjek(df):
    """df: subjek, label, prob_drowsy, pred. MCC hanya untuk subjek dua kelas (kriteria tambahan 3.3.2)."""
    baris = []
    for s, g in df.groupby("subjek", sort=True):
        dua = bool(0 < g["label"].sum() < len(g))
        baris.append(dict(subjek=s, n=len(g), n_drowsy=int(g["label"].sum()), dua_kelas=dua,
                          proporsi_pred1=g["pred"].mean(),
                          mcc=mcc(g["label"], g["pred"]) if dua else np.nan,
                          satu_kelas_diprediksi=bool(g["pred"].nunique() == 1)))
    return pd.DataFrame(baris)


def ringkas(df, ps):
    m = ps.loc[ps["dua_kelas"], "mcc"]
    q1, med, q3 = np.percentile(m, [25, 50, 75])
    return dict(n_subjek_332=len(m), median_mcc_subjek=med, q1_mcc_subjek=q1, q3_mcc_subjek=q3,
                mcc_gabungan=mcc(df["label"], df["pred"]),
                ba_gabungan=balanced_accuracy_score(df["label"], df["pred"]),
                roc_auc_gabungan=auc_aman(df["label"], df["prob_drowsy"]))


# ============================================================================ B1
def fitur_citra(jalur, rgb):
    im = cv2.imread(str(jalur), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(jalur)
    if rgb:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float64)
        y = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
    else:
        if im.ndim != 2:
            raise ValueError(f"PNG IR tidak satu kanal: {jalur} {im.shape}")
        y = im.astype(np.float64)
    p10, p90 = np.percentile(y, [10, 90])
    return y.mean(), y.std(), p10, p90


def b1_fitur(man):
    jalur = KELUARAN / "fitur_kecerahan.csv"
    lama = pd.read_csv(jalur) if jalur.exists() else pd.DataFrame()
    selesai = []
    if not lama.empty:
        for kd, g in lama.groupby("kondisi"):
            if len(g) == N_SAMPEL and not g.duplicated(KUNCI).any() and g[FITUR].notna().all().all():
                selesai.append(kd)
        lama = lama[lama["kondisi"].isin(selesai)]
    if len(selesai) == len(KONDISI):
        log(f"B1: fitur_kecerahan.csv sudah lengkap ({len(lama)} baris), tahap baca PNG dilewati")
        return lama
    bag = [lama] if not lama.empty else []
    for kd in KONDISI:
        if kd in selesai:
            log(f"B1: {kd} sudah ada, dilewati")
            continue
        rgb = kd != "ir"
        nilai = np.empty((len(man), 4))
        t0 = time.time()
        for i, (kode, m) in enumerate(zip(man["kode"], man["m"])):
            nilai[i] = fitur_citra(CROP / kd / kode / f"{m:05d}.png", rgb)
            if (i + 1) % 5000 == 0 or i + 1 == len(man):
                laju = (i + 1) / (time.time() - t0)
                log(f"B1: {kd} {i + 1}/{len(man)} ({laju:.0f} citra/s, sisa ~{(len(man) - i - 1) / laju / 60:.1f} mnt)")
        x = man[KUNCI + ["sesi", "label"]].copy()
        x["kondisi"] = kd
        x[FITUR] = nilai
        bag.append(x)
        pd.concat(bag, ignore_index=True).to_csv(jalur, index=False)   # simpan per kondisi (bisa dilanjutkan)
    return pd.concat(bag, ignore_index=True)


# ============================================================================ B2
def oof_kecerahan(fk, folds, target):
    """Latih di subjek 'latih' fold k, prediksi subjek 'uji' fold k. Tanpa penyetelan hiperparameter."""
    bag = []
    for k in range(N_FOLD):
        st = fk["subjek"].map(folds[f"fold{k}"])
        latih, uji = fk[st == "latih"], fk[st == "uji"]
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000))
        model.fit(latih[FITUR].to_numpy(), latih[target].to_numpy())
        if model[-1].n_iter_[0] >= 1000:
            log(f"PERINGATAN: regresi logistik {target} fold{k} belum konvergen")
        x = uji[KUNCI + ["sesi", "label", "kondisi"] + FITUR].copy()
        x["fold"] = k
        x["prob"] = model.predict_proba(uji[FITUR].to_numpy())[:, 1]
        bag.append(x)
    return pd.concat(bag, ignore_index=True)


def b2_kecerahan(fitur, folds):
    pred, ps_bag, rk = [], [], {}
    for kd in KONDISI:
        o = oof_kecerahan(fitur[fitur["kondisi"] == kd], folds, "label").rename(columns={"prob": "prob_drowsy"})
        o["pred"] = (o["prob_drowsy"] >= AMBANG).astype(int)
        assert len(o) == N_SAMPEL and not o.duplicated(KUNCI).any()
        ps = per_subjek(o)
        ps.insert(0, "kondisi", kd)
        ps["fold_uji"] = ps["subjek"].map(o.groupby("subjek")["fold"].first())
        rk[kd] = ringkas(o, ps)
        pred.append(o)
        ps_bag.append(ps)
        log(f"B2: {kd}: median MCC subjek {rk[kd]['median_mcc_subjek']:.3f}, MCC gabungan {rk[kd]['mcc_gabungan']:.3f}")
    pred = pd.concat(pred, ignore_index=True)
    ps = pd.concat(ps_bag, ignore_index=True)
    pred[["kondisi", "fold"] + KUNCI + ["sesi", "label", "prob_drowsy", "pred"] + FITUR].to_csv(
        KELUARAN / "baseline_kecerahan_prediksi.csv", index=False)
    ps.to_csv(KELUARAN / "baseline_kecerahan_mcc_per_subjek.csv", index=False)
    return pred, ps, rk


# ============================================================================ B3
def muat_cnn():
    st = json.loads((KELUARAN / "audit_status.json").read_text(encoding="utf-8"))
    p = KELUARAN / st["prediksi_gabungan"]
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, dtype={"subjek": str, "kode": str})


def b3_cnn(cnn, rk_kec):
    ps_bag, rinci = [], []
    for kd in KONDISI:
        rinci.append(dict(kondisi=kd, model="kecerahan", kode_k="-", **rk_kec[kd]))
        for ar in ARSITEKTUR:
            kk = KODE_K[(kd, ar)]
            d = cnn[cnn["kode_k"] == kk]
            ps = per_subjek(d)
            ps.insert(0, "kode_k", kk)
            ps.insert(1, "kondisi", kd)
            ps.insert(2, "arsitektur", ar)
            ps_bag.append(ps)
            rinci.append(dict(kondisi=kd, model=ar, kode_k=kk, **ringkas(d, ps)))
    rinci = pd.DataFrame(rinci)
    rinci.to_csv(KELUARAN / "uji_kecerahan_rinci.csv", index=False)
    ps_cnn = pd.concat(ps_bag, ignore_index=True)
    ps_cnn.to_csv(KELUARAN / "cnn_mcc_per_subjek.csv", index=False)

    baris = []
    for kd in KONDISI:
        r = rinci[rinci["kondisi"] == kd].set_index("model")
        b = dict(kondisi=kd, n_subjek_332=int(r.loc["kecerahan", "n_subjek_332"]),
                 median_mcc_subjek_kecerahan=r.loc["kecerahan", "median_mcc_subjek"])
        b.update({f"median_mcc_subjek_{ar}": r.loc[ar, "median_mcc_subjek"] for ar in ARSITEKTUR})
        b["mcc_gabungan_kecerahan"] = r.loc["kecerahan", "mcc_gabungan"]
        b.update({f"mcc_gabungan_{ar}": r.loc[ar, "mcc_gabungan"] for ar in ARSITEKTUR})
        baris.append(b)
    ring = pd.DataFrame(baris)
    ring.to_csv(KELUARAN / "uji_kecerahan_ringkasan.csv", index=False)
    return ring, rinci, ps_cnn


# ============================================================================ B4 (eksploratif)
def b4_diagnostik(fitur, folds, pred_kec, cnn):
    # 1. tumpang tindih sesi-label & seberapa baik kecerahan memisahkan sesi
    baris = []
    for kd in KONDISI:
        fk = fitur[fitur["kondisi"] == kd].copy()
        fk["sesi_biner"] = fk["sesi"].map(SESI_BINER)
        o = oof_sesi(fk, folds)
        baris.append(dict(kondisi=kd, proporsi_label_sama_sesi=(fk["label"] == fk["sesi_biner"]).mean(),
                          roc_auc_sesi_dari_kecerahan=roc_auc_score(o["sesi_biner"], o["prob"]),
                          ba_sesi_dari_kecerahan=balanced_accuracy_score(o["sesi_biner"], (o["prob"] >= AMBANG).astype(int)),
                          roc_auc_label_dari_kecerahan=auc_aman(
                              pred_kec.loc[pred_kec["kondisi"] == kd, "label"],
                              pred_kec.loc[pred_kec["kondisi"] == kd, "prob_drowsy"])))
    sesi = pd.DataFrame(baris)
    sesi.to_csv(KELUARAN / "tumpang_tindih_sesi_label.csv", index=False)

    # 2. ROC-AUC per subjek di dalam sesi D
    model = [("kecerahan", kd, "-", pred_kec[pred_kec["kondisi"] == kd]) for kd in KONDISI]
    model += [(ar, kd, KODE_K[(kd, ar)], cnn[cnn["kode_k"] == KODE_K[(kd, ar)]])
              for kd in KONDISI for ar in ARSITEKTUR]
    baris = []
    for nama, kd, kk, d in model:
        dd = d[d["sesi"] == "D"]
        for s, g in dd.groupby("subjek", sort=True):
            if 0 < g["label"].sum() < len(g):
                baris.append(dict(model=nama, kondisi=kd, kode_k=kk, subjek=s, n_sesi_d=len(g),
                                  n_drowsy_sesi_d=int(g["label"].sum()),
                                  roc_auc=roc_auc_score(g["label"], g["prob_drowsy"])))
    auc_d = pd.DataFrame(baris)
    auc_d.to_csv(KELUARAN / "dalam_sesi_auc.csv", index=False)
    auc_r = auc_d.groupby(["kondisi", "model", "kode_k"], sort=False)["roc_auc"].agg(
        n_subjek="size", median="median", q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75)).reset_index()
    auc_r.to_csv(KELUARAN / "dalam_sesi_auc_ringkasan.csv", index=False)

    # 3. korelasi Spearman prob_drowsy CNN vs rerata kecerahan, per subjek uji
    baris = []
    for kd in KONDISI:
        fk = fitur.loc[fitur["kondisi"] == kd, KUNCI + ["rerata"]]
        for ar in ARSITEKTUR:
            kk = KODE_K[(kd, ar)]
            d = cnn[cnn["kode_k"] == kk].merge(fk, on=KUNCI, how="left", validate="one_to_one")
            assert d["rerata"].notna().all()
            for s, g in d.groupby("subjek", sort=True):
                rho = spearmanr(g["prob_drowsy"], g["rerata"]).statistic if g["prob_drowsy"].nunique() > 1 else np.nan
                baris.append(dict(kode_k=kk, kondisi=kd, arsitektur=ar, subjek=s, n=len(g), rho_spearman=rho))
    kor = pd.DataFrame(baris)
    kor.to_csv(KELUARAN / "korelasi_prob_kecerahan.csv", index=False)
    kor_r = kor.groupby(["kode_k", "kondisi", "arsitektur"], sort=True)["rho_spearman"].agg(
        n_subjek="count", median="median", q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75),
        median_abs=lambda x: x.abs().median()).reset_index()
    kor_r.to_csv(KELUARAN / "korelasi_prob_kecerahan_ringkasan.csv", index=False)
    return sesi, auc_d, auc_r, kor_r


def oof_sesi(fk, folds):
    """Model B2 yang sama, target sesi (A = 0, D = 1)."""
    o = oof_kecerahan(fk, folds, "sesi_biner")
    o["sesi_biner"] = o["sesi"].map(SESI_BINER)
    return o


# ============================================================================ B5
def gaya():
    nama = [f.name for f in font_manager.fontManager.ttflist]
    huruf = "Carlito" if "Carlito" in nama else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": huruf, "font.size": 9, "axes.edgecolor": TINTA_2, "axes.labelcolor": TINTA,
        "axes.titlesize": 10, "axes.titlecolor": TINTA, "xtick.color": TINTA_2, "ytick.color": TINTA_2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
        "figure.facecolor": "white", "axes.facecolor": "white"})
    return huruf


def g_kecerahan_per_sesi(fitur):
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, constrained_layout=True)
    bins = np.arange(0, 256, 4)
    for a, kd in zip(ax.ravel(), KONDISI):
        f = fitur[fitur["kondisi"] == kd]
        for s in ["A", "D"]:
            v = f.loc[f["sesi"] == s, "rerata"]
            a.hist(v, bins=bins, density=True, histtype="stepfilled", alpha=0.25, color=WARNA_SESI[s])
            a.hist(v, bins=bins, density=True, histtype="step", linewidth=1.5, color=WARNA_SESI[s],
                   label=f"Sesi {s} (median {v.median():.0f})")
        a.set_title(NAMA_KONDISI[kd])
        a.legend(loc="upper right", fontsize=8)
        a.grid(axis="x", visible=False)
    for a in ax[1]:
        a.set_xlabel("Rerata luminans potongan wajah (0–255)")
    for a in ax[:, 0]:
        a.set_ylabel("Kepadatan")
    fig.suptitle("Distribusi rerata kecerahan per sesi (A = alert, D = drowsy)", color=TINTA)
    fig.savefig(KELUARAN / "kecerahan_per_sesi.png")
    plt.close(fig)


def g_kecerahan_per_subjek_ir(fitur):
    f = fitur[fitur["kondisi"] == "ir"]
    t = f.groupby(["subjek", "sesi"])["rerata"].mean().unstack()
    fig, a = plt.subplots(figsize=(8, 4), constrained_layout=True)
    x = np.arange(len(t))
    for i, (s, r) in enumerate(t.iterrows()):
        if r.notna().all():
            a.plot([i, i], [r["A"], r["D"]], color=TINTA_2, linewidth=1, zorder=1)
    for s in ["A", "D"]:
        a.scatter(x, t[s], s=40, color=WARNA_SESI[s], edgecolor="white", linewidth=1.2, zorder=2, label=f"Sesi {s}")
    a.set_xticks(x, t.index)
    a.grid(axis="x", visible=False)
    a.set_xlabel("Subjek")
    a.set_ylabel("Rerata luminans IR (0–255)")
    a.set_title("Rerata kecerahan IR per subjek dan sesi (garis menghubungkan sesi subjek yang sama)")
    a.legend(loc="upper left")
    fig.savefig(KELUARAN / "kecerahan_per_subjek_ir.png")
    plt.close(fig)


def g_mcc(ps_kec, ps_cnn):
    fig, a = plt.subplots(figsize=(11, 4.6), constrained_layout=True)
    urutan = ["kecerahan"] + ARSITEKTUR
    lebar, rng = 0.18, np.random.default_rng(0)
    for i, kd in enumerate(KONDISI):
        for j, mdl in enumerate(urutan):
            if mdl == "kecerahan":
                v = ps_kec.loc[(ps_kec["kondisi"] == kd) & ps_kec["dua_kelas"], "mcc"]
            else:
                v = ps_cnn.loc[(ps_cnn["kode_k"] == KODE_K[(kd, mdl)]) & ps_cnn["dua_kelas"], "mcc"]
            pos = i + (j - 1.5) * (lebar + 0.03)
            w = WARNA_MODEL[mdl]
            a.boxplot(v, positions=[pos], widths=lebar, patch_artist=True, showfliers=False,
                      boxprops=dict(facecolor=w + "40", edgecolor=w, linewidth=1.2),
                      medianprops=dict(color=w, linewidth=2), whiskerprops=dict(color=w, linewidth=1),
                      capprops=dict(color=w, linewidth=1))
            a.scatter(pos + rng.uniform(-lebar / 4, lebar / 4, len(v)), v, s=9, color=w, alpha=0.8, zorder=3,
                      linewidth=0)
    a.axhline(0, color=TINTA_2, linewidth=0.8)
    a.set_xticks(range(len(KONDISI)), [NAMA_KONDISI[k] for k in KONDISI])
    a.grid(axis="x", visible=False)
    a.set_ylabel("MCC per subjek")
    n = int(ps_kec.loc[ps_kec["kondisi"] == "ir", "dua_kelas"].sum())
    a.set_title(f"MCC per subjek: model kecerahan saja vs CNN ({n} subjek dua kelas, prediksi out-of-fold)")
    a.legend(handles=[plt.Line2D([], [], color=WARNA_MODEL[m], marker="s", linestyle="", markersize=8,
                                 label="Model kecerahan saja" if m == "kecerahan" else NAMA_ARS[m]) for m in urutan],
             loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4)
    fig.savefig(KELUARAN / "mcc_kecerahan_vs_cnn.png")
    plt.close(fig)


# ============================================================================
def main():
    st = json.loads((KELUARAN / "audit_status.json").read_text(encoding="utf-8"))
    if not st["boleh_bagian_b"]:
        sys.exit("Audit bagian A: ada GAGAL di butir 2/3/4/7. Bagian B tidak dijalankan.")
    man = pd.read_csv(MANIFEST, usecols=["subjek", "sesi", "kode", "m", "label"])
    folds = pd.read_csv(FOLDS).set_index("subjek")

    fitur = b1_fitur(man)
    assert len(fitur) == len(KONDISI) * N_SAMPEL
    pred_kec, ps_kec, rk = b2_kecerahan(fitur, folds)
    cnn = muat_cnn()
    ring, rinci, ps_cnn = b3_cnn(cnn, rk)
    log("B3 selesai")
    sesi, auc_d, auc_r, kor_r = b4_diagnostik(fitur, folds, pred_kec, cnn)
    log("B4 selesai")
    huruf = gaya()
    g_kecerahan_per_sesi(fitur)
    g_kecerahan_per_subjek_ir(fitur)
    g_mcc(ps_kec, ps_cnn)
    log(f"B5 selesai (font {huruf})")

    ps_ir = ps_kec[ps_kec["kondisi"] == "ir"]
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\nSubjek kriteria 3.3.2:", list(ps_ir.loc[ps_ir["dua_kelas"], "subjek"]),
          "| dikecualikan:", list(ps_ir.loc[~ps_ir["dua_kelas"], "subjek"]))
    print("\n== uji_kecerahan_ringkasan\n", ring.round(3).to_string(index=False))
    print("\n== rinci\n", rinci.round(3).to_string(index=False))
    print("\n== sesi\n", sesi.round(3).to_string(index=False))
    print("\n== AUC dalam sesi D\n", auc_r.round(3).to_string(index=False))
    print("\n== Spearman\n", kor_r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
