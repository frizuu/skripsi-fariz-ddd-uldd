"""Langkah 9 bagian A: audit 90 proses pelatihan (3 arsitektur x 6 kondisi x 5 fold).

Hanya membaca. Masukan: salinan lokal folder hasil Colab (tanpa *.pt), manifest, folds.csv,
dan checksum_sha256.txt. Folder Drive asli hanya dibaca untuk memeriksa ketiadaan terakhir.pt.

Keluaran (folder skrip ini):
  audit_laporan.txt, audit_status.json, ringkasan_pelatihan.csv, ringkasan_pelatihan_agregat.csv,
  prediksi_gabungan.parquet (atau prediksi_gabungan.csv.gz bila pyarrow tidak ada).
"""
import json
import math
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)

# ============================================================================ jalur & konstanta
ULDD = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))
HASIL = ULDD / "Train_Model" / "hasil_colab"
DRIVE = Path(os.environ.get("ULDD_DRIVE", r"G:\My Drive\skripsi_uldd"))   # semula G:\My Drive\skripsi_uldd ditulis langsung
HASIL_DRIVE = DRIVE / "hasil"
CHECKSUM = [DRIVE / "data" / "checksum_sha256.txt",
            ULDD / "dataset_siap_latih" / "checksum_sha256.txt"]
MANIFEST = ULDD / "4.Hasil-DeteksiWajah" / "manifest_wajah.csv"
FOLDS = ULDD / "3.Hasil-Fold" / "folds.csv"
KELUARAN = Path(__file__).resolve().parent

# Urutan Tabel 3.7 naskah Bab 3: kondisi-mayor, lalu arsitektur.
KONDISI = ["ir", "rgb_degradasi", "rgb_clahe", "rgb_zerodce", "rgb_sci", "rgb_ruas"]
ARSITEKTUR = ["mobilenetv4_conv_s", "fastvit_t8", "efficientvit_m0"]
KODE_K = {(kd, ar): f"K{i * len(ARSITEKTUR) + j + 1:02d}"
          for i, kd in enumerate(KONDISI) for j, ar in enumerate(ARSITEKTUR)}
N_FOLD = 5
N_SAMPEL = 34614
BATAS_EPOCH = 30
TOL = 1e-6
BERKAS_WAJIB = ["selesai.json", "prediksi_uji.csv", "metrik_uji.json", "log_epoch.csv"]
BERKAS_TERLARANG = ["galat.txt", "terakhir.pt"]
KUNCI = ["subjek", "kode", "m"]
VERSI_DICEK = ["torch", "torchvision", "timm", "numpy", "opencv"]
GPU_HARAP = "Tesla T4"


def baca_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def muat_meta():
    man = pd.read_csv(MANIFEST, usecols=["subjek", "sesi", "kode", "m", "label"])
    assert (man["kode"] == man["subjek"] + "_" + man["sesi"]).all(), "kode != subjek_sesi"
    folds = pd.read_csv(FOLDS).set_index("subjek")
    return man, folds


class Laporan:
    def __init__(self):
        self.baris, self.status = [], {}

    def butir(self, no, judul, lulus, rincian):
        st = "LULUS" if lulus else "GAGAL"
        self.status[no] = st
        self.baris.append(f"[{no}] {judul}: {st}")
        self.baris += [f"    {r}" for r in rincian]
        self.baris.append("")
        print(f"[{no}] {judul}: {st}", flush=True)

    def tulis(self, p, kepala):
        p.write_text("\n".join(kepala + [""] + self.baris), encoding="utf-8")


# ============================================================================ butir 1
def cek_kelengkapan(lap):
    rinci, ok = [], True
    ditemukan = sorted(p for p in HASIL.glob("*/*/fold*") if p.is_dir())
    harap = {(ar, kd, k) for ar in ARSITEKTUR for kd in KONDISI for k in range(N_FOLD)}
    ada = {(p.parent.parent.name, p.parent.name, int(p.name[4:])) for p in ditemukan}
    rinci.append(f"folder proses ditemukan: {len(ditemukan)} (harap {len(harap)})")
    if ada != harap:
        ok = False
        rinci.append(f"hilang: {sorted(harap - ada)}; tak terduga: {sorted(ada - harap)}")
    for ar, kd, k in sorted(harap & ada):
        d = HASIL / ar / kd / f"fold{k}"
        kurang = [b for b in BERKAS_WAJIB if not (d / b).exists()]
        lebih = [b for b in BERKAS_TERLARANG if (d / b).exists()]
        lebih += [p.name for p in d.glob("galat_sebelumnya_*")]
        if HASIL_DRIVE.exists():
            dd = HASIL_DRIVE / ar / kd / f"fold{k}"
            lebih += [f"Drive:{b}" for b in BERKAS_TERLARANG if (dd / b).exists()]
        if kurang or lebih:
            ok = False
            rinci.append(f"{ar}/{kd}/fold{k}: kurang {kurang}, terlarang ada {lebih}")
    if HASIL_DRIVE.exists():
        rinci.append(f"ketiadaan terakhir.pt/galat.txt dicek pula di folder Drive asli {HASIL_DRIVE}")
    else:
        ok = False
        rinci.append("folder Drive asli tidak terjangkau; ketiadaan terakhir.pt tidak dapat dicek")

    for ar in ARSITEKTUR:
        p = HASIL / ar / "status_proses.csv"
        if not p.exists():
            ok = False
            rinci.append(f"{ar}: status_proses.csv tidak ada")
            continue
        st = pd.read_csv(p)
        pasangan = set(zip(st["kondisi"], st["fold"]))
        bukan_selesai = st[st["status"] != "selesai"]
        tak_cocok = []
        for r in st.itertuples():
            fs = HASIL / ar / r.kondisi / f"fold{r.fold}" / "selesai.json"
            if not fs.exists():
                continue
            s = baca_json(fs)
            if (s["epoch_terbaik"] != r.epoch_terbaik or s["n_epoch"] != r.epoch_terakhir
                    or abs(s["mcc_uji"] - r.mcc_uji) > TOL):
                tak_cocok.append(f"{r.kondisi}/fold{r.fold}")
        baik = (len(st) == len(KONDISI) * N_FOLD and pasangan == {(kd, k) for kd in KONDISI for k in range(N_FOLD)}
                and bukan_selesai.empty and not tak_cocok)
        ok &= baik
        rinci.append(f"{ar}: status_proses.csv {len(st)} baris, status={ {k: int(v) for k, v in st['status'].value_counts().items()} }, "
                     f"tidak cocok dengan selesai.json: {tak_cocok or 'tidak ada'}")
    lap.butir(1, "Kelengkapan 90 proses", ok, rinci)


# ============================================================================ muat semua proses
def muat_proses():
    proses = []
    for kd in KONDISI:
        for ar in ARSITEKTUR:
            for k in range(N_FOLD):
                d = HASIL / ar / kd / f"fold{k}"
                proses.append(dict(
                    kode_k=KODE_K[(kd, ar)], arsitektur=ar, kondisi=kd, fold=k, dir=d,
                    selesai=baca_json(d / "selesai.json"), metrik=baca_json(d / "metrik_uji.json"),
                    lingkungan=baca_json(d / "lingkungan.json") if (d / "lingkungan.json").exists() else None,
                    log=pd.read_csv(d / "log_epoch.csv"),
                    pred=pd.read_csv(d / "prediksi_uji.csv", dtype={"subjek": str, "kode": str})))
    return proses


# ============================================================================ butir 2
def cek_subjek_uji(lap, proses, man, folds):
    rinci, ok = [], True
    n_per_subjek = man.groupby("subjek").size()
    for p in proses:
        tag = f"{p['kode_k']} {p['arsitektur']}/{p['kondisi']}/fold{p['fold']}"
        df, k = p["pred"], p["fold"]
        uji = set(folds.index[folds[f"fold{k}"] == "uji"])
        masalah = []
        subj = set(df["subjek"])
        if subj != uji:
            masalah.append(f"subjek {sorted(subj)} != uji {sorted(uji)}")
        dup = int(df.duplicated(KUNCI).sum())
        if dup:
            masalah.append(f"{dup} kunci ganda")
        n_harap = int(n_per_subjek[list(uji)].sum())
        if len(df) != n_harap:
            masalah.append(f"{len(df)} baris != manifest {n_harap}")
        kunci_man = man[man["subjek"].isin(uji)].set_index(KUNCI).index
        if not df.set_index(KUNCI).index.sort_values().equals(kunci_man.sort_values()):
            masalah.append("himpunan kunci sampel berbeda dengan manifest")
        for kol, nilai in [("kondisi", p["kondisi"]), ("arsitektur", p["arsitektur"]), ("fold", k)]:
            if not (df[kol] == nilai).all():
                masalah.append(f"kolom {kol} tidak seragam = {nilai}")
        for kol, nilai in [("kondisi", p["kondisi"]), ("arsitektur", p["arsitektur"]), ("fold", k)]:
            if p["selesai"][kol] != nilai or p["metrik"][kol] != nilai:
                masalah.append(f"{kol} di selesai.json/metrik_uji.json != folder")
        if masalah:
            ok = False
            rinci.append(f"{tag}: " + "; ".join(masalah))
    uji_per_fold = {k: sorted(folds.index[folds[f"fold{k}"] == "uji"]) for k in range(N_FOLD)}
    rinci.insert(0, f"subjek uji per fold: {uji_per_fold}")
    rinci.insert(1, f"{len(proses)} proses diperiksa; bermasalah: {len(rinci) - 1}")
    lap.butir(2, "Subjek uji per fold", ok, rinci)


# ============================================================================ butir 3 & 4
def gabung_oof(proses, man):
    gab = {}
    for kk in sorted({p["kode_k"] for p in proses}):
        bag = [p["pred"] for p in proses if p["kode_k"] == kk]
        gab[kk] = pd.concat(bag, ignore_index=True)
    return gab


def cek_oof(lap, gab, man):
    rinci, ok = [], True
    man_i = man.set_index(KUNCI).sort_index()
    for kk, df in gab.items():
        masalah = []
        if len(df) != N_SAMPEL:
            masalah.append(f"{len(df)} baris")
        hit = df.groupby(KUNCI).size()
        if (hit != 1).any():
            masalah.append(f"{int((hit != 1).sum())} kunci muncul >1 kali")
        idx = df.set_index(KUNCI).sort_index()
        if not idx.index.equals(man_i.index):
            masalah.append("himpunan kunci != manifest")
        else:
            beda = int((idx["label"].to_numpy() != man_i["label"].to_numpy()).sum())
            if beda:
                masalah.append(f"{beda} label berbeda dengan manifest")
        fold_per_subjek = df.groupby("subjek")["fold"].nunique()
        if len(fold_per_subjek) != man["subjek"].nunique() or (fold_per_subjek != 1).any():
            masalah.append(f"subjek tidak diuji tepat sekali: {dict(fold_per_subjek[fold_per_subjek != 1])}")
        if masalah:
            ok = False
            rinci.append(f"{kk}: " + "; ".join(masalah))
    rinci.insert(0, f"{len(gab)} konfigurasi; tiap konfigurasi harap {N_SAMPEL} baris, "
                    f"{man['subjek'].nunique()} subjek")
    lap.butir(3, "Prediksi out-of-fold lengkap", ok, rinci)


def cek_berpasangan(lap, gab):
    acuan_kk = next(iter(gab))
    acuan = gab[acuan_kk].sort_values(KUNCI)[KUNCI + ["label"]].reset_index(drop=True)
    beda = []
    for kk, df in gab.items():
        x = df.sort_values(KUNCI)[KUNCI + ["label"]].reset_index(drop=True)
        if not x.equals(acuan):
            beda.append(kk)
    rinci = [f"acuan {acuan_kk}; konfigurasi berbeda (kunci+label): {beda or 'tidak ada'}",
             f"sesi dari kode: {sorted(acuan['kode'].str.split('_').str[1].unique())}"]
    lap.butir(4, "Berpasangan di 18 konfigurasi", not beda, rinci)


# ============================================================================ butir 5
def cek_prediksi(lap, proses):
    rinci, ok = [], True
    n_ge = n_gt = n_tepat = 0
    ambang_set = set()
    for p in proses:
        df, amb = p["pred"], p["metrik"]["ambang"]
        ambang_set.add(amb)
        pr = df["prob_drowsy"].to_numpy(np.float64)
        if np.isnan(pr).any() or (pr < 0).any() or (pr > 1).any():
            ok = False
            rinci.append(f"{p['kode_k']} fold{p['fold']}: prob di luar [0,1] atau NaN")
        pred = df["pred"].to_numpy()
        ge = np.array_equal(pred, (pr >= amb).astype(int))
        gt = np.array_equal(pred, (pr > amb).astype(int))
        n_ge += ge
        n_gt += gt
        n_tepat += int((pr == amb).sum())
        if not ge and not gt:
            ok = False
            rinci.append(f"{p['kode_k']} fold{p['fold']}: pred tidak sesuai ambang {amb}")
    konv = ">=" if n_ge == len(proses) else (">" if n_gt == len(proses) else "campuran")
    if konv == "campuran":
        ok = False
    rinci.insert(0, f"ambang di metrik_uji.json: {sorted(ambang_set)}; konvensi pred = 1 bila prob {konv} ambang "
                    f"(cocok >= di {n_ge}/{len(proses)} proses, cocok > di {n_gt}/{len(proses)})")
    rinci.insert(1, f"jumlah sampel dengan prob_drowsy tepat = ambang: {n_tepat}"
                    + (" (kedua konvensi tak terbedakan)" if n_tepat == 0 else ""))
    lap.butir(5, "Konsistensi prediksi", ok, rinci)


# ============================================================================ butir 6
def metrik_ulang(y, prob, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(mcc=matthews_corrcoef(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                f1=f1_score(y, pred, zero_division=0), presisi=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                spesifisitas=recall_score(y, pred, pos_label=0, zero_division=0),
                akurasi=accuracy_score(y, pred), pr_auc=average_precision_score(y, prob),
                roc_auc=roc_auc_score(y, prob),
                confusion_matrix=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
                n=len(y), n_drowsy=int(np.sum(y)))


def cek_metrik(lap, proses):
    rinci, ok, maks = [], True, 0.0
    for p in proses:
        df, mj = p["pred"], p["metrik"]
        hit = metrik_ulang(df["label"].to_numpy(), df["prob_drowsy"].to_numpy(np.float64), df["pred"].to_numpy())
        masalah = []
        for kunci, v in hit.items():
            if kunci == "confusion_matrix" or kunci in ("n", "n_drowsy"):
                if v != mj[kunci]:
                    masalah.append(f"{kunci} {v} != {mj[kunci]}")
                continue
            sel = abs(v - mj[kunci])
            maks = max(maks, sel)
            if not sel <= TOL:
                masalah.append(f"{kunci} selisih {sel:.2e}")
        if abs(p["selesai"]["mcc_uji"] - mj["mcc"]) > TOL:
            masalah.append("mcc_uji di selesai.json != metrik_uji.json")
        if masalah:
            ok = False
            rinci.append(f"{p['kode_k']} fold{p['fold']}: " + "; ".join(masalah))
    rinci.insert(0, f"dihitung ulang dengan scikit-learn (implementasi independen); selisih maksimum metrik "
                    f"kontinu = {maks:.2e} (toleransi {TOL:g}); confusion matrix, n, n_drowsy dibandingkan eksak")
    lap.butir(6, "Metrik dapat direproduksi", ok, rinci)


# ============================================================================ butir 7
def baca_checksum():
    for p in CHECKSUM:
        if p.exists():
            ck = {}
            for baris in p.read_text(encoding="utf-8").splitlines():
                if baris.strip():
                    h, nama = baris.split()
                    ck[nama.lstrip("*").removesuffix(".tar")] = h
            return ck, p
    return None, None


def cek_lingkungan(lap, proses):
    rinci, ok = [], True
    # GPU
    bukan_t4 = []
    for p in proses:
        gpus = {p["selesai"].get("gpu")}
        if p["lingkungan"]:
            gpus.add(p["lingkungan"].get("gpu"))
            gpus |= {r.get("gpu") for r in p["lingkungan"].get("riwayat_sesi", [])}
        if gpus != {GPU_HARAP}:
            bukan_t4.append(f"{p['kode_k']} fold{p['fold']}: {gpus}")
    if any(p["lingkungan"] is None for p in proses):
        ok = False
        rinci.append(f"lingkungan.json hilang di {sum(p['lingkungan'] is None for p in proses)} proses")
    ok &= not bukan_t4
    rinci.append(f"GPU: semua {GPU_HARAP} (selesai.json, lingkungan.json, riwayat_sesi)" if not bukan_t4
                 else f"GPU bukan {GPU_HARAP}: {bukan_t4}")
    # versi paket
    for paket in VERSI_DICEK:
        nilai = {}
        for p in proses:
            vs = {p["selesai"]["versi_paket"].get(paket)}
            if p["lingkungan"]:
                vs.add(p["lingkungan"].get(paket))
            for v in vs:
                nilai.setdefault(v, []).append(f"{p['kode_k']}f{p['fold']}")
        ok &= len(nilai) == 1
        rinci.append(f"{paket}: {list(nilai)}" + ("" if len(nilai) == 1 else f" -> {nilai}"))
    lain = {kunci: sorted({str(p['selesai']['versi_paket'].get(kunci)) for p in proses})
            for kunci in ["python", "pandas", "cuda_torch", "cudnn"]}
    rinci.append(f"(info) paket lain: {lain}; driver: {sorted({p['selesai'].get('driver_nvidia') for p in proses})}")
    # sha256 modul
    per_hash = {}
    for p in proses:
        hs = set(p["selesai"].get("sha256_modul_semua") or []) | {p["selesai"]["sha256_modul"]}
        if p["lingkungan"]:
            hs |= {r.get("sha256_modul") for r in p["lingkungan"].get("riwayat_sesi", [])}
        for h in hs:
            per_hash.setdefault(h, []).append(f"{p['kode_k']} fold{p['fold']}")
    ok &= len(per_hash) == 1
    if len(per_hash) == 1:
        rinci.append(f"sha256 pelatihan_uldd.py: satu nilai di 90 proses = {next(iter(per_hash))}")
    else:
        rinci.append(f"sha256 pelatihan_uldd.py: {len(per_hash)} nilai berbeda")
        rinci += [f"  {h}: {len(v)} proses -> {v}" for h, v in per_hash.items()]
    n_sesi = [len(p["lingkungan"].get("riwayat_sesi", [])) for p in proses if p["lingkungan"]]
    rinci.append(f"(info) proses yang dilanjutkan lintas sesi Colab: {sum(n > 1 for n in n_sesi)}")
    # sha256 tar
    ck, sumber = baca_checksum()
    if ck is None:
        ok = False
        rinci.append("checksum_sha256.txt tidak ditemukan")
    else:
        for kd in KONDISI:
            hs = {p["selesai"]["sha256_tar"] for p in proses if p["kondisi"] == kd}
            cocok = hs == {ck.get(kd)}
            ok &= cocok
            rinci.append(f"tar {kd}: {'cocok' if cocok else 'TIDAK cocok'} ({len(hs)} nilai di 15 proses)"
                         + ("" if cocok else f" {hs} vs {ck.get(kd)}"))
        rinci.append(f"acuan checksum: {sumber}")
    hm = {p["selesai"].get("hash_manifest") for p in proses}
    benih = {p["selesai"].get("benih") for p in proses}
    rinci.append(f"(info) hash_manifest: {len(hm)} nilai; benih: {sorted(benih)}")
    lap.butir(7, "Keseragaman lingkungan", ok, rinci)


# ============================================================================ butir 8
def cek_kolaps(lap, proses):
    rinci, ok, flag_subj = [], True, []
    for p in proses:
        df = p["pred"]
        prop = df["pred"].mean()
        p["prop_pred1"] = prop
        if prop < 0.02 or prop > 0.98:
            ok = False
            rinci.append(f"KOLAPS proses {p['kode_k']} {p['arsitektur']}/{p['kondisi']}/fold{p['fold']}: {prop:.4f}")
        for s, g in df.groupby("subjek"):
            ps = g["pred"].mean()
            if ps < 0.02 or ps > 0.98:
                flag_subj.append(dict(kode_k=p["kode_k"], arsitektur=p["arsitektur"], kondisi=p["kondisi"],
                                      fold=p["fold"], subjek=s, proporsi_pred1=ps,
                                      proporsi_label1=g["label"].mean()))
    props = np.array([p["prop_pred1"] for p in proses])
    rinci.insert(0, f"proporsi pred=1 per proses: min {props.min():.3f}, median {np.median(props):.3f}, "
                    f"maks {props.max():.3f}; proses kolaps (<0,02 atau >0,98): {(~((props >= .02) & (props <= .98))).sum()}")
    fs = pd.DataFrame(flag_subj)
    if fs.empty:
        rinci.append("tingkat subjek uji: tidak ada yang ditandai")
    else:
        fs.to_csv(KELUARAN / "audit_kolaps_subjek.csv", index=False)
        satu_kelas = fs["proporsi_label1"].isin([0, 1])
        rinci.append(f"tingkat subjek uji (PERHATIAN, bukan syarat LULUS): {len(fs)} pasangan proses x subjek "
                     f"ditandai, {int(satu_kelas.sum())} di antaranya subjek berlabel satu kelas; "
                     f"rincian di audit_kolaps_subjek.csv")
        rk = fs.groupby("subjek").size().sort_values(ascending=False)
        rinci.append(f"  per subjek: { {k: int(v) for k, v in rk.items()} }")
    lap.butir(8, "Kolaps kelas", ok, rinci)


# ============================================================================ keluaran ringkasan
def tulis_ringkasan(proses, gab, man):
    baris = []
    for p in proses:
        s, log = p["selesai"], p["log"]
        tunggu = log["tunggu_data_s"].sum() if "tunggu_data_s" in log else math.nan
        dur_ep = log["durasi_s"].sum() if "durasi_s" in log else math.nan
        baris.append(dict(
            kode_k=p["kode_k"], arsitektur=p["arsitektur"], kondisi=p["kondisi"], fold=p["fold"],
            epoch_terbaik=s["epoch_terbaik"], n_epoch=s["n_epoch"], n_baris_log=len(log),
            early_stopping=bool(s["early_stopping"]), mcc_val_terbaik=s["mcc_val_terbaik"],
            mcc_uji=p["metrik"]["mcc"], ba_uji=p["metrik"]["balanced_accuracy"],
            proporsi_pred1=p["prop_pred1"], durasi_menit=s["durasi_s"] / 60,
            citra_per_s_rerata=log["citra_per_s"].mean() if "citra_per_s" in log else math.nan,
            persen_tunggu_data=100 * tunggu / dur_ep if dur_ep else math.nan))
    rp = pd.DataFrame(baris)
    rp.to_csv(KELUARAN / "ringkasan_pelatihan.csv", index=False)

    ag = rp.groupby("kode_k", sort=True).agg(
        arsitektur=("arsitektur", "first"), kondisi=("kondisi", "first"),
        epoch_terbaik_median=("epoch_terbaik", "median"), epoch_terbaik_min=("epoch_terbaik", "min"),
        epoch_terbaik_maks=("epoch_terbaik", "max"),
        n_fold_epoch30=("n_epoch", lambda x: int((x >= BATAS_EPOCH).sum())),
        n_fold_early_stopping=("early_stopping", "sum"),
        mcc_uji_rerata_fold=("mcc_uji", "mean"),
        durasi_total_menit=("durasi_menit", "sum")).reset_index()
    ag.to_csv(KELUARAN / "ringkasan_pelatihan_agregat.csv", index=False)

    sesi = man.set_index(KUNCI)["sesi"]
    bag = []
    for kk, df in gab.items():
        x = df.copy()
        x["kode_k"] = kk
        x["sesi"] = sesi.reindex(pd.MultiIndex.from_frame(x[KUNCI])).to_numpy()
        bag.append(x[["kode_k", "arsitektur", "kondisi", "fold", "subjek", "kode", "sesi", "m",
                      "label", "prob_drowsy", "pred"]].sort_values(KUNCI))
    pg = pd.concat(bag, ignore_index=True)
    try:
        import pyarrow  # noqa: F401
        jalur = KELUARAN / "prediksi_gabungan.parquet"
        pg.to_parquet(jalur, index=False)
    except ImportError:
        jalur = KELUARAN / "prediksi_gabungan.csv.gz"
        pg.to_csv(jalur, index=False, compression="gzip")
    return rp, ag, jalur, len(pg)


def main():
    lap = Laporan()
    man, folds = muat_meta()
    cek_kelengkapan(lap)
    if lap.status[1] == "GAGAL" and not all((HASIL / ar / kd / f"fold{k}" / "selesai.json").exists()
                                            for ar in ARSITEKTUR for kd in KONDISI for k in range(N_FOLD)):
        lap.tulis(KELUARAN / "audit_laporan.txt", ["AUDIT DIHENTIKAN: berkas proses tidak lengkap"])
        sys.exit(1)
    proses = muat_proses()
    cek_subjek_uji(lap, proses, man, folds)
    gab = gabung_oof(proses, man)
    cek_oof(lap, gab, man)
    cek_berpasangan(lap, gab)
    cek_prediksi(lap, proses)
    cek_metrik(lap, proses)
    cek_lingkungan(lap, proses)
    cek_kolaps(lap, proses)
    rp, ag, jalur, n_pg = tulis_ringkasan(proses, gab, man)

    kritis = {k: lap.status[k] for k in (2, 3, 4, 7)}
    boleh_b = all(v == "LULUS" for v in kritis.values())
    kepala = ["LANGKAH 9 BAGIAN A: AUDIT HASIL PELATIHAN",
              f"sumber: {HASIL}",
              f"pemetaan K: " + ", ".join(f"{v}={kd}x{ar}" for (kd, ar), v in KODE_K.items()),
              f"ringkas: " + ", ".join(f"{k}:{v}" for k, v in lap.status.items()),
              f"butir kritis 2,3,4,7: {'semua LULUS -> bagian B boleh dijalankan' if boleh_b else 'ADA GAGAL -> bagian B DIHENTIKAN'}",
              f"prediksi gabungan: {jalur.name} ({n_pg} baris)"]
    lap.tulis(KELUARAN / "audit_laporan.txt", kepala)
    (KELUARAN / "audit_status.json").write_text(
        json.dumps(dict(status=lap.status, boleh_bagian_b=boleh_b, prediksi_gabungan=jalur.name), indent=2),
        encoding="utf-8")
    print("\n".join(kepala))


if __name__ == "__main__":
    main()
