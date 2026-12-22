"""Confusion matrix gabungan (Persamaan 3.10) per konfigurasi dan per subjek dari keluaran langkah 9.

Dua sumber dicocokkan: jumlah confusion_matrix 5 fold di metrik_uji.json, dan hitungan langsung
label vs pred di prediksi_gabungan. Hanya membaca; menulis confusion_matrix_gabungan.csv dan
confusion_matrix_per_subjek.csv.
"""
import json

import numpy as np
import pandas as pd

from audit_hasil import ARSITEKTUR, HASIL, KELUARAN, KODE_K, KONDISI, N_FOLD
from uji_kecerahan import mcc, muat_cnn


def hitung_cm(g):
    y, p = g["label"].to_numpy(), g["pred"].to_numpy()
    return dict(tn=int(((p == 0) & (y == 0)).sum()), fp=int(((p == 1) & (y == 0)).sum()),
                fn=int(((p == 0) & (y == 1)).sum()), tp=int(((p == 1) & (y == 1)).sum()))


def tambah_turunan(df):
    df["n"] = df[["tn", "fp", "fn", "tp"]].sum(axis=1)
    df["recall"] = df["tp"] / (df["tp"] + df["fn"]).replace(0, np.nan)
    df["spesifisitas"] = df["tn"] / (df["tn"] + df["fp"]).replace(0, np.nan)
    df["presisi"] = df["tp"] / (df["tp"] + df["fp"]).replace(0, np.nan)
    return df


def main():
    cnn = muat_cnn()
    gab, subj = [], []
    for kd in KONDISI:
        for ar in ARSITEKTUR:
            kk = KODE_K[(kd, ar)]
            d = cnn[cnn["kode_k"] == kk]
            cm = hitung_cm(d)
            cm_json = {k: 0 for k in cm}
            for f in range(N_FOLD):
                mj = json.loads((HASIL / ar / kd / f"fold{f}" / "metrik_uji.json").read_text(encoding="utf-8"))
                for k in cm_json:
                    cm_json[k] += mj["confusion_matrix"][k]
            assert cm == cm_json, f"{kk}: {cm} != {cm_json}"
            y = np.r_[np.zeros(cm["tn"] + cm["fp"]), np.ones(cm["fn"] + cm["tp"])]
            p = np.r_[np.zeros(cm["tn"]), np.ones(cm["fp"]), np.zeros(cm["fn"]), np.ones(cm["tp"])]
            gab.append(dict(kode_k=kk, kondisi=kd, arsitektur=ar, **cm, mcc_gabungan=mcc(y, p)))
            for s, g in d.groupby("subjek", sort=True):
                c = hitung_cm(g)
                subj.append(dict(kode_k=kk, kondisi=kd, arsitektur=ar, subjek=s, **c,
                                 dua_kelas=bool(0 < c["fn"] + c["tp"] < len(g)),
                                 mcc=mcc(g["label"], g["pred"])))
    gab = tambah_turunan(pd.DataFrame(gab))
    subj = tambah_turunan(pd.DataFrame(subj))
    subj.loc[~subj["dua_kelas"], "mcc"] = np.nan          # kriteria tambahan 3.3.2
    rinci = pd.read_csv(KELUARAN / "uji_kecerahan_rinci.csv").set_index("kode_k")
    assert np.allclose(gab["mcc_gabungan"], rinci.loc[gab["kode_k"], "mcc_gabungan"])
    gab.to_csv(KELUARAN / "confusion_matrix_gabungan.csv", index=False)
    subj.to_csv(KELUARAN / "confusion_matrix_per_subjek.csv", index=False)
    print("cocok: jumlah metrik_uji.json == prediksi_gabungan; MCC == uji_kecerahan_rinci.csv")
    print(gab[["kode_k", "kondisi", "arsitektur", "tn", "fp", "fn", "tp", "n", "mcc_gabungan",
               "recall", "spesifisitas"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
