"""Metrik deskriptif per subjek (MCC, BA, PR-AUC) dari prediksi out-of-fold Langkah 9.
Hanya membaca prediksi_gabungan.csv.gz; tidak mengubah berkas apa pun di proyek."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score, average_precision_score, roc_auc_score

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SUBJ = ['A', 'D', 'E', 'G', 'H', 'J', 'K', 'N', 'O', 'P', 'Q', 'R', 'S']

df = pd.read_csv(SRC / "prediksi_gabungan.csv.gz")
baris = []
for (k, kond, ars, s), g in df.groupby(["kode_k", "kondisi", "arsitektur", "subjek"]):
    y, p, pr = g["label"].values, g["pred"].values, g["prob_drowsy"].values
    dua = len(np.unique(y)) == 2
    mcc = matthews_corrcoef(y, p) if dua else np.nan
    satu_pred = len(np.unique(p)) == 1
    if dua and satu_pred:
        mcc = 0.0
    baris.append(dict(kode_k=k, kondisi=kond, arsitektur=ars, subjek=s, n=len(y), dua_kelas=dua,
                      mcc=mcc,
                      ba=balanced_accuracy_score(y, p) if dua else np.nan,
                      pr_auc=average_precision_score(y, pr) if dua else np.nan,
                      roc_auc=roc_auc_score(y, pr) if dua else np.nan))
per = pd.DataFrame(baris)
per.to_csv(OUT / "metrik_per_subjek.csv", index=False)

d = per[per.subjek.isin(SUBJ)]
def q(x): return pd.Series(dict(med=x.median(), q1=x.quantile(.25), q3=x.quantile(.75)))
rows = []
for (k, kond, ars), g in d.groupby(["kode_k", "kondisi", "arsitektur"]):
    r = dict(kode_k=k, kondisi=kond, arsitektur=ars, n_subjek=len(g))
    for m in ["mcc", "ba", "pr_auc", "roc_auc"]:
        s = q(g[m]); r.update({f"{m}_med": s.med, f"{m}_q1": s.q1, f"{m}_q3": s.q3})
    rows.append(r)
ring = pd.DataFrame(rows)
# metrik gabungan (seluruh 16 subjek)
gab = []
for (k,), g in df.groupby(["kode_k"]):
    y, p, pr = g["label"].values, g["pred"].values, g["prob_drowsy"].values
    gab.append(dict(kode_k=k, mcc_gab=matthews_corrcoef(y, p), ba_gab=balanced_accuracy_score(y, p),
                    pr_auc_gab=average_precision_score(y, pr), roc_auc_gab=roc_auc_score(y, pr),
                    n=len(y), prop_drowsy=y.mean()))
ring = ring.merge(pd.DataFrame(gab), on="kode_k")
ring.to_csv(OUT / "ringkasan_deskriptif.csv", index=False)
pd.set_option("display.width", 250)
print(ring.round(3).to_string(index=False))
mat = d.pivot(index="subjek", columns="kode_k", values="mcc")
mat.to_csv(OUT / "mcc_matriks_subjek.csv")
print(mat.round(3).to_string())
for m in ["ba", "pr_auc"]:
    print(m); print(d.pivot(index="subjek", columns="kode_k", values=m).round(3).to_string())
