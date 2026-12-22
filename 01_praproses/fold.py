import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "2.Hasil-Labeling" / "manifest_label.csv"
OUT = ROOT / "3.Hasil-Fold"

K = 5
VAL_FRAC = 0.2
SEED = 2026


def pilih_validasi(latih, fold, min_dua_kelas=2):
    """Pilih split dalam pertama dengan >= min_dua_kelas subjek dua kelas;
    jika tidak ada, ambil split dengan subjek dua kelas terbanyak."""
    n_dalam = int(round(1 / VAL_FRAC))
    sgkf = StratifiedGroupKFold(n_splits=n_dalam, shuffle=True, random_state=SEED + fold)
    dua = latih.groupby("subjek").label.nunique() == 2
    kandidat = []
    for _, idx in sgkf.split(latih, latih.label, latih.subjek):
        s = sorted(latih.iloc[idx].subjek.unique())
        kandidat.append((int(dua[s].sum()), s))
        if kandidat[-1][0] >= min_dua_kelas:
            return s
    n2, s = max(kandidat, key=lambda x: x[0])
    if n2 == 0:
        raise RuntimeError(f"Fold {fold}: validasi tanpa subjek dua kelas")
    print(f"PERINGATAN fold {fold}: validasi hanya {n2} subjek dua kelas")
    return s

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MANIFEST)
    subjek = sorted(df.subjek.unique())

    tabel = pd.DataFrame(index=pd.Index(subjek, name="subjek"))
    tabel["n_sampel"] = df.groupby("subjek").size()
    tabel["proporsi_drowsy"] = df.groupby("subjek").label.mean().round(3)
    tabel["dua_kelas"] = (df.groupby("subjek").label.nunique() == 2).astype(int)

    sgkf = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=SEED)
    for k, (i_lat, i_uji) in enumerate(sgkf.split(df, df.label, df.subjek)):
        uji = sorted(df.iloc[i_uji].subjek.unique())
        val = pilih_validasi(df.iloc[i_lat], k)
        tabel[f"fold{k}"] = "latih"
        tabel.loc[uji, f"fold{k}"] = "uji"
        tabel.loc[val, f"fold{k}"] = "validasi"
        tabel.loc[uji, "fold_uji"] = k

    peran = tabel[[f"fold{k}" for k in range(K)]]
    assert ((peran == "uji").sum(axis=1) == 1).all(), "Setiap subjek harus diuji tepat 1 kali"
    assert ((peran == "validasi").sum(axis=0) >= 1).all(), "Setiap fold harus punya validasi"
    tabel["fold_uji"] = tabel.fold_uji.astype(int)
    tabel.reset_index().to_csv(OUT / "folds.csv", index=False)

    L = ["LAPORAN LANGKAH 3 - PEMBAGIAN FOLD", "=" * 60,
         f"StratifiedGroupKFold K={K}, seed={SEED}, validasi ~{VAL_FRAC:.0%} subjek latih",
         f"Proporsi drowsy keseluruhan: {df.label.mean():.3f}"]
    for k in range(K):
        L.append(f"\nFold {k}:")
        for p in ("latih", "validasi", "uji"):
            s = list(tabel.index[tabel[f"fold{k}"] == p])
            d = df[df.subjek.isin(s)]
            n2 = int(tabel.loc[s, "dua_kelas"].sum())
            L.append(f"  {p:9s}: {len(s):2d} subjek {s} | n={len(d):5d} | "
                     f"drowsy={d.label.mean():.3f} | subjek dua kelas={n2}")
    L.append("\nIntegritas: tiap subjek menjadi data uji tepat satu kali; "
             "subjek latih/validasi dan uji tidak pernah beririsan dalam satu fold.")
    L.append("\n" + tabel.to_string())

    teks = "\n".join(L)
    (OUT / "laporan_fold.txt").write_text(teks, encoding="utf-8")
    print(teks)


if __name__ == "__main__":
    main()