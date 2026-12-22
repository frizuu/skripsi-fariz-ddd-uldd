import re
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent
OUT = ROOT / "hasil_langkah2"
INVENTARIS = ROOT / "hasil_langkah1" / "inventaris.csv"

FS = 0.5            # laju pengambilan (frame/detik), Pers. 2.12
INTERVAL_S = 240    # panjang interval KSS (detik), Pers. 2.1
N_INTERVAL = 10
TAU = 7             # Pers. 2.2: KSS >= 7 -> drowsy

POLA_VIDEO = re.compile(r"^([A-Z])_(IR|L3D)_([AD])\.mp4$", re.IGNORECASE)
POLA_LABEL = re.compile(r"^\s*([A-Za-z])_(Alert|Drowsy)\s*$", re.IGNORECASE)


def baca_label():
    """Format UL-DD: 'A_Alert,4,4,...' tanpa header. Skor bisa pecahan (mis. 7.5)."""
    f = next(p for p in ROOT.rglob("*.csv") if p.stem.lower() == "labels")
    df = pd.read_csv(f, header=None, dtype=str)
    label, pecahan, dilewati = {}, [], []
    for _, r in df.iterrows():
        m = POLA_LABEL.match(str(r.iloc[0]))
        if not m:
            dilewati.append(str(r.iloc[0]))
            continue
        kunci = (m[1].upper(), m[2][0].upper())            # ('A', 'D')
        skor = pd.to_numeric(r.iloc[1:1 + N_INTERVAL], errors="coerce").tolist()
        label[kunci] = skor
        pecahan += [(f"{kunci[0]}_{kunci[1]}", j + 1, s)
                    for j, s in enumerate(skor) if pd.notna(s) and s != int(s)]
    return label, pecahan, dilewati


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(INVENTARIS)
    inv = inv[inv.ada_IR & inv.ada_L3D & inv.ada_label]

    video = {}
    for p in ROOT.rglob("*.mp4"):
        m = POLA_VIDEO.match(p.name)
        if m:
            video.setdefault((m[1].upper(), m[3].upper()), {})[m[2].upper()] = str(p)

    label, pecahan, dilewati = baca_label()

    baris = []
    for _, s in inv.iterrows():
        kss = label[(s.subjek, s.sesi)]
        dur_ir = s.IR_frame / s.IR_fps
        dur_rgb = s.L3D_frame / s.L3D_fps
        t_akhir = min(dur_ir, dur_rgb, N_INTERVAL * INTERVAL_S)
        m = 0
        while (t := m / FS) < t_akhir:
            f_ir, f_rgb = int(round(t * s.IR_fps)), int(round(t * s.L3D_fps))
            j = int(t // INTERVAL_S) + 1                          # Pers. 2.1
            skor = kss[j - 1]
            if f_ir < s.IR_frame and f_rgb < s.L3D_frame and pd.notna(skor):
                baris.append({
                    "sample_id": f"{s.subjek}_{s.sesi}_{m:05d}",
                    "subjek": s.subjek, "sesi": s.sesi, "m": m, "t_detik": t,
                    "frame_ir": f_ir, "frame_rgb": f_rgb,
                    "interval_j": j, "kss": float(skor),
                    "label": int(skor >= TAU),                     # Pers. 2.2
                    "path_ir": video[(s.subjek, s.sesi)]["IR"],
                    "path_rgb": video[(s.subjek, s.sesi)]["L3D"],
                })
            m += 1

    df = pd.DataFrame(baris)
    df.to_csv(OUT / "manifest_label.csv", index=False)

    # ---------------------------------------------------------------- laporan
    L = ["LAPORAN LANGKAH 2 - PELABELAN", "=" * 60,
         f"Baris Labels.csv yang tidak dikenali: {dilewati if dilewati else 'tidak ada'}",
         f"Skor KSS pecahan (dipertahankan apa adanya, lalu dibandingkan dengan tau={TAU}):"]
    L += [f"  {k} interval {j}: {v}" for k, j, v in pecahan] or ["  tidak ada"]

    L.append(f"\nTotal stempel waktu: {len(df)} | subjek: {df.subjek.nunique()} | "
             f"sesi: {df.groupby(['subjek', 'sesi']).ngroups}")
    L.append(f"alert={int((df.label == 0).sum())}  drowsy={int((df.label == 1).sum())}  "
             f"proporsi drowsy={df.label.mean():.3f}")

    L.append("\nJumlah sampel dan interval terakhir per sesi (cek sesi pendek A_D dan N_D):")
    akhir = df.groupby(["subjek", "sesi"]).agg(interval_maks=("interval_j", "max"),
                                                n=("m", "size"))
    L.append(akhir.to_string())

    L.append("\nSampel per subjek x kelas:")
    L.append(pd.crosstab(df.subjek, df.label).rename(columns={0: "alert", 1: "drowsy"}).to_string())
    dua = df.groupby("subjek").label.nunique()
    L.append(f"\nSubjek dua kelas (masuk uji statistik per subjek): {sorted(dua[dua == 2].index)}")
    L.append(f"Subjek satu kelas (hanya pelatihan & metrik gabungan): {sorted(dua[dua == 1].index)}")

    L.append("\nKERANCUAN SESI-LABEL (sesi A/D direkam pada hari berbeda)")
    L.append(pd.crosstab(df.sesi, df.label).rename(columns={0: "alert", 1: "drowsy"}).to_string())
    L.append(f"Proporsi label == sesi: {((df.sesi == 'D').astype(int) == df.label).mean():.3f}")

    L.append("\nDistribusi skor KSS:")
    L.append(df.kss.value_counts().sort_index().to_string())

    teks = "\n".join(L)
    (OUT / "laporan_label.txt").write_text(teks, encoding="utf-8")
    print(teks)


if __name__ == "__main__":
    main()