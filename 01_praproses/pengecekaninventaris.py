import re
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))  # semula Path(__file__).resolve().parent.parent
OUT = ROOT / "hasil_langkah1"
T_SAMPEL = 60.0
POLA = re.compile(r"^([A-Z])_(IR|L3D)_([AD])\.mp4$", re.IGNORECASE)


def meta(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None, None
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {"w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(fps, 3), "frame": n,
            "durasi": f"{int(n / fps // 60):02d}:{int(n / fps % 60):02d}" if fps else "?"}
    cap.set(cv2.CAP_PROP_POS_MSEC, T_SAMPEL * 1000)
    ok, fr = cap.read()
    cap.release()
    return info, (fr if ok else None)


def main():
    (OUT / "sampel_frame").mkdir(parents=True, exist_ok=True)

    # 1) video
    video = {}
    for p in ROOT.rglob("*.mp4"):
        m = POLA.match(p.name)
        if m:
            video.setdefault((m[1].upper(), m[3].upper()), {})[m[2].upper()] = p

    # 2) label: simpan versi mentah untuk dicek manual
    f_label = [p for p in ROOT.rglob("*.csv") if p.stem.lower() == "labels"]
    label = {}
    if f_label:
        mentah = f_label[0].read_text(encoding="utf-8", errors="replace").splitlines()
        (OUT / "labels_mentah.txt").write_text("\n".join(mentah[:10]), encoding="utf-8")
        df_l = pd.read_csv(f_label[0], header=None, dtype=str)
        for _, r in df_l.iterrows():
            m = re.match(r"^\s*([A-Za-z])_(Alert|Drowsy)\s*$", str(r.iloc[0]), re.I)
            if m:
                label[(m[1].upper(), "A" if m[2].lower() == "alert" else "D")] = list(r.iloc[1:11])

    # 3) gabungkan per (subjek, sesi)
    baris = []
    for s in "ABCDEFGHIJKLMNOPQRS":
        for sesi in "AD":
            v = video.get((s, sesi), {})
            r = {"subjek": s, "sesi": sesi, "ada_IR": "IR" in v, "ada_L3D": "L3D" in v,
                 "ada_label": (s, sesi) in label}
            frames = {}
            for jenis in ("IR", "L3D"):
                if jenis in v:
                    info, fr = meta(v[jenis])
                    if info:
                        r.update({f"{jenis}_{k}": x for k, x in info.items()})
                        frames[jenis] = fr
            for i, x in enumerate(label.get((s, sesi), []), 1):
                r[f"KSS{i}"] = x
            baris.append(r)

            # frame contoh berdampingan, skala asli (tanpa resize)
            if all(frames.get(j) is not None for j in ("IR", "L3D")):
                a, b = frames["IR"], frames["L3D"]
                H = max(a.shape[0], b.shape[0])
                pad = lambda im: cv2.copyMakeBorder(im, 0, H - im.shape[0], 0, 10,
                                                    cv2.BORDER_CONSTANT, value=(255, 255, 255))
                gabung = np.hstack([pad(a), pad(b)])
                ok, buf = cv2.imencode(".png", gabung)
                buf.tofile(str(OUT / "sampel_frame" / f"{s}_{sesi}.png"))

    df = pd.DataFrame(baris)
    df.to_csv(OUT / "inventaris.csv", index=False)

    # 4) ringkasan
    pakai = df[df.ada_IR & df.ada_L3D & df.ada_label]
    print(f"File label       : {f_label[0] if f_label else 'TIDAK DITEMUKAN'}")
    print(f"Sesi layak pakai : {len(pakai)}  |  subjek: {pakai.subjek.nunique()}")
    print(f"Subjek tanpa video: {sorted(set(df.subjek) - set(pakai.subjek))}")
    print(f"Subjek satu sesi : {sorted(pakai.groupby('subjek').filter(lambda g: len(g) == 1).subjek.unique())}")
    kol = ["subjek", "sesi", "IR_w", "IR_h", "IR_fps", "IR_durasi", "L3D_w", "L3D_h", "L3D_fps", "L3D_durasi"]
    print("\n" + pakai[[c for c in kol if c in pakai]].to_string(index=False))
    print(f"\nHasil tersimpan di {OUT}")


if __name__ == "__main__":
    main()
