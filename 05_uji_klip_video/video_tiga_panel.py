# -*- coding: utf-8 -*-
"""
TAMBAHAN (di luar Fase 2-6) - Video tiga panel tahapan pra-pemrosesan jalur RGB + CLAHE (K07).

Tujuan: memperlihatkan apa yang terjadi pada frame RGB sebelum masuk model:
  panel 1 : RGB bersih (frame asli video) + kotak wajah YuNet (deteksi pada frame bersih)
  panel 2 : setelah degradasi Poisson-Gaussian frame utuh (simulasi cahaya rendah)
  panel 3 : setelah degradasi + CLAHE frame utuh
  baris bawah: potongan wajah 224x224 ketiga tahap; potongan panel 3 = masukan model K07.

Semua citra dibangkitkan oleh praproses_video.praproses_frame (fungsi yang sama dengan Fase 3, 4, 6)
dengan benih degradasi yang sama (praproses_video.benih_video), sehingga derau yang tampil adalah derau
yang diterima model. Tidak ada parameter baru, tidak membaca checkpoint, tidak mengubah keluaran fase lain.

Pemeriksaan:
  semua 60 frame/klip : indeks frame = round(t*fps); status deteksi = prediksi_per_frame.csv (jalur rgb_clahe)
  15 frame/klip pada stempel waktu pelatihan (t kelipatan 2 s, m ada di manifest_wajah):
    kotak wajah = manifest_wajah
    frame utuh bersih / degradasi  vs dataset_siap_latih/frame_penuh/{rgb_bersih, rgb_degradasi}
    potongan bersih / degradasi / CLAHE vs dataset_siap_latih/crop/{rgb_bersih, rgb_degradasi, rgb_clahe}
    target selisih piksel maks = 0

Keluaran (video_tiga_panel/):
  <subjek>_<sesi>_j<jendela>.mp4 (mp4v, 30 fps, tiap frame sampel ditahan 15 frame = waktu nyata)
  validasi_tiga_panel_rinci.csv, validasi_tiga_panel.txt; catatan di log_uji_video.txt

Pemakaian (dari folder ini):
  ..\.venv\Scripts\python.exe video_tiga_panel.py              -> 26 klip
  ..\.venv\Scripts\python.exe video_tiga_panel.py K_D_j7 A_A_j1 -> klip tertentu
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import praproses_video as pv
from visualisasi_video import GELAP, bgr, koma, teks_label

ROOT, OUT = pv.ROOT, pv.OUT
DIR = OUT / "video_tiga_panel"
DATA = ROOT / "dataset_siap_latih"
FPS_VIDEO = 30
TAHAN = FPS_VIDEO // pv.FPS_SAMPEL               # 15 frame video per frame sampel

W, H = 440, 370                                  # resolusi video RGB UL-DD
S = 224
CELAH, H_KEPALA, H_BAWAH, H_KAKI = 12, 58, S, 58
W_KANVAS = 3 * W + 4 * CELAH                     # 1368
H_KANVAS = H_KEPALA + H + CELAH + H_BAWAH + CELAH + H_KAKI
H_KANVAS += H_KANVAS % 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
G = {k: bgr(v) for k, v in GELAP.items()}
JUDUL = ("1. RGB bersih (frame asli video)", "2. Setelah degradasi Poisson-Gaussian",
         "3. Degradasi + CLAHE (dipotong = masukan model)")
CACHE = (("frame_bersih", "frame_penuh", "rgb_bersih"), ("frame_degradasi", "frame_penuh", "rgb_degradasi"),
         ("crop_bersih", "crop", "rgb_bersih"), ("crop_degradasi", "crop", "rgb_degradasi"),
         ("crop_clahe", "crop", "rgb_clahe"))


def jalur_video(p):
    """Path di klip_uji.csv ditulis di Windows; bila tidak ada apa adanya, petakan relatif ke ROOT."""
    if Path(p).exists():
        return Path(p)
    s = str(p).replace("\\", "/")
    i = s.find("UL-DD/")
    q = ROOT / s[i + len("UL-DD/"):] if i >= 0 else None
    if q is None or not q.exists():
        raise FileNotFoundError(p)
    return q


def tulis(img, teks, x, y, warna, skala=0.45, tebal=1):
    cv2.putText(img, teks, (int(x), int(y)), FONT, skala, warna, tebal, cv2.LINE_AA)


def intensitas(img):
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())


def selisih(a, b):
    if a is None or b is None or a.shape != b.shape:
        return np.nan
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())


def baca_cache(sub, nama, kode, m):
    p = DATA / sub / nama / kode / f"{m:05d}.png"
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) if p.exists() else None


def susun_frame(k, t, idx, fr, h, crop_bersih, cek):
    img = np.full((H_KANVAS, W_KANVAS, 3), G["bidang"], np.uint8)
    tulis(img, f"Subjek {k.subjek} | sesi {k.sesi} | jendela KSS {k.jendela_kss} | KSS {k.kss:g} -> label "
               f"{teks_label(int(k.label)).upper()} | fold uji {k.fold_uji}", CELAH, 24, G["tinta"], 0.58)
    tulis(img, f"Tahapan pra-pemrosesan jalur RGB + CLAHE (K07) | t = {koma(t, 1)} s dari awal sesi "
               f"(detik {koma(t - k.t_mulai_rgb, 1)} dalam klip) | indeks frame video {idx}",
          CELAH, 46, G["tinta2"], 0.45)
    x0, y0, s = h["kotak"]
    par = h["param_degradasi"]
    citra = (fr, h["frame_deg"], h["frame_tampil"])
    crop = (crop_bersih, h["crop_deg"], h["crop"])
    info = ([f"skor YuNet {koma(h['skor'])}", "kotak dari frame ini dipakai", "untuk panel 2 dan 3"],
            ["parameter degradasi frame ini:", f"k = {koma(par['k'], 4)}", f"a = {par['a']:.2e}".replace(".", ","),
             f"sigma_r = {par['sigma_r']:.2e}".replace(".", ",")],
            ["CLAHE kanal L,", "clip limit 2,0, tile 8x8", "-> resize 224, BGR->RGB,", "normalisasi -> model K07"])
    for j in range(3):
        x = CELAH + j * (W + CELAH)
        y = H_KEPALA
        p = citra[j].copy()
        cv2.rectangle(p, (x0, y0), (x0 + s, y0 + s), G["rgb"], 2)
        img[y:y + H, x:x + W] = p
        lebar = cv2.getTextSize(JUDUL[j], FONT, 0.45, 1)[0][0]
        cv2.rectangle(img, (x, y), (x + lebar + 14, y + 24), G["permukaan"], -1)
        tulis(img, JUDUL[j], x + 7, y + 17, G["tinta"])
        # baris bawah: potongan + keterangan
        y += H + CELAH
        img[y:y + S, x:x + S] = crop[j]
        cv2.rectangle(img, (x + S + 8, y), (x + W, y + S), G["permukaan"], -1)
        cv2.rectangle(img, (x + S + 8, y), (x + S + 12, y + S), G["rgb"], -1)
        tx = x + S + 22
        tulis(img, "potongan 224x224", tx, y + 22, G["tinta"])
        tulis(img, "rerata intensitas (0-255)", tx, y + 48, G["redup"], 0.4)
        tulis(img, f"frame {koma(intensitas(citra[j]), 1)} | wajah {koma(intensitas(crop[j]), 1)}",
              tx, y + 68, G["tinta2"], 0.42)
        for n, baris in enumerate(info[j]):
            tulis(img, baris, tx, y + 104 + 22 * n, G["tinta2"], 0.42)
    # kaki: hasil pemeriksaan terhadap cache pelatihan
    y = H_KANVAS - H_KAKI + 22
    if cek is None:
        cv2.circle(img, (CELAH + 8, y - 5), 6, G["redup"], -1, cv2.LINE_AA)
        tulis(img, f"Frame tambahan 2 fps (bukan sampel pelatihan 0,5 fps): tidak ada pembanding cache; benih derau "
                   f"SHA-256('2026|{k.subjek}|{k.sesi}|t={t:.3f}')", CELAH + 22, y, G["tinta2"], 0.42)
    else:
        ok = cek["lulus"]
        cx, cy = CELAH + 8, y - 5
        if ok:
            cv2.circle(img, (cx, cy), 6, G["baik"], -1, cv2.LINE_AA)
        else:
            cv2.line(img, (cx - 5, cy - 5), (cx + 5, cy + 5), G["kritis"], 2, cv2.LINE_AA)
            cv2.line(img, (cx - 5, cy + 5), (cx + 5, cy - 5), G["kritis"], 2, cv2.LINE_AA)
        teks = (f"Sampel pelatihan m = {cek['m']}: kotak wajah = manifest, 5 citra (frame bersih, frame degradasi, "
                f"3 potongan) identik dengan cache pelatihan, selisih piksel maks 0" if ok else
                f"Sampel pelatihan m = {cek['m']}: TIDAK identik dengan cache pelatihan (lihat validasi_tiga_panel_rinci.csv)")
        tulis(img, teks, CELAH + 22, y, G["tinta"], 0.42)
    tulis(img, "Wajah dideteksi pada frame bersih (urutan pelatihan); degradasi dan CLAHE diterapkan pada frame utuh, "
               "lalu dipotong dengan kotak yang sama.", CELAH, H_KANVAS - 12, G["redup"], 0.38)
    return img


def render_klip(k, net, clahe, man, pred, rek):
    klip_id = f"{k.subjek}_{k.sesi}_j{k.jendela_kss}"
    kode = f"{k.subjek}_{k.sesi}"
    ms = man[(man.subjek == k.subjek) & (man.sesi == k.sesi)].set_index("m")
    pr = pred[(pred.klip_id == klip_id) & (pred.jalur == "rgb_clahe")].set_index("timestamp_s")
    path = jalur_video(k.path_rgb)
    fps = cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS)
    p_out = DIR / f"{klip_id}.mp4"
    w = cv2.VideoWriter(str(p_out), cv2.VideoWriter_fourcc(*"mp4v"), FPS_VIDEO, (W_KANVAS, H_KANVAS))
    if not w.isOpened():
        raise RuntimeError(f"VideoWriter gagal dibuka: {p_out}")
    n = 0
    for idx, t, fr in pv.baca_klip(path, k.t_mulai_rgb, k.t_selesai_rgb):
        if fr.shape[:2] != (H, W):
            raise RuntimeError(f"{klip_id}: resolusi {fr.shape[:2]} != {(H, W)}")
        if idx != int(round(t * fps)):
            raise RuntimeError(f"{klip_id} t={t}: indeks frame {idx} != round(t*fps)")
        h = pv.praproses_frame(fr, "rgb", net=net, clahe=clahe, subjek=k.subjek, sesi=k.sesi, t=t)
        if h["status"] != pr.loc[t, "status_deteksi"]:
            raise RuntimeError(f"{klip_id} t={t}: status deteksi berbeda dengan prediksi_per_frame.csv")
        if h["kotak"] is None:
            raise RuntimeError(f"{klip_id} t={t}: wajah tidak terdeteksi (tidak ada di run ini)")
        crop_bersih = pv.cw.potong(fr, *h["kotak"])
        r = dict(klip_id=klip_id, t=t, frame=idx, status=h["status"], status_sama_prediksi=True,
                 k=h["param_degradasi"]["k"], a=h["param_degradasi"]["a"],
                 sigma_r=h["param_degradasi"]["sigma_r"], intensitas_bersih=intensitas(fr),
                 intensitas_degradasi=intensitas(h["frame_deg"]), intensitas_clahe=intensitas(h["frame_tampil"]))
        cek = None
        m = t * pv.lb.FS
        if abs(m - round(m)) < 1e-9 and int(round(m)) in ms.index:
            m = int(round(m))
            b = ms.loc[m]
            r["m"] = m
            r["frame_sama_manifest"] = idx == int(b.frame_rgb)
            r["kotak_sama_manifest"] = h["kotak"] == (int(b.rgb_x0), int(b.rgb_y0), int(b.rgb_sisi))
            kita = dict(frame_bersih=fr, frame_degradasi=h["frame_deg"], crop_bersih=crop_bersih,
                        crop_degradasi=h["crop_deg"], crop_clahe=h["crop"])
            for nama, sub, folder in CACHE:
                r[f"maks_{nama}"] = selisih(kita[nama], baca_cache(sub, folder, kode, m))
            lulus = (r["frame_sama_manifest"] and r["kotak_sama_manifest"]
                     and all(r[f"maks_{nama}"] == 0 for nama, _, _ in CACHE))
            r["lulus"] = lulus
            cek = dict(m=m, lulus=lulus)
        rek.append(r)
        img = susun_frame(k, t, idx, fr, h, crop_bersih, cek)
        for _ in range(TAHAN):
            w.write(img)
        n += 1
    w.release()
    cap = cv2.VideoCapture(str(p_out))
    n_tulis = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n != 60 or n_tulis != n * TAHAN:
        raise RuntimeError(f"{klip_id}: {n} frame sampel, {n_tulis} frame video (harap 60 dan {60 * TAHAN})")
    return klip_id, n


def main():
    t_awal = time.time()
    DIR.mkdir(parents=True, exist_ok=True)
    klip = pd.read_csv(OUT / "klip_uji.csv")
    klip["klip_id"] = klip.subjek + "_" + klip.sesi + "_j" + klip.jendela_kss.astype(str)
    if sys.argv[1:]:
        tak_ada = set(sys.argv[1:]) - set(klip.klip_id)
        if tak_ada:
            raise SystemExit(f"klip tidak ada di klip_uji.csv: {sorted(tak_ada)}")
        klip = klip[klip.klip_id.isin(sys.argv[1:])]
    man = pd.read_csv(ROOT / "4.Hasil-DeteksiWajah" / "manifest_wajah.csv")
    pred = pd.read_csv(OUT / "prediksi_per_frame.csv")
    net, clahe = pv.buat_detektor(), pv.buat_clahe()
    rek = []
    for _, k in klip.iterrows():
        klip_id, n = render_klip(k, net, clahe, man, pred, rek)
        print(f"video_tiga_panel: {klip_id}.mp4 ({n} frame sampel, {time.time() - t_awal:.0f} s)", flush=True)

    df = pd.DataFrame(rek)
    p_rinci = DIR / "validasi_tiga_panel_rinci.csv"
    if p_rinci.exists() and sys.argv[1:]:                    # run sebagian: gabungkan dengan hasil sebelumnya
        lama = pd.read_csv(p_rinci)
        df = pd.concat([lama[~lama.klip_id.isin(df.klip_id)], df], ignore_index=True)
    df.to_csv(p_rinci, index=False)
    sp = df[df.m.notna()]
    lulus = bool(sp.lulus.all()) and len(sp) == 15 * df.klip_id.nunique()
    L = ["VIDEO TIGA PANEL - pemeriksaan terhadap cache pelatihan", "=" * 70, time.strftime("%Y-%m-%d %H:%M:%S"),
         f"Python {sys.version.split()[0]}, OpenCV {cv2.__version__}, numpy {np.__version__}",
         f"Klip: {df.klip_id.nunique()} | frame sampel 2 fps: {len(df)} | status deteksi = prediksi_per_frame.csv: "
         f"{len(df)}/{len(df)}",
         f"Frame pada stempel waktu pelatihan: {len(sp)}",
         f"  indeks frame = manifest  : {int(sp.frame_sama_manifest.sum())}/{len(sp)}",
         f"  kotak wajah = manifest   : {int(sp.kotak_sama_manifest.sum())}/{len(sp)}"]
    for nama, sub, folder in CACHE:
        kol = sp[f"maks_{nama}"]
        L.append(f"  {nama:<16} vs {sub}/{folder:<14}: identik {int((kol == 0).sum())}/{len(sp)} | maks {kol.max():.0f}")
    L += ["", "Rerata intensitas frame utuh (0-255), semua frame sampel:",
          f"  bersih {df.intensitas_bersih.mean():.1f} | degradasi {df.intensitas_degradasi.mean():.1f} | "
          f"degradasi + CLAHE {df.intensitas_clahe.mean():.1f}",
          f"\nKESIMPULAN: {'LULUS - citra yang ditampilkan identik dengan citra pelatihan' if lulus else 'TIDAK LULUS'}"]
    teks = "\n".join(L)
    print(teks)
    n_total = pd.read_csv(OUT / "klip_uji.csv").shape[0]
    if df.klip_id.nunique() < n_total:                      # run bertahap: ringkasan & log saat lengkap
        print(f"(run sebagian: {df.klip_id.nunique()}/{n_total} klip tercatat; validasi_tiga_panel.txt dan "
              f"log ditulis setelah semua klip lengkap)")
    else:
        (DIR / "validasi_tiga_panel.txt").write_text(teks, encoding="utf-8")
        with open(OUT / "log_uji_video.txt", "a", encoding="utf-8") as f:
            f.write(f"\n{'=' * 70}\nTAMBAHAN - video tiga panel ({time.strftime('%Y-%m-%d %H:%M:%S')})\n"
                    f"{n_total} klip di video_tiga_panel/\n{teks}\n")
    if not lulus:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
