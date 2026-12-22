# -*- coding: utf-8 -*-
"""
FASE 6 - Visualisasi uji video (setelah inferensi; prediksi dibaca dari prediksi_per_frame.csv).

1. gambar/prob_<subjek>_<sesi>_j<jendela>.png : prob_drowsy vs waktu, RGB + CLAHE dan IR, garis ambang,
   penanda frame RGB tanpa wajah.
2. video/<subjek>_<sesi>_j<jendela>.mp4        : frame RGB + CLAHE dan IR berdampingan pada stempel waktu
   yang sama, kotak wajah, probabilitas/prediksi, label. Penjajaran hanya untuk tampilan; kedua kamera
   tidak berpasangan secara spasial.
   video/montase_uji_video_13subjek.mp4                 : semua klip + kartu judul per subjek.

Video: frame sampel 2 fps, masing-masing ditahan 0,5 s pada 30 fps (durasi = waktu nyata).
Frame tampilan dibangkitkan ulang dengan praproses_video.praproses_frame (deterministik); status deteksi
dicek sama dengan prediksi_per_frame.csv.
"""
import time
import warnings

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

import praproses_video as pv  # noqa: E402

OUT = pv.OUT
AMBANG = 0.5
FPS_VIDEO = 30
TAHAN = FPS_VIDEO // pv.FPS_SAMPEL           # 15 frame video per frame sampel
DETIK_KARTU = 3

# palet (dataviz: kategorikal slot 1-2 tervalidasi; status good/critical; tinta & permukaan)
TERANG = dict(rgb="#2a78d6", ir="#eb6834", tinta="#0b0b0b", tinta2="#52514e", redup="#898781",
              grid="#e1e0d9", sumbu="#c3c2b7", permukaan="#fcfcfb", kritis="#d03b3b")
GELAP = dict(rgb="#3987e5", ir="#d95926", tinta="#f0efec", tinta2="#c3c2b7", redup="#898781",
             grid="#2c2c2a", sumbu="#383835", permukaan="#1a1a19", bidang="#0d0d0d",
             baik="#0ca30c", kritis="#d03b3b")
NAMA = {"rgb_clahe": "RGB + CLAHE", "ir": "IR"}

plt.rcParams.update({"font.family": ["Carlito", "DejaVu Sans"], "font.size": 9})
warnings.filterwarnings("ignore", message="findfont")


def koma(x, dig=2):
    return f"{x:.{dig}f}".replace(".", ",")


def bgr(hexa):
    h = hexa.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def teks_label(lb):
    return "drowsy" if lb == 1 else "alert"


# ============================================================================ 1. plot
def plot_klip(g, k, klip_id):
    c = TERANG
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
    fig.patch.set_facecolor(c["permukaan"])
    ax.set_facecolor(c["permukaan"])
    t0 = k.t_mulai_rgb
    ax.axhline(AMBANG, color=c["redup"], lw=1, ls=(0, (2, 3)), zorder=1, label=f"ambang {koma(AMBANG, 1)}")
    for jalur in ("rgb_clahe", "ir"):
        s = g[g.jalur == jalur].sort_values("timestamp_s")
        warna = c["rgb" if jalur == "rgb_clahe" else "ir"]
        x = s.timestamp_s - t0
        ax.plot(x, s.prob_drowsy, color=warna, lw=1.8, label=NAMA[jalur], zorder=3,
                solid_capstyle="round", solid_joinstyle="round")
        akhir = s.dropna(subset=["prob_drowsy"]).iloc[-1]
        ax.annotate(NAMA[jalur], (akhir.timestamp_s - t0, akhir.prob_drowsy), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=c["tinta"])
        tanpa = s[s.status_deteksi == "wajah_tidak_terdeteksi"]
        if len(tanpa):
            ax.scatter(tanpa.timestamp_s - t0, np.full(len(tanpa), -0.035), marker="x", s=22, lw=1.2,
                       color=c["kritis"], zorder=4, label="wajah RGB tidak terdeteksi (tidak diprediksi)")
    ax.set_xlim(-0.5, 30)
    ax.set_ylim(-0.07, 1.03)
    ax.set_xlabel("Waktu dalam klip (detik)", color=c["tinta2"])
    ax.set_ylabel("Probabilitas drowsy", color=c["tinta2"])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: koma(v, 1)))
    ax.grid(axis="y", color=c["grid"], lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(c["sumbu"])
    ax.tick_params(colors=c["tinta2"], labelsize=8)
    ax.set_title(f"Subjek {k.subjek}, sesi {k.sesi}, jendela {k.jendela_kss}: KSS {k.kss:g} "
                 f"(label {teks_label(k.label)})", loc="left", fontsize=10, color=c["tinta"], fontweight="bold")
    fig.text(0.0, 0.0, f"Fold uji {k.fold_uji} | t = {koma(t0, 0)}-{koma(k.t_selesai_rgb, 0)} s dari awal sesi | "
             f"MobileNetV4-Conv-S | 2 fps", fontsize=7, color=c["redup"], ha="left", va="bottom")
    ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=10, color=c["tinta"], fontweight="bold", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8, ncol=4,
              labelcolor=c["tinta"], borderaxespad=0.2, handlelength=2.4)
    fig.tight_layout(rect=(0, 0.03, 0.95, 1))
    p = OUT / "gambar" / f"prob_{klip_id}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, facecolor=fig.get_facecolor())
    plt.close(fig)
    return p


# ============================================================================ 2. video
W_RGB, H_PANEL = 440, 370
W_IR = int(round(240 * H_PANEL / 220))          # 404
CELAH, H_KEPALA, H_INFO, H_GARIS = 12, 52, 58, 150
W_KANVAS = W_RGB + W_IR + 3 * CELAH             # 880
H_KANVAS = H_KEPALA + H_PANEL + H_INFO + H_GARIS + 2 * CELAH
H_KANVAS += H_KANVAS % 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
G = {k: bgr(v) for k, v in GELAP.items()}


def tulis(img, teks, x, y, warna, skala=0.5, tebal=1):
    cv2.putText(img, teks, (int(x), int(y)), FONT, skala, warna, tebal, cv2.LINE_AA)


def kanvas_kosong():
    return np.full((H_KANVAS, W_KANVAS, 3), G["bidang"], np.uint8)


def panel_info(img, x, w, y, jalur, b, label):
    cv2.rectangle(img, (x, y), (x + w, y + H_INFO), G["permukaan"], -1)
    warna = G["rgb" if jalur == "rgb_clahe" else "ir"]
    cv2.rectangle(img, (x, y), (x + 4, y + H_INFO), warna, -1)
    if pd.isna(b.prob_drowsy):
        tulis(img, f"{NAMA[jalur]}: wajah tidak terdeteksi - tidak diprediksi", x + 14, y + 24, G["redup"], 0.5)
        return
    pred = int(b.prediksi)
    tulis(img, f"{NAMA[jalur]}  p(drowsy) = {koma(b.prob_drowsy)}  ->  {teks_label(pred).upper()}",
          x + 14, y + 24, G["tinta"], 0.52)
    benar = pred == label
    st = G["baik"] if benar else G["kritis"]
    cx, cy = x + 20, y + 43
    if benar:
        cv2.circle(img, (cx, cy), 6, st, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (cx - 5, cy - 5), (cx + 5, cy + 5), st, 2, cv2.LINE_AA)
        cv2.line(img, (cx - 5, cy + 5), (cx + 5, cy - 5), st, 2, cv2.LINE_AA)
    status = "" if b.status_deteksi in ("wajah_terdeteksi", "normal") else f"  | deteksi: {b.status_deteksi}"
    tulis(img, f"{'sesuai' if benar else 'tidak sesuai'} label{status}", cx + 14, cy + 5, G["tinta2"], 0.45)


def garis_waktu(img, y0, sr, si, i, t_mulai):
    """Kurva prob_drowsy kedua jalur sampai frame ke-i, garis ambang, posisi waktu sekarang."""
    x0, x1 = CELAH + 70, W_KANVAS - CELAH - 16
    y_atas, y_bawah = y0 + 30, y0 + H_GARIS - 22
    cv2.rectangle(img, (CELAH, y0), (W_KANVAS - CELAH, y0 + H_GARIS), G["permukaan"], -1)

    def px(t):
        return int(round(x0 + (t - t_mulai) / 30 * (x1 - x0)))

    def py(p):
        return int(round(y_bawah - p * (y_bawah - y_atas)))

    for v in (0.0, 1.0):
        cv2.line(img, (x0, py(v)), (x1, py(v)), G["grid"], 1)
        tulis(img, koma(v, 1), CELAH + 34, py(v) + 4, G["redup"], 0.38)
    for xx in range(x0, x1, 8):                                  # ambang putus-putus
        cv2.line(img, (xx, py(AMBANG)), (min(xx + 3, x1), py(AMBANG)), G["redup"], 1)
    tulis(img, koma(AMBANG, 1), CELAH + 34, py(AMBANG) + 4, G["redup"], 0.38)
    for s, kunci in ((sr, "rgb"), (si, "ir")):
        tt = s.timestamp_s.to_numpy()[: i + 1]
        pp = s.prob_drowsy.to_numpy()[: i + 1]
        for a in range(1, len(tt)):
            if np.isfinite(pp[a - 1]) and np.isfinite(pp[a]):
                cv2.line(img, (px(tt[a - 1]), py(pp[a - 1])), (px(tt[a]), py(pp[a])), G[kunci], 2, cv2.LINE_AA)
        if np.isfinite(pp[-1]):
            cv2.circle(img, (px(tt[-1]), py(pp[-1])), 5, G[kunci], -1, cv2.LINE_AA)
            cv2.circle(img, (px(tt[-1]), py(pp[-1])), 5, G["permukaan"], 2, cv2.LINE_AA)
    tnan = sr.timestamp_s.to_numpy()[: i + 1][~np.isfinite(sr.prob_drowsy.to_numpy()[: i + 1])]
    for t in tnan:                                               # RGB tanpa wajah
        cv2.drawMarker(img, (px(t), y_bawah + 10), G["kritis"], cv2.MARKER_TILTED_CROSS, 8, 2)
    # legenda
    lx = CELAH + 14
    for kunci, nama in (("rgb", "RGB + CLAHE"), ("ir", "IR")):
        cv2.line(img, (lx, y0 + 16), (lx + 18, y0 + 16), G[kunci], 3, cv2.LINE_AA)
        tulis(img, nama, lx + 24, y0 + 21, G["tinta2"], 0.42)
        lx += 24 + cv2.getTextSize(nama, FONT, 0.42, 1)[0][0] + 22
    tulis(img, "probabilitas drowsy per frame (2 fps)", lx + 10, y0 + 21, G["redup"], 0.42)
    tulis(img, f"{koma(sr.timestamp_s.iloc[i] - t_mulai, 1)} s", x1 - 46, y0 + 21, G["tinta2"], 0.42)


def susun_frame(k, b_rgb, b_ir, h_rgb, h_ir, sr, si, i):
    img = kanvas_kosong()
    label = int(k.label)
    # kepala
    tulis(img, f"Subjek {k.subjek} | sesi {k.sesi} | jendela KSS {k.jendela_kss} | KSS {k.kss:g} -> "
               f"label {teks_label(label).upper()}", CELAH, 24, G["tinta"], 0.58, 1)
    tulis(img, f"fold uji {k.fold_uji} | MobileNetV4-Conv-S | t = {koma(b_rgb.timestamp_s, 1)} s dari awal sesi",
          CELAH, 44, G["tinta2"], 0.45)
    y = H_KEPALA
    # panel RGB
    x_rgb, x_ir = CELAH, 2 * CELAH + W_RGB
    rgb = h_rgb["frame_tampil"].copy()
    if h_rgb["kotak"] is not None:
        x0, y0, s = h_rgb["kotak"]
        cv2.rectangle(rgb, (x0, y0), (x0 + s, y0 + s), G["rgb"], 2)
    img[y:y + H_PANEL, x_rgb:x_rgb + W_RGB] = rgb
    # panel IR (diskalakan ke tinggi panel)
    sk = H_PANEL / h_ir["frame_tampil"].shape[0]
    ir = cv2.resize(h_ir["frame_tampil"], (W_IR, H_PANEL), interpolation=cv2.INTER_LINEAR)
    x0, y0, s = (int(round(v * sk)) for v in h_ir["kotak"])
    cv2.rectangle(ir, (x0, y0), (x0 + s, y0 + s), G["ir"], 2)
    img[y:y + H_PANEL, x_ir:x_ir + W_IR] = ir
    for x, teks in ((x_rgb, "RGB + CLAHE (setelah degradasi simulasi)"), (x_ir, "IR (tanpa degradasi)")):
        lebar = cv2.getTextSize(teks, FONT, 0.45, 1)[0][0]
        cv2.rectangle(img, (x, y), (x + lebar + 14, y + 24), G["permukaan"], -1)
        tulis(img, teks, x + 7, y + 17, G["tinta"], 0.45)
    y += H_PANEL
    panel_info(img, x_rgb, W_RGB, y, "rgb_clahe", b_rgb, label)
    panel_info(img, x_ir, W_IR, y, "ir", b_ir, label)
    y += H_INFO + CELAH
    garis_waktu(img, y, sr, si, i, k.t_mulai_rgb)
    tulis(img, "Penjajaran berdampingan hanya untuk tampilan; kamera RGB dan IR tidak berpasangan secara spasial.",
          CELAH, H_KANVAS - 6, G["redup"], 0.38)
    return img


def kartu(baris):
    """baris: list (teks, skala, warna, tebal)."""
    img = kanvas_kosong()
    tinggi = sum(int(42 * s) + 14 for _, s, _, _ in baris)
    y = (H_KANVAS - tinggi) // 2
    for teks, s, w, tb in baris:
        y += int(42 * s) + 14
        lebar = cv2.getTextSize(teks, FONT, s, tb)[0][0]
        tulis(img, teks, (W_KANVAS - lebar) // 2, y, w, s, tb)
    return img


def penulis(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), FPS_VIDEO, (W_KANVAS, H_KANVAS))
    if not w.isOpened():
        raise RuntimeError(f"VideoWriter gagal dibuka: {p}")
    return w


def render_klip(k, g, net, clahe, montase):
    klip_id = f"{k.subjek}_{k.sesi}_j{k.jendela_kss}"
    sr = g[g.jalur == "rgb_clahe"].sort_values("timestamp_s").reset_index(drop=True)
    si = g[g.jalur == "ir"].sort_values("timestamp_s").reset_index(drop=True)
    w = penulis(OUT / "video" / f"{klip_id}.mp4")
    gen_rgb = pv.baca_klip(k.path_rgb, k.t_mulai_rgb, k.t_selesai_rgb)
    gen_ir = pv.baca_klip(k.path_ir, k.t_mulai_ir, k.t_selesai_ir)
    n = 0
    for i, ((_, t_r, fr_r), (_, t_i, fr_i)) in enumerate(zip(gen_rgb, gen_ir)):
        b_rgb, b_ir = sr.iloc[i], si.iloc[i]
        if not (np.isclose(t_r, b_rgb.timestamp_s) and np.isclose(t_i, b_ir.timestamp_s) and np.isclose(t_r, t_i)):
            raise RuntimeError(f"{klip_id}: stempel waktu tidak sejajar pada frame {i}")
        h_rgb = pv.praproses_frame(fr_r, "rgb", net=net, clahe=clahe, subjek=k.subjek, sesi=k.sesi, t=t_r)
        h_ir = pv.praproses_frame(fr_i, "ir", net=net)
        if (h_rgb["status"], h_ir["status"]) != (b_rgb.status_deteksi, b_ir.status_deteksi):
            raise RuntimeError(f"{klip_id} t={t_r}: status deteksi berbeda dengan prediksi_per_frame.csv")
        img = susun_frame(k, b_rgb, b_ir, h_rgb, h_ir, sr, si, i)
        for _ in range(TAHAN):
            w.write(img)
            montase.write(img)
        n += 1
    w.release()
    if n != len(sr):
        raise RuntimeError(f"{klip_id}: {n} frame dirender dari {len(sr)}")
    return n


def main():
    t_awal = time.time()
    df = pd.read_csv(OUT / "prediksi_per_frame.csv")
    klip = pd.read_csv(OUT / "klip_uji.csv")
    klip["klip_id"] = klip.subjek + "_" + klip.sesi + "_j" + klip.jendela_kss.astype(str)

    for _, k in klip.iterrows():
        print("gambar:", plot_klip(df[df.klip_id == k.klip_id], k, k.klip_id).name, flush=True)

    net, clahe = pv.buat_detektor(), pv.buat_clahe()
    montase = penulis(OUT / "video" / "montase_uji_video_13subjek.mp4")
    n_kartu = DETIK_KARTU * FPS_VIDEO
    pembuka = kartu([("Uji video UL-DD: ilustrasi kualitatif", 0.9, G["tinta"], 2),
                     ("MobileNetV4-Conv-S | RGB + CLAHE (degradasi simulasi) vs IR", 0.55, G["tinta2"], 1),
                     ("checkpoint dari fold yang menempatkan subjek di data uji | 2 fps | ambang 0,5", 0.48,
                      G["redup"], 1)])
    for _ in range(n_kartu + FPS_VIDEO):
        montase.write(pembuka)
    for subjek, gk in klip.groupby("subjek", sort=False):
        isi = [(f"Subjek {subjek}", 1.1, G["tinta"], 2),
               (f"fold uji {gk.fold_uji.iloc[0]}", 0.6, G["tinta2"], 1)]
        isi += [(f"{teks_label(r.label)}: sesi {r.sesi}, jendela {r.jendela_kss}, KSS {r.kss:g}, "
                 f"t = {koma(r.t_mulai_rgb, 0)}-{koma(r.t_selesai_rgb, 0)} s", 0.5, G["tinta2"], 1)
                for _, r in gk.iterrows()]
        img = kartu(isi)
        for _ in range(n_kartu):
            montase.write(img)
        for _, k in gk.iterrows():
            n = render_klip(k, df[df.klip_id == k.klip_id], net, clahe, montase)
            print(f"video: {k.klip_id}.mp4 ({n} frame sampel, {time.time() - t_awal:.0f} s)", flush=True)
    montase.release()
    with open(OUT / "log_uji_video.txt", "a", encoding="utf-8") as f:
        f.write(f"\n{'=' * 70}\nFASE 6 - visualisasi ({time.strftime('%Y-%m-%d %H:%M:%S')})\n"
                f"Plot: {len(klip)} PNG di gambar/ (font Carlito tidak terpasang -> DejaVu Sans).\n"
                f"Video: {len(klip)} klip + montase_uji_video_13subjek.mp4, codec mp4v (openh264 tidak tersedia), "
                f"{FPS_VIDEO} fps, tiap frame sampel ditahan {TAHAN} frame (durasi = waktu nyata).\n")


if __name__ == "__main__":
    main()
