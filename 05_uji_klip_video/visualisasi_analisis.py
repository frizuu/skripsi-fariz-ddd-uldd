# -*- coding: utf-8 -*-
"""
FASE 6 - Grafik analisis 13 subjek (gaya dan palet visualisasi_video.py).

1. gambar/scatter_mcc_cv_vs_video.png : MCC validasi silang (x) vs MCC video (y) per subjek, dua jalur
   (warna + bentuk penanda), garis identitas y = x, label subjek.
2. gambar/mcc_per_subjek.png          : batang berpasangan MCC video RGB + CLAHE vs IR per subjek,
   garis MCC = 0; subjek dengan penyebut MCC nol ditandai.

Masukan: analisis/konsistensi_cv.csv, analisis/spearman_cv_video.csv, analisis/metrik_frame_subjek.csv
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import visualisasi_video as vv

OUT = vv.OUT
ANALISIS = OUT / "analisis"
GAMBAR = OUT / "gambar"
C = vv.TERANG
JALUR = ["rgb_clahe", "ir"]
WARNA = {"rgb_clahe": C["rgb"], "ir": C["ir"]}
PENANDA = {"rgb_clahe": "o", "ir": "s"}


def gaya_sumbu(ax, fig):
    fig.patch.set_facecolor(C["permukaan"])
    ax.set_facecolor(C["permukaan"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C["sumbu"])
    ax.tick_params(colors=C["tinta2"], labelsize=8)
    ax.set_axisbelow(True)


def scatter(kons, sp):
    fig, ax = plt.subplots(figsize=(6.4, 6.0), dpi=200)
    gaya_sumbu(ax, fig)
    lo, hi = -0.35, 1.0
    ax.plot([lo, hi], [lo, hi], color=C["redup"], lw=1, ls=(0, (2, 3)), zorder=1, label="y = x")
    ax.axhline(0, color=C["sumbu"], lw=0.8, zorder=1)
    ax.axvline(0, color=C["sumbu"], lw=0.8, zorder=1)
    rho = sp.set_index("jalur")
    for j in JALUR:
        g = kons[kons.jalur == j]
        ax.scatter(g.mcc_cv, g.mcc_video, s=46, marker=PENANDA[j], color=WARNA[j], edgecolor=C["permukaan"],
                   linewidth=1.5, zorder=3,
                   label=f"{vv.NAMA[j]} ({rho.loc[j, 'kode_cv']}): ρ Spearman = {vv.koma(rho.loc[j, 'rho'])}")
        for _, r in g.iterrows():
            ax.annotate(r.subjek, (r.mcc_cv, r.mcc_video), xytext=(5, 3), textcoords="offset points",
                        fontsize=7.5, color=C["tinta"], zorder=4)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(color=C["grid"], lw=0.6)
    fmt = FuncFormatter(lambda v, _: vv.koma(v, 1))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("MCC validasi silang per subjek (MNV4)", color=C["tinta2"])
    ax.set_ylabel("MCC uji video per subjek (frame, 2 fps)", color=C["tinta2"])
    ax.set_title("MCC validasi silang vs uji video, 13 subjek", loc="left", fontsize=10, color=C["tinta"],
                 fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor=C["permukaan"], edgecolor=C["grid"], framealpha=1,
              fontsize=8, ncol=1, labelcolor=C["tinta"])
    fig.text(0.01, 0.005, "Satu titik = satu subjek (120 frame video: 60 alert + 60 drowsy). "
             "MCC video J dan O pada IR = 0 (penyebut nol).", fontsize=6.5, color=C["redup"], ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    p = GAMBAR / "scatter_mcc_cv_vs_video.png"
    fig.savefig(p, facecolor=fig.get_facecolor())
    plt.close(fig)
    return p


def batang(ms):
    subjek = sorted(ms.subjek.unique())
    x = np.arange(len(subjek))
    lebar = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=200)
    gaya_sumbu(ax, fig)
    for k, j in enumerate(JALUR):
        g = ms[ms.jalur == j].set_index("subjek").loc[subjek]
        xx = x + (k - 0.5) * (lebar + 0.02)
        ax.bar(xx, g.mcc, width=lebar, color=WARNA[j], edgecolor=C["permukaan"], linewidth=1, zorder=3,
               label=vv.NAMA[j])
        for xi, (_, r) in zip(xx, g.iterrows()):
            if r.mcc_penyebut_nol:
                ax.annotate("0*", (xi, 0), xytext=(0, 3), textcoords="offset points", ha="center",
                            fontsize=7, color=C["tinta2"], zorder=4)
    ax.axhline(0, color=C["tinta2"], lw=1, zorder=4)
    ax.set_xticks(x, subjek)
    ax.set_xlim(-0.6, len(subjek) - 0.4)
    ax.set_ylim(-0.35, 1.0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vv.koma(v, 1)))
    ax.grid(axis="y", color=C["grid"], lw=0.6)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Subjek", color=C["tinta2"])
    ax.set_ylabel("MCC uji video per subjek", color=C["tinta2"])
    ax.set_title("MCC uji video per subjek: RGB + CLAHE vs IR", loc="left", fontsize=10, color=C["tinta"],
                 fontweight="bold", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8, ncol=2,
              labelcolor=C["tinta"], borderaxespad=0.2)
    fig.text(0.01, 0.005, "* Penyebut MCC nol (semua frame diprediksi alert), MCC ditetapkan 0. "
             "120 frame per subjek, MobileNetV4-Conv-S, checkpoint fold uji subjek.",
             fontsize=6.5, color=C["redup"], ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    p = GAMBAR / "mcc_per_subjek.png"
    fig.savefig(p, facecolor=fig.get_facecolor())
    plt.close(fig)
    return p


def main():
    GAMBAR.mkdir(parents=True, exist_ok=True)
    kons = pd.read_csv(ANALISIS / "konsistensi_cv.csv")
    sp = pd.read_csv(ANALISIS / "spearman_cv_video.csv")
    ms = pd.read_csv(ANALISIS / "metrik_frame_subjek.csv")
    for p in (scatter(kons, sp), batang(ms)):
        print("gambar:", p.name)


if __name__ == "__main__":
    main()
