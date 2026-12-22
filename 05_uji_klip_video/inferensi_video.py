# -*- coding: utf-8 -*-
"""
FASE 4 - Inferensi pada klip video (MobileNetV4-Conv-S; jalur RGB + CLAHE dan IR).

Untuk setiap baris klip_uji.csv: checkpoint fold_uji subjek tersebut (subjek ada di data uji fold itu),
model.eval(), torch.no_grad(), fp32, batch 16. Frame RGB tanpa wajah tidak diprediksi.

Pemeriksaan tambahan: pada frame yang juga sampel uji pelatihan, prob_drowsy dibandingkan dengan
prediksi_uji.csv hasil Colab (evaluasi FP16), sehingga selisih kecil dapat diharapkan.

Keluaran: hasil_uji_video/prediksi_per_frame.csv, catatan di log_uji_video.txt
"""
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

import praproses_video as pv

ROOT = pv.ROOT
OUT = pv.OUT
ARSITEKTUR = "mobilenetv4_conv_s"
DIR_CKPT = Path(os.environ.get("ULDD_DRIVE", r"G:\My Drive\skripsi_uldd")) / "hasil" / ARSITEKTUR
DIR_PRED_COLAB = ROOT / "Train_Model" / "hasil_colab" / ARSITEKTUR
JALUR = {"rgb": "rgb_clahe", "ir": "ir"}            # modalitas -> kondisi pelatihan
BATCH = 16
KOLOM = ["subjek", "sesi", "klip_id", "jalur", "timestamp_s", "status_deteksi", "prob_drowsy", "prediksi", "label"]

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(teks):
    with open(OUT / "log_uji_video.txt", "a", encoding="utf-8") as f:
        f.write(teks + "\n")
    print(teks, flush=True)


def muat_model(kondisi, fold):
    p = DIR_CKPT / kondisi / f"fold{fold}" / "terbaik.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if (ck["arsitektur"], ck["kondisi"], int(ck["fold"])) != (ARSITEKTUR, kondisi, fold):
        raise RuntimeError(f"{p}: metadata {ck['arsitektur']}/{ck['kondisi']}/fold{ck['fold']} tidak cocok")
    kanal = 1 if kondisi == "ir" else 3
    harap = (pv.pu.MEAN_IR, pv.pu.STD_IR) if kanal == 1 else (pv.pu.MEAN_RGB, pv.pu.STD_RGB)
    if ck["in_chans"] != kanal or (tuple(ck["mean"]), tuple(ck["std"])) != harap or ck["ukuran"] != pv.pu.UKURAN:
        raise RuntimeError(f"{p}: in_chans/mean/std/ukuran checkpoint berbeda dengan praproses_eval")
    pv.pu.set_benih()
    model = timm.create_model(ck["nama_timm"], pretrained=False, num_classes=2, in_chans=ck["in_chans"])
    model.load_state_dict(ck["model"], strict=True)
    model.to(DEV).eval()
    log(f"  model {kondisi} fold{fold}: {p} (epoch {ck['epoch']}, ambang {ck['ambang']})")
    return model, float(ck["ambang"])


@torch.no_grad()
def prediksi(model, masukan):
    x = pv.ke_tensor(masukan, DEV).float()               # fp32, tanpa autocast
    return torch.softmax(model(x), 1)[:, 1].double().cpu().numpy()


def proses_klip(k, modalitas, model, ambang, net, clahe):
    path, t0, t1 = (k.path_rgb, k.t_mulai_rgb, k.t_selesai_rgb) if modalitas == "rgb" else \
                   (k.path_ir, k.t_mulai_ir, k.t_selesai_ir)
    klip_id = f"{k.subjek}_{k.sesi}_j{k.jendela_kss}"
    baris, antre = [], []

    def kosongkan():
        if antre:
            prob = prediksi(model, [b.pop("_masukan") for b in antre])
            for b, p in zip(antre, prob):
                b.update(prob_drowsy=p, prediksi=int(p >= ambang))
            antre.clear()

    for _, t, fr in pv.baca_klip(path, t0, t1):
        h = pv.praproses_frame(fr, modalitas, net=net, clahe=clahe, subjek=k.subjek, sesi=k.sesi, t=t)
        b = dict(subjek=k.subjek, sesi=k.sesi, klip_id=klip_id, jalur=JALUR[modalitas], timestamp_s=t,
                 status_deteksi=h["status"], prob_drowsy=np.nan, prediksi=pd.NA, label=int(k.label))
        baris.append(b)
        if h["masukan"] is not None:
            b["_masukan"] = h["masukan"]
            antre.append(b)
            if len(antre) == BATCH:
                kosongkan()
    kosongkan()
    return baris


def cek_colab(df):
    """Bandingkan dengan prediksi_uji.csv Colab pada stempel waktu pelatihan (t = m / FS)."""
    hasil = []
    for (jalur, fold), g in df.groupby(["jalur", "fold_uji"]):
        ref = pd.read_csv(DIR_PRED_COLAB / jalur / f"fold{fold}" / "prediksi_uji.csv")
        g = g.assign(m=g.timestamp_s * pv.lb.FS, kode=g.subjek + "_" + g.sesi)
        g = g[np.isclose(g.m, g.m.round())].assign(m=lambda x: x.m.round().astype(int))
        gab = g.merge(ref[["kode", "m", "prob_drowsy", "pred"]], on=["kode", "m"], suffixes=("", "_colab"))
        hasil.append(gab.assign(selisih=(gab.prob_drowsy - gab.prob_drowsy_colab).abs(),
                                pred_sama=gab.prediksi.astype(int) == gab.pred))
    return pd.concat(hasil, ignore_index=True)


def main():
    klip = pd.read_csv(OUT / "klip_uji.csv")
    log(f"\n{'=' * 70}\nFASE 4 - inferensi ({time.strftime('%Y-%m-%d %H:%M:%S')})\n"
        f"torch {torch.__version__}, timm {timm.__version__}, perangkat {DEV}"
        f"{' (' + torch.cuda.get_device_name(0) + ')' if DEV.type == 'cuda' else ''}, fp32, batch {BATCH}, "
        f"benih {pv.pu.BENIH}, cudnn.deterministic=True")
    net, clahe = pv.buat_detektor(), pv.buat_clahe()
    model_cache, semua = {}, []
    for _, k in klip.iterrows():
        t_awal = time.time()
        for modalitas, kondisi in JALUR.items():
            kunci = (kondisi, int(k.fold_uji))
            if kunci not in model_cache:
                model_cache.clear()                          # cukup satu fold di memori GPU
                if DEV.type == "cuda":
                    torch.cuda.empty_cache()
                for kd in JALUR.values():
                    model_cache[(kd, int(k.fold_uji))] = muat_model(kd, int(k.fold_uji))
            model, ambang = model_cache[kunci]
            for b in proses_klip(k, modalitas, model, ambang, net, clahe):
                semua.append(dict(b, fold_uji=int(k.fold_uji)))
        log(f"  {k.subjek}_{k.sesi}_j{k.jendela_kss} (fold {k.fold_uji}): {time.time() - t_awal:.0f} s")

    df = pd.DataFrame(semua)
    df[KOLOM].to_csv(OUT / "prediksi_per_frame.csv", index=False)

    c = cek_colab(df)
    log(f"prediksi_per_frame.csv: {len(df)} baris "
        f"({df.groupby('jalur').size().to_dict()}), RGB tanpa wajah: "
        f"{int((df.status_deteksi == 'wajah_tidak_terdeteksi').sum())}")
    log("Pemeriksaan terhadap prediksi_uji.csv Colab (FP16) pada stempel waktu pelatihan:")
    for jalur, g in c.groupby("jalur"):
        log(f"  {jalur}: {len(g)} frame | |selisih prob| maks {g.selisih.max():.2e}, rerata {g.selisih.mean():.2e} "
            f"| prediksi sama {int(g.pred_sama.sum())}/{len(g)}")


if __name__ == "__main__":
    main()
