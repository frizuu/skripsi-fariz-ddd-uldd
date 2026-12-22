# -*- coding: utf-8 -*-
"""
LANGKAH 6b - Penerapan Zero-DCE++, SCI, dan RUAS pada citra terdegradasi (Subbab 3.6, Tabel 3.6)

Ketiga metode dijalankan dalam mode INFERENSI saja dengan bobot pralatih resmi apa adanya
(tanpa pelatihan, fine-tuning, atau pembaruan bobot). Urutan per frame, identik dengan CLAHE:

  frame UTUH 440x370 (BGR) -> RGB [0,1] -> enhance -> clip [0,1] -> kuantisasi 8-bit
  -> RGB->BGR -> potong (koordinat manifest) -> resize 224 (INTER_LINEAR) -> PNG

Kuantisasi: round(x*255) dengan clamp [0,255], setara torchvision.utils.save_image (dipakai
skrip uji resmi Zero-DCE++). Aturan yang sama dipakai untuk ketiga metode agar setara.

Konfigurasi terkunci (Tabel 3.6) - dibaca dari kode repositori resmi:
  Zero-DCE++ : enhance_net_nopool(scale_factor=1), 8 iterasi kurva bawaan.
               forward -> (enhance_image, x_r); diambil [0] = citra hasil.
  SCI        : Finetunemodel (satu tahap modul iluminasi), bobot medium.pt.
               forward -> (i, r); diambil [1] = r = reflektansi (citra hasil).
  RUAS       : Network, bobot lol.pt. forward -> (u_list, t_list); test.py resmi untuk
               'lol' menyimpan u_list[-1] = keluaran IEM ke-3 setelah denoise NRM.

Padding: ketiga jaringan hanya memakai konvolusi stride-1 berpadding tanpa pooling
(Zero-DCE++ dengan scale_factor=1 tidak melakukan downsampling), sehingga 440x370 diterima
apa adanya. Mekanisme padding reflektif tetap tersedia lewat KELIPATAN bila diperlukan.

Catatan: skrip ini TIDAK mengukur latensi (lihat Langkah 7, protokol 3.10.2.2).
Konstruktor RUAS resmi membuat objek optimizer SGD; objek itu tidak pernah dipanggil.

Pemakaian:
  python langkah6b_enhancement.py <zerodce|sci|ruas|semua> verifikasi
  python langkah6b_enhancement.py <zerodce|sci|ruas|semua> penuh [A_A D_D ...]

Masukan : UL-DD\\4.Hasil-DeteksiWajah\\manifest_wajah.csv
          UL-DD\\dataset_siap_latih\\frame_penuh\\rgb_degradasi\\<S_Sesi>\\<m>.png
Keluaran: UL-DD\\dataset_siap_latih\\crop\\rgb_<metode>\\<S_Sesi>\\<m>.png
          UL-DD\\enhacement\\hasil\\laporan_<metode>.txt
          UL-DD\\enhacement\\hasil\\pratinjau_enhancement.png   (mode verifikasi)
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # syarat determinisme cuBLAS

import functools
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get("ULDD_ROOT", r"D:\Kuliah\Semester 7\Skripsi\Dataset\UL-DD"))
MANIFEST = ROOT / "4.Hasil-DeteksiWajah" / "manifest_wajah.csv"
DATA = ROOT / "dataset_siap_latih"
OUT = ROOT / "enhacement" / "hasil"
PARSIAL = OUT / "_parsial"

SIZE = 224
W_FRAME, H_FRAME = 440, 370
N_IO = 4                  # thread baca/tulis PNG (inferensi tetap berurutan, batch 1)
PREFETCH = 16
N_VERIFIKASI = 12

METODE = {
    "zerodce": dict(
        nama="Zero-DCE++",
        repo=ROOT / "Zero-DCE_extension" / "Zero-DCE++",
        url="https://github.com/Li-Chongyi/Zero-DCE_extension",
        bobot="snapshots_Zero_DCE++/Epoch99.pth",
        varian="Epoch99.pth (snapshot resmi Zero-DCE++)",
        konfig="enhance_net_nopool(scale_factor=1); 8 iterasi kurva bawaan (tidak diubah); "
               "masukan RGB [0,1] tanpa normalisasi",
        keluaran="forward -> (enhance_image, x_r); diambil indeks 0 = citra hasil "
                 "(x_r = peta parameter kurva, dibuang)",
        kelipatan=1),
    "sci": dict(
        nama="SCI",
        repo=ROOT / "sci" / "SCI" / "CVPR",
        url="https://github.com/vis-opt-group/SCI (CVPR 2022)",
        bobot="weights/medium.pt",
        varian="medium.pt (dilatih terutama pada LOL + LSRW; cahaya rendah umum)",
        konfig="Finetunemodel = inferensi satu tahap modul iluminasi (EnhanceNetwork); "
               "modul kalibrasi tidak dipakai saat inferensi; masukan RGB [0,1]",
        keluaran="forward -> (i, r); diambil indeks 1 = r = clamp(input / i, 0, 1) = "
                 "reflektansi (citra hasil); i = peta iluminasi, dibuang",
        kelipatan=1),
    "ruas": dict(
        nama="RUAS",
        repo=ROOT / "RUAS",
        url="https://github.com/KarelZhang/RUAS",
        bobot="ckpt/lol.pt",
        varian="lol.pt (dilatih pada LOL)",
        konfig="Network: 3 IEM (unrolling) + 3 NRM (denoise), genotipe bawaan; "
               "masukan RGB [0,1]",
        keluaran="forward -> (u_list, t_list); diambil u_list[-1] = keluaran IEM ke-3 "
                 "setelah denoise NRM (aturan test.py resmi untuk model 'lol')",
        kelipatan=1),
}
KUANTISASI = "clamp [0,1] -> round(x*255) (setara torchvision.utils.save_image) -> uint8"

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)


# ---------------------------------------------------------------- I/O (sama dengan CLAHE.py)
def baca(p):
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"gagal membaca {p}")
    if img.shape[:2] != (H_FRAME, W_FRAME):
        raise RuntimeError(f"ukuran frame {img.shape[:2]} bukan {(H_FRAME, W_FRAME)}: {p}")
    return img


def simpan(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"gagal mengenkode {p}")
    buf.tofile(str(p))


def potong(img, b):
    x0, y0, s = int(b.rgb_x0), int(b.rgb_y0), int(b.rgb_sisi)
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def path_frame(kode, m):
    return DATA / "frame_penuh" / "rgb_degradasi" / kode / f"{int(m):05d}.png"


def path_crop(metode, kode, m):
    return DATA / "crop" / f"rgb_{metode}" / kode / f"{int(m):05d}.png"


def file_parsial(metode, kode):
    return PARSIAL / f"{metode}_{kode}.csv"


# ---------------------------------------------------------------- pemuatan model resmi
@contextmanager
def lingkungan_repo(repo):
    """Impor dari folder repo dengan cwd = repo dan torch.load yang memetakan ke DEV.
    Modul pembantu bernama generik (loss, operations, ...) dibersihkan setelahnya agar
    repo lain tidak memakai versi yang salah."""
    sebelum, cwd, load_asli = set(sys.modules), os.getcwd(), torch.load
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    torch.load = functools.partial(load_asli, map_location=DEV)
    try:
        yield
    finally:
        torch.load = load_asli
        os.chdir(cwd)
        sys.path.remove(str(repo))
        for n in set(sys.modules) - sebelum:
            f = getattr(sys.modules[n], "__file__", None) or ""
            if Path(f).resolve().is_relative_to(Path(repo).resolve()):
                del sys.modules[n]


def impor_model(metode, repo):
    spec = importlib.util.spec_from_file_location(f"model_{metode}", repo / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def muat_state_dict(p):
    sd = torch.load(p, map_location=DEV)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def muat_model(metode):
    c = METODE[metode]
    repo, p_bobot = c["repo"], c["repo"] / c["bobot"]
    if not p_bobot.exists():
        raise SystemExit(f"Bobot tidak ditemukan: {p_bobot}")
    sd = muat_state_dict(p_bobot)
    with lingkungan_repo(repo):
        mod = impor_model(metode, repo)
        if metode == "zerodce":
            model = mod.enhance_net_nopool(1)                 # scale_factor = 1 (Tabel 3.6)
        elif metode == "sci":
            model = mod.Finetunemodel(str(p_bobot))           # memuat bobot dengan filter kunci
        else:
            model = mod.Network()                             # memuat model/denoise.pt bawaan
    # Muat ulang secara ketat agar kunci yang tidak cocok (mis. awalan 'module.') tidak
    # terlewat diam-diam - Finetunemodel resmi membuang kunci yang tidak cocok tanpa peringatan.
    kunci_model = set(model.state_dict())
    sub = {k: v for k, v in sd.items() if k in kunci_model}
    if set(sub) != kunci_model:
        raise SystemExit(f"{metode}: {len(kunci_model - set(sub))} kunci model tidak ada di bobot")
    model.load_state_dict(sub, strict=True)
    model.to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    c["info_kunci"] = (f"{len(sub)} tensor dimuat dari {len(sd)} di berkas"
                       + (f" ({len(sd) - len(sub)} kunci modul kalibrasi tidak dipakai saat inferensi)"
                          if len(sd) > len(sub) else ""))
    return model


def ambil_keluaran(metode, out):
    if metode == "zerodce":
        return out[0]          # (enhance_image, x_r)
    if metode == "sci":
        return out[1]          # (i, r) -> r
    return out[0][-1]          # (u_list, t_list) -> u_list[-1] untuk lol


# ---------------------------------------------------------------- inferensi
def ke_tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).to(DEV).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)


@torch.no_grad()
def enhance(metode, model, x, kembalikan_mentah=False):
    """x: 1x3xHxW RGB [0,1] -> frame uint8 BGR HxW (belum dipotong)."""
    H, W = x.shape[-2:]
    k = METODE[metode]["kelipatan"]
    ph, pw = (-H) % k, (-W) % k
    xin = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x   # kanan/bawah saja
    out = model(xin)
    y = ambil_keluaran(metode, out)[..., :H, :W]
    if y.shape != x.shape:
        raise RuntimeError(f"{metode}: bentuk keluaran {tuple(y.shape)} != masukan {tuple(x.shape)}")
    if not torch.isfinite(y).all():
        raise RuntimeError(f"{metode}: keluaran mengandung NaN/Inf")
    q = y.clamp(0, 1).mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8)  # kuantisasi SEBELUM potong
    bgr = cv2.cvtColor(q[0].permute(1, 2, 0).cpu().numpy(), cv2.COLOR_RGB2BGR)
    return (bgr, out) if kembalikan_mentah else bgr


def statistik(c, akhiran):
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    return {f"terang_{akhiran}": float(g.mean()), f"kontras_{akhiran}": float(g.std()),
            f"clip0_{akhiran}": int((c == 0).sum()), f"clip255_{akhiran}": int((c == 255).sum())}


def baca_berurutan(g, kode, io):
    """Membaca frame sesi secara berurutan dengan prefetch terbatas."""
    baris = iter(list(g.itertuples(index=False)))
    antre = deque()

    def isi():
        b = next(baris, None)
        if b is not None:
            antre.append((b, io.submit(baca, path_frame(kode, b.m))))

    for _ in range(PREFETCH):
        isi()
    while antre:
        b, f = antre.popleft()
        isi()
        yield b, f.result()


# ---------------------------------------------------------------- mode penuh
def kunci_konfig(metode):
    """Invarian 7: konfigurasi dicatat saat pertama dijalankan; lanjutan dengan konfigurasi
    berbeda ditolak agar satu dataset tidak tercampur dari dua konfigurasi."""
    c = METODE[metode]
    info = {"repo": str(c["repo"]), "bobot": c["bobot"], "sha256": c["sha256"],
            "konfig": c["konfig"], "keluaran": c["keluaran"], "kelipatan": c["kelipatan"],
            "kuantisasi": KUANTISASI}
    p = PARSIAL / f"{metode}_konfig.json"
    PARSIAL.mkdir(parents=True, exist_ok=True)
    if p.exists():
        lama = json.loads(p.read_text(encoding="utf-8"))
        if lama != info:
            raise SystemExit(f"{metode}: konfigurasi berbeda dari proses sebelumnya ({p}). "
                             "Hapus _parsial dan potongan metode ini bila memang ingin mengulang.")
    else:
        p.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def proses_sesi(kode, g, model_aktif):
    tunda = {m: md for m, md in model_aktif.items() if not file_parsial(m, kode).exists()}
    if not tunda:
        return "dilewati (sudah selesai)"
    rek = {m: [] for m in tunda}
    with ThreadPoolExecutor(max_workers=N_IO) as io:
        tulis = []
        for b, bgr in baca_berurutan(g, kode, io):
            st_deg = statistik(potong(bgr, b), "deg")
            x = ke_tensor(bgr)                                   # enhancement pada frame utuh
            for m, model in tunda.items():
                c = potong(enhance(m, model, x), b)              # potong dengan koordinat sama
                tulis.append(io.submit(simpan, path_crop(m, kode, b.m), c))
                rek[m].append({"sample_id": b.sample_id, **st_deg, **statistik(c, "enh")})
        for f in tulis:
            f.result()                                           # galat tulis dimunculkan di sini
    for m in tunda:
        if len(rek[m]) != len(g):
            raise RuntimeError(f"{m} {kode}: {len(rek[m])} frame diproses dari {len(g)}")
        tmp = file_parsial(m, kode).with_suffix(".tmp")
        pd.DataFrame(rek[m]).to_csv(tmp, index=False)
        tmp.replace(file_parsial(m, kode))                       # atomik: sesi tercatat utuh
    return f"{len(g)} frame -> {', '.join(tunda)}"


def mode_penuh(df, daftar, pilih):
    model_aktif = {m: muat_model(m) for m in daftar}
    for m in daftar:
        kunci_konfig(m)
    grup = [(k, df[df.kode == k]) for k in pilih]
    print(f"{len(grup)} sesi, metode: {', '.join(daftar)}, perangkat: {DEV}")
    galat = []
    for i, (k, g) in enumerate(grup, 1):
        t0 = time.time()
        try:
            info = proses_sesi(k, g, model_aktif)
        except Exception as e:                                   # hentikan sesi, jangan dilewati diam-diam
            info = f"GALAT - sesi dihentikan: {e!r}"
            galat.append(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {k}: {e!r}")
        print(f"[{i:2d}/{len(grup)}] {k}: {info} ({time.time() - t0:.0f} dtk)", flush=True)
    if galat:
        with open(OUT / "galat_langkah6b.txt", "a", encoding="utf-8") as f:
            f.write("\n".join(galat) + "\n")
        print(f"\n{len(galat)} sesi gagal - lihat {OUT / 'galat_langkah6b.txt'}")
    for m in daftar:
        laporan(m, df)


# ---------------------------------------------------------------- laporan
def info_lingkungan():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "- (CPU)"
    return [f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, "
            f"cuDNN {torch.backends.cudnn.version()}, GPU: {gpu}, perangkat dipakai: {DEV}",
            "Determinisme: model.eval(), torch.no_grad(), cudnn.deterministic=True, "
            "cudnn.benchmark=False, use_deterministic_algorithms(True)"]


def komit_repo(repo):
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or "tidak diketahui"
    except Exception:
        return "tidak diketahui"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def laporan(metode, df):
    c = METODE[metode]
    parts = sorted(PARSIAL.glob(f"{metode}_*.csv"))
    hasil = (pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
             if parts else pd.DataFrame(columns=["sample_id"]))
    gab = df.merge(hasil, on="sample_id", how="inner")
    id_manifest, id_hasil = set(df.sample_id), set(hasil.sample_id)
    ada_berkas = sum(path_crop(metode, k, m).exists() for k, m in zip(df.kode, df.m))
    n_px = len(gab) * SIZE * SIZE * 3
    k = c["kelipatan"]
    ph, pw = (-H_FRAME) % k, (-W_FRAME) % k

    def pct(col):
        return f"{gab[col].sum():,} ({100 * gab[col].sum() / max(n_px, 1):.3f}%)"

    L = [f"LAPORAN LANGKAH 6b - {c['nama']}", "=" * 70,
         f"Repositori : {c['url']}",
         f"Lokasi     : {c['repo']}  (komit {komit_repo(c['repo'])})",
         f"Bobot      : {c['bobot']}  sha256={c['sha256']}",
         f"Varian     : {c['varian']}",
         f"Pemuatan   : {c.get('info_kunci', '-')}",
         "\nKonfigurasi (Tabel 3.4, dikunci sebelum dijalankan):",
         f"  {c['konfig']}",
         f"  Keluaran  : {c['keluaran']}",
         f"  Urutan    : frame utuh {W_FRAME}x{H_FRAME} -> enhance -> {KUANTISASI}",
         f"              -> potong koordinat manifest (rgb_x0, rgb_y0, rgb_sisi) -> resize "
         f"{SIZE} INTER_LINEAR -> PNG",
         f"  Padding   : " + ("tidak dipakai (jaringan menerima 440x370 apa adanya)" if not (ph or pw)
                             else f"reflektif kanan {pw} px, bawah {ph} px, dipotong kembali ke 440x370"),
         "\nKelengkapan:",
         f"  Baris manifest           : {len(df)}",
         f"  Potongan tercatat (CSV)  : {len(gab)}",
         f"  Berkas PNG di disk       : {ada_berkas}",
         f"  Himpunan sample_id identik: {'YA' if id_hasil == id_manifest else 'TIDAK'}"
         + ("" if id_hasil == id_manifest else
            f"  (kurang {len(id_manifest - id_hasil)}, lebih {len(id_hasil - id_manifest)})"),
         f"  Sesi selesai             : {len(parts)} dari {df.kode.nunique()}"]
    if len(gab):
        L += ["\nKecerahan dan kontras potongan (abu-abu, 0-255):",
              f"  terdegradasi : terang {gab.terang_deg.mean():6.2f}, kontras {gab.kontras_deg.mean():6.2f}",
              f"  {c['nama']:<13}: terang {gab.terang_enh.mean():6.2f}, kontras {gab.kontras_enh.mean():6.2f}",
              f"\nNilai kanal ter-clip pada potongan (dari {n_px:,} nilai kanal):",
              f"  terdegradasi : di 0 = {pct('clip0_deg')}, di 255 = {pct('clip255_deg')}",
              f"  {c['nama']:<13}: di 0 = {pct('clip0_enh')}, di 255 = {pct('clip255_enh')}",
              "\nRerata per sesi x label (pemantauan jalan pintas kecerahan):",
              gab.groupby(["sesi", "label"])[["terang_deg", "terang_enh", "kontras_deg", "kontras_enh"]]
              .mean().round(2).to_string()]
    L += ["\nLingkungan:"] + ["  " + s for s in info_lingkungan()]
    teks = "\n".join(L)
    (OUT / f"laporan_{metode}.txt").write_text(teks, encoding="utf-8")
    print("\n" + teks)


# ---------------------------------------------------------------- mode verifikasi
def pilih_sampel(df):
    """12 subjek berbeda (urut abjad), sesi berselang A/D, frame tengah sesi - deterministik."""
    out = []
    for i, s in enumerate(sorted(df.subjek.unique())[:N_VERIFIKASI]):
        d = df[df.subjek == s]
        ses = "A" if i % 2 == 0 else "D"
        d = d[d.sesi == ses] if (d.sesi == ses).any() else d
        out.append(d.iloc[len(d) // 2])
    return pd.DataFrame(out)


def susun_pratinjau(baris, judul, per_blok=6):
    T, HH = SIZE, 34
    kepala = np.full((HH, T * len(judul), 3), 255, np.uint8)
    for j, s in enumerate(judul):
        cv2.putText(kepala, s, (j * T + 8, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 1, cv2.LINE_AA)
    blok = []
    for i in range(0, len(baris), per_blok):
        r = [np.hstack(x) for x in baris[i:i + per_blok]]
        r += [np.zeros_like(r[0])] * (per_blok - len(r))
        blok.append(np.vstack([kepala] + r))
    jarak = np.full((blok[0].shape[0], 16, 3), 255, np.uint8)
    return np.hstack(sum([[b, jarak] for b in blok], [])[:-1])


def tulis_label(img, teks):
    img = img.copy()
    for warna, tebal in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(img, teks, (6, SIZE - 8), cv2.FONT_HERSHEY_SIMPLEX, .45, warna, tebal, cv2.LINE_AA)
    return img


def ringkas(t):
    if torch.is_tensor(t):
        return f"tensor{tuple(t.shape)} rentang [{t.min():.3f}, {t.max():.3f}] rerata {t.mean():.3f}"
    if isinstance(t, (list, tuple)):
        return f"{type(t).__name__}[{len(t)}]: " + "; ".join(f"[{i}] {ringkas(x)}" for i, x in enumerate(t))
    return type(t).__name__


def mode_verifikasi(df, daftar):
    model_aktif = {m: muat_model(m) for m in daftar}
    sampel = pilih_sampel(df)
    print(f"Verifikasi {len(sampel)} frame dari {sampel.subjek.nunique()} subjek, perangkat {DEV}")
    print("Tidak ada berkas dataset yang ditulis.\n")

    # 1) Struktur keluaran forward pada frame pertama - memastikan elemen yang diambil benar
    b0 = sampel.iloc[0]
    x0 = ke_tensor(baca(path_frame(b0.kode, b0.m)))
    print(f"Masukan: {ringkas(x0)}")
    for m, model in model_aktif.items():
        bgr1, out = enhance(m, model, x0, kembalikan_mentah=True)
        bgr2 = enhance(m, model, x0)
        print(f"\n[{METODE[m]['nama']}] forward -> {ringkas(out)}")
        print(f"  diambil : {METODE[m]['keluaran']}")
        print(f"  frame   : {bgr1.shape}, deterministik (2x jalan identik): "
              f"{'YA' if np.array_equal(bgr1, bgr2) else 'TIDAK'}")

    # 2) Potongan untuk pratinjau + statistik
    rek, baris = [], []
    for _, b in sampel.iterrows():
        bgr = baca(path_frame(b.kode, b.m))
        x = ke_tensor(bgr)
        c_deg = potong(bgr, b)
        isi = [tulis_label(c_deg, f"{b.sample_id} L{b.label}")]
        r = {"sample_id": b.sample_id, **statistik(c_deg, "deg"),
             "RB_deg": c_deg[..., 2].mean() / max(c_deg[..., 0].mean(), 1e-6)}
        for m, model in model_aktif.items():
            c = potong(enhance(m, model, x), b)
            isi.append(c)
            r.update({f"{k}_{m}": v for k, v in statistik(c, "enh").items()})
            r[f"RB_{m}"] = c[..., 2].mean() / max(c[..., 0].mean(), 1e-6)
        baris.append(isi)
        rek.append(r)
    st = pd.DataFrame(rek)
    n_px = SIZE * SIZE * 3 * len(st)
    print("\nStatistik potongan (abu-abu 0-255; clip = % nilai kanal; R/B = rasio rerata kanal):")
    print(f"  {'kondisi':<14}{'terang':>8}{'kontras':>9}{'clip0%':>9}{'clip255%':>10}{'R/B':>7}")
    kolom = [("terdegradasi", "terang_deg", "kontras_deg", "clip0_deg", "clip255_deg", "RB_deg")]
    kolom += [(METODE[m]["nama"], f"terang_enh_{m}", f"kontras_enh_{m}", f"clip0_enh_{m}",
               f"clip255_enh_{m}", f"RB_{m}") for m in model_aktif]
    for nama, t, k, c0, c255, rb in kolom:
        print(f"  {nama:<14}{st[t].mean():8.2f}{st[k].mean():9.2f}{100 * st[c0].sum() / n_px:9.3f}"
              f"{100 * st[c255].sum() / n_px:10.3f}{st[rb].mean():7.3f}")
    print("  (R/B jauh berbeda dari terdegradasi -> curigai BGR/RGB tertukar; kulit tampak kebiruan)")

    OUT.mkdir(parents=True, exist_ok=True)
    judul = ["terdegradasi"] + [METODE[m]["nama"] for m in model_aktif]
    simpan(OUT / "pratinjau_enhancement.png", susun_pratinjau(baris, judul))
    print(f"\nPratinjau: {OUT / 'pratinjau_enhancement.png'}")
    print("\n".join(info_lingkungan()))


# ---------------------------------------------------------------- utama
def main():
    if len(sys.argv) < 3 or sys.argv[1] not in (*METODE, "semua") \
            or sys.argv[2] not in ("verifikasi", "penuh"):
        raise SystemExit(__doc__.split("Pemakaian:")[1].split("Masukan")[0])
    daftar = list(METODE) if sys.argv[1] == "semua" else [sys.argv[1]]
    for m in daftar:
        METODE[m]["sha256"] = sha256(METODE[m]["repo"] / METODE[m]["bobot"])

    df = pd.read_csv(MANIFEST)
    df["kode"] = df.subjek + "_" + df.sesi
    if sys.argv[2] == "verifikasi":
        mode_verifikasi(df, daftar)
        return
    pilih = sys.argv[3:] or sorted(df.kode.unique())
    tak_dikenal = set(pilih) - set(df.kode)
    if tak_dikenal:
        raise SystemExit(f"Sesi tidak ada di manifest: {sorted(tak_dikenal)}")
    OUT.mkdir(parents=True, exist_ok=True)
    mode_penuh(df, daftar, pilih)


if __name__ == "__main__":
    main()
