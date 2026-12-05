#!/usr/bin/env python3
"""Dua analisis sensitivitas lokasi crossover. Menjawab koreksi No. 7 dan No. 23.

(A) Sensitivitas terhadap CARA PEMASANGAN. Repetisi REST dan gRPC tidak berpasangan
    secara alamiah: keduanya run yang saling bebas, dan pemasangan menurut nomor
    repetisi bersifat sembarang. Model regresi logistik dipasang ulang pada 1.000
    pemasangan repetisi acak di dalam setiap kombinasi payload dan concurrency,
    lalu batas keputusannya dibandingkan dengan yang dilaporkan.

(B) Sensitivitas terhadap BENTUK INTERPOLASI. Titik crossover yang dilaporkan
    memakai interpolasi linear pada skala log terhadap log ukuran payload. Di sini
    interpolasi diulang secara linear pada ukuran payload asli, sehingga pengaruh
    pilihan bentuk kurva terhadap titik potong dapat dilihat langsung.

Keduanya memakai seed 42, sama dengan seluruh pengacakan lain pada penelitian ini.

Contoh: python3 scripts/sensitivitas_crossover.py
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg

NULANG = int(os.environ.get("NULANG", 1000))
SEED = 42

c = cfg.load()
SUF = cfg.suffix(c)
DATA = c["output"]["data_dir"]
CONC = c["concurrency_levels"]
A, B = cfg.protocols(c)                      # A=rest, B=grpc; log_rasio>0 → B lebih cepat

df = pd.read_csv(f"{DATA}/dataset{SUF}.csv")
lebar = df.pivot_table(index=["payload_class", "payload_bytes", "concurrency", "rep"],
                       columns="protocol", values="p50_ms").reset_index()
print(f"{len(lebar)} pasangan · {lebar.payload_bytes.nunique()} kelas payload · "
      f"{len(CONC)} level concurrency")


def batas_logit(pasang):
    """Batas keputusan per concurrency dari regresi logistik menang_b ~ lp*lc."""
    p = pasang.assign(menang_b=(np.log(pasang[A] / pasang[B]) > 0).astype(int),
                      lp=np.log10(pasang.payload_bytes),
                      lc=np.log10(pasang.concurrency))
    if p.menang_b.nunique() < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = smf.logit("menang_b ~ lp * lc", data=p).fit(disp=False, maxiter=200)
    if not fit.mle_retvals.get("converged", False) or np.abs(fit.params).max() > 100:
        return None
    b0, b1, b2, b3 = (fit.params[k] for k in ["Intercept", "lp", "lc", "lp:lc"])
    return {cc: 10 ** (-(b0 + b2 * np.log10(cc)) / (b1 + b3 * np.log10(cc))) / 1000
            for cc in CONC}


# =================================================== (A) pemasangan ulang acak
print(f"\n[A] {NULANG} pemasangan repetisi acak, seed {SEED}")
dilapor = batas_logit(lebar)
if dilapor is None:
    sys.exit("Regresi logistik pada pemasangan yang dilaporkan tidak dapat difit.")
print("  batas yang dilaporkan: " + " · ".join(f"c={cc} {v:.1f} KB" for cc, v in dilapor.items()))

rng = np.random.default_rng(SEED)
sel = list(lebar.groupby(["payload_bytes", "concurrency"]).indices.items())
kumpul, gagal = [], 0
t0 = time.time()
for _ in range(NULANG):
    ulang = lebar.copy()
    for _, idx in sel:                       # acak pemasangan DI DALAM tiap sel
        ulang.loc[ulang.index[idx], B] = lebar[B].values[rng.permutation(idx)]
    b = batas_logit(ulang)
    if b is None:
        gagal += 1
    else:
        kumpul.append(b)

konv = len(kumpul)
print(f"  {konv} dari {NULANG} pengulangan konvergen ({gagal} gagal) · {time.time() - t0:.0f}s")
baris = []
for cc in CONC:
    v = np.array([k[cc] for k in kumpul])
    baris.append({"concurrency": cc,
                  "batas_dilaporkan_kb": round(dilapor[cc], 1),
                  "min_kb": round(v.min(), 1), "maks_kb": round(v.max(), 1),
                  "simpangan_terjauh_kb": round(max(abs(v.max() - dilapor[cc]),
                                                    abs(v.min() - dilapor[cc])), 1),
                  "pengulangan_konvergen": konv})
pemasangan = pd.DataFrame(baris)
pemasangan.to_csv(f"{DATA}/tabel_sensitivitas_pemasangan{SUF}.csv", index=False)
print(pemasangan.to_string(index=False))

# ============================================== (B) bentuk interpolasi
print("\n[B] bentuk interpolasi: log-rasio pada log byte (dilaporkan) lawan byte asli")
lebar["log_rasio"] = np.log(lebar[A] / lebar[B])
baris = []
for cc, g in lebar.groupby("concurrency"):
    rata = g.groupby("payload_bytes").log_rasio.mean().sort_index()
    bs = rata.index.values
    for b1, b2 in zip(bs[:-1], bs[1:]):
        if np.sign(rata[b1]) == np.sign(rata[b2]):
            continue
        frak = (0 - rata[b1]) / (rata[b2] - rata[b1])
        log_kb = 10 ** (np.log10(b1) + frak * (np.log10(b2) - np.log10(b1))) / 1000
        lin_kb = (b1 + frak * (b2 - b1)) / 1000
        baris.append({"concurrency": cc,
                      "crossover_log_kb": round(log_kb, 1),
                      "crossover_linear_kb": round(lin_kb, 1),
                      "selisih_kb": round(lin_kb - log_kb, 1),
                      "kelas_bawah_byte": int(b1), "kelas_atas_byte": int(b2)})
bentuk = pd.DataFrame(baris)
bentuk.to_csv(f"{DATA}/tabel_sensitivitas_interpolasi{SUF}.csv", index=False)
print(bentuk.to_string(index=False))
print(f"\n  selisih terjauh dari angka tak dibulatkan: "
      f"{bentuk.selisih_kb.abs().max():.1f} KB; dari angka tercetak: "
      f"{(bentuk.crossover_linear_kb - bentuk.crossover_log_kb).abs().max():.1f} KB")
print("keluaran → "
      f"{DATA}/tabel_sensitivitas_pemasangan{SUF}.csv dan "
      f"{DATA}/tabel_sensitivitas_interpolasi{SUF}.csv")
