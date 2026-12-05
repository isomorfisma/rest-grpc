#!/usr/bin/env python3
"""Uji permutasi Freedman-Lane dengan permutasi dibatasi di dalam blok waktu.

Menjawab koreksi pembimbing No. 10 dan No. 36 (pemeriksaan ketahanan terhadap
pelanggaran normalitas) sesuai deskripsi metode pada Subbab 3.2.6 dan 4.3.2:

  - yang dipermutasi adalah RESIDUAL MODEL TEREDUKSI, bukan nilai respons mentah,
    mengikuti Freedman & Lane (1983), sehingga efek faktor lain dipertahankan saat
    satu suku diuji;
  - permutasi DIBATASI DI DALAM BLOK WAKTU, sehingga pengamatan yang tidak dapat
    dipertukarkan antarblok tidak dipermutasi secara bebas;
  - statistik ujinya F untuk setiap suku, dihitung dengan definisi tipe II yang
    sama dengan statsmodels anova_lm(typ=2) pada Tabel 4.8;
  - 2.000 permutasi, seed 42.

Model tereduksi untuk suku T adalah himpunan suku yang TIDAK memuat T (prinsip
marginalitas tipe II). Untuk suku tiga arah, model tereduksi adalah seluruh efek
utama, seluruh interaksi dua arah, dan blok.

F dihitung lewat dekomposisi QR, bukan dengan memanggil anova_lm 6.000 kali.
Hasilnya diverifikasi identik dengan anova_lm(typ=2) sebelum permutasi dijalankan
(lihat tahap VALIDASI di keluaran).

Contoh: python3 scripts/permutasi_freedman_lane.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from statsmodels.formula.api import ols

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg

NPERM = int(os.environ.get("NPERM", 2000))   # NPERM=5 untuk uji cepat tahap validasi
SEED = 42
FORMULA = "log_p50 ~ C(protocol)*C(payload_class)*C(concurrency) + C(block)"
KUNCI = [
    "C(protocol):C(payload_class)",
    "C(protocol):C(concurrency)",
    "C(protocol):C(payload_class):C(concurrency)",
]

c = cfg.load()
SUF = cfg.suffix(c)
DATA = c["output"]["data_dir"]

df = pd.read_csv(f"{DATA}/dataset{SUF}.csv")
if "log_p50" not in df:
    df["log_p50"] = np.log(df.p50_ms)
print(f"{len(df)} run · {df.block.nunique()} blok "
      f"(ukuran {sorted(df.groupby('block').size().unique())})")

# ---------------------------------------------------------------- desain & suku
y_asli, Xfull = patsy.dmatrices(FORMULA, df, return_type="dataframe")
y_asli = y_asli.values.ravel()
info = Xfull.design_info
Xfull = Xfull.values

# nama suku -> kolom, dan himpunan faktor tiap suku (untuk menentukan "memuat")
slices, faktor = {}, {}
for term, sl in info.term_slices.items():
    nama = term.name()
    slices[nama] = sl
    faktor[nama] = frozenset(f.name() for f in term.factors)


def kolom(nama_suku):
    """Indeks kolom untuk himpunan nama suku."""
    idx = []
    for n in nama_suku:
        sl = slices[n]
        idx.extend(range(sl.start, sl.stop))
    return np.array(sorted(idx), dtype=int)


def tereduksi(T):
    """Suku model tereduksi untuk T: semua suku yang TIDAK memuat T (tipe II)."""
    fT = faktor[T]
    return [n for n in slices if not (fT < faktor[n] or n == T)]


def qr(X):
    """Q ekonomis dengan kolom bebas linear saja."""
    Q, R = np.linalg.qr(X)
    bebas = np.abs(np.diag(R)) > 1e-9 * max(1.0, np.abs(np.diag(R)).max())
    return Q[:, bebas], int(bebas.sum())


def sse(Q, y):
    p = Q.T @ y
    return float(y @ y - p @ p)


Qfull, rfull = qr(Xfull)
df_resid = len(y_asli) - rfull

# pra-hitung QR sekali saja; yang berubah antarpermutasi cuma y
siap = {}
for T in KUNCI:
    suku_B = tereduksi(T)
    XB = Xfull[:, kolom(suku_B)]
    XBT = Xfull[:, kolom(suku_B + [T])]
    QB, rB = qr(XB)
    QBT, rBT = qr(XBT)
    siap[T] = dict(QB=QB, QBT=QBT, df_T=rBT - rB, suku_B=suku_B)


def F_tipe2(T, y, sse_full=None):
    s = siap[T]
    if sse_full is None:
        sse_full = sse(Qfull, y)
    ss_T = sse(s["QB"], y) - sse(s["QBT"], y)
    return (ss_T / s["df_T"]) / (sse_full / df_resid)


# ------------------------------------------------------------------- VALIDASI
print("\n[VALIDASI] F hitung-sendiri harus identik dengan anova_lm(typ=2)")
aov = sm.stats.anova_lm(ols(FORMULA, data=df).fit(), typ=2)
F_obs, ok = {}, True
for T in KUNCI:
    mine = F_tipe2(T, y_asli)
    theirs = float(aov.loc[T, "F"])
    cocok = abs(mine - theirs) < 1e-6 * max(1.0, abs(theirs))
    ok &= cocok
    F_obs[T] = theirs            # pakai nilai anova_lm sebagai F teramati resmi
    print(f"  {T:<46} sendiri {mine:12.4f}  anova_lm {theirs:12.4f}  "
          f"df {siap[T]['df_T']:2d}  {'OK' if cocok else '<-- BEDA'}")
if not ok:
    sys.exit("VALIDASI GAGAL: statistik F tidak cocok, permutasi tidak dijalankan.")
print(f"  df residual {df_resid} (naskah: 670)")

# ------------------------------------------------- permutasi Freedman-Lane
blok = df.block.to_numpy()
idx_blok = [np.where(blok == b)[0] for b in np.unique(blok)]
rng = np.random.default_rng(SEED)

lebih = {T: 0 for T in KUNCI}
t0 = time.time()
for T in KUNCI:
    s = siap[T]
    QB = s["QB"]
    # model tereduksi dipasang SEKALI; residual dan dugaannya tetap sepanjang permutasi
    fit_B = QB @ (QB.T @ y_asli)
    resid_B = y_asli - fit_B
    for _ in range(NPERM):
        e = resid_B.copy()
        for ib in idx_blok:                       # permutasi DIBATASI di dalam blok
            e[ib] = resid_B[rng.permutation(ib)]
        y_bintang = fit_B + e
        if F_tipe2(T, y_bintang) >= F_obs[T]:
            lebih[T] += 1

hasil = pd.DataFrame([{
    "efek": T,
    "df": siap[T]["df_T"],
    "F_teramati": round(F_obs[T], 4),
    "melebihi": lebih[T],
    "p_permutasi": (lebih[T] + 1) / (NPERM + 1),
    "p_parametrik": float(aov.loc[T, "PR(>F)"]),
} for T in KUNCI])

keluaran = f"{DATA}/tabel_permutasi_freedman_lane{SUF}.csv"
hasil.to_csv(keluaran, index=False)
print(f"\n[HASIL] {NPERM} permutasi Freedman-Lane dibatasi blok, seed {SEED}, "
      f"{time.time() - t0:.0f}s")
print(hasil.to_string(index=False))
print(f"\nbatas p terkecil yang mungkin: {1 / (NPERM + 1):.6f}")
print("keluaran →", keluaran)
