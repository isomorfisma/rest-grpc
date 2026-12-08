#!/usr/bin/env python3
"""Analisis sensitivitas desain: apakah pergeseran antarblok berinteraksi dengan protokol.

Dibuat untuk koreksi dosen 27 November 2026 butir A-63..65. Keberatannya sah: ANOVA
memasukkan blok sebagai efek utama saja, sementara pelaksanaannya menjalankan seluruh run
satu protokol secara berurutan sebelum protokol lain. Dengan begitu efek urutan dan drift
waktu bisa berinteraksi dengan protokol tanpa tertangkap model.

Tiga hal yang dihitung di sini, dan ketiganya dari data yang sama, tanpa eksperimen baru:

  1. UJI ADITIVITAS BLOK. Kedua interaksi blok dipasang ke model, lalu diuji:
       C(block):C(protocol)       -> apakah pergeseran blok berbeda menurut protokol
       C(block):C(payload_class)  -> apakah pergeseran blok berbeda menurut kelas payload
     Keduanya diuji dalam SATU model supaya tidak saling menyerap.

  2. UJI SPLIT-PLOT UNTUK EFEK UTAMA PROTOKOL. Karena protokol tidak diacak di dalam blok,
     galat yang tepat untuk efek utamanya adalah tingkat petak-utama, yaitu MS dari
     C(block):C(protocol), bukan MS galat tingkat run. Yang dihitung:
       F = MS(protocol) / MS(block x protocol),  df = (df_protokol, df_blok x protokol)
     F ini jauh lebih konservatif daripada F biasa, dan itu memang maksudnya.

  3. TREN WAKTU. Korelasi Spearman antara urutan pelaksanaan dan residual model, per
     protokol, sebagai pemeriksaan drift yang tidak bergantung pada pembagian blok.

Catatan penting soal nomor 1: p yang besar pada C(block):C(payload_class) berarti TIDAK ADA
BUKTI pergeseran blok berbeda menurut payload. Itu bukan bukti bahwa pergeserannya sama.
Jangan dibalik saat menuliskannya ke naskah.

Jalankan dari direktori hasil (yang memuat data/dataset.csv):
    CFG=../config/experiment.json python3 ../scripts/sensitivitas_blok.py
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.formula.api import ols

sys.path.insert(0, "scripts")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import cfg

c = cfg.load()
SUF = cfg.suffix(c)
DATA = c["output"]["data_dir"]

df = pd.read_csv(f"{DATA}/dataset{SUF}.csv")
df["log_p50"] = np.log(df.p50_ms)
if df.block.isna().all() or df.block.nunique() < 2:
    sys.exit("Kolom block kosong atau hanya satu blok: analisis ini tidak berlaku.")
print(f"{len(df)} run · {df.block.nunique()} blok · {df.protocol.nunique()} protokol\n")

DASAR = "log_p50 ~ C(protocol) * C(payload_class) * C(concurrency) + C(block)"

# ---------------------------------------------------- 1. uji aditivitas blok
print("[1] Uji aditivitas pergeseran blok")
formula = DASAR + " + C(block):C(protocol) + C(block):C(payload_class)"
model = ols(formula, data=df).fit()
print(f"  model: {formula}")
print(f"  rank {model.df_model + 1} / {model.model.exog.shape[1]} parameter"
      f"  ({'penuh' if model.df_model + 1 == model.model.exog.shape[1] else 'TIDAK PENUH'})")
aov = sm.stats.anova_lm(model, typ=2)
baris = []
for suku in ("C(block):C(protocol)", "C(block):C(payload_class)"):
    r = aov.loc[suku]
    baris.append({"suku": suku, "df": int(r.df), "sum_sq": r.sum_sq,
                  "F": r.F, "p": r["PR(>F)"],
                  "putusan": "signifikan" if r["PR(>F)"] < .05 else "tidak signifikan"})
    print(f"  {suku:28s} df={int(r.df):2d}  F={r.F:7.3f}  p={r['PR(>F)']:.4f}  -> {baris[-1]['putusan']}")
adit = pd.DataFrame(baris)

# ------------------------------------- 2. uji split-plot untuk efek utama protokol
print("\n[2] Uji split-plot untuk efek utama protokol")
# Taksiran SS/df diambil dari model yang sama supaya kedua suku konsisten.
ss_p, df_p = aov.loc["C(protocol)", "sum_sq"], int(aov.loc["C(protocol)", "df"])
ss_bp, df_bp = aov.loc["C(block):C(protocol)", "sum_sq"], int(aov.loc["C(block):C(protocol)", "df"])
ms_p, ms_bp = ss_p / df_p, ss_bp / df_bp
F_sp = ms_p / ms_bp
p_sp = stats.f.sf(F_sp, df_p, df_bp)
F_kritis = stats.f.ppf(.95, df_p, df_bp)
print(f"  MS protokol            = {ms_p:.5f}  (df {df_p})")
print(f"  MS blok x protokol     = {ms_bp:.5f}  (df {df_bp})   <- galat petak-utama")
print(f"  F split-plot           = {F_sp:.2f} pada df ({df_p}, {df_bp}),  p = {p_sp:.4f}")
print(f"  F kritis 5%            = {F_kritis:.2f}"
      f"  -> efek utama protokol {'SELAMAT' if F_sp > F_kritis else 'TIDAK selamat'}")
F_biasa = aov.loc["C(protocol)", "F"]
print(f"  pembanding: F tingkat run = {F_biasa:.2f} (turun {F_biasa / F_sp:.1f} kali)")

# ------------------------------------------------------------- 3. tren waktu
print("\n[3] Tren waktu pada residual, per protokol")
# Waktu pelaksanaan sebenarnya diambil dari runlog, bukan dari urutan baris dataset:
# urutan baris adalah hasil pengurutan nama berkas, bukan urutan run yang diacak.
d = df.copy()
d["residual"] = ols(DASAR, data=d).fit().resid
kunci = "start_ts"
if kunci not in d.columns:
    log = f"{DATA}/runlog{SUF}.csv"
    if os.path.exists(log):
        rl = pd.read_csv(log)[["protocol", "payload_class", "concurrency", "rep", "start_ts"]]
        d = d.merge(rl, on=["protocol", "payload_class", "concurrency", "rep"], how="left")
        print(f"  start_ts digabungkan dari {log}")
    else:
        kunci = None
if kunci and d[kunci].isna().any():
    print(f"  PERINGATAN: {int(d[kunci].isna().sum())} run tanpa start_ts, dikeluarkan dari uji tren")
# Trennya diuji DI DALAM setiap blok, bukan atas seluruh rentang waktu, dan residualnya
# diambil dari model PENUH (yang memuat C(block):C(protocol)) supaya seluruh pergeseran
# antarblok per protokol sudah dibuang lebih dulu.
#
# Spearman atas seluruh rentang waktu untuk satu protokol TIDAK boleh dipakai di sini, dan
# ini bukan soal selera: blok tiap protokol tidak berurutan di sumbu waktu (REST blok 1
# paling awal, blok 2 dan 3 jauh sesudahnya, dengan blok gRPC di antaranya). Dengan
# residual yang hanya dibersihkan dari efek blok BERSAMA, sisa pergeseran khas-protokol
# ikut terbaca sebagai "tren waktu", padahal ia hal yang sama yang sudah diukur pada
# bagian [1]. Pada data ini versi global memberi rho -0,70 untuk REST, dan angka itu
# artefak, bukan drift.
d["residual_penuh"] = model.resid                     # model penuh dari bagian [1]
tren = []
for (p, b), g in d.groupby(["protocol", "block"]):
    g = g.dropna(subset=[kunci]) if kunci else g
    urut = g[kunci].values if kunci else np.arange(len(g))
    rho, pv = stats.spearmanr(urut, g.residual_penuh.values)
    tren.append({"protocol": p, "block": int(b), "n": len(g), "spearman_rho": rho, "p": pv,
                 "putusan": "ada tren" if pv < .05 else "tidak ada tren"})
    print(f"  {p:6s} blok {int(b)}  n={len(g):4d}  rho={rho:+.4f}  p={pv:.4f}"
          f"  -> {tren[-1]['putusan']}")
for p in sorted(d.protocol.unique()):
    r = [t["spearman_rho"] for t in tren if t["protocol"] == p]
    arah = "searah" if min(r) * max(r) > 0 else "BERLAWANAN arah antarblok"
    print(f"  {p:6s} rentang rho {min(r):+.3f} .. {max(r):+.3f}  -> {arah}")
print("  Tren yang berlawanan arah antarblok bukan drift monoton: ia struktur derau di")
print("  dalam satu putaran, dan tidak bisa menggeser kesimpulan ke satu arah tertentu.")
if kunci is None:
    print("  CATATAN: start_ts tidak tersedia; urutan baris dipakai sebagai pengganti (lebih lemah).")

# ------------------------------------------------------------------- simpan
ringkas = pd.concat([
    adit.assign(bagian="aditivitas blok"),
    pd.DataFrame([{"bagian": "split-plot protokol", "suku": "C(protocol) / C(block):C(protocol)",
                   "df": df_p, "sum_sq": ss_p, "F": F_sp, "p": p_sp,
                   "putusan": "selamat" if F_sp > F_kritis else "tidak selamat"}]),
    pd.DataFrame([{"bagian": "tren waktu di dalam blok",
                   "suku": f"spearman {t['protocol']} blok {t['block']}", "df": t["n"],
                   "sum_sq": np.nan, "F": t["spearman_rho"], "p": t["p"],
                   "putusan": t["putusan"]} for t in tren]),
], ignore_index=True)[["bagian", "suku", "df", "sum_sq", "F", "p", "putusan"]]
out = f"{DATA}/tabel_sensitivitas_blok{SUF}.csv"
ringkas.round(6).to_csv(out, index=False)
print(f"\n  tabel  → {out}")
print("\nSelesai.")
