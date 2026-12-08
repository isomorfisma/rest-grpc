#!/usr/bin/env python3
"""Uji invariant pencarian split pada PohonRegresi.

Dibuat untuk koreksi dosen 27 November 2026 butir C-112, yang meminta invariant
pembagian pada sse_kiri/sse_kanan didokumentasikan dan diuji untuk tiga kasus
batas: fitur konstan, fitur dengan tepat dua nilai unik, dan simpul yang jumlah
sampelnya tepat berada di batas minimum.

Jalankan:  python3 tests/test_rf_manual.py
Tidak memerlukan pytest. Keluar dengan status bukan nol bila ada yang gagal.
"""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import rf_manual as rfm

LULUS, GAGAL = [], []


def uji(nama):
    def bungkus(f):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")      # RuntimeWarning pembagian -> gagal
                f()
            LULUS.append(nama)
        except Exception as e:
            GAGAL.append((nama, "%s: %s" % (type(e).__name__, e)))
        return f
    return bungkus


def pohon(**kw):
    return rfm.PohonRegresi(rng=np.random.default_rng(42), **kw)


# ---------------------------------------------------------------- fitur konstan
@uji("fitur konstan: tidak ada split sah, pohon jadi satu daun, prediksi = rata-rata")
def _():
    X = np.ones((12, 1))                            # satu nilai unik -> len(nilai) < 2
    y = np.arange(12, dtype=float)
    p = pohon(min_daun=3).fit(X, y)
    assert p.fitur.tolist() == [-1], "harus satu daun, dapat %r" % p.fitur.tolist()
    assert np.allclose(p.predict(X), y.mean())


@uji("fitur konstan di antara fitur yang berguna: fitur konstan tidak pernah dipilih")
def _():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=60), np.full(60, 7.0)])
    y = X[:, 0] * 3.0
    p = pohon(maks_fitur=2).fit(X, y)
    assert 1 not in set(p.fitur[p.fitur >= 0].tolist()), "fitur konstan terpilih sebagai split"
    assert p.penting[1] == 0.0, "fitur konstan mendapat importance bukan nol"


# ------------------------------------------------------------- dua nilai unik
@uji("tepat dua nilai unik: satu ambang, di titik tengah kedua nilai")
def _():
    X = np.array([[0.0]] * 5 + [[10.0]] * 5)
    y = np.array([1.0] * 5 + [9.0] * 5)
    p = pohon(min_daun=3).fit(X, y)
    assert p.fitur[0] == 0, "akar harus membelah, dapat daun"
    assert np.isclose(p.ambang[0], 5.0), "ambang harus 5.0, dapat %r" % p.ambang[0]
    assert np.allclose(p.predict(np.array([[0.0], [10.0]])), [1.0, 9.0])


@uji("dua nilai unik tetapi satu sisi di bawah min_daun: tidak ada split sah")
def _():
    X = np.array([[0.0]] * 2 + [[10.0]] * 10)       # sisi kiri hanya 2 < min_daun 3
    y = np.array([1.0] * 2 + [9.0] * 10)
    p = pohon(min_daun=3).fit(X, y)
    assert p.fitur.tolist() == [-1], "tidak boleh ada split, dapat %r" % p.fitur.tolist()
    assert np.allclose(p.predict(X[:1]), y.mean())


# ------------------------------------------------- jumlah sampel tepat di batas
@uji("n tepat = 2 * min_daun: boleh membelah, kedua daun tepat min_daun")
def _():
    X = np.array([[float(i)] for i in range(6)])    # n = 6 = 2 * 3
    y = np.array([0.0, 0.0, 0.0, 9.0, 9.0, 9.0])
    p = pohon(min_daun=3).fit(X, y)
    assert p.fitur[0] == 0, "n == 2*min_daun harus masih boleh membelah"
    pred = p.predict(X)
    assert np.allclose(pred[:3], 0.0) and np.allclose(pred[3:], 9.0)


@uji("n tepat = 2 * min_daun - 1: dijaga oleh _bangun, langsung daun")
def _():
    X = np.array([[float(i)] for i in range(5)])    # n = 5 < 6
    y = np.array([0.0, 0.0, 0.0, 9.0, 9.0])
    p = pohon(min_daun=3).fit(X, y)
    assert p.fitur.tolist() == [-1], "n < 2*min_daun harus langsung daun"


@uji("min_daun = 1 dengan n = 2: batas terkecil yang mungkin, tanpa pembagian nol")
def _():
    X = np.array([[0.0], [1.0]])
    y = np.array([0.0, 4.0])
    p = pohon(min_daun=1).fit(X, y)
    assert p.fitur[0] == 0
    assert np.allclose(p.predict(X), y)


# --------------------------------------------------------------- forest & utilitas
@uji("hutan pada data degenerate (semua target sama): prediksi konstan, tanpa nan")
def _():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3))
    y = np.full(40, 2.5)
    h = rfm.RandomForestManual(n_pohon=10, seed=42).fit(X, y)
    p = h.predict(X)
    assert np.all(np.isfinite(p)) and np.allclose(p, 2.5)


@uji("leave_one_group_out: setiap grup ditahan tepat sekali dan lipatan menutupi semua baris")
def _():
    grup = np.array(["a", "a", "b", "b", "c"])
    lipatan = list(rfm.leave_one_group_out(grup))
    assert len(lipatan) == 3, "harus 3 lipatan, dapat %d" % len(lipatan)
    for latih, uji_ in lipatan:
        assert len(set(grup[uji_])) == 1, "satu lipatan menahan lebih dari satu grup"
        assert not (set(latih.tolist()) & set(uji_.tolist())), "latih dan uji beririsan"
        assert len(latih) + len(uji_) == len(grup)


if __name__ == "__main__":
    for nama in LULUS:
        print("  LULUS  ", nama)
    for nama, pesan in GAGAL:
        print("  GAGAL  %s\n           -> %s" % (nama, pesan))
    print("\n%d lulus, %d gagal" % (len(LULUS), len(GAGAL)))
    sys.exit(1 if GAGAL else 0)
