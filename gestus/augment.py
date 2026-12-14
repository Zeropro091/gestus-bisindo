"""Augmentasi fitur 81-d. Tanpa data tambahan, tanpa video baru.

Tata letak kolom (lihat features.py):
   0-14  sudut jari (derajat)        32-46  sama, tangan kiri
  15-17  normal telapak             47-49
  18-22  rasio ekstensi             50-54
  23-26  sebaran ujung jari         55-58
  27-29  jarak ke wajah (rasio)     59-61
  30     jarak ke torso             62
  31     z relatif                  63
  64     jarak antar-tangan
  65-66  sudut siku (derajat)
  67-69  kecepatan pergelangan kanan   70-72  percepatan kanan
  73-75  kecepatan kiri                76-78  percepatan kiri
  79-80  flag kehadiran

Semua fungsi menerima (T, 81) dan mengembalikan (T, 81). NaN tetap NaN:
augmentasi tidak boleh mengubah "tidak terdeteksi" menjadi angka.
"""

from __future__ import annotations

import numpy as np

N = 81
RIGHT = slice(0, 32)
LEFT = slice(32, 64)
ANGLE_COLS = list(range(0, 15)) + list(range(32, 47)) + [65, 66]
NORMAL_COLS = [15, 16, 17, 47, 48, 49]
RATIO_COLS = list(range(18, 27)) + list(range(50, 59))
DIST_COLS = list(range(27, 31)) + list(range(59, 63)) + [64]
TEMPO_COLS = list(range(67, 79))
PALM_NORMAL_X = [15, 47]
VEL_X = [67, 70, 73, 76]
# Di luar blok tangan, urutannya KIRI dulu: siku kiri 65, kanan 66;
# tempo kanan 67-72, kiri 73-78; flag kiri 79, kanan 80.
ELBOW_R, ELBOW_L = 66, 65
TEMPO_R, TEMPO_L = slice(67, 73), slice(73, 79)
FLAG_R, FLAG_L = 80, 79


def _noise(x: np.ndarray, cols: list[int], sigma: float, rng: np.random.Generator) -> np.ndarray:
    out = x.copy()
    n = rng.normal(0, sigma, (x.shape[0], len(cols))).astype(np.float32)
    out[:, cols] += n
    return out


def jitter(x: np.ndarray, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Getaran kecil per frame: meniru noise landmark, bukan mengubah isyarat.

    Sigma dipilih di bawah variasi antar-take: sudut 3 derajat, rasio 0.04,
    jarak 0.08. Lebih besar dari ini, `MAAF` dan `TOLONG` mulai bertukar.
    """
    out = _noise(x, ANGLE_COLS, 3.0 * scale, rng)
    out = _noise(out, NORMAL_COLS, 0.05 * scale, rng)
    out = _noise(out, RATIO_COLS, 0.04 * scale, rng)
    out = _noise(out, DIST_COLS, 0.08 * scale, rng)
    return out


def time_warp(x: np.ndarray, rng: np.random.Generator, max_rate: float = 0.25) -> np.ndarray:
    """Regangkan/mampatkan waktu non-linear. Meniru tempo penutur berbeda.

    Kecepatan dan percepatan TIDAK ikut di-warp: keduanya turunan waktu, jadi
    menggeser sumbu waktu berarti nilainya harus dihitung ulang dari posisi --
    dan posisi tidak ada di vektor fitur. Dibiarkan apa adanya.
    """
    t = x.shape[0]
    rate = 1.0 + rng.uniform(-max_rate, max_rate)
    warp = 1.0 + (rate - 1.0) * np.sin(np.linspace(0, np.pi, t))  # halus di ujung
    src = np.clip(np.cumsum(warp) - warp[0], 0, t - 1)
    src = src / src[-1] * (t - 1)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (src - lo)[:, None]
    out = x[lo] * (1 - w) + x[hi] * w
    # kolom tempo tidak diinterpolasi; ambil dari frame asal terdekat
    out[:, TEMPO_COLS] = x[lo][:, TEMPO_COLS]
    return out.astype(np.float32)


def amplitude(x: np.ndarray, rng: np.random.Generator, max_gain: float = 0.3) -> np.ndarray:
    """Perbesar/perkecil gerakan. Meniru penutur ekspresif vs pelan."""
    g = 1.0 + rng.uniform(-max_gain, max_gain)
    out = x.copy()
    out[:, TEMPO_COLS] *= g
    return out


def time_mask(x: np.ndarray, rng: np.random.Generator, max_frac: float = 0.15) -> np.ndarray:
    """Tutup satu potongan pendek: meniru tangan keluar frame sebentar.

    Kolom yang ditutup jadi NaN, bukan 0 -- konsisten dengan arti NaN di
    seluruh pipeline.
    """
    t = x.shape[0]
    w = max(1, int(round(t * rng.uniform(0.05, max_frac))))
    start = int(rng.integers(0, max(2, t - w)))
    out = x.copy()
    out[start:start + w, :] = np.nan
    return out


def mirror(x: np.ndarray) -> np.ndarray:
    """Tukar tangan kiri/kanan: penutur kidal dilatih sebagai kanan.

    SEMUA yang berpasangan harus ikut ditukar, bukan hanya blok tangan:
    sudut, normal telapak, kecepatan/percepatan, sudut siku, dan flag
    kehadiran. Menukar sebagian menghasilkan data yang mustahil -- tangan
    kanan dengan kecepatan tangan kiri -- dan model belajar dari situ.

    Yang dinegasikan hanya komponen x dari vektor. Sudut, rasio, dan jarak
    invarian terhadap cermin; menegasikannya salah.
    """
    out = x.copy()
    out[:, RIGHT] = x[:, LEFT]
    out[:, LEFT] = x[:, RIGHT]
    out[:, ELBOW_R] = x[:, ELBOW_L]
    out[:, ELBOW_L] = x[:, ELBOW_R]
    out[:, TEMPO_R] = x[:, TEMPO_L]
    out[:, TEMPO_L] = x[:, TEMPO_R]
    out[:, FLAG_R] = x[:, FLAG_L]
    out[:, FLAG_L] = x[:, FLAG_R]
    out[:, PALM_NORMAL_X] = -out[:, PALM_NORMAL_X]
    out[:, VEL_X] = -out[:, VEL_X]
    return out


def augment(x: np.ndarray, rng: np.random.Generator, *, p: float = 0.8) -> np.ndarray:
    """Rantai augmentasi acak. p = peluang tiap langkah diterapkan."""
    out = x
    if rng.random() < p:
        out = time_warp(out, rng)
    if rng.random() < p:
        out = jitter(out, rng)
    if rng.random() < p:
        out = amplitude(out, rng)
    if rng.random() < 0.4:
        out = time_mask(out, rng)
    return out
