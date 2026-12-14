"""Uji augmentasi: bentuk, invarian, dan NaN tidak berubah jadi angka."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gestus.augment import (amplitude, augment, jitter, mirror, time_mask,  # noqa: E402
                            time_warp)

rng = np.random.default_rng(0)
T = 30
x = rng.normal(0, 1, (T, 81)).astype(np.float32)
x[:, 0:15] = rng.uniform(10, 170, (T, 15))   # sudut wajar
x[:, 15:18] = rng.normal(0, 0.3, (T, 3))     # normal telapak

fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if not cond else ""))
    if not cond:
        fails.append(name)


for fn, name in [(lambda a: jitter(a, rng), "jitter"), (lambda a: time_warp(a, rng), "time_warp"),
                 (lambda a: amplitude(a, rng), "amplitude"), (mirror, "mirror")]:
    out = fn(x)
    check(f"{name} bentuk tetap (T,81)", out.shape == (T, 81), str(out.shape))
    check(f"{name} tidak mengembalikan NaN", not np.isnan(out).any())

# time_mask memang menghasilkan NaN -- itu tujuannya
check("time_mask bentuk tetap (T,81)", time_mask(x, rng).shape == (T, 81))

# augment memang boleh menghasilkan NaN (time_mask), yang penting bentuknya benar
check("augment bentuk tetap (T,81)", augment(x, rng).shape == (T, 81))

check("mirror involusi (dua kali = asal)", np.allclose(mirror(mirror(x)), x, equal_nan=True))
check("mirror menukar blok tangan", np.allclose(mirror(x)[:, 0:15], x[:, 32:47]))
check("mirror menegasikan normal-x dari tangan hasil tukar",
      np.allclose(mirror(x)[:, 15], -x[:, 47]))
check("mirror membiarkan normal-y/z", np.allclose(mirror(x)[:, 16:18], x[:, 48:50]))
check("mirror menegasikan kecepatan-x", np.allclose(mirror(x)[:, 67], -x[:, 73]))
check("mirror menukar sudut siku", np.allclose(mirror(x)[:, 66], x[:, 65]))
check("mirror menukar flag kehadiran", np.allclose(mirror(x)[:, 80], x[:, 79]))
check("mirror membiarkan jarak antar-tangan", np.allclose(mirror(x)[:, 64], x[:, 64]))

# NaN harus tetap NaN: ini yang mencegah "tangan tidak terlihat" jadi geometri palsu
xn = x.copy()
xn[:, 32:64] = np.nan
check("jitter tidak mengisi NaN", np.isnan(jitter(xn, rng)[:, 32:64]).all())
check("time_warp tidak mengisi NaN", np.isnan(time_warp(xn, rng)[:, 32:64]).all())
check("time_mask menutup sebagian frame", np.isnan(time_mask(x, rng)).any())

# jitter tidak boleh merusak sinyal: korelasi dengan aslinya harus tinggi
corr = np.corrcoef(jitter(x, rng, 1.0)[:, 0], x[:, 0])[0, 1]
check("jitter mempertahankan sinyal (r>0.95)", corr > 0.95, f"r={corr:.3f}")

print(f"\n{len(fails)} gagal" if fails else "\nSEMUA PASS")
sys.exit(1 if fails else 0)
