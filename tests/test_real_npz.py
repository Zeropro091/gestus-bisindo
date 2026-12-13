"""Uji fitur pada .npz hasil ekstraksi nyata (bukan frame sintetis)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gestus.features import frame_features, impute, resample  # noqa: E402
from gestus.landmarker import quality_report  # noqa: E402

p = Path(r"C:/Users/Putu Ari/AppData/Local/hermes/cache/scratch/gestus_sample/in.npz")
d = dict(np.load(p))
x = frame_features(d)
r = resample(x, 30)

print("quality:", quality_report(d))
print("fitur:", x.shape, "resample:", r.shape)
print("kolom berisi:", int(np.isfinite(x).any(axis=0).sum()), "/", x.shape[1])
print("NaN rate:", round(float(np.isnan(x).mean()), 3))
print("sudut jari (frame 0, tangan kanan):", np.round(x[0, :15], 1).tolist())
print("jarak tangan-wajah (0..5):", np.round(x[0, 25:28], 3).tolist())

xi, m = impute(r)
print("setelah imputasi: NaN =", int(np.isnan(xi).sum()), "| mask rate =", round(float(m.mean()), 3))
assert xi.shape == (30, 81) and m.shape == (30, 81)
assert not np.isnan(xi).any(), "masih ada NaN setelah imputasi"
assert m[:, 32:47].sum() == 0, "tangan kiri tidak pernah terdeteksi tapi mask != 0"
assert m[:, :15].sum() > 0, "tangan kanan terdeteksi tapi mask nol"

assert x.shape == (30, 81) and r.shape == (30, 81)
assert np.isfinite(x[:, :15]).any(), "tidak ada sudut jari yang valid"
print("OK")
