"""Uji jalur inference (model .pkl -> prediksi) tanpa membuka GUI webcam."""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gestus.live  # noqa: E402,F401  (pastikan modul live bisa diimpor)

dest = Path("GESTUS_DATASET/_train_check")
blob = pickle.loads((dest / "models" / "baseline.pkl").read_bytes())
clf, dims = blob["model"], blob["dims"]

rows = []
for npz in sorted((dest / "landmarks").glob("*/*.npz")):
    f = np.load(npz)["features"].astype(np.float32)
    rows.append((npz.stem, f))

ok = 0
for vid, f in rows:
    x = np.concatenate([f.mean(0), f.std(0)])[None, :]
    assert x.shape[1] == dims, f"{vid}: {x.shape[1]} != {dims}"
    p = clf.predict_proba(x)[0]
    assert abs(float(p.sum()) - 1.0) < 1e-6, f"{vid}: proba tidak berjumlah 1"
    pred = str(clf.classes_[int(np.argmax(p))])
    ok += pred in vid
    print(f"{vid:28s} -> {pred:6s} conf {float(p.max()):.2f}")

print(f"\nakurasi pada data latih (bukan generalisasi): {ok}/{len(rows)}")
assert ok > len(rows) * 0.7, "model tidak belajar sama sekali"
print("OK")
