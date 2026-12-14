"""Menunjukkan CARA gagalnya, bukan cuma angkanya.

Latih dari 1 penutur, lalu tunjukkan ke penutur lain. Yang biasanya orang
bayangkan: model bingung, bilang "tidak yakin". Yang sebenarnya terjadi:
model tetap percaya diri, dan menjawab satu kelas untuk hampir semua input.

Data sintetis; ini demonstrasi mekanisme, bukan pengukuran BISINDO.
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
with contextlib.redirect_stdout(io.StringIO()):
    import experiment_signer_gap as exp  # noqa: E402  (import ini mencetak laporan penuh)

exp.reseed(0)
Xtr, ytr, _ = exp.dataset(["S01"])
model = exp.fit(Xtr, ytr)

for who in ("S01", "S02", "S03", "S04"):
    Xte, yte, _ = exp.dataset([who])
    proba = model.predict_proba(Xte)
    pred = model.classes_[proba.argmax(1)]
    acc = float((pred == yte).mean())
    # seberapa sering model menjawab kelas yang SAMA untuk semua input
    dominant = max(np.bincount(pred == "HALO"))
    conf = proba.max(1)
    cm = confusion_matrix(yte, pred, labels=["HALO", "TIDAK"])
    print(f"\n{who}  akurasi {acc:.3f}  |  keyakinan rata-rata {conf.mean():.2f}")
    print(f"      jawaban: {dict(zip(*np.unique(pred, return_counts=True)))}")
    print(f"      {'':6} HALO TIDAK")
    for lab, row in zip(["HALO", "TIDAK"], cm):
        print(f"      {lab:6} {row[0]:>4} {row[1]:>5}")

print("\n" + "-" * 60)
print("S01 = penutur yang dipakai latihan. Sisanya orang baru.")
print("Kalau model 'tahu dirinya tidak tahu', akurasi jatuh TAPI keyakinan")
print("juga jatuh, dan jawabannya menyebar. Yang terjadi sebaliknya.")
