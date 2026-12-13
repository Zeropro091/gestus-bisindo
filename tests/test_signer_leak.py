"""Bukti: normalisasi skeleton TIDAK menghapus identitas penutur.

Buat data tanpa sinyal kelas sama sekali (dua kelas identik), hanya berbeda
bias penutur. Kalau classifier masih bisa menebak SIAPA penuturnya, berarti
informasi penutur masih ada di fitur -- dan model bisa curang memakainya
untuk menebak KATA.

Data sintetis: ini demonstrasi mekanisme, bukan bukti tentang BISINDO.
"""
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(1)
# bias penutur: cara masing-masing menekuk jari, amplitudo, posisi istirahat
SIGNERS = {"S01": 0.0, "S02": 0.55, "S03": -0.5, "S04": 0.9, "S05": -0.85}
N_TAKE = 6

X, y = [], []
for s, off in SIGNERS.items():
    for _ in range(N_TAKE):
        f = rng.normal(0, 0.30, (30, 81))
        f[:, :15] += off                      # gaya tangan khas penutur
        f[:, 15:18] *= 1 + off / 2            # orientasi telapak
        f[:, 47] += off * 0.6                 # jarak antar-tangan
        pooled = np.concatenate([f.mean(0), f.std(0)])
        X.append(pooled)
        y.append(s)

X, y = np.array(X), np.array(y)
# 24 sampel latih per fold: MLP 162-d akan menghafal. Pakai model linear.
from sklearn.linear_model import LogisticRegression  # noqa: E402

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
cv = StratifiedKFold(5, shuffle=True, random_state=0)
acc = cross_val_score(clf, X, y, cv=cv)
print(f"tebak PENUTUR dari fitur (tanpa sinyal kelas): {acc.mean():.3f}  (chance {1/len(SIGNERS):.3f})")
print(f"per fold: {np.round(acc, 3).tolist()}")
print(f"jumlah penutur: {len(SIGNERS)}, sampel: {len(y)}, dim fitur: {X.shape[1]}")

# kontrol: kalau label diacak, akurasi harus jatuh ke chance
y_shuf = rng.permutation(y)
ctrl = cross_val_score(clf, X, y_shuf, cv=cv).mean()
print(f"kontrol label diacak: {ctrl:.3f}")

assert acc.mean() > 2 * (1 / len(SIGNERS)), "identitas penutur tidak terbaca di atas kebetulan"
assert acc.mean() - ctrl > 0.1, "sinyal tidak lebih baik dari kontrol"
print(f"\nKESIMPULAN: identitas penutur terbaca {acc.mean() / (1/len(SIGNERS)):.1f}x di atas kebetulan.")
print("Catatan: 6 take/penutur terlalu sedikit untuk angka ini stabil -- itu sendiri")
print("gejala masalahnya: data kecil bikin segalanya goyah, termasuk evaluasi.")
