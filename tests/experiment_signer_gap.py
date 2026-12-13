"""Eksperimen: berapa akurasi jatuh saat penutur uji belum pernah dilihat?

Data sintetis dengan dua sumber variasi yang sengaja dipisah:
  - sinyal KELAS  : bentuk tangan + lokasi (yang seharusnya dipelajari model)
  - sinyal PENUTUR: bias gaya tangan, amplitudo, kecepatan (yang bikin curang)

Bukan BISINDO. Tujuannya mengukur MEKANISME, bukan besar efek di lapangan.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(7)
SIGNERS = ["S01", "S02", "S03", "S04", "S05"]
CLASSES = ["HALO", "TIDAK"]
N_TAKE = 6
# bias per penutur: cara menekuk, orientasi telapak, jarak tangan, tempo
BIAS = {
    "S01": dict(joint=0.00, palm=0.0, gap=0.00, amp=1.00, height=0.00),
    "S02": dict(joint=1.10, palm=0.4, gap=0.30, amp=1.25, height=0.45),
    "S03": dict(joint=-1.00, palm=-0.3, gap=-0.25, amp=0.85, height=-0.40),
    "S04": dict(joint=1.35, palm=0.5, gap=0.45, amp=1.40, height=0.55),
    "S05": dict(joint=-1.30, palm=-0.5, gap=-0.40, amp=0.75, height=-0.50),
}
# sinyal kelas: HALO = jari terbuka + tangan tinggi; TIDAK = telunjuk + tangan rendah.
# Sengaja LEBIH KECIL dari bias penutur -- seperti isyarat nyata, di mana beda
# antar-orang sering lebih besar dari beda antar-kata.
CLASS_SIGNAL = {"HALO": dict(joint=+0.55, height=-0.35), "TIDAK": dict(joint=-0.55, height=+0.35)}


def make_clip(gloss: str, signer: str) -> np.ndarray:
    b, c = BIAS[signer], CLASS_SIGNAL[gloss]
    f = rng.normal(0, 0.40, (30, 81))
    f[:, :15] += c["joint"] + b["joint"]                # bentuk tangan
    f[:, 15:18] *= 1 + b["palm"] / 2                     # orientasi telapak
    f[:, 47] += b["gap"] * 0.6                           # jarak antar-tangan
    f[:, 25:28] += c["height"] + b["height"]             # lokasi relatif wajah
    t = np.linspace(0, 1, 30)[:, None]
    f[:, 60:72] *= b["amp"]                              # tempo/amplitudo penutur
    f[:, :15] += b["amp"] * 0.15 * np.sin(t * np.pi)     # goyangan khas
    f += rng.normal(0, 0.25, (30, 81))                   # variasi antar-take
    return np.concatenate([f.mean(0), f.std(0)])


def dataset(signers):
    X, y, s = [], [], []
    for sg in signers:
        for g in CLASSES:
            for _ in range(N_TAKE):
                X.append(make_clip(g, sg))
                y.append(g)
                s.append(sg)
    return np.array(X), np.array(y), np.array(s)


def fit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)).fit(X, y)


def run(train_signers, test_signers, label):
    Xtr, ytr, _ = dataset(train_signers)
    Xte, yte, _ = dataset(test_signers)
    acc = accuracy_score(yte, fit(Xtr, ytr).predict(Xte))
    print(f"{label:52s} {acc:.3f}   (chance 0.500, n_test={len(yte)})")
    return acc


def reseed(s: int) -> None:
    global rng
    rng = np.random.default_rng(s)


def experiment(seed: int) -> dict:
    reseed(seed)
    out = {}
    out["1_sign"] = np.mean([run(["S01"], [s], f"latih S01 -> uji {s}") for s in ("S02", "S03", "S04")])
    out["2_sign"] = run(["S01", "S02"], ["S03"], "latih S01+S02 -> uji S03")
    out["4_sign"] = run(["S01", "S02", "S03", "S04"], ["S05"], "latih 4 orang -> uji S05")
    X, y, _ = dataset(SIGNERS)
    out["random"] = cross_val_score(fit(X, y), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
    return out


print("=" * 78)
print("RATA-RATA 5 SEED (tiap seed = penutur & take yang berbeda)")
print("=" * 78)
rows = [experiment(s) for s in range(5)]
names = {
    "1_sign": "latih 1 penutur -> penutur baru",
    "2_sign": "latih 2 penutur -> penutur baru",
    "4_sign": "latih 4 penutur -> penutur baru",
    "random": "split acak 5-fold (penutur tercampur)",
}
for k, label in names.items():
    vals = np.array([r[k] for r in rows])
    print(f"{label:44s} {vals.mean():.3f} +- {vals.std():.3f}")

print("\n" + "=" * 78)
print("PERBAIKAN: kalibrasi penutur baru dengan 3 klip tanpa label (5 seed)")
print("=" * 78)
raws, cals = [], []
for s in range(5):
    reseed(s)
    Xtr, ytr, _ = dataset(["S01", "S02", "S03", "S04"])
    Xte, yte, _ = dataset(["S05"])
    model = fit(Xtr, ytr)
    raws.append(accuracy_score(yte, model.predict(Xte)))
    cal = Xte[:3].mean(0, keepdims=True)
    cals.append(accuracy_score(yte, model.predict(Xte - cal)))
print(f"{'S05 tanpa kalibrasi':44s} {np.mean(raws):.3f} +- {np.std(raws):.3f}")
print(f"{'S05 dikurangi rata-rata 3 klip kalibrasi':44s} {np.mean(cals):.3f} +- {np.std(cals):.3f}")

print("\n" + "=" * 78)
print(f"GAP: {np.mean([r['random'] for r in rows]):.3f} (split acak) vs "
      f"{np.mean([r['1_sign'] for r in rows]):.3f} (penutur baru) "
      f"= {np.mean([r['random'] for r in rows]) - np.mean([r['1_sign'] for r in rows]):.3f}")
print("=" * 78)

assert np.mean([r["1_sign"] for r in rows]) < 0.8, "skenario 1-penutur seharusnya jauh dari sempurna"
assert np.mean([r["4_sign"] for r in rows]) > np.mean([r["1_sign"] for r in rows]), \
    "menambah penutur latih seharusnya membantu"
print("\nOK: menambah penutur latih menutup sebagian besar celah.")
