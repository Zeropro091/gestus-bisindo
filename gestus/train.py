"""Latih klasifikasi kata dari fitur landmark. Skala pilot sampai menengah.

  python -m gestus.train --dest GESTUS_DATASET                # tanpa augmentasi
  python -m gestus.train --dest GESTUS_DATASET --augment 4    # 4 salinan/sampel
  python -m gestus.train --dest GESTUS_DATASET --temporal     # + statistik temporal

Kenapa pooling + MLP, bukan GRU: pada ratusan klip, model temporal menghafal
penutur lebih cepat daripada mempelajari isyarat. Pooling (mean+std sepanjang
waktu) membuang dinamika yang tidak stabil. GRU 2x64 baru masuk setelah
>1.000 klip dan setelah augmentasi tidak lagi menolong (spec §10.4).

Aturan yang tidak boleh dilanggar:
  - augmentasi HANYA pada lipatan latih, tidak pernah pada lipatan uji
  - split utama leave-one-signer-out; split acak dilaporkan sebagai upper bound
"""

from __future__ import annotations

import json
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np

from gestus.augment import augment as aug_one

ROOT = Path(__file__).resolve().parent.parent
TEMPO = slice(67, 79)


def load_sequences(dest: Path) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, list[dict]]:
    seqs, y, s, meta = [], [], [], []
    for ap in sorted((dest / "annotations").glob("*.json")):
        ann = json.loads(ap.read_text(encoding="utf-8"))
        npz = dest / "landmarks" / ann["gloss"] / f"{ann['video_id']}.npz"
        if not npz.exists():
            continue
        seqs.append(np.load(npz)["features"].astype(np.float32))
        y.append(ann["gloss"])
        s.append(ann["signer_id"])
        meta.append(ann)
    if not seqs:
        raise SystemExit(f"tidak ada sampel di {dest}/annotations + landmarks")
    return seqs, np.array(y), np.array(s), meta


def pool(f: np.ndarray, temporal: bool = False) -> np.ndarray:
    """(T,81) -> 162-d (mean+std). NaN diabaikan; kolom kosong jadi 0."""
    with np.errstate(invalid="ignore"):
        m = np.nanmean(f, axis=0)
        sd = np.nanstd(f, axis=0)
        if temporal and f.shape[0] >= 3:
            # turunan pertama: gerakan itu sendiri, bukan hanya posisi
            d = np.diff(f[:, TEMPO], axis=0)
            extra = np.concatenate([np.nanmean(d, axis=0), np.nanmax(np.abs(d), axis=0)])
        else:
            extra = np.zeros(0, dtype=np.float32)
    return np.concatenate([np.nan_to_num(m), np.nan_to_num(sd), np.nan_to_num(extra)])


def build(seqs, y, k_aug: int, seed: int, temporal: bool) -> tuple[np.ndarray, np.ndarray]:
    """Bangun matriks latih; k_aug salinan augmentasi per sampel asli."""
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for f, lab in zip(seqs, y):
        X.append(pool(f, temporal))
        Y.append(lab)
        for _ in range(k_aug):
            X.append(pool(aug_one(f, rng), temporal))
            Y.append(lab)
    return np.stack(X), np.array(Y)


def fit(X: np.ndarray, y: np.ndarray, seed: int = 0):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=600,
                      early_stopping=True, n_iter_no_change=20,
                      validation_fraction=0.15, random_state=seed),
    )
    clf.fit(X, y)
    return clf


def loso(seqs, y, signers, k_aug: int, temporal: bool, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Latih per lipatan; augmentasi hanya di sisi latih."""
    from sklearn.metrics import accuracy_score

    pred = np.empty(len(y), dtype=object)
    folds = {}
    for held in sorted(set(signers)):
        tr, te = signers != held, signers == held
        Xtr, ytr = build([s for s, m in zip(seqs, tr) if m], y[tr], k_aug, seed, temporal)
        Xte = np.stack([pool(f, temporal) for f, m in zip(seqs, te) if m])
        p = fit(Xtr, ytr, seed).predict(Xte)
        pred[te] = p
        folds[held] = round(float(accuracy_score(y[te], p)), 3)
    return pred, folds


def evaluate(pred, y, signers, folds, protocol: str) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    labels = sorted(set(y))
    cm = confusion_matrix(y, pred, labels=labels)
    return {
        "protocol": protocol,
        "accuracy": round(float(accuracy_score(y, pred)), 3),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 3),
        "chance": round(1 / len(labels), 3),
        "n_samples": int(len(y)),
        "n_classes": len(labels),
        "n_signers": int(len(set(signers))),
        "per_fold": folds,
        "confusion": {"labels": labels, "matrix": cm.tolist()},
        "per_class": {lab: round(float(cm[i, i] / max(cm[i].sum(), 1)), 3)
                      for i, lab in enumerate(labels)},
    }


def random_split(seqs, y, k_aug: int, temporal: bool, seed: int = 0) -> dict:
    """Split acak: penutur sama di latih dan uji. Upper bound, bukan generalisasi."""
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import StratifiedKFold

    pred = np.empty(len(y), dtype=object)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y):
        Xtr, ytr = build([seqs[i] for i in tr], y[tr], k_aug, seed, temporal)
        Xte = np.stack([pool(seqs[i], temporal) for i in te])
        pred[te] = fit(Xtr, ytr, seed).predict(Xte)
    return {"accuracy": round(float(accuracy_score(y, pred)), 3)}


def train(dest: Path, k_aug: int = 0, temporal: bool = False) -> dict:
    t0 = time.time()
    seqs, y, signers, meta = load_sequences(dest)
    load_s = time.time() - t0

    t1 = time.time()
    pred, folds = loso(seqs, y, signers, k_aug, temporal)
    loso_s = time.time() - t1
    m = evaluate(pred, y, signers, folds, "signer-independent (LOSO)")

    m["augment_copies"] = k_aug
    m["temporal_stats"] = temporal
    m["class_counts"] = dict(Counter(y.tolist()))
    m["eligible_for_training"] = int(sum(x["validation"]["eligible_for_training"] for x in meta))
    m["verification"] = dict(Counter(x["validation"]["verification_status"] for x in meta))

    if len(set(signers)) >= 2:
        m["upper_bound_random_split"] = random_split(seqs, y, k_aug, temporal)
        m["gap_vs_random"] = round(m["upper_bound_random_split"]["accuracy"] - m["accuracy"], 3)

    X, Y = build(seqs, y, k_aug, 0, temporal)
    final = fit(X, Y)
    out = dest / "models"
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline.pkl").write_bytes(pickle.dumps({
        "model": final, "pooling": "mean+std" + ("+diff" if temporal else ""),
        "dims": int(X.shape[1]), "augment_copies": k_aug, "temporal_stats": temporal,
    }))
    (out / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    m["timing_s"] = {"load": round(load_s, 1), "loso": round(loso_s, 1),
                     "total": round(time.time() - t0, 1)}
    return m


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Latih baseline GESTUS")
    ap.add_argument("--dest", default=str(ROOT / "GESTUS_DATASET"))
    ap.add_argument("--augment", type=int, default=0, help="salinan augmentasi per sampel latih")
    ap.add_argument("--temporal", action="store_true", help="tambah statistik turunan temporal")
    a = ap.parse_args()
    m = train(Path(a.dest), a.augment, a.temporal)
    print(json.dumps({k: v for k, v in m.items() if k != "confusion"}, indent=2, ensure_ascii=False))
    print("\nconfusion:")
    labels = m["confusion"]["labels"]
    print("        " + " ".join(f"{l[:6]:>6}" for l in labels))
    for lab, row in zip(labels, m["confusion"]["matrix"]):
        print(f"{lab[:7]:>7} " + " ".join(f"{v:>6}" for v in row))
