"""Latih klasifikasi kata dari fitur landmark. Baseline pooling + MLP.

  python -m gestus.train --dest GESTUS_DATASET

Kenapa MLP atas fitur ter-pooling, bukan GRU: dengan ratusan klip, GRU
cenderung menghafal penutur. Pooling (mean+std sepanjang waktu) membuang
identitas temporal yang tidak stabil dan menyisakan konfigurasi tangan.
GRU 2x64 tetap target F2 setelah >1000 klip (spec §10.4).

Protokol evaluasi:
  - >= 2 penutur -> leave-one-signer-out (angka yang boleh dilaporkan)
  - 1 penutur   -> split stratified 70/15/15, DITANDAI signer-dependent
                   (upper bound; bukan bukti generalisasi)
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_samples(dest: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    X, y, s, meta = [], [], [], []
    for ap in sorted((dest / "annotations").glob("*.json")):
        ann = json.loads(ap.read_text(encoding="utf-8"))
        npz = dest / "landmarks" / ann["gloss"] / f"{ann['video_id']}.npz"
        if not npz.exists():
            continue
        f = np.load(npz)["features"].astype(np.float32)
        pooled = np.concatenate([f.mean(0), f.std(0)])
        X.append(pooled)
        y.append(ann["gloss"])
        s.append(ann["signer_id"])
        meta.append(ann)
    if not X:
        raise SystemExit(f"tidak ada sampel di {dest}/annotations + landmarks")
    return np.stack(X), np.array(y), np.array(s), meta


def fit(X: np.ndarray, y: np.ndarray):
    from sklearn.model_selection import cross_val_predict
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=800,
                      early_stopping=True, n_iter_no_change=25, random_state=0),
    )
    clf.fit(X, y)
    return clf


def evaluate(X, y, signers) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

    uniq = sorted(set(signers))
    if len(uniq) >= 2:
        pred = cross_val_predict(fit(X, y), X, y, cv=LeaveOneGroupOut(), groups=signers)
        protocol = "signer-independent (LOSO)"
        per_fold = {}
        for g in uniq:
            m = signers == g
            per_fold[g] = round(float(accuracy_score(y[m], pred[m])), 3)
    else:
        from sklearn.model_selection import StratifiedKFold

        pred = cross_val_predict(fit(X, y), X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0))
        protocol = "signer-dependent (UPPER BOUND, bukan generalisasi)"
        per_fold = {}

    labels = sorted(set(y))
    cm = confusion_matrix(y, pred, labels=labels)
    return {
        "protocol": protocol,
        "accuracy": round(float(accuracy_score(y, pred)), 3),
        "chance": round(1 / len(labels), 3),
        "n_samples": int(len(y)),
        "n_classes": len(labels),
        "n_signers": len(uniq),
        "per_fold": per_fold,
        "confusion": {"labels": labels, "matrix": cm.tolist()},
        "per_class": {
            lab: round(float(cm[i, i] / max(cm[i].sum(), 1)), 3) for i, lab in enumerate(labels)
        },
    }


def train(dest: Path) -> dict:
    X, y, signers, meta = load_samples(dest)
    metrics = evaluate(X, y, signers)
    metrics["class_counts"] = dict(Counter(y.tolist()))
    metrics["eligible_for_training"] = int(sum(m["validation"]["eligible_for_training"] for m in meta))
    metrics["verification"] = dict(Counter(m["validation"]["verification_status"] for m in meta))

    clf = fit(X, y)
    out = dest / "models"
    out.mkdir(parents=True, exist_ok=True)
    import pickle

    (out / "baseline.pkl").write_bytes(pickle.dumps({"model": clf, "pooling": "mean+std", "dims": int(X.shape[1])}))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Latih baseline GESTUS")
    ap.add_argument("--dest", default=str(ROOT / "GESTUS_DATASET"))
    a = ap.parse_args()
    m = train(Path(a.dest))
    print(json.dumps({k: v for k, v in m.items() if k != "confusion"}, indent=2, ensure_ascii=False))
    print("\nconfusion:")
    print("        " + " ".join(f"{l[:6]:>6}" for l in m["confusion"]["labels"]))
    for lab, row in zip(m["confusion"]["labels"], m["confusion"]["matrix"]):
        print(f"{lab[:7]:>7} " + " ".join(f"{v:>6}" for v in row))
