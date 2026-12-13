"""Split dataset: LOSO (utama) + signer-dependent (upper bound)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def load(ann_dir: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ann_dir.glob("*.json"))]


def _by_signer(anns: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for a in anns:
        out[a["signer_id"]].append(a["video_id"])
    return dict(out)


def loso(anns: list[dict]) -> dict[str, dict]:
    """Satu fold per penutur: penutur itu jadi test, sisanya train."""
    by = _by_signer(anns)
    folds = {}
    for held in sorted(by):
        folds[f"loso_{held}"] = {
            "protocol": "signer-independent",
            "test_signer": held,
            "train": sorted(v for s, ids in by.items() if s != held for v in ids),
            "val": [],
            "test": sorted(by[held]),
        }
    return folds


def signer_dependent(anns: list[dict], ratios=(0.7, 0.15, 0.15)) -> dict:
    """Split per penutur per gloss, deterministik. Hanya untuk upper bound."""
    buckets: dict[tuple[str, str], list[str]] = defaultdict(list)
    for a in anns:
        buckets[(a["signer_id"], a["gloss"])].append(a["video_id"])
    train, val, test = [], [], []
    for key in sorted(buckets):
        ids = sorted(buckets[key])
        n = len(ids)
        n_tr = max(1, round(n * ratios[0]))
        n_va = max(0, round(n * ratios[1]))
        train += ids[:n_tr]
        val += ids[n_tr:n_tr + n_va]
        test += ids[n_tr + n_va:]
    return {"protocol": "signer-dependent", "train": train, "val": val, "test": test}


def check_leak(fold: dict) -> list[str]:
    """Pastikan tidak ada video_id di dua split sekaligus, dan tidak ada
    penutur uji yang bocor ke train."""
    errs = []
    tr, va, te = set(fold["train"]), set(fold.get("val") or []), set(fold["test"])
    for a, b, name in [(tr, te, "train/test"), (tr, va, "train/val"), (va, te, "val/test")]:
        if a & b:
            errs.append(f"overlap {name}: {sorted(a & b)[:3]}")
    held = fold.get("test_signer")
    if held and any(held in v for v in tr):
        errs.append(f"penutur {held} bocor ke train")
    return errs


def build_all(ann_dir: Path, out_dir: Path) -> list[Path]:
    anns = load(ann_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fold in {**loso(anns), "signer_dependent_70_15_15": signer_dependent(anns)}.items():
        errs = check_leak(fold)
        if errs:
            raise SystemExit(f"{name}: " + "; ".join(errs))
        p = out_dir / f"{name}.json"
        p.write_text(json.dumps(fold, indent=2), encoding="utf-8")
        written.append(p)
    return written


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="GESTUS_DATASET/annotations")
    ap.add_argument("--out", default="GESTUS_DATASET/splits")
    a = ap.parse_args()
    for p in build_all(Path(a.annotations), Path(a.out)):
        print(p)
