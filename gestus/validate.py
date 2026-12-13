"""Validasi anotasi: schema + konsistensi semantik + gate kelayakan training."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "schema" / "annotation-v1.0.json"
VOCAB = ROOT / "vocab" / "vocabulary.json"

CORE_FIELDS = [
    ("hand_configuration", "handshape"),
    ("hand_configuration", "palm_orientation"),
    ("spatial_position", "initial_location"),
    ("movement", "direction"),
    ("movement", "trajectory"),
]


def load_schema() -> dict:
    return json.loads(SCHEMA.read_text(encoding="utf-8"))


def load_vocab() -> dict:
    v = json.loads(VOCAB.read_text(encoding="utf-8"))
    return {e["gloss"]: e for e in v["entries"]}


def _get(d: dict, path: tuple[str, str]):
    return (d.get(path[0]) or {}).get(path[1])


def validate(ann: dict, schema: dict | None = None, vocab: dict | None = None) -> dict:
    """Kembalikan {"errors": [...], "warnings": [...]}; list kosong = valid."""
    schema = schema or load_schema()
    vocab = vocab or load_vocab()
    errors: list[str] = []
    warnings: list[str] = []

    try:
        jsonschema.validate(ann, schema)
    except jsonschema.ValidationError as e:
        errors.append(f"schema: {e.message} (path: {'/'.join(map(str, e.path))})")
        return {"errors": errors, "warnings": warnings}

    # --- konsistensi semantik (§9.6) ---
    n = ann["n_frames"]
    phases = ann["temporal"]["phases"]
    stroke = next((p for p in phases if p["phase"] == "stroke"), None)
    if stroke is None and ann["temporal"]["movement_type"] == "dynamic":
        errors.append("temporal: isyarat dinamis tanpa fase stroke")
    for p in phases:
        if not (0 <= p["start_frame"] <= p["end_frame"] < n):
            errors.append(f"temporal: fase {p['phase']} di luar 0..{n - 1}")

    if stroke and ann["movement"]["duration_ms"] is not None:
        expect = (stroke["end_frame"] - stroke["start_frame"]) / ann["fps"] * 1000
        if abs(expect - ann["movement"]["duration_ms"]) > 150:
            errors.append(
                f"temporal: duration_ms {ann['movement']['duration_ms']} != "
                f"{expect:.0f} dari batas stroke"
            )
    cf = ann["temporal"].get("contact_frame")
    if cf is not None and stroke and not (stroke["start_frame"] <= cf <= stroke["end_frame"]):
        errors.append("temporal: contact_frame di luar fase stroke")

    # --- silang dengan registry kosakata ---
    entry = vocab.get(ann["gloss"])
    if entry is None:
        errors.append(f"vocab: gloss {ann['gloss']} tidak ada di registry")
    else:
        if entry["status"] == "NEEDS VALIDATION" and ann["validation"]["verification_status"] != "NEEDS_VALIDATION":
            errors.append("vocab: status kelas masih NEEDS VALIDATION, anotasi mengklaim lebih")
        exp = entry.get("handshape")
        got = ann["hand_configuration"]["handshape"]
        if exp and got and exp != got and not ann.get("variant"):
            warnings.append(f"vocab: handshape {got} != expected {exp} untuk {ann['gloss']} (tanpa variant)")

    # --- gate G4 ---
    missing = [f"{a}.{b}" for a, b in CORE_FIELDS if _get(ann, (a, b)) is None]
    if ann["validation"]["eligible_for_training"]:
        if not ann["validation"]["community_verified"]:
            errors.append("gate: eligible_for_training=true tapi community_verified=false")
        if missing:
            errors.append(f"gate: eligible_for_training=true tapi field inti null: {missing}")
        if not ann["validation"]["reviewer"]:
            errors.append("gate: eligible_for_training=true tapi reviewer kosong")
    elif missing:
        warnings.append(f"info: field inti null (wajar selama belum validasi): {missing}")

    return {"errors": errors, "warnings": warnings}


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    schema, vocab = load_schema(), load_vocab()

    bad = 0
    for p in a.paths:
        for f in sorted(Path().glob(p)) if any(c in p for c in "*?") else [Path(p)]:
            res = validate(json.loads(f.read_text(encoding="utf-8")), schema, vocab)
            status = "OK" if not res["errors"] else "FAIL"
            bad += bool(res["errors"])
            print(f"{status} {f.name}")
            for e in res["errors"]:
                print("   E:", e)
            for w in res["warnings"]:
                print("   W:", w)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
