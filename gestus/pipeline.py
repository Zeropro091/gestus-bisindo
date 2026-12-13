"""Satu perintah: video -> landmark -> fitur -> draf anotasi -> validasi.

Draf anotasi SELALU `eligible_for_training: false`. Yang diisi otomatis hanya
hal yang bisa diukur mesin (n_frames, fps, durasi stroke, kehadiran tangan).
Handshape, lokasi, arah tetap null sampai anotator manusia mengisinya --
mengisinya otomatis berarti mengarang isyarat.

Contoh:
  python -m gestus.pipeline video.mp4 --gloss HALO --signer S01 --video-id GESTUS_S01_HALO_r01
"""

from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

from gestus.features import frame_features, impute, resample
from gestus.landmarker import extract_video, quality_report
from gestus.validate import load_schema, load_vocab, validate

ROOT = Path(__file__).resolve().parent.parent
WIB = timezone(timedelta(hours=8))
MIN_DOMINANT_RATE = 0.9


def draft_annotation(
    *, gloss: str, signer_id: str, video_id: str, n_frames: int, fps: float,
    dominant: str, quality: dict, annotator: str = "AUTO_DRAFT",
) -> dict:
    vocab = load_vocab()
    if gloss not in vocab:
        raise SystemExit(f"gloss {gloss} tidak ada di vocab/vocabulary.json")
    e = vocab[gloss]
    dynamic = e.get("trajectory") not in (None, "STATIONARY", "CONTACT_RELEASE")
    pad = max(3, int(round(n_frames * 0.1)))
    stroke = (pad, n_frames - pad - 1) if dynamic else None

    phases = [{"phase": "rest_start", "start_frame": 0, "end_frame": max(0, pad - 1)}]
    if stroke:
        phases.append({"phase": "stroke", "start_frame": stroke[0], "end_frame": stroke[1]})
    phases.append({"phase": "rest_end", "start_frame": max(0, n_frames - pad), "end_frame": n_frames - 1})

    status = "NEEDS_VALIDATION" if e["status"] == "NEEDS VALIDATION" else e["status"]
    return {
        "schema_version": "1.0",
        "dataset": "GESTUS_V1",
        "language": "BISINDO",
        "region": "Denpasar",
        "gloss": gloss,
        "signer_id": signer_id,
        "video_id": video_id,
        "fps": fps,
        "n_frames": n_frames,
        "context": "isolated",
        "register": "peer",
        "variant": None,
        "hand_configuration": {
            "hand_count": e["hands"],
            "dominant_hand": dominant,
            "handshape": None,          # diisi anotator manusia
            "handshape_non_dominant": None,
            "finger_configuration": None,
            "thumb_position": None,
            "palm_orientation": None,
            "wrist_orientation": None,
            "finger_state": None,
        },
        "spatial_position": {
            "initial_location": None,
            "final_location": None,
            "body_relation": None,
            "lateral_offset_norm": None,
            "depth_relative": None,
        },
        "movement": {
            "direction": None,
            "trajectory": None,
            "wrist_rotation": None,
            "finger_movement": None,
            "repetitions": None,
            "duration_ms": int(round((stroke[1] - stroke[0]) / fps * 1000)) if stroke else None,
            "amplitude_norm": None,
            "two_handed": e["hands"] == 2,
            "hand_coordination": None,
        },
        "non_manual_features": {
            "facial_expression": None,
            "head_movement": None,
            "mouth_movement": None,
            "body_posture": None,
            "meaning_changing": None,
        },
        "temporal": {
            "movement_type": "dynamic" if dynamic else "static",
            "contact_frame": None,
            "phases": phases,
        },
        "validation": {
            "community_verified": False,
            "verification_status": status,
            "eligible_for_training": False,
            "reviewer": None,
            "review_date": None,
            "source": e.get("source"),
            "confidence": e.get("confidence"),
            "notes": f"auto-draft; detection {quality}",
        },
        "annotator_id": annotator,
        "annotated_at": datetime.now(WIB).isoformat(timespec="seconds"),
    }


def run(video: Path, gloss: str, signer: str, video_id: str, dest: Path,
        model: str | None = None) -> dict:
    d = extract_video(video, **({"model": model} if model else {}))
    q = quality_report(d)
    dominant = "right" if q["right_rate"] >= q["left_rate"] else "left"

    x = frame_features(d)
    x30 = resample(x, 30)
    xf, mask = impute(x30, max_gap=5)

    (dest / "landmarks" / gloss).mkdir(parents=True, exist_ok=True)
    (dest / "annotations").mkdir(parents=True, exist_ok=True)
    npz = dest / "landmarks" / gloss / f"{video_id}.npz"
    np.savez_compressed(npz, features=xf, mask=mask, fps=d["fps"],
                        present=d["present"], quality=np.array(json.dumps(q)))

    ann = draft_annotation(gloss=gloss, signer_id=signer, video_id=video_id,
                           n_frames=q["n_frames"], fps=q["fps"], dominant=dominant, quality=q)
    ap = dest / "annotations" / f"{video_id}.json"
    ap.write_text(json.dumps(ann, indent=2, ensure_ascii=False), encoding="utf-8")

    res = validate(ann, load_schema(), load_vocab())
    return {
        "video_id": video_id,
        "quality": q,
        "dominant_hand": dominant,
        "dominant_rate": q[f"{dominant}_rate"],
        "gate_g1_pass": q[f"{dominant}_rate"] >= MIN_DOMINANT_RATE,
        "features": list(xf.shape),
        "mask_rate": round(float(mask.mean()), 3),
        "landmark_file": str(npz),
        "annotation_file": str(ap),
        "validate_errors": res["errors"],
        "validate_warnings": len(res["warnings"]),
        "eligible_for_training": ann["validation"]["eligible_for_training"],
    }


def run_all(dest: Path, model: str | None = None) -> list[dict]:
    """Proses semua video di videos/<GLOSS>/<video_id>.mp4 yang belum punya anotasi.

    Nama file menentukan gloss/signer/video_id -- itu sebabnya record.py
    menamai GESTUS_<signer>_<gloss>_r<NN>.mp4.
    """
    out = []
    for vid in sorted((dest / "videos").glob("*/*.mp4")):
        gloss, stem = vid.parent.name, vid.stem
        parts = stem.split("_")
        if len(parts) < 4 or parts[0] != "GESTUS":
            print(f"SKIP {vid.name}: nama tidak sesuai pola GESTUS_<signer>_<gloss>_r<NN>")
            continue
        if (dest / "annotations" / f"{stem}.json").exists():
            continue
        out.append(run(vid, gloss, parts[1], stem, dest, model))
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Video -> landmark -> fitur -> draf anotasi")
    ap.add_argument("video", nargs="?", help="satu file video")
    ap.add_argument("--all", action="store_true", help="proses semua video di <dest>/videos")
    ap.add_argument("--gloss", default=None)
    ap.add_argument("--signer", default=None)
    ap.add_argument("--video-id", default=None)
    ap.add_argument("--dest", default=str(ROOT / "GESTUS_DATASET"))
    ap.add_argument("--model", default=None)
    a = ap.parse_args()

    if a.all:
        res = run_all(Path(a.dest), a.model)
        print(json.dumps({"processed": len(res),
                          "failed_g1": [r["video_id"] for r in res if not r["gate_g1_pass"]],
                          "with_errors": [r["video_id"] for r in res if r["validate_errors"]]},
                         indent=2, ensure_ascii=False))
    else:
        if not (a.video and a.gloss and a.signer and a.video_id):
            ap.error("butuh <video> --gloss --signer --video-id, atau --all")
        print(json.dumps(run(Path(a.video), a.gloss, a.signer, a.video_id,
                             Path(a.dest), a.model), indent=2, ensure_ascii=False))
