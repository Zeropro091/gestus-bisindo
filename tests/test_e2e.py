"""Smoke test end-to-end: landmark sintetis -> fitur -> anotasi -> validasi -> split.

Bukan data BISINDO. Tujuannya membuktikan pipeline-nya jalan dan gate-nya
benar-benar menolak, sebelum ada satu video pun direkam.

Jalankan: python -m tests.test_e2e  (atau python tests/test_e2e.py)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gestus.features import frame_features, resample  # noqa: E402
from gestus.splits import check_leak, loso  # noqa: E402
from gestus.validate import load_schema, load_vocab, validate  # noqa: E402

T = 60


def synthetic_frame() -> dict:
    pose = np.full((33, 3), np.nan, dtype=np.float32)
    pose[:, :2] = 0.5
    pose[11] = [0.40, 0.60, 0.0]   # bahu kiri
    pose[12] = [0.60, 0.60, 0.0]   # bahu kanan
    pose[13], pose[14] = [0.36, 0.72, 0], [0.64, 0.72, 0]
    pose[15], pose[16] = [0.34, 0.82, 0], [0.66, 0.50, 0]  # pergelangan kanan terangkat

    face = np.full((478, 3), np.nan, dtype=np.float32)
    face[:] = [0.5, 0.35, 0.0]
    face[10] = [0.5, 0.25, 0.0]    # dahi
    face[152] = [0.5, 0.45, 0.0]   # dagu
    face[1] = [0.5, 0.35, 0.0]

    hand = np.full((21, 3), np.nan, dtype=np.float32)
    hand[0] = [0.66, 0.50, 0.0]
    hand[9] = [0.66, 0.42, 0.0]    # middle MCP -> palm size 0.08
    for fi, base in enumerate([5, 9, 13, 17]):
        for j in range(4):
            hand[base + j] = [0.64 + 0.012 * fi, 0.42 - 0.02 * j, 0.0]
    hand[1:5] = [[0.68, 0.48, 0], [0.70, 0.46, 0], [0.71, 0.45, 0], [0.72, 0.44, 0]]
    return {"pose": pose, "face": face, "left": np.full((21, 3), np.nan, np.float32), "right": hand}


def synth_video(n: int = T) -> dict:
    base = synthetic_frame()
    out = {k: np.stack([v] * n) for k, v in base.items()}
    # gerakkan pergelangan kanan sedikit supaya velocity/accel tidak nol semua
    out["right"][:, 0, 1] += np.linspace(0, 0.05, n)
    out["present"] = np.tile(np.array([True, True, False, True]), (n, 1))
    out["fps"] = np.float32(30.0)
    return out


def annotation(**over) -> dict:
    ann = {
        "schema_version": "1.0", "dataset": "GESTUS_V1", "language": "BISINDO",
        "region": "Denpasar", "gloss": "HALO", "signer_id": "S01",
        "video_id": "GESTUS_S01_HALO_r01", "fps": 30, "n_frames": T,
        "context": "isolated", "register": "peer", "variant": "wave_beside_head",
        "hand_configuration": {
            "hand_count": 1, "dominant_hand": "right", "handshape": "OPEN_5",
            "handshape_non_dominant": "NONE", "finger_configuration": "empat jari ekstensi",
            "thumb_position": "EXTENDED", "palm_orientation": "TOWARD_CAMERA",
            "wrist_orientation": "NEUTRAL", "finger_state": "SPREAD",
        },
        "spatial_position": {
            "initial_location": "Z7_SHOULDER", "final_location": "Z7_SHOULDER",
            "body_relation": "NEAR", "lateral_offset_norm": 0.7, "depth_relative": "AT_BODY_PLANE",
        },
        "movement": {
            "direction": "COMPOUND", "trajectory": "OSCILLATION", "wrist_rotation": "±12°",
            "finger_movement": "tidak ada", "repetitions": 2, "duration_ms": 1200,
            "amplitude_norm": 0.18, "two_handed": False, "hand_coordination": "SINGLE",
        },
        "non_manual_features": {
            "facial_expression": ["SMILE"], "head_movement": "NONE",
            "mouth_movement": None, "body_posture": "UPRIGHT", "meaning_changing": False,
        },
        "temporal": {
            "movement_type": "dynamic", "contact_frame": None,
            "phases": [
                {"phase": "rest_start", "start_frame": 0, "end_frame": 8},
                {"phase": "stroke", "start_frame": 9, "end_frame": 45},
                {"phase": "rest_end", "start_frame": 46, "end_frame": T - 1},
            ],
        },
        "validation": {
            "community_verified": False, "verification_status": "VERIFIED-DICT",
            "eligible_for_training": False, "reviewer": None, "review_date": None,
            "source": "DisabilitasKu", "confidence": 0.6, "notes": None,
        },
        "annotator_id": "TEST", "annotated_at": "2026-12-13T00:00:00+08:00",
    }
    for k, v in over.items():
        ann[k] = v
    return ann


def main() -> int:
    schema, vocab = load_schema(), load_vocab()
    fails = []

    def check(name, cond, detail=""):
        print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail and not cond else ""))
        if not cond:
            fails.append(name)

    # 1. fitur
    x = frame_features(synth_video())
    check("fitur shape (T,81)", x.shape == (60, 81), str(x.shape))
    check("fitur tidak seluruhnya NaN", np.isfinite(x).any(), "semua NaN")
    check("tidak ada NaN di kolom sudut jari (tangan hadir)",
          np.isfinite(x[:, 0:15]).all(), "sudut jari NaN")
    check("tangan kiri tetap NaN saat tidak hadir", np.isnan(x[:, 32:47]).all())

    r = resample(x, 30)
    check("resample ke 30 frame", r.shape == (30, 81), str(r.shape))

    # 2. anotasi valid
    res = validate(annotation(), schema, vocab)
    check("anotasi baik lolos", not res["errors"], str(res["errors"]))

    # 3. gate menolak yang salah
    duration_bad = annotation()
    duration_bad["movement"]["duration_ms"] = 5000
    check("durasi tidak cocok ditolak", bool(validate(duration_bad, schema, vocab)["errors"]))

    eligible_bad = annotation()
    eligible_bad["validation"]["eligible_for_training"] = True
    check("eligible tanpa verifikasi ditolak", bool(validate(eligible_bad, schema, vocab)["errors"]))

    core_null = annotation()
    core_null["hand_configuration"]["handshape"] = None
    core_null["validation"]["eligible_for_training"] = True
    core_null["validation"]["community_verified"] = True
    core_null["validation"]["reviewer"] = "R1"
    check("field inti null + eligible ditolak", bool(validate(core_null, schema, vocab)["errors"]))

    # 4. split
    anns = []
    for s in ("S01", "S02"):
        for g, hs in (("HALO", "OPEN_5"), ("MAAF", "FIST_A")):
            for rep in range(3):
                a = annotation()
                a["signer_id"], a["gloss"] = s, g
                a["video_id"] = f"GESTUS_{s}_{g}_r{rep:02d}"
                a["hand_configuration"]["handshape"] = hs
                anns.append(a)
    for name, fold in loso(anns).items():
        check(f"loso {name} tanpa kebocoran", not check_leak(fold), str(check_leak(fold)))

    # 5. draf anotasi untuk SEMUA kelas harus lolos schema
    from gestus.pipeline import draft_annotation

    vocab_all = json.loads((Path(__file__).resolve().parent.parent / "vocab" / "vocabulary.json").read_text(encoding="utf-8"))
    for e in vocab_all["entries"]:
        a = draft_annotation(
            gloss=e["gloss"], signer_id="S01", video_id=f"GESTUS_S01_{e['gloss']}_r01",
            n_frames=90, fps=30.0, dominant="right",
            quality={"n_frames": 90, "fps": 30.0},
        )
        r = validate(a, schema, vocab)
        check(f"draf {e['gloss']} valid", not r["errors"], str(r["errors"])[:200])
        check(f"draf {e['gloss']} tidak eligible", a["validation"]["eligible_for_training"] is False)

    print(f"\n{len(fails)} gagal" if fails else "\nSEMUA PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
