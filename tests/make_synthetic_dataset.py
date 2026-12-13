"""Bangun dataset sintetis untuk menguji gestus.train + gestus.live.

BUKAN data BISINDO. Dua kelas buatan dengan sinyal berbeda + noise + offset
per penutur, supaya LOSO menghasilkan angka yang jujur (bukan 100% trivial).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gestus.pipeline import draft_annotation  # noqa: E402
from gestus.validate import load_schema, load_vocab  # noqa: E402

DEST = Path(sys.argv[1] if len(sys.argv) > 1 else "GESTUS_DATASET/_train_check")
rng = np.random.default_rng(0)
CLASSES = {"HALO": 1.0, "TIDAK": -1.0}
SIGNERS = {"S01": 0.0, "S02": 0.6, "S03": -0.5}

for s, off in SIGNERS.items():
    for gloss, sign in CLASSES.items():
        for r in range(1, 7):
            vid = f"GESTUS_{s}_{gloss}_r{r:02d}"
            f = rng.normal(0, 0.35, (30, 81)).astype(np.float32)
            f[:, :15] += sign * 1.2 + off          # sinyal kelas + bias penutur
            f[:, 47] += sign * 0.8                 # jarak antar-tangan
            npz = DEST / "landmarks" / gloss / f"{vid}.npz"
            npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(npz, features=f, mask=np.ones_like(f),
                                fps=np.float32(30.0),
                                present=np.ones((30, 4), bool), quality=np.array("{}"))

            ann = draft_annotation(gloss=gloss, signer_id=s, video_id=vid,
                                   n_frames=30, fps=30.0, dominant="right",
                                   quality={"n_frames": 30, "fps": 30.0})
            assert not __import__("gestus.validate", fromlist=["x"]).validate(
                ann, load_schema(), load_vocab())["errors"]
            (DEST / "annotations").mkdir(parents=True, exist_ok=True)
            (DEST / "annotations" / f"{vid}.json").write_text(
                json.dumps(ann, indent=2), encoding="utf-8")

print(json.dumps({"dest": str(DEST), "samples": len(SIGNERS) * len(CLASSES) * 6}))
