"""Generator dataset skala penuh untuk menguji training massal.

BUKAN BISINDO. 15 kelas x 5 penutur x 6 take = 450 klip, supaya jalur latih
diuji pada ukuran yang sama dengan target pilot (spec §7).

  python tests/make_big_synthetic.py GESTUS_DATASET/_big_check
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gestus.pipeline import draft_annotation  # noqa: E402

DEST = Path(sys.argv[1] if len(sys.argv) > 1 else "GESTUS_DATASET/_big_check")
GLOSSES = ["HALO", "TERIMA_KASIH", "MAAF", "TOLONG", "YA", "TIDAK", "SAYA", "KAMU",
           "NAMA", "TEMAN", "MAKAN", "MINUM", "AIR", "BELAJAR", "SEKOLAH"]
SIGNERS = [f"S{i:02d}" for i in range(1, int(next(
    (a.split("=")[1] for a in sys.argv if a.startswith("--signers=")), 5)) + 1)]
N_TAKE = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--takes=")), 6))
T = 30
rng = np.random.default_rng(11)

# tiap kelas punya sidik jari sendiri di fitur: lokasi (jarak wajah), bentuk
# tangan (sudut), dan dinamika (tempo). Dibuat saling tumpang tindih sebagian.
CLASS = {g: dict(loc=rng.normal(0, 1.0, 3), joint=rng.normal(0, 1.2, 15),
                 tempo=rng.normal(0, 0.8, 12)) for g in GLOSSES}
# bias penutur: lebih besar dari jarak antar-kelas (kasus tersulit, realistis)
BIAS = {s: dict(loc=rng.normal(0, 1.1, 3), joint=rng.normal(0, 1.3, 15),
                tempo=rng.normal(0, 0.9, 12), scale=rng.uniform(0.8, 1.3))
        for s in SIGNERS}


def clip(gloss: str, signer: str) -> np.ndarray:
    c, b = CLASS[gloss], BIAS[signer]
    f = rng.normal(0, 0.45, (T, 81)).astype(np.float32)
    f[:, 0:15] += 45 + 12 * c["joint"] + 10 * b["joint"]        # sudut jari
    f[:, 27:30] += 2.5 + 0.7 * c["loc"] + 0.7 * b["loc"]        # jarak ke wajah
    f[:, 67:79] *= b["scale"]
    f[:, 67:79] += c["tempo"]
    # beberapa klip kehilangan tangan kiri sepanjang rekaman (nyata di lapangan)
    if rng.random() < 0.15:
        f[:, 32:64] = np.nan
    return f


count = 0
for s in SIGNERS:
    for g in GLOSSES:
        d = DEST / "landmarks" / g
        d.mkdir(parents=True, exist_ok=True)
        (DEST / "annotations").mkdir(parents=True, exist_ok=True)
        for r in range(1, N_TAKE + 1):
            vid = f"GESTUS_{s}_{g}_r{r:02d}"
            np.savez_compressed(d / f"{vid}.npz", features=clip(g, s),
                                mask=np.ones((T, 81), np.float32),
                                fps=np.float32(30.0),
                                present=np.ones((T, 4), bool), quality=np.array("{}"))
            ann = draft_annotation(gloss=g, signer_id=s, video_id=vid,
                                   n_frames=T, fps=30.0, dominant="right",
                                   quality={"n_frames": T, "fps": 30.0})
            (DEST / "annotations" / f"{vid}.json").write_text(
                json.dumps(ann, indent=2), encoding="utf-8")
            count += 1

print(json.dumps({"dest": str(DEST), "clips": count,
                  "classes": len(GLOSSES), "signers": len(SIGNERS)}))
