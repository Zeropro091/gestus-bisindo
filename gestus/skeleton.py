"""Bangun kerangka GESTUS_DATASET/ sesuai spec §8. Idempoten."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GLOSSES = [
    "HALO", "TERIMA_KASIH", "MAAF", "TOLONG", "YA", "TIDAK", "SAYA", "KAMU",
    "NAMA", "TEMAN", "MAKAN", "MINUM", "AIR", "BELAJAR", "SEKOLAH",
]
SIGNERS = """signer_id,handedness,deaf_status,home_city,signing_since,notes
S01,right,deaf,Denpasar,childhood,
S02,right,deaf,Denpasar,childhood,
S03,left,deaf,Badung,childhood,kidal; mirror x=true
S04,right,coda,Denpasar,childhood,
S05,right,deaf,Singaraja,adolescence,varian Bali utara - catat perbedaan
"""
SESSIONS = """session_id,signer_id,date,camera,lens,resolution,fps,lux,background,notes
"""

CARD = """# GESTUS Dataset Card (v1.0)

Status: **kerangka**. Belum ada video. Jangan diklaim sebagai dataset.

| Field | Nilai |
|---|---|
| Kelas | 15 (3 masih NEEDS VALIDATION: AIR, BELAJAR, TEMAN) |
| Target | 5 penutur x 6 repetisi x 15 kata = 450 video |
| Split utama | leave-one-signer-out (5 fold) |
| Split sekunder | signer-dependent 70/15/15 (upper bound saja) |

## Yang wajib diisi sebelum training
1. Gate G2: validasi 2 penutur Tuli Denpasar (lihat spec §12).
2. Gate G1: kualitas teknis per take.
3. `eligible_for_training=true` di setiap anotasi.

## Batasan
- Word-level isolated, bukan kalimat.
- Varian Banten (WL-BISINDO) BUKAN varian Denpasar.
- Tidak ada klaim akurasi sebelum evaluasi LOSO.
"""


def build(dest: Path) -> dict:
    created = []
    for sub in ("videos", "landmarks"):
        for g in GLOSSES:
            d = dest / sub / g
            d.mkdir(parents=True, exist_ok=True)
            created.append(str(d))
    for sub in ("annotations", "metadata", "splits", "documentation"):
        (dest / sub).mkdir(parents=True, exist_ok=True)

    files = {
        dest / "metadata" / "signers.csv": SIGNERS,
        dest / "metadata" / "sessions.csv": SESSIONS,
        dest / "documentation" / "DATASET_CARD.md": CARD,
    }
    for p, content in files.items():
        if not p.exists():
            p.write_text(content, encoding="utf-8")

    vocab = json.loads((ROOT / "vocab" / "vocabulary.json").read_text(encoding="utf-8"))
    vcsv = dest / "metadata" / "vocabulary.csv"
    if not vcsv.exists():
        with vcsv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["gloss", "status", "hands", "handshape", "location", "direction", "confidence"])
            for e in vocab["entries"]:
                w.writerow([e["gloss"], e["status"], e["hands"], e["handshape"],
                            e["location"], e["direction"], e["confidence"]])
    return {"dirs": len(created), "root": str(dest)}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(ROOT / "GESTUS_DATASET"))
    a = ap.parse_args()
    print(json.dumps(build(Path(a.dest)), indent=2))
