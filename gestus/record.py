"""Perekam take terpandu dari webcam. Simpan MP4 ke videos/<GLOSS>/.

  python -m gestus.record --gloss HALO --signer S01 --takes 6

Kontrol: SPASI = mulai take, R = ulangi take terakhir, ESC = selesai.
Setiap take 3 detik setelah hitungan 3-2-1, dengan jeda 1 detik di antara take.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
W, H = 1280, 720
FPS = 30
SECONDS = 3.0


def _put(img, text, y, scale=0.8, color=(255, 255, 255)):
    cv2.putText(img, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def open_cam(index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    return cap


def next_index(dest: Path, gloss: str, signer: str) -> int:
    d = dest / "videos" / gloss
    d.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in d.glob(f"GESTUS_{signer}_{gloss}_r*.mp4"):
        try:
            n = max(n, int(f.stem.rsplit("_r", 1)[1]))
        except ValueError:
            pass
    return n + 1


def record(dest: Path, gloss: str, signer: str, takes: int, cam: int = 0) -> list[Path]:
    cap = open_cam(cam)
    if not cap.isOpened():
        raise SystemExit("webcam tidak bisa dibuka")
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    saved: list[Path] = []
    idx = next_index(dest, gloss, signer)
    state = "idle"
    frames: list = []
    t0 = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror: nyaman untuk penutur
        now = cv2.getTickCount() / cv2.getTickFrequency()

        if state == "idle":
            _put(frame, f"{gloss}  |  signer {signer}", 44)
            _put(frame, f"take berikutnya: r{idx:02d}   ({len(saved)}/{takes} selesai)", 92, 0.65)
            _put(frame, "SPASI mulai   ESC keluar", H - 30, 0.65, (0, 255, 0))
        elif state == "countdown":
            left = 3 - int(now - t0)
            _put(frame, str(max(left, 1)), H // 2, 4.0, (0, 220, 255))
            _put(frame, "bersiap", 92, 0.7)
            if now - t0 >= 3:
                state, t0, frames = "recording", now, []
        elif state == "recording":
            frames.append(frame.copy())
            left = SECONDS - (now - t0)
            _put(frame, f"REKAM  {left:.1f}s", 44, 0.9, (0, 0, 255))
            if now - t0 >= SECONDS:
                vid = dest / "videos" / gloss / f"GESTUS_{signer}_{gloss}_r{idx:02d}.mp4"
                writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (fw, fh))
                for f in frames:
                    writer.write(f)
                writer.release()
                saved.append(vid)
                _log_session(dest, vid, signer, fw, fh)
                idx += 1
                state = "idle"
                if len(saved) >= takes:
                    break

        cv2.imshow("GESTUS recorder", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            break
        if k == 32 and state == "idle":
            state, t0 = "countdown", cv2.getTickCount() / cv2.getTickFrequency()

    cap.release()
    cv2.destroyAllWindows()
    return saved


def _log_session(dest: Path, vid: Path, signer: str, w: int, h: int) -> None:
    p = dest / "metadata" / "sessions.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["session_id", "signer_id", "date", "camera", "lens", "resolution", "fps", "lux", "background", "notes"])
        wr.writerow([
            datetime.now().strftime("%Y%m%d_%H%M%S"), signer,
            datetime.now().strftime("%Y-%m-%d"), "webcam", "builtin",
            f"{w}x{h}", FPS, "", "", vid.name,
        ])


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Rekam take BISINDO dari webcam")
    ap.add_argument("--gloss", required=True)
    ap.add_argument("--signer", required=True)
    ap.add_argument("--takes", type=int, default=6)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--dest", default=str(ROOT / "GESTUS_DATASET"))
    a = ap.parse_args()
    out = record(Path(a.dest), a.gloss, a.signer, a.takes, a.cam)
    print(json.dumps({"saved": [str(p) for p in out]}, indent=2))
