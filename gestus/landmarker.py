"""Ekstraksi landmark MediaPipe Holistic (Tasks API): video -> .npz.

MediaPipe 1.4 menghapus `mp.solutions`; hanya Tasks API yang tersedia, dan
Tasks API butuh file model .task. Unduh sekali:

  curl -L -o models/holistic_landmarker.task https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task

Format .npz (satu file per video):
  pose        (T,33,3)  float32  normalized image coords
  pose_world  (T,33,3)  float32  meter, origin pinggul
  face        (T,478,3) float32
  left        (T,21,3)  float32
  right       (T,21,3)  float32
  present     (T,4)     bool     [pose, face, left, right]
  fps         ()        float32

Landmark yang tidak terdeteksi diisi NaN, bukan nol. Mask `present` yang
menentukan; NaN berarti "tidak ada", 0 berarti "titik di origin" -- beda.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

N_FACE = 478  # 468 mesh + 10 iris (Tasks API selalu menyertakan iris)
MODEL = Path(__file__).resolve().parent.parent / "models" / "holistic_landmarker.task"


def _blank(n: int) -> np.ndarray:
    return np.full((n, 3), np.nan, dtype=np.float32)


def _to_arr(lms, n: int) -> np.ndarray:
    if not lms:
        return _blank(n)
    return np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)


def extract_video(path: str | Path, *, model: str | Path = MODEL) -> dict:
    """Jalankan Holistic pada video, kembalikan dict siap np.savez."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model = Path(model)
    if not model.exists():
        raise FileNotFoundError(f"model tidak ada: {model} (lihat docstring modul)")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"tidak bisa membuka {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: list[dict] = []

    opts = vision.HolisticLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_face_landmarks_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )

    with vision.HolisticLandmarker.create_from_options(opts) as hz:
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = hz.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps)
            )
            frames.append(
                {
                    "pose": _to_arr(res.pose_landmarks, 33),
                    "pose_world": _to_arr(res.pose_world_landmarks, 33),
                    "face": _to_arr(res.face_landmarks, N_FACE),
                    "left": _to_arr(res.left_hand_landmarks, 21),
                    "right": _to_arr(res.right_hand_landmarks, 21),
                    "present": np.array(
                        [
                            bool(res.pose_landmarks),
                            bool(res.face_landmarks),
                            bool(res.left_hand_landmarks),
                            bool(res.right_hand_landmarks),
                        ]
                    ),
                }
            )
            i += 1
    cap.release()

    if not frames:
        raise RuntimeError(f"tidak ada frame terbaca dari {path}")

    out = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    out["fps"] = np.float32(fps)
    return out


def quality_report(d: dict) -> dict:
    """Ringkasan deteksi; dipakai gate G1."""
    present = d["present"]
    t = present.shape[0]
    return {
        "n_frames": int(t),
        "fps": float(d["fps"]),
        "face_rate": float(present[:, 1].mean()),
        "left_rate": float(present[:, 2].mean()),
        "right_rate": float(present[:, 3].mean()),
        "pose_rate": float(present[:, 0].mean()),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Ekstraksi landmark MediaPipe Holistic")
    ap.add_argument("video")
    ap.add_argument("out", help="path .npz")
    ap.add_argument("--model", default=str(MODEL))
    a = ap.parse_args()

    data = extract_video(a.video, model=a.model)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **data)
    print(json.dumps(quality_report(data), indent=2))
