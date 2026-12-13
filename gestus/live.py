"""Pengenalan real-time dari webcam.

  python -m gestus.live --dest GESTUS_DATASET

Butuh GESTUS_DATASET/models/baseline.pkl (dari `python -m gestus.train`).
ESC keluar. SPASI menahan (pause) prediksi.
"""

from __future__ import annotations

import pickle
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from gestus.features import frame_features, impute
from gestus.landmarker import MODEL, N_FACE

ROOT = Path(__file__).resolve().parent.parent
WIN = 30
EVERY = 2
CONF_MIN = 0.55
DEBOUNCE = 3


def _arr(lms, n):
    if not lms:
        return np.full((1, n, 3), np.nan, dtype=np.float32)
    return np.array([[[p.x, p.y, p.z] for p in lms]], dtype=np.float32)


def main(dest: Path, cam: int = 0) -> None:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    mpath = dest / "models" / "baseline.pkl"
    if not mpath.exists():
        raise SystemExit(f"{mpath} belum ada. Jalankan: python -m gestus.train")
    blob = pickle.loads(mpath.read_bytes())
    clf, dims = blob["model"], blob["dims"]

    cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam)

    opts = vision.HolisticLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_face_landmarks_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )

    buf: deque = deque(maxlen=WIN)
    hist: deque = deque(maxlen=DEBOUNCE)
    label, conf, i = "-", 0.0, 0
    paused = False

    with vision.HolisticLandmarker.create_from_options(opts) as hz:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hz.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / 30)
            )
            i += 1

            buf.append({
                "pose": _arr(res.pose_landmarks, 33),
                "face": _arr(res.face_landmarks, N_FACE),
                "left": _arr(res.left_hand_landmarks, 21),
                "right": _arr(res.right_hand_landmarks, 21),
                "present": np.array([[bool(res.pose_landmarks), bool(res.face_landmarks),
                                      bool(res.left_hand_landmarks), bool(res.right_hand_landmarks)]]),
                "fps": np.float32(30.0),
            })

            if not paused and len(buf) == WIN and i % EVERY == 0:
                d = {k: np.concatenate([b[k] for b in buf], axis=0) for k in buf[0]}
                d["fps"] = np.float32(30.0)
                f, _ = impute(frame_features(d))
                if f.shape[1] != dims:
                    raise SystemExit(f"dimensi fitur {f.shape[1]} != model {dims}")
                x = np.concatenate([f.mean(0), f.std(0)])[None, :]
                p = clf.predict_proba(x)[0]
                k = int(np.argmax(p))
                label, conf = str(clf.classes_[k]), float(p[k])
                hist.append(label if conf >= CONF_MIN else "-")

            shown = hist.most_common(1)[0][0] if hist and len(hist) == DEBOUNCE else "-"
            color = (0, 220, 0) if shown != "-" else (200, 200, 200)
            cv2.putText(frame, shown, (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(frame, shown, (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 3, cv2.LINE_AA)
            cv2.putText(frame, f"conf {conf:.2f}  buf {len(buf)}/{WIN}{'  PAUSED' if paused else ''}",
                        (24, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("GESTUS live", frame)

            k = cv2.waitKey(1) & 0xFF
            if k == 27:
                break
            if k == 32:
                paused = not paused
                buf.clear()
                hist.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="GESTUS live recognition")
    ap.add_argument("--dest", default=str(ROOT / "GESTUS_DATASET"))
    ap.add_argument("--cam", type=int, default=0)
    a = ap.parse_args()
    main(Path(a.dest), a.cam)
