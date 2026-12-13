"""Fitur F2-F15 dari landmark mentah (spec §5.5).

frame_features() menghasilkan matriks (T, 81) per video:
  per tangan (2 x 32): 15 sudut jari, 3 normal telapak, 5 rasio ekstensi,
  4 sebaran ujung jari, 3 jarak ke wajah, 1 jarak ke torso, 1 z relatif
  1  jarak antar-tangan
  2  sudut siku
  12 kecepatan + percepatan pergelangan (2 tangan x 3 x 2)
  2  flag kehadiran tangan
"""

from __future__ import annotations

import numpy as np

FINGERS = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20],
}
TIPS = [4, 8, 12, 16, 20]
FACE_KEYS = {"forehead": 10, "nose": 1, "chin": 152}


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    # NaN harus tetap NaN. Tanpa ini, landmark hilang berubah jadi sudut 90°
    # palsu dan model belajar dari geometri yang tidak ada.
    return np.divide(v, n, out=np.full_like(v, np.nan), where=n > 1e-8)


def body_frame(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Origin (titik tengah bahu) dan skala (lebar bahu) per frame."""
    origin = (pose[:, 11] + pose[:, 12]) / 2.0
    scale = np.linalg.norm(pose[:, 11] - pose[:, 12], axis=-1)
    scale = np.where(scale > 1e-6, scale, np.nan)
    return origin, scale


def normalize_hand(hand: np.ndarray) -> np.ndarray:
    """Level 2: origin pergelangan, skala palm (wrist->middle MCP)."""
    palm = np.linalg.norm(hand[:, 9] - hand[:, 0], axis=-1, keepdims=True)
    palm = np.where(palm > 1e-6, palm, np.nan)
    return (hand - hand[:, 0:1]) / palm[..., None]


def joint_angles(q: np.ndarray) -> np.ndarray:
    """15 sudut (5 jari x 3 sendi: MCP, PIP, DIP) dari tangan ternormalisasi.

    Sudut MCP diukur terhadap pergelangan; tanpa titik itu, satu-satunya
    sudut yang bisa dihitung adalah PIP dan DIP (10 per tangan), dan
    `FIST_A` vs `OPEN_5` jadi jauh lebih sulit dipisahkan.
    """
    out = []
    for idx in FINGERS.values():
        mcp, pip, dip, tip = (q[:, i] for i in idx)
        out.append(_angle(q[:, 0], mcp, pip))
        out.append(_angle(mcp, pip, dip))
        out.append(_angle(pip, dip, tip))
    return np.stack(out, axis=-1)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Sudut di titik b, dalam derajat."""
    cos = np.sum(_unit(a - b) * _unit(c - b), axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def palm_normal(q: np.ndarray) -> np.ndarray:
    return _unit(np.cross(q[:, 5] - q[:, 0], q[:, 17] - q[:, 0]))


def extension_ratios(q: np.ndarray) -> np.ndarray:
    palm = np.linalg.norm(q[:, 9] - q[:, 0], axis=-1, keepdims=True)
    d = np.linalg.norm(q[:, TIPS] - q[:, 0:1], axis=-1)
    return d / np.where(palm > 1e-6, palm, np.nan)


def tip_spread(q: np.ndarray) -> np.ndarray:
    pairs = [(4, 8), (8, 12), (12, 16), (16, 20)]
    return np.stack([np.linalg.norm(q[:, i] - q[:, j], axis=-1) for i, j in pairs], axis=-1)


def hand_features(hand: np.ndarray, face: np.ndarray, origin: np.ndarray, scale: np.ndarray) -> np.ndarray:
    q = normalize_hand(hand)
    palm = np.linalg.norm(hand[:, 9] - hand[:, 0], axis=-1, keepdims=True)
    palm = np.where(palm > 1e-6, palm, np.nan)

    feats = [
        joint_angles(q),                                    # 15
        palm_normal(q),                                     # 3
        extension_ratios(q),                                # 5
        tip_spread(q),                                      # 4
    ]
    # jarak ke wajah, diskalakan oleh palm (bukan shoulder) supaya stabil
    # saat tangan jauh dari tubuh
    for k in FACE_KEYS.values():
        feats.append((np.linalg.norm(hand[:, 0] - face[:, k], axis=-1) / palm[:, 0])[..., None])
    # jarak ke torso, diskalakan oleh lebar bahu
    feats.append((np.linalg.norm(hand[:, 0] - origin, axis=-1) / scale)[..., None])
    # z relatif terhadap bahu
    feats.append(((hand[:, 0, 2] - origin[:, 2]) / scale)[..., None])
    return np.concatenate(feats, axis=-1)  # 32


def elbow_angle(pose: np.ndarray) -> np.ndarray:
    out = []
    for sh, el, wr in [(11, 13, 15), (12, 14, 16)]:
        a = pose[:, sh] - pose[:, el]
        b = pose[:, wr] - pose[:, el]
        cos = np.sum(_unit(a) * _unit(b), axis=-1)
        out.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    return np.stack(out, axis=-1)


def temporal_terms(wrist: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    v = np.zeros_like(wrist)
    v[1:] = (wrist[1:] - wrist[:-1]) * fps
    a = np.zeros_like(v)
    a[1:] = v[1:] - v[:-1]
    return v, a


def frame_features(d: dict) -> np.ndarray:
    """(T,79) fitur per frame. NaN dipertahankan; model wajib pakai mask."""
    pose, face = d["pose"], d["face"]
    origin, scale = body_frame(pose)
    fps = float(d["fps"])

    right = hand_features(d["right"], face, origin, scale)
    left = hand_features(d["left"], face, origin, scale)

    hand_gap = (np.linalg.norm(d["left"][:, 0] - d["right"][:, 0], axis=-1) / scale)[..., None]
    elbows = elbow_angle(pose)

    tempos = []
    for h in ("right", "left"):
        v, a = temporal_terms(d[h][:, 0], fps)
        tempos += [v, a]
    flags = d["present"][:, 2:4].astype(np.float32)

    return np.concatenate(
        [right, left, hand_gap, elbows, *tempos, flags], axis=-1
    ).astype(np.float32)


def resample(x: np.ndarray, n: int = 30) -> np.ndarray:
    """Resampling seragam ke n frame (spec §10.2)."""
    t = x.shape[0]
    if t == n:
        return x
    idx = np.linspace(0, t - 1, n)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (idx - lo)[:, None]
    return (x[lo] * (1 - w) + x[hi] * w).astype(np.float32)


def _fill(a: np.ndarray, max_gap: int, reverse: bool = False) -> tuple[np.ndarray, np.ndarray]:
    out = a.copy()
    seq = range(a.shape[0] - 1, -1, -1) if reverse else range(a.shape[0])
    last_t = np.full(a.shape[1], -10**6, dtype=np.int64)
    last_v = np.zeros(a.shape[1], dtype=np.float32)
    filled = np.zeros_like(a, dtype=bool)
    for t in seq:
        m = np.isfinite(a[t])
        last_t = np.where(m, t, last_t)
        last_v = np.where(m, a[t], last_v)
        gap = np.abs(t - last_t)
        take = (~m) & (gap <= max_gap)
        out[t, take] = last_v[take]
        filled[t, take] = True
    return out, filled


def impute(x: np.ndarray, max_gap: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Isi NaN pendek, zero-fill sisanya. Kembalikan (x_isi, mask).

    mask=1 berarti ada informasi (teramati atau terisi dari frame tetangga
    dalam <= max_gap). mask=0 berarti tidak ada. Mask WAJIB ikut masuk model:
    tanpa itu, nol hasil imputasi dibaca sebagai geometri asli dan model
    belajar dari tangan yang sebenarnya tidak terlihat.
    """
    x = x.astype(np.float32, copy=True)
    fwd, f1 = _fill(x, max_gap)
    bwd, f2 = _fill(x, max_gap, reverse=True)
    out = np.where(np.isfinite(fwd), fwd, bwd)
    mask = (np.isfinite(out) | f1 | f2).astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out, mask
