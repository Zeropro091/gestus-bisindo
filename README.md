# GESTUS — BISINDO gesture annotation & recognition pipeline

Spesifikasi anotasi gestur **BISINDO** (Bahasa Isyarat Indonesia) + kode yang
benar-benar jalan: rekam dari webcam → 553 landmark MediaPipe → 81 fitur →
draf anotasi tervalidasi → latih → prediksi real-time.

Dokumen utama: **[`GESTUS-BISINDO-Spec-v1.0.md`](GESTUS-BISINDO-Spec-v1.0.md)**
— 14 bab + Lampiran A–E (protokol rekam, consent, schema anotasi, checklist
validasi, status implementasi).

> **Status jujur:** kode siap. Dataset BISINDO **belum ada** — nol video, nol
> model terlatih. 3 dari 15 kata (`AIR`, `BELAJAR`, `TEMAN`) masih
> `NEEDS VALIDATION` karena belum ada sumber yang bisa dipertanggungjawabkan.
> Jangan kutip angka akurasi apa pun dari repo ini sebagai kemampuan BISINDO.

## Setup

Python 3.11 (mediapipe belum mendukung 3.14).

```bash
git clone https://github.com/Zeropro091/gestus-bisindo.git
cd gestus-bisindo
pip install -r requirements.txt
bash scripts/fetch_model.sh     # unduh model 14 MB (tidak di-commit)
```

MediaPipe 1.4 menghapus `mp.solutions`; kode ini memakai Tasks API dan **wajib**
file `.task` di atas. Tanpa itu `extract_video` melempar `FileNotFoundError`.

## Alur

```bash
# 0. sekali saja: kerangka folder + metadata
python -m gestus.skeleton --dest GESTUS_DATASET

# 1. REKAM (webcam, terpandu, 3 detik per take)
python -m gestus.record --gloss HALO  --signer S01 --takes 6
python -m gestus.record --gloss TIDAK --signer S01 --takes 6

# 2. ekstraksi + draf anotasi untuk SEMUA video sekaligus
python -m gestus.pipeline --all --dest GESTUS_DATASET

# 3. cek gate
python -m gestus.validate "GESTUS_DATASET/annotations/*.json"

# 4. latih + evaluasi
python -m gestus.train --dest GESTUS_DATASET

# 5. coba live di webcam
python -m gestus.live --dest GESTUS_DATASET
```

Dua kelas (`HALO` + `TIDAK`) × 6 take = 12 video, cukup untuk demo jalan
dalam ~10 menit. Angka yang keluar **signer-dependent** — itu upper bound,
bukan bukti generalisasi.

`pipeline` mengisi otomatis hanya yang bisa diukur mesin: `n_frames`, `fps`,
batas fase stroke, `duration_ms`, tangan dominan, laporan deteksi. Semua field
semantik tetap `null` dan `eligible_for_training` selalu `false` — draf, bukan
label. Anotator yang mengisi sisanya, reviewer yang menaikkan gate.

`gate_g1_pass: false` berarti deteksi tangan dominan < 0.9 sepanjang klip.
Rekam ulang take itu; jangan tambal.

## Uji

```bash
python tests/test_e2e.py              # sintetis + draf 15 kelas, tanpa file eksternal
python tests/test_real_npz.py         # butuh .npz hasil langkah 2
python tests/make_synthetic_dataset.py GESTUS_DATASET/_train_check
python -m gestus.train --dest GESTUS_DATASET/_train_check   # LOSO 3 penutur sintetis
python tests/test_infer.py            # model .pkl -> prediksi, tanpa GUI
```

## Kenapa butuh banyak penutur (hasil eksperimen)

Simulasi 5 penutur sintetis × 2 kelas × 6 take, rata-rata 5 seed, `chance=0.500`:

| Setup latihan | Akurasi ke penutur BARU |
|---|---|
| 1 penutur | **0.511 ± 0.022** — setara tebak koin |
| 2 penutur | 0.717 ± 0.100 |
| 4 penutur | 0.967 ± 0.041 |
| split acak 5-fold (angka bohong) | 0.967 ± 0.024 |

Gap 0.456. Artinya: model 1-penutur kelihatan sempurna di split acak, lalu jatuh ke kebetulan begitu ketemu orang lain. Itu bukan bug — itu model yang mempelajari *gaya orangnya*, bukan *isyaratnya*.

Kalibrasi naif (kurangi rata-rata 3 klip penutur baru, tanpa label) **memperburuk**: 0.917 → 0.583. Jangan dipakai; ia ikut menghapus sinyal kelas yang memang statis (bentuk tangan). Solusi yang benar tetap penambahan penutur, bukan trik normalisasi.

Reproduksi: `python tests/experiment_signer_gap.py` (data sintetis — mengukur mekanisme, bukan besar efek di BISINDO asli).

## Batas yang tidak boleh dilanggar

- `HALO`/`TIDAK` di atas = demo 2 kelas, 1 penutur. **Bukan** pengenalan 15 kata.
- Nama orang **tidak** ada di 15 kelas. BISINDO memakai *name sign* (disepakati
  komunitas) atau fingerspelling alfabet — keduanya kelas terpisah.
- `AIR`, `BELAJAR`, `TEMAN` masih `null`; jangan isi dengan tebakan.
- Tidak ada angka akurasi yang boleh dilaporkan dari split signer-dependent.

## Status

| Komponen | Status |
|---|---|
| Ekstraksi landmark | jalan, diuji pada video nyata |
| Fitur 81-d + imputasi + mask | jalan |
| Schema + gate anotasi | jalan, 3 kasus negatif ditolak |
| Split LOSO | jalan |
| Dataset BISINDO | **kosong** |
| Model terlatih | **belum ada** |

`AIR`, `BELAJAR`, `TEMAN` sengaja `null` sampai ada demonstrasi penutur Tuli
Denpasar. Jangan isi dengan tebakan: lihat §3.17 dan Lampiran B di spec.

## Catatan teknis

- Landmark hilang = `NaN`, bukan 0. `impute()` mengisi gap ≤ 5 frame lalu
  zero-fill sisanya, dan mengembalikan mask yang **wajib** ikut ke model.
- Fitur dihitung dalam frame tubuh: origin = titik tengah bahu, skala = lebar
  bahu. Karena itu jarak tahan terhadap jarak kamera dan tinggi penutur.
- `pose_rate`/`hand_rate` dari `quality_report()` dipakai gate G1. Di bawah 0.9
  untuk tangan dominan, take ditolak, bukan diperbaiki.
