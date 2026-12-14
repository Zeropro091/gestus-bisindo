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

## Training massal

Augmentasi ada di `gestus/augment.py` (jitter, time-warp, amplitudo, time-mask,
mirror kiri-kanan). Augmentasi **hanya** diterapkan pada lipatan latih, tidak
pernah pada lipatan uji.

```bash
python -m gestus.train --dest GESTUS_DATASET --augment 2
```

Hasil pada dataset sintetis 450 klip (15 kelas × 5 penutur × 6 take, chance 0.067):

| Konfigurasi | LOSO | gap vs split acak | waktu |
|---|---|---|---|
| tanpa augmentasi | 0.896 | 0.057 | 7.6 s |
| **augmentasi ×2** | **0.976** | **0.006** | 16.8 s |
| augmentasi ×4 | 0.973 | 0.014 | 26.0 s |
| augmentasi ×2 + `--temporal` | 0.936 | 0.042 | 15.0 s |

Tiga hal yang bisa dibaca dari tabel ini:

1. **Augmentasi menutup gap penutur.** 0.057 → 0.006. Bukan karena datanya
   bertambah banyak, tapi karena variasi buatan memaksa model berhenti
   bergantung pada kebiasaan satu orang.
2. **×4 tidak lebih baik dari ×2.** 24 salinan per sampel mulai menenggelamkan
   data asli dalam noise sintetis. Mulai dari ×2.
3. **`--temporal` memperburuk** (0.976 → 0.936). Statistik turunan dari fitur
   tempo menambah varians tanpa sinyal pada data ini. Jangan dipakai sampai ada
   bukti sebaliknya pada data asli.

Waktu latih linear terhadap jumlah klip: 450 klip (augmentasi ×2, 5 lipatan LOSO
+ split acak + fit akhir) ≈ 17 detik di CPU laptop ini. 2.250 klip ≈ 1,5–2
menit. Bukan penghalang; bottleneck-nya rekaman, bukan training.

### Tambah take atau tambah penutur?

450 → 900 klip, dua cara berbeda:

| Cara menambah | LOSO | waktu |
|---|---|---|
| 5 penutur × 12 take | 0.986 | 23.8 s |
| 10 penutur × 6 take | 0.990 | 34.2 s |

Keduanya berhenti di ~0.99 — generator sintetis ini sudah di plafon, jadi ia
**tidak bisa** membedakan keduanya. Yang bisa membedakan adalah eksperimen di
bagian sebelumnya, di mana bias penutur dibuat lebih kuat dari sinyal kelas:
di sana jumlah penutur menaikkan akurasi 0.511 → 0.967.

Kesimpulan praktisnya: **tambah penutur, bukan tambah take.** Take ke-7 sampai
ke-12 dari orang yang sama mengulang kebiasaan orang itu. Lima orang berbeda
memberi model sesuatu yang tidak bisa diberikan 30 take dari satu orang.

### Kapan pindah ke GRU

| Kondisi | Model |
|---|---|
| < 1.000 klip | pooling + MLP `(256,128)` — yang dipakai sekarang |
| 1.000–3.000 klip | GRU 2×64 atas sekuens 30 frame |
| > 3.000 klip, banyak penutur | Transformer encoder (eksperimen) |

Pindah **setelah** augmentasi berhenti menolong. Kalau augmentasi masih
menaikkan akurasi, masalahnya data, bukan arsitektur.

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
