# GESTUS Dataset Card (v1.0)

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
