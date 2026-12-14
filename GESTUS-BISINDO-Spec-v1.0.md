# GESTUS — BISINDO Gesture Annotation & Dataset Specification v1.0

**Resman Widya Lab · Dokumen Teknis GESTUS-SPEC-001**

| Field | Nilai |
|---|---|
| Judul | GESTUS — BISINDO Gesture Annotation & Dataset Specification |
| Versi | 1.0 (Draft for Community Review) |
| Tanggal | 13 Desember 2026 |
| Pemilik dokumen | Resman Widya Lab — GESTUS Recognition Team |
| Cakupan | 15 kelas kosakata word-level, varian BISINDO Denpasar/Bali |
| Status linguistik | **Belum divalidasi komunitas.** Lihat §1.6 dan §12. |
| Bahasa | Indonesia (teknis), istilah Inggris dipertahankan bila lebih presisi |
| Dokumen terkait | GESTUS-ML-002 (training pipeline), GESTUS-OPS-003 (deployment) |

---

## Daftar Isi

| § | Bagian | Untuk siapa |
|---|---|---|
| 0 | Cara membaca dokumen, legenda status | semua |
| 1 | Konteks, BISINDO vs SIBI, variasi Denpasar, etika | semua |
| 2 | Matriks 15 kosakata + peta zona artikulasi | semua |
| 3 | **15 lembar spesifikasi gerakan** (A–F) + pasangan rawan + skrip elisitasi | linguist, signer coordinator |
| 4 | Standar anotasi, tier ELAN, kesepakatan antar-anotator | anotator |
| 5 | **Spesifikasi MediaPipe Holistic**: 553 landmark, normalisasi, fitur F1–F15 | ML engineer |
| 6 | Anotasi temporal (fase, aturan batas, format) | anotator, ML |
| 7 | Protokol pengumpulan data, etika, signer-independent split | signer coordinator |
| 8 | Struktur dataset & konvensi penamaan | semua |
| 9 | **JSON Schema v1.0** + 3 contoh tervalidasi | ML engineer |
| 10 | Rekomendasi model, perbandingan, deploy, evaluasi | ML engineer |
| 11 | Riset & validasi: apa yang sumber benar-benar buktikan | linguist, PI |
| 12 | Checklist validasi G1–G5 | semua |
| 13 | Peta jalan F0–F3 | PI |
| 14 | Daftar rujukan | semua |
| A–D | Consent, formulir koreksi, tabel cepat, kontrol dokumen | operasional |

---

## 0. Cara Membaca Dokumen Ini

Dokumen ini adalah **spesifikasi kerja**, bukan kamus. Ia dipakai oleh empat peran berbeda, dan setiap peran hanya perlu membaca bagian tertentu:

| Peran | Bagian wajib | Keluaran yang diharapkan |
|---|---|---|
| Linguist / Deaf consultant | §1, §3, §12 | Validasi 15 lembar isyarat, koreksi deskripsi |
| Signer coordinator | §3, §7, §12 | Sesi rekam sesuai protokol, consent terisi |
| Annotator | §4, §6, §9 | File anotasi JSON + tier temporal |
| ML engineer | §5, §8, §9, §10 | Ekstraksi landmark, dataset, model |

### 0.1 Legenda status verifikasi

Setiap isyarat wajib membawa salah satu label berikut. Label ini **bukan formalitas** — ia menentukan apakah entri boleh dipakai sebagai label training.

| Label | Arti | Boleh jadi label training? |
|---|---|---|
| `VERIFIED-DICT` | Deskripsi gerak dinyatakan eksplisit pada kamus rujukan (DisabilitasKu), dan tidak bertentangan dengan sumber lain | Ya, setelah 1 penutur Tuli mengonfirmasi |
| `VERIFIED-DATASET` | Kata ada sebagai kelas pada dataset/penelitian akademik, tetapi deskripsi gerak tidak dirinci di sumber | Hanya setelah deskripsi diisi dari demonstrasi penutur |
| `NEEDS VALIDATION` | Deskripsi berasal dari sumber sekunder non-akademik, satu baris kamus tanpa video, atau inferensi tim | **Tidak.** Rekam dulu, validasi, baru labeling |
| `UNVERIFIED` | Tidak ada sumber yang memadai | Tidak |

### 0.2 Prinsip anti-fabrikasi

Tiga aturan yang mengikat seluruh dokumen:

1. **Tidak ada gerakan yang dikarang.** Bila sumber hanya menyebut nama kata tanpa mendemonstrasikan gerak, entri ditulis dengan field `null` + status `NEEDS VALIDATION`. Field kosong lebih berharga daripada field yang salah.
2. **Satu label = satu varian gerak.** Dua varian yang berbeda (mis. TERIMA_KASIH versi dagu vs versi bibir) tidak boleh digabung dalam satu kelas tanpa dokumentasi eksplisit. Penggabungan diam-diam membuat model belajar rata-rata dari dua hal yang berbeda — dan gagal pada keduanya.
3. **Kutipan tidak boleh dikarang.** Semua rujukan di §14 dapat ditelusuri. Bila satu klaim tidak punya rujukan, klaim itu ditandai sebagai asumsi tim, bukan fakta.

### 0.3 Konvensi glos

- Gloss ditulis **HURUF KAPITAL** dengan garis bawah: `TERIMA_KASIH`.
- Gloss adalah label identitas leksikal, **bukan terjemahan**. `MAAF` adalah nama isyarat, bukan kata "maaf".
- Varian daerah ditulis dengan sufiks: `MAAF@DPS` (Denpasar), `MAAF@BTN` (Banten).
- Bentuk jamak/berulang ditandai `++` bila nanti diperlukan: `TIDAK++`.

---

## 1. Konteks, Ruang Lingkup, dan Batasan

### 1.1 Apa yang dibangun GESTUS

GESTUS adalah sistem pengenalan BISINDO word-level berbasis webcam: MediaPipe Holistic mengekstraksi 553 landmark per frame (33 pose + 478 wajah + 21 tangan kiri + 21 tangan kanan), fitur relasional diturunkan dari landmark tersebut, lalu model temporal (GRU/LSTM, dengan Transformer Encoder sebagai eksperimen) mengklasifikasikan isyarat ke 15 kelas.

Yang **benar-benar** dikenali sistem ini secara teknis:

- konfigurasi jari dan bentuk tangan (handshape);
- lintasan dan kecepatan tangan dalam ruang gambar;
- posisi tangan relatif terhadap wajah, dada, dan bahu;
- koordinasi tangan kiri–kanan;
- pola temporal (durasi, repetisi, fase gerak);
- sinyal non-manual yang terekam sebagai landmark wajah dan pose (ekspresi, anggukan, gelengan, postur).

Yang **tidak** dikenali: tata bahasa BISINDO, isyarat non-manual murni tanpa gerak tangan, isyarat nama diri, dan kalimat kontinu. Dokumen ini secara sadar dibatasi pada **isolated word-level recognition**, karena itulah yang bisa dievaluasi secara jujur dengan dataset kecil.

### 1.2 BISINDO bukan SIBI — dan mengapa ini penting untuk dataset

BISINDO (Bahasa Isyarat Indonesia) adalah bahasa alami yang tumbuh di komunitas Tuli; SIBI (Sistem Isyarat Bahasa Indonesia) adalah sistem buatan yang mengikuti struktur bahasa Indonesia dan dipakai sebagai bahasa pengantar di sekolah luar biasa (Wedayanti, Lintangsari & Wirawan, 2021; Palfreyman, 2019). Konsekuensi praktisnya:

- **Kosakata domain sekolah paling rawan terkontaminasi SIBI.** `SEKOLAH`, `BELAJAR`, `NAMA` adalah kata yang paling sering muncul dalam konteks kelas. Saat merekam, penutur harus diinstruksikan memakai isyarat yang ia pakai **dengan teman Tuli**, bukan isyarat yang ia pakai menghadap guru.
- **Jumlah isyarat per kata berbeda.** SIBI mengeja imbuhan sehingga ujaran lebih panjang; BISINDO lebih padat. Model yang dilatih pada data SIBI tidak akan valid untuk BISINDO dan sebaliknya.
- **Jangan campur sumber.** Dataset publik yang beredar (mis. WL-BISINDO) adalah varian **Banten**. Menggabungkannya dengan data Denpasar tanpa penandaan region akan menghasilkan model yang "benar" secara agregat dan salah secara lokal.

### 1.3 Variasi regional: Denpasar dan Bali

BISINDO memiliki variasi kota yang signifikan; Palfreyman (2019) mendokumentasikan perbedaan sistematis antar-kota pada domain negasi dan aspektualitas, dan korpusnya mencakup Singaraja (Bali) di samping Solo, Makassar, Ambon, Padang, dan Pontianak. Untuk Bali:

- Terdapat **Buku Saku Bahasa Isyarat Daerah Denpasar** (2018/2019) yang berfungsi sebagai panduan kosakata isyarat daerah Denpasar — diterbitkan oleh komunitas, bukan kamus akademik.
- Bahasa isyarat Denpasar dipakai oleh komunitas Tuli di **Denpasar dan Badung**, dan menurut Wedayanti dkk. (2021) memiliki kemiripan dengan isyarat Makassar — kemungkinan satu rumpun — tetapi **tidak universal**.
- Penelitian rekognisi dengan dataset primer **100 kosakata dialek Denpasar** sudah ada (Gunaya, Kesiman & Suputra, 2026), memakai LSTM dan sampling 15/20/25/30 frame; konfigurasi 30 frame terbaik (validation loss 7,8%, WER 13%).

Implikasi untuk GESTUS: label dataset harus eksplisit `BISINDO@DPS`. Bila suatu isyarat Denpasar berbeda dari kamus nasional, **Denpasar yang menang** untuk dataset ini, dan perbedaannya didokumentasikan di field `regional_variation`.

### 1.4 Batasan yang harus diakui di muka

| Batasan | Dampak | Mitigasi |
|---|---|---|
| 5 penutur, 450 video (fase 1) | Generalisasi antar-penutur tidak bisa diklaim kuat | Laporkan sebagai pilot; lihat §7.6 untuk target riset |
| Kosakata isolated, bukan kalimat | Tidak ada konteks gramatikal | Nyatakan sebagai word-level recognition |
| Deskripsi 3 kata (`AIR`, `BELAJAR`, `TEMAN`) belum lengkap | Kelas tidak bisa dilatih | Blokir labeling sampai validasi (§12, gate G2) |
| Kamus daring = deskripsi teks satu baris | Gerakan tidak terverifikasi visual | Rekam demonstrasi penutur sebagai sumber primer |
| MediaPipe 2D tidak mengukur kedalaman metrik | `KAMU` vs `SAYA` rawan tertukar | Gunakan fitur relasional + world landmarks (§5.4) |

### 1.5 Etika dan kepemilikan bahasa

BISINDO adalah bahasa komunitas Tuli, bukan aset bebas. Tiga konsekuensi operasional yang mengikat proyek:

1. **Deaf-led validation.** Penutur Tuli adalah otoritas linguistik, bukan "narasumber data". Mereka harus muncul sebagai konsultan (dan idealnya co-author) pada publikasi.
2. **Consent eksplisit dan dapat ditarik.** Lihat §7.5 dan Lampiran A. Rujukan hukum Indonesia: UU No. 27/2022 tentang Pelindungan Data Pribadi (data biometrik wajah termasuk data pribadi spesifik).
3. **Rilis data dua tingkat.** Rilis penuh (video) hanya dengan izin; rilis terbatas (landmark-only, tanpa RGB) sebagai default untuk dataset publik — ini tetap memungkinkan reproduksi model tanpa mengekspos identitas penutur.

### 1.6 Pernyataan batas klaim

Dokumen ini **tidak** menyatakan bahwa 15 isyarat di bawah adalah "BISINDO Denpasar yang benar". Ia menyatakan: *inilah deskripsi terbaik yang bisa dipertanggungjawabkan dari sumber yang tersedia, beserta tingkat keyakinannya.* Kalimat "BISINDO Denpasar menandatangani X seperti ini" hanya boleh ditulis setelah §12 gate G2 lulus.

---

## 2. Matriks 15 Kosakata

Tabel ini adalah indeks kerja. Kolom "gerak inti" sengaja diringkas; detail ada di §3.

| # | Gloss | Arti | Tangan | Lokasi artikulasi | Gerak inti | Status | Sumber utama |
|---|---|---|---|---|---|---|---|
| 1 | `HALO` | sapaan pembuka | 1 (dominan) | samping kepala | lambaian pendek, 1–3 ayun | `VERIFIED-DICT` | DisabilitasKu |
| 2 | `TERIMA_KASIH` | terima kasih | 1 | dagu → depan | sentuh dagu, lepas ke depan | `VERIFIED-DICT` (varian dagu/bibir) | DisabilitasKu; meenta.net |
| 3 | `MAAF` | permintaan maaf | 1 | dada | kepalan, lingkaran | `VERIFIED-DICT` | DisabilitasKu; meenta.net |
| 4 | `TOLONG` | permintaan bantuan | 1 | dada | telapak terbuka, lingkaran | `VERIFIED-DICT` | DisabilitasKu |
| 5 | `YA` | afirmasi | 1 | depan dada | kepalan, dorong ke depan | `VERIFIED-DICT` | DisabilitasKu |
| 6 | `TIDAK` | negasi | 1 | depan dada/bahu | telunjuk kiri–kanan | `VERIFIED-DICT` | DisabilitasKu; Palfreyman 2019 (negasi) |
| 7 | `SAYA` | pronomina 1 | 1 | dada | telunjuk ke dada sendiri | `VERIFIED-DICT` | DisabilitasKu; WL-BISINDO |
| 8 | `KAMU` | pronomina 2 | 1 | depan torso | telunjuk ke lawan bicara | `VERIFIED-DICT` | DisabilitasKu |
| 9 | `NAMA` | nama | 1 | dahi | telunjuk+tengah mengetuk | `VERIFIED-DICT` | DisabilitasKu |
| 10 | `TEMAN` | teman | 2 | depan dada | dua jari saling mengait | `NEEDS VALIDATION` | WL-BISINDO (kelas saja) |
| 11 | `MAKAN` | makan | 1 | mulut | tangan menyuap ke mulut | `VERIFIED-DICT` | DisabilitasKu; WL-BISINDO |
| 12 | `MINUM` | minum | 1 | mulut | tangan seperti gelas ke mulut | `VERIFIED-DICT` | DisabilitasKu |
| 13 | `AIR` | air | — | — | — | `NEEDS VALIDATION` | WL-BISINDO (kelas saja) |
| 14 | `BELAJAR` | belajar | — | — | — | `NEEDS VALIDATION` | WL-BISINDO (kelas saja) |
| 15 | `SEKOLAH` | sekolah | 2 | depan dada | dua tangan membuka buku | `NEEDS VALIDATION` | DisabilitasKu (1 baris) |

**Bacaan cepat:** 10 entri punya deskripsi eksplisit dari kamus, 3 entri hanya punya bukti keberadaan kelas, 2 entri (`TEMAN`, `SEKOLAH`) punya deskripsi tapi kualitas sumbernya rendah. **Tidak satu pun** sudah divalidasi penutur Tuli Denpasar.

### 2.1 Peta zona artikulasi (rujukan spasial)

Zona dipakai konsisten di seluruh §3 dan di schema (§9). Koordinat dinormalisasi terhadap wajah dan bahu, bukan piksel.

```
                 ┌──────────── ZONA KEPALA ────────────┐
   Z5 FOREHEAD   │            (di atas alis, < 6 cm)    │
   Z4 EYE        │   [mata kiri]        [mata kanan]   │
   Z3 CHEEK      │                                     │
   Z2 NOSE       │               (ujung hidung)        │
   Z1 MOUTH      │            (bibir atas–bawah)       │
   Z0 CHIN       │              (dagu, bawah bibir)    │
                 └─────────────────────────────────────┘
   Z6 NECK / Z7 SHOULDER_L · SHOULDER_R
   Z8 CHEST_UPPER (setinggi sternum atas, ± 10 cm di depan dada)
   Z9 TORSO       (perut atas)
   Z10 NEUTRAL_SPACE (di depan torso, 25–40 cm, tinggi siku)
```

Aturan pengukuran: jarak dihitung dari **landmark wajah** (bukan kotak wajah) dan **landmark bahu** (pose 11/12), lalu dinormalisasi oleh lebar bahu. Dengan begitu, "dekat dagu" berarti `dist(wrist, chin_152) < 0.35 × shoulder_width`, bukan "sekitar 5 cm" yang berubah-ubah menurut jarak kamera.
---

## 3. Lembar Spesifikasi Gerakan

### 3.0 Kosakata kontrol untuk handshape dan orientasi

Supaya anotasi bisa dihitung (dan bukan puisi), semua deskripsi memakai kosakata tertutup berikut. Ini juga yang dipakai sebagai `enum` di JSON Schema (§9).

| Kode | Nama | Deskripsi fisik | Cek landmark |
|---|---|---|---|
| `OPEN_5` | tangan terbuka | 4 jari lurus & renggang, ibu jari keluar | semua sudut PIP > 160° |
| `FLAT_B` | telapak datar | 4 jari lurus & rapat, ibu jari menempel telapak | sudut antar-jari < 10° |
| `FIST_A` | kepalan | semua falang tertekuk, ibu jari melintang | ujung jari–pergelangan < 0.55× palm |
| `INDEX_1` | telunjuk | telunjuk lurus, tiga jari lain menekuk, ibu jari menekuk | hanya tip 8 jauh dari wrist |
| `TWO_H` | telunjuk+tengah | dua jari lurus & rapat, sisanya menekuk | tip 8 & 12 jauh, 16 & 20 dekat |
| `CUP_C` | mangkuk | jari-jari melengkung seperti memegang gelas | sudut PIP 90–140° |
| `PINCH` | jumputan | ibu jari–telunjuk menyentuh | dist(4,8) < 0.25× palm |
| `CROSS_2` | dua jari menyilang | telunjuk & tengah menyilang | tip 8 & 12 berdekatan, x berlawanan |
| `UNKNOWN` | belum terverifikasi | — | — |

Orientasi telapak (`palm_orientation`): `TOWARD_CAMERA`, `AWAY_FROM_CAMERA`, `TOWARD_SIGNER`, `TOWARD_LEFT`, `TOWARD_RIGHT`, `UP`, `DOWN`, `DIAGONAL_*`.
Orientasi pergelangan (`wrist_orientation`): `NEUTRAL`, `FLEXED`, `EXTENDED`, `ULNAR_DEVIATED`, `RADIAL_DEVIATED`, `PRONATED`, `SUPINATED`.

> **Catatan metodologis.** `palm_orientation` di MediaPipe tidak bisa dibaca langsung; ia diturunkan dari vektor normal telapak (silang dari `wrist→index_MCP` dan `wrist→pinky_MCP`). Arah normal yang menghadap kamera berarti telapak menghadap kamera **hanya jika** tangan kanan dan tidak terbalik. Implementasi: lihat §5.5 butir F3.

---

### 3.1 `HALO`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | halo |
| Gloss BISINDO | `HALO` |
| Makna semantik | sapaan pembuka, menyapa kehadiran orang lain |
| Konteks pemakaian | awal percakapan, masuk ruangan, memulai panggilan video |
| Variasi regional | Denpasar: belum terdokumentasi. Varian "telapak di dahi lalu maju" beredar di panduan umum Indonesia dan mirip pola isyarat Malaysia/ASL — **jangan dicampur** dengan varian lambaian |
| Sumber | DisabilitasKu, Kamus BISINDO (49 entri, deskripsi teks) |
| Status | `VERIFIED-DICT` (deskripsi eksplisit, belum ada video pembanding) |
| Keyakinan | Sedang. Deskripsi konsisten dengan pola sapaan lintas-bahasa isyarat, tetapi bukan bukti varian Denpasar |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | kanan (default; penutur kidal dicatat di metadata) |
| Jumlah tangan | 1 |
| Handshape | `OPEN_5` |
| Konfigurasi jari | empat jari ekstensi penuh, renggang alami (bukan kaku) |
| Ibu jari | ekstensi, terpisah dari telapak, membentuk sudut ± 45° |
| Orientasi telapak | `TOWARD_CAMERA` (menghadap lawan bicara) |
| Orientasi pergelangan | `NEUTRAL` sampai `RADIAL_DEVIATED` ringan saat mengayun |
| Status jari | extended + spread |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi awal | `Z7 SHOULDER_R`–`Z5 FOREHEAD`, di samping kepala, lateral ± 1 lebar kepala dari garis tengah |
| Relasi tubuh | tangan di luar siluet kepala; jarak lateral > 0.5 × shoulder_width dari sumbu hidung |
| Kedalaman | sejajar bidang wajah, tidak di belakang kepala |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | tangan terangkat di samping kepala, telapak menghadap depan |
| Posisi akhir | kembali mendekati posisi awal (osilasi), atau turun ke netral bila isyarat selesai |
| Arah | lateral kiri–kanan (bolak-balik) pada bidang frontal |
| Trajektori | busur pendek; pusat rotasi di pergelangan, bukan di siku |
| Rotasi pergelangan | osilasi ± 10–15° pada sumbu radio-ulnar; tidak ada pronasi/supinasi penuh |
| Gerakan jari | tidak ada; jari tetap terbuka sepanjang isyarat |
| Repetisi | 1–3 ayunan (varian bebas; dicatat, tidak dinormalisasi) |
| Durasi | ≈ 0.6–1.2 s untuk 2 ayunan (target produksi; diisi dari data aktual) |
| Kedua tangan | tidak; bila penutur memakai dua tangan, catat sebagai `variant: two_handed` dan pisahkan |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Ekspresi wajah | senyum ringan, netral–ramah |
| Alis | netral; tidak ada raised brow |
| Mulut | tertutup atau tersenyum; tidak ada gerakan mulut leksikal |
| Kepala | netral; kadang sedikit mengangguk — **jangan** dijadikan fitur pembeda |
| Postur | tegak, bahu rileks |
| Mengubah makna? | Tidak. Non-manual di sini pragmatis (keramahan), bukan gramatikal |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | DisabilitasKu — "Lambaikan tangan terbuka di samping kepala" (`disabilitasku.id/isyarat`, entri Halo, thumbnail statis) |
| Apakah sumber mendemonstrasikan gerakan? | **Tidak.** Hanya deskripsi teks + satu gambar diam. Arah dan jumlah ayunan tidak terlihat. |
| Kompatibilitas regional | Tidak diketahui untuk Denpasar |
| Keyakinan anotasi | Sedang (0.6) |

**Catatan produksi.** Rekam dalam 3 kondisi jarak (1.2 m / 1.8 m / 2.4 m) karena `HALO` satu-satunya kelas yang artikulasinya berada di **luar** kotak wajah — ia menguji apakah pipeline tetap mendeteksi tangan saat keluar dari region crop wajah. Bila penutur mengayun terlalu lebar hingga tangan keluar frame, take dibuang, bukan di-crop.

---

### 3.2 `TERIMA_KASIH`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | terima kasih |
| Gloss BISINDO | `TERIMA_KASIH` |
| Makna semantik | ungkapan syukur/terima kasih |
| Konteks | setelah menerima bantuan, barang, atau layanan; penutup interaksi |
| Variasi regional | Dua deskripsi beredar: (a) ujung jari menyentuh **dagu**, lalu maju; (b) telapak menghadap penutur menyentuh **bibir**, lalu maju. Perbedaan titik kontak (dagu vs bibir) adalah **varian**, bukan error. Pilih satu per penutur dan catat |
| Sumber | DisabilitasKu (versi dagu); meenta.net (versi bibir) |
| Status | `VERIFIED-DICT` dengan catatan varian |
| Keyakinan | Sedang-tinggi untuk pola "dari wajah ke depan"; rendah untuk titik kontak spesifik |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | kanan |
| Jumlah tangan | 1 |
| Handshape | `OPEN_5` versi rapat, atau `FLAT_B` dengan ujung jari merapat; sebagian penutur memakai jari sedikit menekuk (`CUP_C` dangkal) |
| Konfigurasi jari | ekstensi, rapat (bukan renggang); ujung jari membentuk satu bidang kontak |
| Ibu jari | ekstensi, menempel sisi telunjuk |
| Orientasi telapak | `TOWARD_SIGNER` (telapak ke dalam, menghadap dagu/bibir sendiri) |
| Orientasi pergelangan | `NEUTRAL`, lalu `EXTENDED` ringan saat tangan bergerak menjauh |
| Status jari | extended, closed (rapat) |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi awal | `Z0 CHIN` (varian a) atau `Z1 MOUTH` (varian b) |
| Lokasi akhir | `Z10 NEUTRAL_SPACE`, ± 25–35 cm di depan dada |
| Relasi tubuh | kontak fisik ringan dengan wajah; jarak awal `dist(wrist, chin) < 0.25 × shoulder_width` |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | ujung jari menyentuh dagu/bibir |
| Posisi akhir | tangan di depan dada, telapak masih menghadap penutur atau berputar sedikit ke atas |
| Arah | maju (`FORWARD`) dan sedikit turun |
| Trajektori | garis hampir lurus dengan sedikit busur ke bawah; panjang ± 0.4–0.6 × shoulder_width |
| Rotasi pergelangan | `SUPINATED → NEUTRAL` bila penutur membuka telapak di akhir; tidak wajib |
| Gerakan jari | tidak ada; jari tetap rapat |
| Repetisi | 1 (varian berulang 2× ada, tetapi bukan default) |
| Durasi | ≈ 0.8–1.4 s |
| Kedua tangan | tidak |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Ekspresi | senyum, kontak mata dengan lawan bicara |
| Alis | netral atau sedikit naik (sopan) |
| Mulut | dapat disertai senyum tertutup; **tidak** ada bentuk mulut leksikal yang terdokumentasi |
| Kepala | anggukan ringan sering menyertai (ko-artikulasi, bukan wajib) |
| Mengubah makna? | Tidak, tetapi intensitas senyum berkorelasi dengan kesopanan — jangan dipakai sebagai fitur kelas |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | DisabilitasKu — "Sentuh dagu dengan ujung jari lalu gerakkan tangan ke depan"; meenta.net — "tangan kanan terbuka dengan tapak ke dalam dikenakan pada bibir dan digerakkan ke depan" |
| Mendemonstrasikan gerakan? | Tidak (keduanya teks). Arah gerak konsisten di dua sumber independen → keyakinan arah lebih tinggi daripada titik kontak |
| Kompatibilitas regional | Tidak diketahui; WL-BISINDO (Banten) memuat `Terima kasih` sebagai kelas tanpa deskripsi |
| Keyakinan | 0.65 |

**Catatan produksi.** Ini kelas dengan **kontak wajah** — kasus tersulit untuk MediaPipe karena tangan menutupi dagu dan sebagian bibir, sehingga landmark wajah (61, 291, 17, 18) bisa hilang tepat di frame paling diskriminatif. Wajib: (1) rekam resolusi ≥ 720p, (2) jangan memakai tangan menutup penuh wajah, (3) tandai frame kontak di anotasi temporal (`contact_frame`). Tanpa penanda ini, model akan belajar dari frame yang landmark-nya bolong.

---

### 3.3 `MAAF`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | maaf |
| Gloss BISINDO | `MAAF` |
| Makna semantik | permintaan maaf, pengakuan kesalahan |
| Konteks | setelah kesalahan, meminta lewat, meminta perhatian |
| Variasi regional | Tidak terdokumentasi untuk Denpasar. Bentuk "kepalan berputar di dada" muncul konsisten di dua sumber Indonesia |
| Sumber | DisabilitasKu ("Kepalkan tangan dan gerakkan melingkar di dada"); meenta.net ("Tangan Kanan 'A' pada paras dada, kemudian buat satu pusingan arah jam") |
| Status | `VERIFIED-DICT` |
| Keyakinan | Tinggi untuk handshape + lokasi; sedang untuk arah putaran |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | kanan |
| Jumlah tangan | 1 |
| Handshape | `FIST_A` |
| Konfigurasi jari | semua falang tertekuk; ujung jari menempel telapak |
| Ibu jari | melintang di depan jari tengah–telunjuk (bukan menempel samping) |
| Orientasi telapak | `TOWARD_SIGNER` (punggung tangan menghadap kamera) |
| Orientasi pergelangan | `NEUTRAL`, berputar mengikuti lingkaran |
| Status jari | closed |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi | `Z8 CHEST_UPPER`, setinggi sternum, ± 10–15 cm di depan dada |
| Relasi tubuh | tangan tidak menyentuh dada; jarak `dist(wrist, shoulder_mid) ≈ 0.5–0.7 × shoulder_width` |
| Lateralitas | dekat garis tengah, sedikit ke sisi dominan |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | kepalan di dada |
| Posisi akhir | kepalan kembali ke titik awal setelah satu putaran |
| Arah | sirkular pada bidang frontal (`CIRCULAR_CW` atau `CCW`) |
| Trajektori | lingkaran penuh, diameter ± 0.25–0.35 × shoulder_width; pusat lingkaran di depan sternum |
| Rotasi pergelangan | tidak ada rotasi aksial; orientasi kepalan tetap |
| Gerakan jari | tidak ada |
| Repetisi | 1 putaran (varian 2 putaran dicatat terpisah) |
| Durasi | ≈ 0.9–1.6 s per putaran |
| Kedua tangan | tidak |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Ekspresi | sedih/penyesalan ringan; alis bagian dalam terangkat |
| Mulut | dapat disertai bibir menekan; tidak leksikal |
| Kepala | sedikit menunduk atau miring — ko-artikulasi afektif |
| Mengubah makna? | Tidak, tetapi nada emosional berubah; jangan jadikan fitur kelas |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | DisabilitasKu (Maaf); meenta.net §C.1 |
| Mendemonstrasikan gerakan? | Tidak (teks). Dua sumber independen menyebut arah putaran yang sama (searah jarum jam dari sudut penutur) → konsisten |
| Kompatibilitas regional | Tidak diketahui; WL-BISINDO memuat `Maaf` sebagai kelas |
| Keyakinan | 0.8 untuk bentuk, 0.6 untuk arah |

**Catatan produksi — pasangan rawan.** `MAAF` dan `TOLONG` punya **lokasi dan lintasan yang hampir identik**; pembeda utamanya handshape (`FIST_A` vs `OPEN_5`). Ini kasus di mana fitur bentuk tangan mendominasi dan fitur lintasan hampir tidak berguna. Lihat §3.16 dan §10.5 (confusion pair handling).

---

### 3.4 `TOLONG`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | tolong |
| Gloss BISINDO | `TOLONG` |
| Makna semantik | permintaan bantuan; juga "silakan" dalam beberapa konteks |
| Konteks | meminta bantuan, meminta bantuan orang asing, memanggil perhatian |
| Variasi regional | Varian dua tangan dan varian "menyerahkan" beredar di beberapa daerah; **tidak** boleh digabung dengan varian satu tangan tanpa dokumentasi |
| Sumber | DisabilitasKu ("Telapak tangan terbuka di dada, gerakkan melingkar") |
| Status | `VERIFIED-DICT` |
| Keyakinan | Sedang-tinggi |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | kanan |
| Jumlah tangan | 1 (varian 2 tangan: catat `variant`) |
| Handshape | `OPEN_5` |
| Konfigurasi jari | ekstensi, renggang sedang (bukan rapat seperti `TERIMA_KASIH`) |
| Ibu jari | ekstensi, terpisah |
| Orientasi telapak | `TOWARD_CAMERA` (telapak menghadap luar/dada orang lain) |
| Orientasi pergelangan | `NEUTRAL`, `EXTENDED` ringan |
| Status jari | extended + spread |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi | `Z8 CHEST_UPPER`, setinggi dada |
| Relasi tubuh | telapak menghadap menjauh dari tubuh; jarak dari dada ± 15–20 cm |
| Lateralitas | dekat garis tengah |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | telapak terbuka di dada, menghadap depan |
| Posisi akhir | kembali ke titik awal (satu putaran) |
| Arah | `CIRCULAR`, bidang frontal |
| Trajektori | lingkaran, diameter sedikit lebih besar dari `MAAF` (± 0.3–0.4 × shoulder_width) |
| Rotasi pergelangan | minimal; telapak tetap menghadap depan |
| Gerakan jari | tidak ada |
| Repetisi | 1–2 putaran |
| Durasi | ≈ 0.9–1.6 s |
| Kedua tangan | tidak (varian dua tangan dicatat terpisah) |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Ekspresi | mengharap, alis naik, kontak mata langsung |
| Mulut | netral; kadang terbuka sedikit |
| Kepala | condong ke depan (memohon) |
| Mengubah makna? | Intensitas permohonan berubah; bukan pembeda leksikal |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | DisabilitasKu (Tolong) |
| Mendemonstrasikan gerakan? | Tidak (teks + thumbnail statis) |
| Kompatibilitas regional | Tidak diketahui |
| Keyakinan | 0.7 |

**Catatan produksi.** Karena `TOLONG` dan `MAAF` hanya berbeda pada tangan, protokol wajib merekam keduanya **berpasangan dalam satu sesi** dengan penutur yang sama. Kalau tidak, variasi antar-penutur akan lebih besar daripada perbedaan antar-kelas, dan model akan mempelajari identitas penutur, bukan isyarat.

---

### 3.5 `YA`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | ya |
| Gloss BISINDO | `YA` |
| Makna semantik | afirmasi, persetujuan |
| Konteks | menjawab pertanyaan, menyetujui ajakan |
| Variasi regional | Di banyak bahasa isyarat, afirmasi dilakukan **hanya** dengan anggukan tanpa gerak tangan. Varian kepalan-didorong adalah bentuk leksikal tambahan; keduanya harus dicatat sebagai sub-varian, bukan dirata-ratakan |
| Sumber | DisabilitasKu ("Kepalkan tangan dan anggukkan ke depan") |
| Status | `VERIFIED-DICT` |
| Keyakinan | Sedang — deskripsi satu baris, dan "anggukkan" ambigu (kepala atau tangan) |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | kanan |
| Jumlah tangan | 1 |
| Handshape | `FIST_A` |
| Konfigurasi jari | tertekuk penuh |
| Ibu jari | melintang di depan falang |
| Orientasi telapak | `TOWARD_SIGNER` atau `DOWN` (bervariasi) |
| Orientasi pergelangan | `FLEXED` saat mendorong |
| Status jari | closed |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi | `Z8 CHEST_UPPER` sampai `Z10 NEUTRAL_SPACE` |
| Relasi tubuh | di depan dada, tidak menyentuh |
| Lateralitas | garis tengah |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | kepalan di depan dada |
| Posisi akhir | kepalan maju ± 10–15 cm dari posisi awal |
| Arah | `FORWARD` (menjauh dari tubuh) |
| Trajektori | garis lurus pendek; **bukan** lingkaran (pembeda dari `MAAF`) |
| Rotasi pergelangan | tidak ada |
| Gerakan jari | tidak ada |
| Repetisi | 1–2 dorongan pendek |
| Durasi | ≈ 0.4–0.8 s |
| Kedua tangan | tidak |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Kepala | **anggukan** — pada banyak penutur ini wajib, bukan opsional |
| Ekspresi | netral–positif |
| Alis | netral atau naik sekali |
| Mengubah makna? | **Ya, berpotensi.** Tanpa anggukan, isyarat bisa terbaca sebagai dorongan/netral. Anotasi wajib mencatat `head_nod: true/false` |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | DisabilitasKu (Ya) |
| Mendemonstrasikan gerakan? | Tidak |
| Kompatibilitas regional | Tidak diketahui |
| Keyakinan | 0.55 — perlu konfirmasi apakah "angguk" merujuk pada kepala, tangan, atau keduanya |

**Catatan produksi.** Ini kelas dengan **risiko label noise tertinggi**: tiga penutur bisa melakukan tiga hal berbeda (angguk saja, kepalan saja, keduanya). Sebelum rekam massal, minta satu penutur memperagakan 5 kali dan sepakati definisi operasional. Tanpa itu, akurasi kelas `YA` tidak akan pernah stabil.

---

### 3.6 `TIDAK`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | tidak |
| Gloss BISINDO | `TIDAK` |
| Makna semantik | negasi, penolakan |
| Konteks | menjawab negatif, menolak, mengoreksi |
| Variasi regional | Negasi BISINDO sangat bervariasi antar-kota dan antar-penutur; Palfreyman (2019) menunjukkan negasi gramatikal melibatkan komponen manual **dan** non-manual secara sistematis. Varian: telunjuk kiri–kanan, telapak menolak, dan gelengan kepala saja |
| Sumber | DisabilitasKu ("Jari telunjuk digerakkan ke kiri dan kanan"); Palfreyman (2019) untuk konteks gramatikal |
| Status | `VERIFIED-DICT` |
| Keyakinan | Sedang-tinggi untuk varian telunjuk; rendah untuk klaim cakupan |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | kanan |
| Jumlah tangan | 1 |
| Handshape | `INDEX_1` |
| Konfigurasi jari | telunjuk ekstensi; tengah, manis, kelingking tertekuk; ibu jari menekuk di depan falang tengah |
| Ibu jari | fleksi, menempel sisi telunjuk |
| Orientasi telapak | `TOWARD_LEFT` (telapak menghadap ke dalam, bila tangan kanan) |
| Orientasi pergelangan | `NEUTRAL` dengan deviasi ulnar/radial bergantian |
| Status jari | extended (1), closed (3) |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi | `Z10 NEUTRAL_SPACE`, setinggi dada–bahu, ± 20–30 cm di depan tubuh |
| Relasi tubuh | di luar garis tubuh, tidak menyentuh |
| Lateralitas | bergeser sedikit ke sisi dominan |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | telunjuk terangkat di depan dada |
| Posisi akhir | kembali ke posisi tengah setelah 2–3 ayunan |
| Arah | `LATERAL` bolak-balik (kiri–kanan) pada bidang frontal |
| Trajektori | osilasi horizontal, amplitudo ± 0.15–0.25 × shoulder_width |
| Rotasi pergelangan | rotasi ringan pada sumbu lengan bawah mengikuti ayunan |
| Gerakan jari | tidak ada |
| Repetisi | 2–3 (jarang 1) |
| Durasi | ≈ 0.6–1.2 s |
| Kedua tangan | tidak |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Kepala | **gelengan** (head shake) sering ko-okuren dan pada sebagian penutur wajib |
| Alis | menurun/berkerut |
| Mulut | dapat menutup rapat atau sudut turun |
| Mengubah makna? | Ya. Negasi BISINDO bergantung pada kombinasi manual + non-manual; `head_shake: true/false` wajib dianotasi |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | DisabilitasKu (Tidak); Palfreyman (2019), bab 6 "The grammatical domain of negation" |
| Mendemonstrasikan gerakan? | DisabilitasKu: tidak. Palfreyman: mendemonstrasikan negasi dalam ujaran spontan, tetapi bukan entri leksikal `TIDAK` |
| Kompatibilitas regional | Palfreyman mencakup Solo, Makassar, dan Singaraja (Bali) — relevan untuk variasi, bukan untuk bentuk Denpasar spesifik |
| Keyakinan | 0.7 |

**Catatan produksi.** Rekam **dua kondisi**: (1) `TIDAK` terisolasi, (2) `TIDAK` sebagai jawaban atas pertanyaan (konteks percakapan). Kondisi 2 menghasilkan gelengan yang lebih natural. Simpan sebagai `context: isolated` vs `context: elicited_response`, jangan dicampur dalam satu split.

---

### 3.7 `SAYA`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | saya |
| Gloss BISINDO | `SAYA` |
| Makna semantik | pronomina persona pertama tunggal |
| Konteks | memperkenalkan diri, menunjuk diri, menyatakan kepemilikan |
| Variasi regional | Bentuk titik-dada hampir universal di BISINDO; varian "telapak ke dada" juga ada dan biasanya menandai penekanan/emosi, bukan pronomina netral |
| Sumber | DisabilitasKu ("Jari telunjuk menunjuk ke dada sendiri"); WL-BISINDO (kelas `Saya`) |
| Status | `VERIFIED-DICT` |
| Keyakinan | Tinggi |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | kanan |
| Jumlah tangan | 1 |
| Handshape | `INDEX_1` |
| Konfigurasi jari | telunjuk ekstensi, tiga jari tertekuk, ibu jari fleksi |
| Ibu jari | menekuk di depan falang tengah |
| Orientasi telapak | `TOWARD_SIGNER` (telapak menghadap dada sendiri) |
| Orientasi pergelangan | `NEUTRAL` |
| Status jari | extended (1), closed (3) |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi awal | `Z10 NEUTRAL_SPACE` |
| Lokasi akhir | `Z8 CHEST_UPPER`, ujung telunjuk ± 3–8 cm dari sternum |
| Relasi tubuh | kontak atau hampir kontak dengan dada; telunjuk mengarah ke tubuh |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | tangan di depan dada |
| Posisi akhir | telunjuk menyentuh/mendekati dada |
| Arah | `TOWARD_BODY` (menuju penutur, menjauh dari kamera) |
| Trajektori | garis pendek, kadang tanpa gerak sama sekali (isyarat statis) |
| Rotasi pergelangan | tidak ada |
| Gerakan jari | tidak ada |
| Repetisi | 1; dapat diulang 2× untuk penekanan |
| Durasi | ≈ 0.3–0.8 s |
| Kedua tangan | tidak |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Ekspresi | netral |
| Kepala | netral; kadang dagu terangkat untuk penekanan |
| Mengubah makna? | Tidak untuk bentuk dasar |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | DisabilitasKu (Saya); Kindy, Leonali & Lucky (2025) — WL-BISINDO memuat kelas `Saya` |
| Mendemonstrasikan gerakan? | WL-BISINDO: ya, video tersedia (varian Banten). DisabilitasKu: tidak |
| Kompatibilitas regional | Varian Banten ≠ otomatis Denpasar; bentuk titik-dada diperkirakan sama, tetapi **belum diverifikasi** |
| Keyakinan | 0.85 |

**Catatan produksi — jebakan kamera.** `SAYA` mengarah **menjauh** dari kamera. Dalam proyeksi 2D frontal, telunjuk yang menunjuk ke dada dan telunjuk yang menunjuk ke kamera (`KAMU`) menghasilkan siluet yang mirip. Diskriminator yang dapat diandalkan: (1) jarak ujung telunjuk ke sternum mengecil pada `SAYA`, membesar pada `KAMU`; (2) nilai `z` relatif (world landmark) berubah tanda; (3) panjang proyeksi telunjuk memendek drastis pada `KAMU` (foreshortening). Model **wajib** menerima fitur jarak relasional, bukan hanya koordinat mentah.

---

### 3.8 `KAMU`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | kamu |
| Gloss BISINDO | `KAMU` |
| Makna semantik | pronomina persona kedua tunggal |
| Konteks | menunjuk lawan bicara, bertanya tentang orang lain yang hadir |
| Variasi regional | Titik ke lawan bicara; bila lawan bicara tidak hadir, arah menunjuk ruang/netral. Varian "telapak terbuka ke arah orang" menandai jamak/sopan |
| Sumber | DisabilitasKu ("Jari telunjuk menunjuk ke lawan bicara") |
| Status | `VERIFIED-DICT` |
| Keyakinan | Tinggi untuk makna; sedang untuk bentuk dataset |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | kanan |
| Jumlah tangan | 1 |
| Handshape | `INDEX_1` |
| Konfigurasi jari | telunjuk ekstensi, tiga jari tertekuk, ibu jari fleksi |
| Ibu jari | menekuk |
| Orientasi telapak | `TOWARD_LEFT` (telapak menghadap ke dalam) atau `DOWN`, bervariasi |
| Orientasi pergelangan | `NEUTRAL` |
| Status jari | extended (1), closed (3) |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi | `Z10 NEUTRAL_SPACE`, setinggi dada |
| Relasi tubuh | telunjuk mengarah keluar dari tubuh, ke arah lawan bicara/kamera |
| Kedalaman | ujung jari lebih dekat ke kamera daripada pergelangan |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | tangan di depan dada |
| Posisi akhir | telunjuk terentang ke depan, dipertahankan sebentar (hold) |
| Arah | `FORWARD` (menjauh dari penutur, menuju kamera) |
| Trajektori | garis lurus pendek, sering hanya sebuah **hold** tanpa perpindahan berarti |
| Rotasi pergelangan | tidak ada |
| Gerakan jari | tidak ada |
| Repetisi | 1, kadang 2 untuk penekanan |
| Durasi | ≈ 0.4–0.9 s |
| Kedua tangan | tidak |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Kontak mata | langsung ke lawan bicara — fitur pragmatis penting |
| Alis | netral atau naik (mengarahkan perhatian) |
| Kepala | dapat sedikit mendongak |
| Mengubah makna? | Arah pandangan membantu disambiguasi, tetapi tidak leksikal |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | DisabilitasKu (Kamu) |
| Mendemonstrasikan gerakan? | Tidak |
| Kompatibilitas regional | Tidak diketahui |
| Keyakinan | 0.75 |

**Catatan produksi.** Dalam rekaman frontal, "lawan bicara" adalah kamera. Ini menciptakan artefak: penutur akan menunjuk **tepat ke lensa**, sehingga model bisa belajar "menunjuk kamera = KAMU" — benar untuk dataset, salah untuk dunia nyata. Mitigasi: instruksikan penutur menunjuk ke arah **wajah operator** yang berdiri sedikit di samping kamera (10–15°), dan catat `pointing_target: off_axis`. Tambahkan field `camera_relative_artifact_risk: high` pada metadata kelas ini.

---

### 3.9 `NAMA`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | nama |
| Gloss BISINDO | `NAMA` |
| Makna semantik | nama (orang, tempat, benda) |
| Konteks | perkenalan, menanyakan nama, merujuk nama diri |
| Variasi regional | Bentuk dua jari mengetuk dahi lazim di kawasan Asia Tenggara dan mirip isyarat `NAME` pada ASL/MSL. Di Denpasar, varian ini perlu dikonfirmasi; varian "telunjuk mengetuk dahi" juga beredar dan **berbeda** dari `NAMA` dua jari |
| Sumber | DisabilitasKu ("Jari telunjuk dan tengah mengetuk dahi") |
| Status | `VERIFIED-DICT` |
| Keyakinan | Sedang-tinggi untuk handshape; sedang untuk jumlah ketukan |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | kanan |
| Jumlah tangan | 1 |
| Handshape | `TWO_H` |
| Konfigurasi jari | telunjuk & tengah ekstensi dan rapat; manis & kelingking tertekuk; ibu jari menekuk menahan jari manis |
| Ibu jari | fleksi, menempel sisi jari manis |
| Orientasi telapak | `TOWARD_SIGNER` (punggung jari menghadap dahi) |
| Orientasi pergelangan | `FLEXED` saat kontak, `NEUTRAL` saat lepas |
| Status jari | extended (2), closed (2) |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi | `Z5 FOREHEAD`, sisi dominan dahi, ± 2–5 cm di atas alis |
| Relasi tubuh | kontak ringan dengan dahi; jarak `dist(tip_8, forehead_10) < 0.2 × shoulder_width` |
| Lateralitas | sedikit ke sisi dominan dari garis tengah |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | dua jari di depan dahi |
| Posisi akhir | dua jari kembali ke depan dahi setelah ketukan |
| Arah | `TOWARD_BODY` lalu `AWAY` (osilasi kecil, amplitudo 3–6 cm) |
| Trajektori | garis pendek tegak lurus dahi; gerakan dominan adalah **kontak–lepas**, bukan perpindahan besar |
| Rotasi pergelangan | `FLEXED → NEUTRAL` per ketukan |
| Gerakan jari | tidak ada; dua jari tetap rapat |
| Repetisi | 2 ketukan (kadang 1) |
| Durasi | ≈ 0.6–1.2 s |
| Kedua tangan | tidak |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Ekspresi | netral, alis sedikit naik (mengajukan pertanyaan) bila dipakai bertanya |
| Mulut | netral |
| Kepala | netral; kadang sedikit menunduk mengikuti ketukan |
| Mengubah makna? | Alis naik mengubah fungsi menjadi pertanyaan ("siapa namamu?") — **anotasi `brow_raise` wajib** |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | DisabilitasKu (Nama) |
| Mendemonstrasikan gerakan? | Tidak (teks + thumbnail) |
| Kompatibilitas regional | Tidak diketahui; bentuk ini juga dipakai di Malaysia (BIM) — kemungkinan difusi historis, bukan bukti varian Bali |
| Keyakinan | 0.7 |

**Catatan produksi.** Risiko kontaminasi **name sign**: setelah isyarat `NAMA`, penutur sering otomatis melanjutkan dengan isyarat nama dirinya. Instruksi eksplisit: "peragakan hanya kata NAMA, lalu berhenti dan turunkan tangan". Take yang mengandung name sign **dibuang**, bukan dipotong — pemotongan otomatis menghasilkan boundary yang salah dan mengajari model bahwa `NAMA` diikuti gerakan acak.

---

### 3.10 `TEMAN`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | teman |
| Gloss BISINDO | `TEMAN` |
| Makna semantik | teman, sahabat, rekan |
| Konteks | memperkenalkan teman, merujuk relasi sosial |
| Variasi regional | **Tidak diketahui.** Deskripsi "dua jari saling mengait" berasal dari panduan non-akademik dan tidak dapat diverifikasi. Varian dua tangan menggenggam, atau `TEMAN` yang dibedakan dari `SAUDARA`, sangat mungkin ada |
| Sumber | WL-BISINDO (kelas `Teman`, tanpa deskripsi); panduan non-akademik (deskripsi) |
| Status | `NEEDS VALIDATION` |
| Keyakinan | Rendah (0.35) |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | kanan (kandidat) |
| Jumlah tangan | 2 (kandidat) |
| Handshape | `UNKNOWN` — kandidat `CROSS_2` atau `PINCH` |
| Konfigurasi jari | belum terverifikasi |
| Ibu jari | belum terverifikasi |
| Orientasi telapak | belum terverifikasi |
| Orientasi pergelangan | belum terverifikasi |
| Status jari | belum terverifikasi |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi | `Z8 CHEST_UPPER` (kandidat) |
| Relasi tubuh | kedua tangan di depan dada, saling mendekat |
| Kedalaman | belum terverifikasi |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | dua tangan berjauhan di depan dada (kandidat) |
| Posisi akhir | dua jari/dua tangan bertaut |
| Arah | `INWARD` (saling mendekat) |
| Trajektori | dua lintasan berlawanan yang bertemu di garis tengah |
| Rotasi pergelangan | belum terverifikasi |
| Gerakan jari | kandidat: jari mengait |
| Repetisi | 1 (kandidat) |
| Durasi | belum terukur |
| Kedua tangan | **simultan** (kandidat) |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Ekspresi | netral–ramah |
| Kepala | netral |
| Mengubah makna? | Tidak diketahui |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | Kindy, Leonali & Lucky (2025) — kelas `Teman` pada WL-BISINDO (video tersedia di Kaggle, varian Banten) |
| Mendemonstrasikan gerakan? | **Ya, bila video WL-BISINDO diakses.** Ini satu-satunya kelas di antara 15 yang punya bukti visual publik — tetapi varian Banten |
| Kompatibilitas regional | Tidak diketahui untuk Denpasar. Jangan asumsikan sama |
| Keyakinan | 0.35 (deskripsi), 0.9 (keberadaan kelas) |

**Protokol pengisian.** Sebelum entri ini boleh dipakai: (1) tonton video WL-BISINDO kelas `Teman`, catat deskripsi objektif; (2) minta penutur Denpasar memperagakan **tanpa** melihat video tersebut (hindari priming); (3) bandingkan; (4) bila berbeda, buat `TEMAN@DPS` sebagai varian terpisah dan simpan keduanya dengan field `region`. Jangan memilih salah satu sebagai "yang benar" — keduanya benar di komunitasnya.

---

### 3.11 `MAKAN`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | makan |
| Gloss BISINDO | `MAKAN` |
| Makna semantik | aktivitas makan |
| Konteks | mengajak makan, menyatakan sudah makan, membicarakan makanan |
| Variasi regional | Varian satu tangan (dominan) dan dua tangan (kedua tangan menyuap) beredar. Varian "tangan ke mulut berkali-kali" vs "sekali" juga ada dan menandai aspek (sedang makan vs akan makan) |
| Sumber | DisabilitasKu ("Gerakan tangan seperti menyuap makanan ke mulut"); WL-BISINDO (kelas `Makan`) |
| Status | `VERIFIED-DICT` |
| Keyakinan | Tinggi untuk pola umum; sedang untuk handshape spesifik |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | kanan |
| Jumlah tangan | 1 (varian 2 dicatat) |
| Handshape | `PINCH` longgar atau `CUP_C` — tangan seperti memegang makanan/bulir nasi |
| Konfigurasi jari | jari-jari melengkung ke dalam, ujung jari berkumpul di depan ibu jari |
| Ibu jari | berhadapan dengan ujung telunjuk–tengah |
| Orientasi telapak | `TOWARD_SIGNER` atau `UP` |
| Orientasi pergelangan | `FLEXED` saat mendekat mulut |
| Status jari | bent, sebagian closed |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi awal | `Z10 NEUTRAL_SPACE`, setinggi dada bawah |
| Lokasi akhir | `Z1 MOUTH`, ± 2–5 cm dari bibir |
| Relasi tubuh | lintasan menuju mulut; tangan tidak menutupi seluruh wajah |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | tangan di depan perut/dada |
| Posisi akhir | tangan di depan mulut |
| Arah | `UPWARD` + `FORWARD` (diagonal menuju mulut) |
| Trajektori | busur dari bawah ke atas, mendekati wajah dari sisi dominan (bukan lurus dari depan) |
| Rotasi pergelangan | `SUPINATED → NEUTRAL` (telapak berputar menghadap mulut) |
| Gerakan jari | jari menutup sedikit saat mendekat (gerakan menggenggam) |
| Repetisi | 1–3 kali (2 paling umum) |
| Durasi | ≈ 0.8–1.6 s |
| Kedua tangan | tidak (varian 2 tangan: simultan) |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Ekspresi | netral; dapat disertai mulut terbuka sedikit |
| Mulut | kadang gerakan mengunyah — **bukan** leksikal, jangan dijadikan fitur |
| Kepala | sedikit mundur saat tangan mendekat (menghindar reflek) |
| Mengubah makna? | Tidak |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | DisabilitasKu (Makan); WL-BISINDO kelas `Makan` |
| Mendemonstrasikan gerakan? | WL-BISINDO: ya (video, Banten). DisabilitasKu: tidak |
| Kompatibilitas regional | Perlu verifikasi Denpasar |
| Keyakinan | 0.8 |

**Catatan produksi.** `MAKAN` menguji **occlusion wajah parsial**: tangan masuk ke zona `Z1 MOUTH` dan menutupi bibir bawah. Pastikan tidak ada cincin/gelang yang memantulkan cahaya di area itu, dan instruksikan penutur tidak menempelkan tangan ke wajah.

---

### 3.12 `MINUM`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | minum |
| Gloss BISINDO | `MINUM` |
| Makna semantik | aktivitas minum |
| Konteks | menawarkan minuman, menyatakan sedang minum |
| Variasi regional | Varian "memegang gelas" dan varian "tangan seperti menenggak" ada. Perbedaan ini bermakna (objek eksplisit vs aksi), jangan digabung |
| Sumber | DisabilitasKu ("Gerakan tangan seperti memegang gelas ke mulut") |
| Status | `VERIFIED-DICT` |
| Keyakinan | Tinggi untuk pola; sedang untuk handshape |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | kanan |
| Jumlah tangan | 1 |
| Handshape | `CUP_C` (jari melengkung membentuk silinder gelas) |
| Konfigurasi jari | empat jari melengkung mengelilingi ruang imajiner; tidak menggenggam penuh |
| Ibu jari | ekstensi ke samping, membentuk sisi lain gelas |
| Orientasi telapak | `TOWARD_LEFT` (telapak menghadap ke dalam) |
| Orientasi pergelangan | `NEUTRAL → EXTENDED` saat mengangkat |
| Status jari | bent, spread ringan |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi awal | `Z10 NEUTRAL_SPACE`, setinggi dada |
| Lokasi akhir | `Z1 MOUTH`, gelas imajiner menyentuh bibir bawah |
| Relasi tubuh | lintasan vertikal dekat garis tengah tubuh |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | tangan di depan dada, membentuk silinder |
| Posisi akhir | tangan di depan mulut, pergelangan terangkat |
| Arah | `UPWARD`, sedikit `FORWARD` |
| Trajektori | garis hampir vertikal; **tidak** menyapu dari samping seperti `MAKAN` |
| Rotasi pergelangan | `SUPINATED` ringan saat mengangkat (menyesuaikan gelas) |
| Gerakan jari | tidak ada; bentuk `CUP_C` dipertahankan |
| Repetisi | 1 (kadang 2) |
| Durasi | ≈ 0.9–1.5 s |
| Kedua tangan | tidak |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Kepala | sedikit mendongak (menenggak) — ko-artikulasi kuat, sering wajib |
| Mulut | dapat terbuka |
| Mengubah makna? | Mendongak memperkuat "sedang minum"; tanpa itu isyarat bisa terbaca sebagai "memberi gelas" |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | DisabilitasKu (Minum) |
| Mendemonstrasikan gerakan? | Tidak |
| Kompatibilitas regional | Tidak diketahui |
| Keyakinan | 0.75 |

**Catatan produksi.** Pasangan rawan dengan `MAKAN`: keduanya berakhir di mulut. Pembeda andal: **handshape** (`CUP_C` vs `PINCH`) dan **bentuk lintasan** (vertikal vs diagonal dari samping). Rekam berpasangan dalam satu sesi.

---

### 3.13 `AIR`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | air |
| Gloss BISINDO | `AIR` |
| Makna semantik | air (zat), air minum |
| Konteks | meminta air, membicarakan air/hujan/banjir |
| Variasi regional | **Tidak diketahui sama sekali.** Tidak ada deskripsi gerak yang dapat diverifikasi dari sumber yang tersedia |
| Sumber | WL-BISINDO (kelas `Air` ada, tanpa deskripsi gerak) |
| Status | `NEEDS VALIDATION` |
| Keyakinan | 0.0 untuk deskripsi gerak; 0.9 untuk keberadaan kelas |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | `null` (belum terverifikasi) |
| Jumlah tangan | `null` |
| Handshape | `UNKNOWN` |
| Konfigurasi jari | `null` |
| Ibu jari | `null` |
| Orientasi telapak | `null` |
| Orientasi pergelangan | `null` |
| Status jari | `null` |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi | `null` |
| Relasi tubuh | `null` |
| Kedalaman | `null` |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | `null` |
| Posisi akhir | `null` |
| Arah | `null` |
| Trajektori | `null` |
| Rotasi pergelangan | `null` |
| Gerakan jari | `null` |
| Repetisi | `null` |
| Durasi | `null` |
| Kedua tangan | `null` |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Semua field | `null` sampai demonstrasi direkam |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | Kindy, Leonali & Lucky (2025), WL-BISINDO — video kelas `Air` tersedia (Banten) |
| Mendemonstrasikan gerakan? | Ya, untuk varian Banten. **Bukan** bukti varian Denpasar |
| Kompatibilitas regional | Tidak diketahui |
| Keyakinan | 0.0 |

**Protokol pengisian (wajib, sebelum kelas ini boleh masuk training set).**

1. Tonton video WL-BISINDO `Air`, tulis deskripsi objektif (handshape, lokasi, arah) tanpa menyalin istilah.
2. Sesi elisitasi dengan penutur Denpasar, **tanpa** memperlihatkan video Banten lebih dulu.
3. Rekam 5 demonstrasi; isi field B–E dari rekaman, bukan dari dugaan.
4. Bila hasil Denpasar berbeda dari Banten: dua entri terpisah (`AIR@DPS`, `AIR@BTN`), masing-masing dengan `region`.
5. Bila penutur memberi lebih dari satu bentuk (mis. "air minum" vs "air hujan"), catat sebagai `sense_variants` — **jangan** rata-ratakan menjadi satu label.

> **Peringatan eksplisit.** Jangan mengasumsikan `AIR` = `MINUM` tanpa gerakan tambahan, dan jangan mengisi field dari pola lintas-bahasa isyarat. Kedua jalan itu menghasilkan label yang tampak masuk akal dan salah secara linguistik — kesalahan yang paling mahal karena tidak terdeteksi sampai evaluasi dengan penutur asli.

---

### 3.14 `BELAJAR`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | belajar |
| Gloss BISINDO | `BELAJAR` |
| Makna semantik | aktivitas belajar, mempelajari sesuatu |
| Konteks | membicarakan sekolah, tugas, proses menguasai keterampilan |
| Variasi regional | **Tidak diketahui.** Domain sekolah paling rawan kontaminasi SIBI (lihat §1.2), sehingga varian yang muncul dalam sesi bisa jadi bentuk SIBI, bukan BISINDO |
| Sumber | WL-BISINDO (kelas `Belajar`, tanpa deskripsi) |
| Status | `NEEDS VALIDATION` |
| Keyakinan | 0.0 untuk deskripsi; 0.9 untuk keberadaan kelas |

**B–E. Konfigurasi, posisi, gerakan, non-manual**

Seluruh field `null` sampai demonstrasi direkam. Isi mengikuti checklist §3.14.F.

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | WL-BISINDO kelas `Belajar` (video, Banten) |
| Mendemonstrasikan gerakan? | Ya untuk Banten; tidak untuk Denpasar |
| Kompatibilitas regional | Tidak diketahui |
| Keyakinan | 0.0 |

**Protokol elisitasi khusus (karena risiko SIBI).** Tiga langkah, berurutan:

1. **Pertanyaan konteks natural:** "Kalau kamu cerita ke teman Tuli, 'aku sedang belajar buat ujian', isyaratnya bagaimana?" — bukan "apa isyarat BELAJAR?"
2. **Kontras register:** minta penutur memperagakan versi yang ia pakai **di sekolah** dan versi yang ia pakai **dengan teman Tuli**. Bila berbeda, rekam keduanya dan beri `register: school` vs `register: peer`. Dataset GESTUS memakai `peer` sebagai default.
3. **Cek jumlah isyarat:** bila penutur mengeja B-E-L-A-J-A-R atau memecah menjadi `BELAJAR` + `ILMU`, catat `production_type: fingerspelled` atau `compound`. Jangan dipaksa menjadi satu kelas.

---

### 3.15 `SEKOLAH`

**A. Identitas isyarat**

| Field | Nilai |
|---|---|
| Kata Indonesia | sekolah |
| Gloss BISINDO | `SEKOLAH` |
| Makna semantik | sekolah (institusi/tempat) |
| Konteks | membicarakan tempat, aktivitas sekolah, asal sekolah |
| Variasi regional | Deskripsi "seperti membuka buku" berasal dari satu kamus daring. Di Bali, isyarat sekolah dapat dipengaruhi SIBI karena SLB memakai SIBI sebagai bahasa pengantar (Wedayanti dkk., 2021). Varian ejaan jari juga mungkin |
| Sumber | DisabilitasKu ("Gerakan tangan seperti membuka buku") |
| Status | `NEEDS VALIDATION` |
| Keyakinan | 0.4 |

**B. Konfigurasi tangan**

| Field | Nilai |
|---|---|
| Tangan dominan | keduanya (simetris) |
| Jumlah tangan | 2 |
| Handshape | `FLAT_B` pada kedua tangan (kandidat) |
| Konfigurasi jari | empat jari rapat & ekstensi, ibu jari menempel telapak |
| Ibu jari | adduksi |
| Orientasi telapak | `UP` (telapak menghadap atas, seperti menopang buku) |
| Orientasi pergelangan | `NEUTRAL`, lalu `EXTENDED` |
| Status jari | extended, closed (rapat) |

**C. Posisi spasial**

| Field | Nilai |
|---|---|
| Lokasi | `Z8 CHEST_UPPER`, kedua tangan di depan dada, berdampingan |
| Relasi tubuh | kedua tangan sejajar, jarak awal saling menempel di sisi ulnar |
| Kedalaman | ± 20–25 cm di depan dada |

**D. Gerakan**

| Field | Nilai |
|---|---|
| Posisi awal | dua telapak rapat/berdampingan, menghadap atas |
| Posisi akhir | dua telapak terbuka ke samping, seperti buku terbuka |
| Arah | `OUTWARD` (kedua tangan membuka ke lateral, simetris) |
| Trajektori | dua busur cermin; sumbu rotasi di pergelangan masing-masing |
| Rotasi pergelangan | `SUPINATED → NEUTRAL` pada keduanya |
| Gerakan jari | tidak ada |
| Repetisi | 1 |
| Durasi | ≈ 0.7–1.2 s |
| Kedua tangan | **simultan & simetris** |

**E. Fitur non-manual**

| Fitur | Nilai |
|---|---|
| Ekspresi | netral |
| Kepala | netral |
| Mengubah makna? | Tidak diketahui |

**F. Referensi visual**

| Item | Nilai |
|---|---|
| Rujukan | DisabilitasKu (Sekolah) — satu baris, tanpa video |
| Mendemonstrasikan gerakan? | Tidak |
| Kompatibilitas regional | Tidak diketahui; risiko SIBI tinggi |
| Keyakinan | 0.4 |

**Catatan produksi.** `SEKOLAH` adalah satu-satunya kelas **simetris dua tangan** di set ini (selain `TEMAN`). Ini penting untuk evaluasi: bila model berlatih pada data di mana kedua tangan selalu simetris, ia bisa belajar "dua tangan simetris = SEKOLAH" dan gagal pada `TEMAN` yang asimetris. Sertakan minimal 3 take di mana satu tangan bergerak lebih dulu.

---

### 3.16 Pasangan rawan dan fitur pembeda

Tabel ini adalah kontrak antara anotasi linguistik dan rekayasa fitur. Setiap pasangan di bawah **harus** bisa dibedakan oleh fitur yang disebut; bila tidak, tambahkan fitur atau tambahkan data.

| Pasangan | Kemiripan | Pembeda utama | Fitur yang dipakai | Risiko |
|---|---|---|---|---|
| `MAAF` vs `TOLONG` | lokasi dada, lintasan melingkar | handshape (`FIST_A` vs `OPEN_5`) | 15 sudut jari, 5 rasio ekstensi, jarak antar-ujung jari | **Tinggi** — lintasan hampir identik |
| `MAKAN` vs `MINUM` | keduanya berakhir di mulut | handshape + bentuk lintasan (diagonal vs vertikal) | `CUP_C` vs `PINCH`; sudut vektor lintasan | Tinggi |
| `SAYA` vs `KAMU` | handshape identik (`INDEX_1`) | arah & titik akhir relatif tubuh | jarak telunjuk–sternum, `z` relatif, rasio foreshortening | **Tinggi** — 2D frontal lemah |
| `YA` vs `MAAF` | handshape sama, area dada | lintasan lurus vs sirkular | straightness ratio, kelengkungan, net displacement | Sedang |
| `TIDAK` vs `HALO` | keduanya osilasi lateral | handshape (`INDEX_1` vs `OPEN_5`) + lokasi (dada vs samping kepala) | jarak ke bahu, jumlah jari ekstensi | Rendah |
| `NAMA` vs `TERIMA_KASIH` | keduanya menyentuh wajah | titik kontak (dahi vs dagu/bibir) + jumlah jari | jarak ke landmark 10 vs 152; jumlah jari ekstensi | Sedang |
| `SEKOLAH` vs `TEMAN` | dua tangan di depan dada | simetri vs konvergensi | korelasi lintasan L/R; jarak antar-pergelangan | Sedang |
| `AIR` vs `MINUM` | belum diketahui | tidak dapat ditentukan sebelum validasi | — | **Tidak diketahui** — blokir training |

**Implikasi untuk desain model.** Empat pasangan teratas tidak dapat dipisahkan oleh koordinat mentah yang di-pool; mereka butuh fitur relasional eksplisit (§5.5) dan/atau arsitektur yang mempertahankan struktur jari (bukan hanya rata-rata). Ini alasan teknis mengapa §5 tidak boleh dilewati dan mengapa baseline "flatten 553×3 lalu MLP" akan mengecewakan.

### 3.17 Skrip elisitasi untuk sesi validasi

Dipakai oleh linguist/koordinator saat bertemu penutur Tuli. Tujuannya mendapatkan produksi natural, bukan konfirmasi deskripsi kita (hindari bias konfirmasi).

**Urutan sesi (60–75 menit):**

1. **Pemanasan (10 menit).** Percakapan bebas. Tujuan: penutur nyaman, kamera tidak terasa.
2. **Elisitasi konteks (25 menit).** Untuk setiap kata, ajukan **situasi**, bukan kata: "Kamu datang ke rumah teman, ibunya buka pintu. Apa yang kamu isyaratkan?" Catat produksi, jangan koreksi.
3. **Kontras minimal (10 menit).** Minta penutur memperagakan pasangan dari §3.16 berurutan. Tanyakan: "Apa bedanya?" — jawaban penutur adalah ground truth.
4. **Cek variasi (10 menit).** "Kalau ke teman yang lebih tua / ke anak kecil / ke orang dengar, isyaratnya berubah?" Catat `register`.
5. **Konfirmasi deskripsi (10 menit).** Baru di sini tunjukkan deskripsi kita. Minta koreksi eksplisit: "Ini benar, hampir benar, atau salah?"
6. **Penutup (5 menit).** Tanyakan isyarat lain yang sering dipakai untuk makna yang sama (`synonyms`).

**Larangan:**

- Jangan memperlihatkan video Banten/kamus sebelum elisitasi (priming).
- Jangan mengoreksi produksi penutur di tengah sesi.
- Jangan meminta penutur "memperagakan pelan-pelan untuk kamera" pada sesi validasi — itu sesi rekam, bukan sesi validasi.
- Jangan mencatat "benar/salah"; catat **apa yang diproduksi** dan **apa yang dikoreksi**.

**Keluaran sesi:** (1) video sesi penuh (dengan izin), (2) lembar koreksi per kata, (3) daftar sinonim dan varian register, (4) catatan penutur tentang perbedaan Denpasar vs daerah lain yang ia ketahui.

---

## 4. Standar Anotasi

### 4.1 Parameter wajib per isyarat

Setiap video menghasilkan **satu** objek anotasi. Field yang tidak dapat diverifikasi diisi `null` dan dicatat alasannya di `notes`. Tidak ada field yang diisi dengan tebakan.

| Parameter | Tipe | Nilai yang diizinkan | Cara memperoleh |
|---|---|---|---|
| `gloss` | enum | 15 gloss §2 | dari desain eksperimen |
| `handshape` | enum | `OPEN_5`, `FLAT_B`, `FIST_A`, `INDEX_1`, `TWO_H`, `CUP_C`, `PINCH`, `CROSS_2`, `UNKNOWN` | observasi frame stroke |
| `handshape_non_dominant` | enum | idem + `NONE` | observasi |
| `palm_orientation` | enum | `TOWARD_CAMERA`, `AWAY_FROM_CAMERA`, `TOWARD_SIGNER`, `TOWARD_LEFT`, `TOWARD_RIGHT`, `UP`, `DOWN`, `DIAGONAL_*` | observasi + cek normal telapak |
| `wrist_orientation` | enum | `NEUTRAL`, `FLEXED`, `EXTENDED`, `ULNAR_DEVIATED`, `RADIAL_DEVIATED`, `PRONATED`, `SUPINATED` | observasi |
| `location` | enum | `Z0`–`Z10` (§2.1) | observasi, diverifikasi dengan jarak ternormalisasi |
| `movement_direction` | enum | `UP`, `DOWN`, `FORWARD`, `BACKWARD`, `LEFT`, `RIGHT`, `CIRCULAR_CW`, `CIRCULAR_CCW`, `STATIONARY`, `COMPOUND` | observasi |
| `trajectory` | enum | `LINEAR`, `ARC`, `CIRCLE`, `OSCILLATION`, `CONTACT_RELEASE`, `NONE` | observasi |
| `repetitions` | integer ≥ 0 | hitung aktual | hitung dari video |
| `duration_ms` | integer | durasi stroke saja | dari timestamp |
| `two_handed` | boolean | — | observasi |
| `hand_coordination` | enum | `SINGLE`, `SIMULTANEOUS_SYMMETRIC`, `SIMULTANEOUS_ASYMMETRIC`, `SEQUENTIAL`, `ALTERNATING` | observasi |
| `facial_expression` | enum | `NEUTRAL`, `SMILE`, `FROWN`, `BROW_RAISE`, `BROW_FURROW`, `MOUTH_OPEN`, `MOUTH_TENSE`, `OTHER` | observasi (boleh multi) |
| `head_movement` | enum | `NONE`, `NOD`, `SHAKE`, `TILT`, `TURN`, `OTHER` | observasi |
| `body_posture` | enum | `UPRIGHT`, `LEAN_FORWARD`, `LEAN_BACK`, `SHOULDER_RAISE`, `OTHER` | observasi |
| `meaning_changing_nonmanual` | boolean | — | penilaian linguist |
| `dominant_hand` | enum | `LEFT`, `RIGHT`, `BOTH`, `UNKNOWN` | dari metadata penutur |
| `context` | enum | `isolated`, `elicited_response`, `narrative` | dari protokol |
| `register` | enum | `peer`, `school`, `formal` | dari protokol |
| `confidence` | float 0–1 | — | penilaian anotator |
| `verification_status` | enum | 4 label §0.1 | dari §3 |
| `annotator_id` | string | — | wajib untuk audit |

### 4.2 Tier anotasi (kompatibel ELAN)

Empat tier, disimpan sebagai satu file `.eaf` untuk linguist dan satu JSON untuk pipeline:

| Tier | Tipe | Isi |
|---|---|---|
| `sign` | interval | satu interval per produksi isyarat, label = gloss |
| `phase` | interval (child of `sign`) | `prep`, `stroke`, `hold`, `recovery` |
| `hand` | interval | `L_ACTIVE`, `R_ACTIVE`, `BOTH`, `NONE` |
| `nonmanual` | interval | ekspresi/gerak kepala yang berubah selama isyarat |

Aturan: `phase` tidak boleh keluar dari batas `sign`; `sign` tidak boleh bertumpuk; setiap `sign` minimal punya satu `stroke` **atau** satu `hold`.

### 4.3 Disiplin `null`

- `null` berarti **tidak diketahui**, bukan "tidak ada". Untuk "tidak ada", pakai nilai eksplisit (`NONE`, `STATIONARY`, `repetitions: 0`).
- Setiap `null` pada field wajib memicu entri di `notes` dengan alasan: `not_observable`, `source_silent`, `awaiting_validation`.
- Rasio `null` per kelas dilaporkan di dataset card. Kelas dengan > 40% `null` pada field inti **tidak boleh** masuk training set.

### 4.4 Kesepakatan antar-anotator

Sebelum anotasi massal, dua anotator mengannotasi 30 video yang sama (2 per kelas). Target:

| Field | Metrik | Ambang minimum |
|---|---|---|
| `gloss` | Cohen's κ | ≥ 0.90 |
| `handshape` | Cohen's κ | ≥ 0.80 |
| `location` | Cohen's κ | ≥ 0.75 |
| `movement_direction` | Cohen's κ | ≥ 0.70 |
| batas `stroke` | selisih rata-rata | ≤ 3 frame (± 100 ms) |

Bila ambang tidak tercapai: perbaiki definisi operasional di §3, **bukan** melatih ulang anotator berkali-kali. Ketidaksepakatan biasanya menandakan definisi yang ambigu, bukan anotator yang buruk.

---

## 5. Spesifikasi MediaPipe Holistic

### 5.1 Anggaran landmark

| Komponen | Jumlah | Keterangan |
|---|---|---|
| Pose | 33 | termasuk 11/12 bahu, 13/14 siku, 15/16 pergelangan, 23/24 pinggul |
| Wajah | 478 | 468 mesh + 10 titik iris (butuh refine iris) |
| Tangan kiri | 21 | 0 pergelangan … 20 ujung kelingking |
| Tangan kanan | 21 | idem |
| **Total** | **553** | |

**Catatan versi — penting untuk reproduksibilitas.** Angka 553 hanya berlaku bila iris diaktifkan. Solusi Holistic lama (2020) mengembalikan **468** landmark wajah → total 543, dan dokumentasi lama menyebut "540+ keypoints". Bila pipeline memakai MediaPipe Tasks `HolisticLandmarker`, 478 sudah termasuk. Tulis versi library dan mode iris di `metadata/extraction_config.json`; tanpa itu, dataset tidak dapat direproduksi.

Selain 553 landmark gambar, API juga mengembalikan `pose_world_landmarks` (33 titik, satuan meter, origin di pinggul) dan opsional `face_blendshapes` (52 skor). Keduanya **tidak** dihitung dalam 553.

### 5.2 Peta indeks anatomi

**Tangan (21 titik, berlaku untuk kiri & kanan):**

```
            8   12  16  20        TIP
            |   |   |   |
            7   11  15  19        DIP
            |   |   |   |
            6   10  14  18        PIP
            |   |   |   |
       4    5   9   13  17        MCP
       |    |   |   |   |
       3    └───┴───┴───┘
       |        0 (wrist)
       2
       |
       1  (thumb CMC)

  thumb: 1 CMC, 2 MCP, 3 IP, 4 TIP
  index: 5 MCP, 6 PIP, 7 DIP, 8 TIP
  middle:9 MCP,10 PIP,11 DIP,12 TIP
  ring: 13 MCP,14 PIP,15 DIP,16 TIP
  pinky:17 MCP,18 PIP,19 DIP,20 TIP
```

**Pose (33 titik, indeks yang dipakai GESTUS):**

| Indeks | Titik | Dipakai untuk |
|---|---|---|
| 0 | hidung | origin wajah, arah hadap |
| 7, 8 | telinga kiri/kanan | lebar kepala, rotasi |
| 9, 10 | sudut mulut | zona `Z1` |
| 11, 12 | bahu kiri/kanan | **skala & origin tubuh** |
| 13, 14 | siku | sudut lengan, deteksi tangan terlipat |
| 15, 16 | pergelangan | fallback bila hand detector gagal |
| 23, 24 | pinggul | stabilitas postur |

> **Jebakan penamaan.** MediaPipe memberi label anatomis subjek, bukan sisi gambar. `left_shoulder` (11) bisa muncul di kanan layar bila subjek tidak di-mirror. Selalu verifikasi dengan uji cermin satu kali per setup kamera; jangan mengandalkan asumsi.

**Wajah (titik kunci untuk GESTUS):**

| Indeks | Titik | Dipakai untuk |
|---|---|---|
| 10 | dahi atas | zona `Z5`, jarak `NAMA` |
| 152 | dagu bawah | zona `Z0`, jarak `TERIMA_KASIH` |
| 1 | ujung hidung | origin wajah |
| 33 / 263 | sudut mata luar | lebar wajah, rotasi |
| 61 / 291 | sudut mulut | lebar mulut (senyum) |
| 13 / 14 | bibir dalam atas/bawah | bukaan mulut |
| 468–472 | iris kanan (468 = pusat) | arah pandang |
| 473–477 | iris kiri (473 = pusat) | arah pandang |

### 5.3 Konfigurasi ekstraksi

| Parameter | Nilai untuk dataset | Alasan |
|---|---|---|
| API | MediaPipe Tasks `HolisticLandmarker` | satu graf, timestamp konsisten |
| `running_mode` | `VIDEO` | frame diolah berurutan, tracking aktif |
| `model_complexity` | 1 (pose) | kompromi akurasi/latensi; 2 untuk subset validasi |
| `min_detection_confidence` | 0.5 | default; dinaikkan ke 0.6 bila banyak false hand |
| `min_tracking_confidence` | 0.5 | idem |
| `output_face_blendshapes` | `false` untuk dataset, `true` untuk eksperimen | biaya komputasi |
| `output_segmentation_mask` | `false` | tidak dipakai |
| timestamp | `frame_idx * (1000/fps)` ms, monoton naik | syarat `VIDEO` mode |
| Dekode video | PyAV/FFmpeg, `-vsync 0` | jangan biarkan FFmpeg membuang frame |

**Aturan emas:** ekstraksi dilakukan **sekali**, hasilnya disimpan sebagai `.npz` per video. Jangan mengekstraksi ulang saat training — hasilnya akan berbeda antar-run dan membuat eksperimen tidak reproducible.

### 5.4 Normalisasi tiga tingkat

Koordinat mentah MediaPipe adalah `x, y ∈ [0,1]` relatif terhadap gambar, `z` relatif terhadap origin pergelangan/pinggul dengan skala mendekati lebar gambar. Ini **bukan** satuan metrik. Tanpa normalisasi, model akan belajar jarak penutur ke kamera, bukan isyarat.

**Level 0 — mentah.** Simpan apa adanya untuk audit. Jangan dipakai training.

**Level 1 — body-centric (wajib).**

```
O = (p11 + p12) / 2                    # origin: titik tengah bahu
S = ||p11 - p12||                       # skala: lebar bahu
θ = atan2(p12.y - p11.y, p12.x - p11.x) # rotasi bahu
p' = R(-θ) · (p - O) / S
```

Hasil: translasi, skala, dan roll ternormalisasi. Bila penutur kidal dan dataset di-mirror, terapkan `x → -x` pada **semua** landmark termasuk wajah, dan catat `mirrored: true`.

**Level 2 — hand-centric (untuk fitur bentuk tangan).**

```
q' = (q - q0) / ||q0 - q9||
```

dengan `q0` = pergelangan tangan, `q9` = MCP jari tengah. Pembagi `||q0 - q9||` adalah **ukuran telapak**, sehingga tangan yang dekat kamera dan jauh kamera menghasilkan vektor yang sebanding.

**Level 3 — relasional (fitur interpretatif).** Lihat §5.5.

### 5.5 Fitur turunan dan kontribusinya

Setiap fitur harus punya alasan. Fitur yang tidak bisa dijelaskan kontribusinya ke salah satu pasangan di §3.16 sebaiknya dibuang — ia hanya menambah dimensi dan risiko overfit.

| Kode | Fitur | Rumus | Dimensi | Kontribusi |
|---|---|---|---|---|
| F1 | Landmark Level-1 | §5.4 | 553×3 = 1659 | dasar semua fitur |
| F2 | Sudut jari | `cos θ = (a·b)/(‖a‖‖b‖)`, `a = p_{j-1}-p_j`, `b = p_{j+1}-p_j` | 15/tangan | `MAAF` vs `TOLONG`; `INDEX_1` vs `OPEN_5` |
| F3 | Normal telapak | `n = normalize((q5-q0) × (q17-q0))` | 3/tangan | orientasi telapak, `TOLONG` vs `MAAF` |
| F4 | Rasio ekstensi jari | `e_f = ‖p_tip - p0‖ / ‖p9 - p0‖` | 5/tangan | handshape terkontrol (§3.0) |
| F5 | Sebaran ujung jari | jarak pasangan tip (4-8, 8-12, 12-16, 16-20) | 4/tangan | `OPEN_5` (renggang) vs `FLAT_B` (rapat) |
| F6 | Jarak tangan–wajah | `‖p_wrist - f_k‖ / S`, `f_k ∈ {10, 1, 152}` | 3/tangan | `NAMA` (dahi), `TERIMA_KASIH` (dagu), `MAKAN`/`MINUM` (mulut) |
| F7 | Jarak tangan–torso | `‖p_wrist - O‖ / S` | 1/tangan | `SAYA` (mengecil) vs `KAMU` (membesar) |
| F8 | Jarak antar-tangan | `‖p_L0 - p_R0‖ / S` | 1 | `SEKOLAH`/`TEMAN` vs satu tangan |
| F9 | Sudut lengan | sudut bahu–siku–pergelangan | 2 | tinggi artikulasi, `HALO` (terangkat) |
| F10 | Displacement | `Δp_t = p_t - p_{t-1}` | 553×3 | arah & kecepatan |
| F11 | Kecepatan | `v_t = Δp_t · fps` | 553×3 | fase gerak, repetisi |
| F12 | Percepatan | `a_t = v_t - v_{t-1}` | 553×3 | deteksi onset/offset stroke |
| F13 | Statistik lintasan | panjang, net displacement, `straightness = ‖net‖/path`, kelengkungan | 4/tangan | `MAAF` (sirkular) vs `YA` (lurus) |
| F14 | Jarak relatif z | `(p_wrist.z - O.z) / S` | 1/tangan | `SAYA` vs `KAMU` |
| F15 | Kehadiran | mask biner per komponen | 4 | penanganan landmark hilang |

**Catatan dimensi.** Beberapa pipeline publik melaporkan vektor 1.662 dimensi (mis. penelitian GRU BISINDO dengan MediaPipe Holistic). Angka itu konsisten dengan 543×3 + 33, bukan dengan 553×3 — artinya pipeline tersebut memakai set landmark lama atau menambahkan blok pose world. Ini contoh nyata mengapa **feature manifest** (§5.7) wajib: tanpa manifest, dua tim bisa mengklaim "MediaPipe Holistic" dan menghasilkan vektor yang tidak kompatibel.

### 5.6 Landmark hilang dan penyaringan keyakinan

MediaPipe **tidak** mengembalikan array nol untuk komponen yang tidak terdeteksi; ia mengembalikan list kosong. Tiga lapis penanganan:

1. **Deteksi.** Untuk setiap frame, catat `has_pose`, `has_face`, `has_left`, `has_right`.
2. **Imputasi terbatas.** Isi gap dengan interpolasi linear maksimum **5 frame** (± 167 ms). Di luar itu, biarkan `NaN` + mask 0. Jangan pernah mengisi gap panjang dengan rata-rata — itu menciptakan gerakan palsu yang halus dan meyakinkan.
3. **Penolakan sekuens.** Buang take bila:
   - wajah hilang > 10% frame;
   - tangan dominan hilang > 15% frame pada isyarat satu tangan;
   - salah satu tangan hilang > 25% frame pada isyarat dua tangan;
   - ada lompatan posisi > 0.25 × S dalam satu frame (kemungkinan ID switch).

**Keyakinan per titik.** Tasks API tidak mengekspos skor per landmark tangan (hanya `presence`), dan `visibility` hanya ada pada pose. Karena itu jangan menulis filter berbasis `visibility` untuk tangan — filter itu tidak akan pernah berjalan. Yang tersedia dan wajib dipakai:

| Sinyal | Sumber | Ambang |
|---|---|---|
| `presence` komponen | hasil deteksi | harus 1 |
| `visibility` pose | pose landmark | ≥ 0.5 untuk 11/12/15/16 |
| konsistensi temporal | turunan | tolak frame dengan `‖Δp‖ > 3 × median‖Δp‖` |
| rasio ukuran tangan | turunan | `‖q0-q9‖ / S` harus dalam rentang wajar (0.15–0.55); di luar itu kemungkinan deteksi palsu |

### 5.7 Feature manifest

File `metadata/feature_manifest.json` wajib ada dan berisi: versi MediaPipe, mode iris, `model_complexity`, daftar fitur yang dipakai beserta urutan kolom, fungsi normalisasi, dan hash commit kode ekstraksi. Model yang dilatih tanpa manifest tidak boleh dideploy — ia tidak bisa direproduksi maupun diaudit.

---

## 6. Anotasi Temporal

### 6.1 Fase

| Fase | Definisi operasional | Wajib? |
|---|---|---|
| `rest_start` | frame terakhir sebelum tangan mulai bergerak menuju tempat artikulasi | ya |
| `prep` | perpindahan tangan menuju tempat artikulasi | tidak selalu |
| `stroke` | bagian isyarat yang membawa makna leksikal | ya, kecuali isyarat statis |
| `hold` | tangan bertahan di tempat artikulasi tanpa gerak berarti | opsional |
| `recovery` | tangan kembali ke posisi netral | tidak selalu |
| `rest_end` | frame pertama setelah tangan diam kembali | ya |

### 6.2 Aturan untuk isyarat statis

Beberapa isyarat tidak punya gerakan bermakna (mis. `SAYA` versi kontak dada, `KAMU` versi hold). Untuk kasus ini:

- `movement_type: "static"`;
- `stroke_start == hold_start` dan `stroke_end == hold_end`;
- `prep` dan `recovery` boleh `null` bila tangan sudah berada di tempat artikulasi sejak frame pertama;
- **jangan** memaksakan fase gerak buatan. Memaksakan `prep → stroke → recovery` pada isyarat statis menghasilkan label batas yang acak, dan model akan belajar batas itu.

### 6.3 Aturan penentuan batas

1. Hitung `v_t` (F11) pada pergelangan tangan aktif, dinormalisasi oleh `S`.
2. `stroke_start` = frame pertama dengan `v > 0.15 × v_max` yang bertahan ≥ 2 frame.
3. `stroke_end` = frame terakhir sebelum `v` turun di bawah ambang yang sama selama ≥ 3 frame (histeresis).
4. Untuk isyarat dengan kontak (`NAMA`, `TERIMA_KASIH`, `SAYA`), tambahkan `contact_frame` = frame jarak minimum ke landmark target.
5. `stroke` minimal 5 frame (167 ms @30fps). Bila kurang, periksa apakah take terlalu cepat atau batas salah.

### 6.4 Format

Dua representasi, satu sumber kebenaran (JSON):

**A. JSON per video** (disimpan di `annotations/`):

```json
{
  "video_id": "GESTUS_0012",
  "fps": 30,
  "n_frames": 96,
  "movement_type": "dynamic",
  "phases": [
    {"phase": "rest_start",  "start_frame": 0,  "end_frame": 8},
    {"phase": "prep",        "start_frame": 9,  "end_frame": 18},
    {"phase": "stroke",      "start_frame": 19, "end_frame": 61},
    {"phase": "recovery",    "start_frame": 62, "end_frame": 84},
    {"phase": "rest_end",    "start_frame": 85, "end_frame": 95}
  ],
  "contact_frame": null,
  "repetitions": 2,
  "annotator_id": "A02",
  "annotated_at": "2026-12-13T10:22:00+08:00"
}
```

**B. CSV frame-level** (untuk training & QA):

```csv
frame,phase,hand_active,head,note
0,rest_start,NONE,NONE,
19,stroke,R_ACTIVE,NONE,onset terdeteksi v>0.15vmax
33,stroke,R_ACTIVE,NONE,ayunan 1 puncak
48,stroke,R_ACTIVE,NONE,ayunan 2 puncak
61,stroke,R_ACTIVE,NONE,offset
```

**C. ELAN `.eaf`** untuk review linguist. Dibuat dari JSON, bukan sebaliknya — satu arah, supaya tidak ada dua sumber kebenaran yang menyimpang.

### 6.5 Jendela training dari anotasi temporal

Anotasi fase bukan hiasan; ia menentukan jendela input model:

- **Window utama:** `stroke` ± 5 frame konteks (prep & recovery ringan).
- **Window augmentasi:** `prep+stroke` dan `stroke+recovery`, untuk ketahanan terhadap segmentasi runtime yang tidak sempurna.
- **Window negatif:** `rest` murni dipakai sebagai kelas `IDLE` (bukan salah satu dari 15). Tanpa kelas ini, model akan memaksa setiap frame menjadi salah satu dari 15 kata — kesalahan desain paling umum pada demo webcam.
---

## 7. Protokol Pengumpulan Data

### 7.1 Target fase 1 (pilot)

| Parameter | Nilai | Catatan |
|---|---|---|
| Kelas | 15 | §2 |
| Penutur | 5 | minimal 3 Tuli native BISINDO, 1 pengguna aktif komunitas Denpasar |
| Repetisi per penutur per kata | 6 | 2 normal, 2 lambat, 2 cepat |
| Video per kata | 30 | 5 × 6 |
| **Total video** | **450** | |
| FPS | 30 | konstan, CFR |
| Format | MP4 / H.264, yuv420p | `-crf 18`, `-pix_fmt yuv420p` |
| Resolusi | 1920×1080 atau 1280×720 | satu resolusi per sesi, jangan dicampur |
| Posisi kamera | frontal, setinggi mata | tripod, tidak dipegang |
| Jarak | 1.8–2.2 m | tangan tidak keluar frame saat bergerak penuh |
| Framing | dari pinggang ke atas kepala + headroom 10% | wajah & kedua tangan selalu terlihat |
| Durasi klip | 3–6 detik | termasuk rest sebelum & sesudah |
| Audio | tidak dipakai (boleh direkam untuk sinkronisasi) | buang saat rilis |

**Penilaian jujur atas 450 video.** 6 repetisi per penutur per kelas cukup untuk *pilot* dan untuk menguji pipeline, tetapi **tidak cukup** untuk klaim generalisasi antar-penutur yang layak publikasi. Dengan leave-one-signer-out, satu fold uji hanya berisi 6 sampel/kelas = 90 sampel. Interval kepercayaan pada akurasi akan sangat lebar. Rekomendasi:

| Fase | Skala | Tujuan |
|---|---|---|
| F1 (pilot) | 5 penutur × 6 rep × 15 = 450 | validasi pipeline, baseline, temukan bug |
| F2 (riset) | 5 penutur × 20 rep × 15 = 1.500 | evaluasi LOSO yang dapat dilaporkan |
| F3 (produk) | 8–10 penutur × 15 rep × 15 = 1.800–2.250 | ketahanan terhadap variasi penutur baru |

Jangan menaikkan jumlah *kata* sebelum jumlah *penutur* cukup. 50 kata dengan 3 penutur lebih buruk daripada 15 kata dengan 10 penutur, untuk tujuan generalisasi.

### 7.2 Setup fisik

| Aspek | Spesifikasi | Alasan |
|---|---|---|
| Latar | dinding polos, abu-abu/netral, tanpa pola | pola tinggi mengganggu segmentasi & menambah noise visual |
| Pencahayaan | 2 sumber difus (key + fill), 500–800 lux di wajah, tanpa backlight | backlight membuat silhouette & wajah gelap → landmark wajah gagal |
| Suhu warna | 5000–5600 K, konsisten per sesi | konsistensi warna kulit antar-take |
| Green screen | **jangan** | chroma-key mengubah warna tepi tangan; MediaPipe tidak butuh itu |
| Kursi | kursi tanpa sandaran tinggi, penutur duduk tegak | postur konsisten, bahu terlihat |
| Pakaian | lengan pendek atau digulung di atas pergelangan, warna kontras dengan kulit, tanpa logo besar | pergelangan harus terlihat; pola garis membingungkan pose |
| Aksesori | tanpa jam tangan, gelang, cincin, kalung panjang; rambut diikat bila menutupi telinga/dahi | landmark pergelangan & wajah |
| Masker | tidak | wajah wajib terlihat |
| Layar monitor | di belakang kamera, menampilkan preview | penutur bisa memantau framing sendiri |

### 7.3 Variasi yang harus ada

Dataset yang semua take-nya identik akan menghasilkan model yang rapuh. Variasi **terkontrol** berikut wajib ada:

| Dimensi variasi | Level | Distribusi |
|---|---|---|
| Kecepatan | lambat / normal / cepat | 2/2/2 per penutur per kata |
| Jarak | dekat (1.6 m) / normal (2.0 m) | 1 take dekat per penutur per kata |
| Sudut tubuh | frontal / 15° menyamping | 1 take menyamping per penutur per kata |
| Sesi | hari berbeda | penutur S01 & S02 wajib 2 sesi berbeda (uji stabilitas intra-penutur) |
| Register | peer (default) | `school` hanya untuk `SEKOLAH`/`BELAJAR`, disimpan terpisah |
| Ekspresi | natural | jangan diinstruksikan; rekam apa adanya |

Yang **tidak** boleh divariasikan dalam satu sesi: resolusi, lensa, pencahayaan, latar, posisi kamera. Perubahan itu harus menjadi sesi baru dengan `session_id` baru.

### 7.4 Alur perekaman per take

1. Operator menampilkan target kata di monitor **di belakang kamera** (penutur melihat kata, bukan gerakan).
2. Hitung mundur 3 detik; penutur mulai dari tangan di pangkuan.
3. Penutur memperagakan **satu** isyarat, lalu menurunkan tangan dan diam 1 detik.
4. Operator menandai take: OK / ulang (alasan).
5. Setiap 10 take, cek cepat: apakah landmark terdeteksi di semua frame kunci? (skrip QA §12 gate G1).

Take dibuang bila: tangan keluar frame, penutur tertawa/berhenti di tengah, ada orang lewat, ada notifikasi suara, isyarat salah kata.

### 7.5 Etika, consent, dan perlindungan data

**Sebelum sesi:**

- Jelaskan tujuan, durasi, dan bahwa partisipasi sukarela.
- Jelaskan **apa yang akan dirilis**: pilihan (a) video penuh, (b) landmark-only, (c) tidak dirilis. Default rekomendasi: (b).
- Jelaskan siapa yang bisa mengakses data mentah dan berapa lama disimpan.
- Minta izin terpisah untuk: penggunaan penelitian, publikasi contoh frame di paper, demo publik.
- Bayar kompensasi sesuai waktu (bukan "sukarela" yang menyalahgunakan kesukarelaan).

**Consent (Lampiran A) minimal memuat:** identitas & kontak, tujuan, hak menarik diri kapan saja tanpa konsekuensi, opsi anonimisasi, opsi blur wajah, batas penggunaan, durasi penyimpanan, dasar hukum (UU PDP No. 27/2022 untuk data biometrik), tanda tangan/verbal-recorded consent.

**Perlindungan teknis:**

| Risiko | Mitigasi |
|---|---|
| Identitas terekspos | rilis default landmark-only; video penuh hanya dengan izin tertulis |
| Re-identifikasi dari wajah | blur wajah untuk rilis publik; simpan versi tidak diblur hanya di storage terenkripsi |
| Kebocoran dataset | akses berbasis peran, audit log unduhan, tanpa link publik |
| Data dipakai untuk tujuan lain | consent spesifik; perubahan tujuan butuh consent ulang |
| Penutur minor | consent orang tua/wali + persetujuan anak |

**Yang tidak boleh dilakukan:** mengunggah video penutur ke layanan cloud pihak ketiga untuk "coba-coba model" tanpa izin eksplisit; memakai rekaman sebagai konten media sosial; menjual atau membagikan ke pihak ketiga.

### 7.6 Mengapa split harus signer-independent

Model yang dilatih dan diuji pada penutur yang sama akan menghafal **gaya** penutur: panjang lengan, postur, kecepatan, kebiasaan transisi. Angka akurasinya bisa 98% dan sistemnya tetap gagal pada orang pertama yang bukan bagian dataset.

Aturan split:

1. **Group by signer, bukan by video.** Tidak ada take dari penutur yang sama di train dan test.
2. **Leave-one-signer-out (LOSO)** untuk 5 penutur = 5 fold. Laporkan **rata-rata ± standar deviasi** antar-fold, bukan angka fold terbaik.
3. **Group by session** juga: take dari sesi yang sama tidak boleh terpisah antara train dan val.
4. **Protokol pelaporan:** (a) signer-dependent (70/15/15) sebagai *upper bound* yang menyesatkan — laporkan hanya untuk perbandingan internal; (b) signer-independent LOSO sebagai angka utama; (c) signer-independent + session-independent sebagai uji stres.
5. **Jangan** memilih hyperparameter pada fold uji. Gunakan nested split atau tetapkan hyperparameter sebelum LOSO.

Bila akurasi signer-dependent 98% dan signer-independent 71%, **angka 71% adalah performa sistem**. Selisih itu bukan bug, itu realitas.

### 7.7 Kualitas teknis saat capture

Checklist 30 detik per take (dijalankan skrip, bukan mata):

- [ ] resolusi & fps sesuai konfigurasi sesi
- [ ] durasi 3–6 detik
- [ ] wajah terdeteksi di ≥ 90% frame
- [ ] tangan dominan terdeteksi di ≥ 85% frame
- [ ] tidak ada frame dengan `‖Δp‖ > 0.25 × S` (lompatan)
- [ ] pencahayaan: rata-rata luminance wajah dalam rentang 90–180 (0–255), tanpa clipping > 2% piksel
- [ ] latar: varians tekstur rendah (bukan pola ramai)
- [ ] tidak ada watermark/timestamp tertanam

Take yang gagal 2 kriteria atau lebih: rekam ulang saat sesi berjalan, jangan "diperbaiki nanti".

---

## 8. Struktur Dataset

```
GESTUS_DATASET/
├── videos/
│   ├── HALO/
│   │   ├── GESTUS_S01_HALO_r01.mp4
│   │   ├── GESTUS_S01_HALO_r02.mp4
│   │   └── ...
│   ├── TERIMA_KASIH/
│   ├── MAAF/
│   ├── TOLONG/
│   ├── YA/
│   ├── TIDAK/
│   ├── SAYA/
│   ├── KAMU/
│   ├── MAKAN/
│   ├── MINUM/
│   ├── AIR/
│   ├── NAMA/
│   ├── TEMAN/
│   ├── BELAJAR/
│   └── SEKOLAH/
├── landmarks/
│   ├── HALO/
│   │   └── GESTUS_S01_HALO_r01.npz      # F1..F15 + mask
│   └── ...
├── annotations/
│   ├── GESTUS_S01_HALO_r01.json          # anotasi lengkap (§9)
│   └── ...
├── metadata/
│   ├── signers.csv                        # S01..S05, handedness, tuli/CODA, kota asal
│   ├── sessions.csv                       # session_id, tanggal, kamera, lensa, lux, latar
│   ├── vocabulary.csv                     # 15 gloss + status verifikasi + sumber
│   ├── extraction_config.json             # versi MediaPipe, mode iris, thresholds
│   └── feature_manifest.json              # urutan kolom fitur + hash kode
├── splits/
│   ├── loso_S01.json                      # {"train": [...], "val": [...], "test": [...]}
│   ├── loso_S02.json
│   ├── ... 
│   └── signer_dependent_70_15_15.json     # hanya untuk upper bound
└── documentation/
    ├── DATASET_CARD.md
    ├── ANNOTATION_GUIDE.md                # dokumen ini, versi ringkas untuk anotator
    ├── CONSENT_TEMPLATE.md
    └── CHANGELOG.md
```

### 8.1 Konvensi penamaan

```
GESTUS_<SIGNER>_<GLOSS>_<REP>[_<VAR>].mp4

SIGNER : S01 … S99
GLOSS  : sesuai §2, huruf kapital, garis bawah
REP    : r01 … r99 (urut perekaman, bukan urut kualitas)
VAR    : opsional — slow | fast | near | side | school
```

Contoh: `GESTUS_S03_TERIMA_KASIH_r04_slow.mp4`.

Aturan: nama file **tidak boleh** mengandung spasi, karakter non-ASCII, atau info pribadi (nama asli penutur). ID penutur hanya boleh dipetakan ke identitas di `signers.csv` yang disimpan terpisah dan terenkripsi.

### 8.2 `signers.csv`

```csv
signer_id,handedness,deaf_status,home_city,signing_since,notes
S01,right,deaf,Denpasar,childhood,native BISINDO; aktif komunitas
S02,right,deaf,Denpasar,childhood,
S03,left,deaf,Badung,childhood,kidal; mirror x=true
S04,right,coda,Denpasar,childhood,CODA; register peer
S05,right,deaf,Singaraja,adolescence,varian Bali utara — catat perbedaan
```

`deaf_status` penting secara metodologis: penutur Tuli native dan CODA menghasilkan produksi yang berbeda dalam kelancaran dan ko-artikulasi. Keduanya valid, tetapi komposisinya harus dilaporkan.

### 8.3 `DATASET_CARD.md` — isi minimum

Ukuran & komposisi, definisi kelas, status verifikasi per kelas, proses perekaman, distribusi penutur, split yang tersedia, metrik baseline, batasan yang diketahui, lisensi, dan cara mengutip. Dataset tanpa card tidak boleh dibagikan.

---

## 9. JSON Annotation Schema

### 9.1 Prinsip schema

1. `null` **diizinkan** dan bermakna "belum diverifikasi"; string kosong **tidak** diizinkan.
2. Field inti wajib ada meskipun `null` — struktur yang konsisten lebih penting daripada kelengkapan.
3. `verification_status` menentukan apakah record boleh masuk training set (`eligible_for_training`).
4. Semua enum tertutup. Nilai baru menuntut versi schema baru (`schema_version`).

### 9.2 JSON Schema (Draft 2020-12)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://gestus.resmanwidya.id/schema/annotation-v1.0.json",
  "title": "GESTUS BISINDO Annotation v1.0",
  "type": "object",
  "required": [
    "schema_version", "dataset", "language", "region", "gloss",
    "signer_id", "video_id", "fps", "n_frames", "hand_configuration",
    "spatial_position", "movement", "non_manual_features", "temporal",
    "validation"
  ],
  "additionalProperties": false,
  "properties": {
    "schema_version": { "const": "1.0" },
    "dataset": { "const": "GESTUS_V1" },
    "language": { "const": "BISINDO" },
    "region": { "type": "string", "enum": ["Denpasar", "Badung", "Bali", "Banten", "unknown"] },
    "gloss": {
      "type": "string",
      "enum": ["HALO","TERIMA_KASIH","MAAF","TOLONG","YA","TIDAK","SAYA",
               "KAMU","MAKAN","MINUM","AIR","NAMA","TEMAN","BELAJAR","SEKOLAH"]
    },
    "signer_id": { "type": "string", "pattern": "^S[0-9]{2}$" },
    "video_id": { "type": "string", "pattern": "^GESTUS_S[0-9]{2}_[A-Z_]+_r[0-9]{2}(_[a-z]+)?$" },
    "fps": { "type": "integer", "minimum": 24, "maximum": 60 },
    "n_frames": { "type": "integer", "minimum": 1 },
    "context": { "type": "string", "enum": ["isolated", "elicited_response", "narrative"] },
    "register": { "type": "string", "enum": ["peer", "school", "formal"] },
    "variant": { "type": ["string", "null"] },

    "hand_configuration": {
      "type": "object",
      "required": ["hand_count", "dominant_hand", "handshape", "palm_orientation"],
      "additionalProperties": false,
      "properties": {
        "hand_count": { "type": ["integer", "null"], "minimum": 1, "maximum": 2 },
        "dominant_hand": { "type": "string", "enum": ["left", "right", "both", "unknown"] },
        "handshape": {
          "type": ["string", "null"],
          "enum": ["OPEN_5","FLAT_B","FIST_A","INDEX_1","TWO_H","CUP_C","PINCH","CROSS_2","UNKNOWN", null]
        },
        "handshape_non_dominant": {
          "type": ["string", "null"],
          "enum": ["OPEN_5","FLAT_B","FIST_A","INDEX_1","TWO_H","CUP_C","PINCH","CROSS_2","UNKNOWN","NONE", null]
        },
        "finger_configuration": { "type": ["string", "null"] },
        "thumb_position": { "type": ["string", "null"], "enum": ["EXTENDED","ADDUCTED","FLEXED","OPPOSED", null] },
        "palm_orientation": {
          "type": ["string", "null"],
          "enum": ["TOWARD_CAMERA","AWAY_FROM_CAMERA","TOWARD_SIGNER","TOWARD_LEFT","TOWARD_RIGHT","UP","DOWN","DIAGONAL_UP_LEFT","DIAGONAL_UP_RIGHT","DIAGONAL_DOWN_LEFT","DIAGONAL_DOWN_RIGHT", null]
        },
        "wrist_orientation": {
          "type": ["string", "null"],
          "enum": ["NEUTRAL","FLEXED","EXTENDED","ULNAR_DEVIATED","RADIAL_DEVIATED","PRONATED","SUPINATED", null]
        },
        "finger_state": {
          "type": ["string", "null"],
          "enum": ["EXTENDED","BENT","CLOSED","SPREAD","MIXED", null]
        }
      }
    },

    "spatial_position": {
      "type": "object",
      "required": ["initial_location", "final_location"],
      "additionalProperties": false,
      "properties": {
        "initial_location": {
          "type": ["string", "null"],
          "enum": ["Z0_CHIN","Z1_MOUTH","Z2_NOSE","Z3_CHEEK","Z4_EYE","Z5_FOREHEAD",
                   "Z6_NECK","Z7_SHOULDER","Z8_CHEST_UPPER","Z9_TORSO","Z10_NEUTRAL_SPACE", null]
        },
        "final_location": {
          "type": ["string", "null"],
          "enum": ["Z0_CHIN","Z1_MOUTH","Z2_NOSE","Z3_CHEEK","Z4_EYE","Z5_FOREHEAD",
                   "Z6_NECK","Z7_SHOULDER","Z8_CHEST_UPPER","Z9_TORSO","Z10_NEUTRAL_SPACE", null]
        },
        "body_relation": { "type": ["string", "null"], "enum": ["CONTACT","NEAR","DISTANT", null] },
        "lateral_offset_norm": { "type": ["number", "null"] },
        "depth_relative": { "type": ["string", "null"], "enum": ["IN_FRONT","AT_BODY_PLANE","BEHIND", null] }
      }
    },

    "movement": {
      "type": "object",
      "required": ["direction", "trajectory", "duration_ms"],
      "additionalProperties": false,
      "properties": {
        "direction": {
          "type": ["string", "null"],
          "enum": ["UP","DOWN","FORWARD","BACKWARD","LEFT","RIGHT","CIRCULAR_CW","CIRCULAR_CCW","STATIONARY","COMPOUND", null]
        },
        "trajectory": {
          "type": ["string", "null"],
          "enum": ["LINEAR","ARC","CIRCLE","OSCILLATION","CONTACT_RELEASE","NONE", null]
        },
        "wrist_rotation": { "type": ["string", "null"] },
        "finger_movement": { "type": ["string", "null"] },
        "repetitions": { "type": ["integer", "null"], "minimum": 0 },
        "duration_ms": { "type": ["integer", "null"], "minimum": 0 },
        "amplitude_norm": { "type": ["number", "null"] },
        "two_handed": { "type": ["boolean", "null"] },
        "hand_coordination": {
          "type": ["string", "null"],
          "enum": ["SINGLE","SIMULTANEOUS_SYMMETRIC","SIMULTANEOUS_ASYMMETRIC","SEQUENTIAL","ALTERNATING", null]
        }
      }
    },

    "non_manual_features": {
      "type": "object",
      "required": ["facial_expression", "head_movement"],
      "additionalProperties": false,
      "properties": {
        "facial_expression": {
          "type": ["array", "null"],
          "items": { "type": "string", "enum": ["NEUTRAL","SMILE","FROWN","BROW_RAISE","BROW_FURROW","MOUTH_OPEN","MOUTH_TENSE","OTHER"] }
        },
        "head_movement": { "type": ["string", "null"], "enum": ["NONE","NOD","SHAKE","TILT","TURN","OTHER", null] },
        "mouth_movement": { "type": ["string", "null"] },
        "body_posture": { "type": ["string", "null"], "enum": ["UPRIGHT","LEAN_FORWARD","LEAN_BACK","SHOULDER_RAISE","OTHER", null] },
        "meaning_changing": { "type": ["boolean", "null"] }
      }
    },

    "temporal": {
      "type": "object",
      "required": ["movement_type", "phases"],
      "additionalProperties": false,
      "properties": {
        "movement_type": { "type": "string", "enum": ["dynamic", "static"] },
        "contact_frame": { "type": ["integer", "null"], "minimum": 0 },
        "phases": {
          "type": "array",
          "minItems": 1,
          "items": {
            "type": "object",
            "required": ["phase", "start_frame", "end_frame"],
            "additionalProperties": false,
            "properties": {
              "phase": { "type": "string", "enum": ["rest_start","prep","stroke","hold","recovery","rest_end"] },
              "start_frame": { "type": "integer", "minimum": 0 },
              "end_frame": { "type": "integer", "minimum": 0 }
            }
          }
        }
      }
    },

    "validation": {
      "type": "object",
      "required": ["community_verified", "verification_status", "eligible_for_training"],
      "additionalProperties": false,
      "properties": {
        "community_verified": { "type": "boolean" },
        "verification_status": {
          "type": "string",
          "enum": ["VERIFIED-DICT","VERIFIED-DATASET","NEEDS_VALIDATION","UNVERIFIED"]
        },
        "eligible_for_training": { "type": "boolean" },
        "reviewer": { "type": ["string", "null"] },
        "review_date": { "type": ["string", "null"], "format": "date" },
        "source": { "type": ["string", "null"] },
        "confidence": { "type": ["number", "null"], "minimum": 0, "maximum": 1 },
        "notes": { "type": ["string", "null"] }
      }
    },

    "annotator_id": { "type": "string" },
    "annotated_at": { "type": "string", "format": "date-time" }
  }
}
```

### 9.3 Contoh 1 — `HALO` (terverifikasi kamus, satu tangan, dua ayunan)

```json
{
  "schema_version": "1.0",
  "dataset": "GESTUS_V1",
  "language": "BISINDO",
  "region": "Denpasar",
  "gloss": "HALO",
  "signer_id": "S01",
  "video_id": "GESTUS_S01_HALO_r01",
  "fps": 30,
  "n_frames": 96,
  "context": "isolated",
  "register": "peer",
  "variant": "wave_beside_head",
  "hand_configuration": {
    "hand_count": 1,
    "dominant_hand": "right",
    "handshape": "OPEN_5",
    "handshape_non_dominant": "NONE",
    "finger_configuration": "empat jari ekstensi, renggang alami",
    "thumb_position": "EXTENDED",
    "palm_orientation": "TOWARD_CAMERA",
    "wrist_orientation": "NEUTRAL",
    "finger_state": "SPREAD"
  },
  "spatial_position": {
    "initial_location": "Z7_SHOULDER",
    "final_location": "Z7_SHOULDER",
    "body_relation": "NEAR",
    "lateral_offset_norm": 0.72,
    "depth_relative": "AT_BODY_PLANE"
  },
  "movement": {
    "direction": "COMPOUND",
    "trajectory": "OSCILLATION",
    "wrist_rotation": "RADIAL_DEVIATED ringan, osilasi ±12°",
    "finger_movement": "tidak ada",
    "repetitions": 2,
    "duration_ms": 1400,
    "amplitude_norm": 0.18,
    "two_handed": false,
    "hand_coordination": "SINGLE"
  },
  "non_manual_features": {
    "facial_expression": ["SMILE"],
    "head_movement": "NONE",
    "mouth_movement": "tersenyum tertutup",
    "body_posture": "UPRIGHT",
    "meaning_changing": false
  },
  "temporal": {
    "movement_type": "dynamic",
    "contact_frame": null,
    "phases": [
      { "phase": "rest_start", "start_frame": 0,  "end_frame": 8 },
      { "phase": "prep",       "start_frame": 9,  "end_frame": 21 },
      { "phase": "stroke",     "start_frame": 22, "end_frame": 63 },
      { "phase": "recovery",   "start_frame": 64, "end_frame": 82 },
      { "phase": "rest_end",   "start_frame": 83, "end_frame": 95 }
    ]
  },
  "validation": {
    "community_verified": false,
    "verification_status": "VERIFIED-DICT",
    "eligible_for_training": false,
    "reviewer": null,
    "review_date": null,
    "source": "DisabilitasKu, Kamus BISINDO, entri Halo (deskripsi teks)",
    "confidence": 0.6,
    "notes": "Deskripsi gerak eksplisit; arah dan jumlah ayunan tidak terlihat di sumber. Menunggu konfirmasi penutur Tuli Denpasar."
  },
  "annotator_id": "A01",
  "annotated_at": "2026-12-13T09:40:00+08:00"
}
```

### 9.4 Contoh 2 — `TERIMA_KASIH` (dua fase kontak, varian dagu)

```json
{
  "schema_version": "1.0",
  "dataset": "GESTUS_V1",
  "language": "BISINDO",
  "region": "Denpasar",
  "gloss": "TERIMA_KASIH",
  "signer_id": "S02",
  "video_id": "GESTUS_S02_TERIMA_KASIH_r03_slow",
  "fps": 30,
  "n_frames": 132,
  "context": "elicited_response",
  "register": "peer",
  "variant": "chin_to_forward",
  "hand_configuration": {
    "hand_count": 1,
    "dominant_hand": "right",
    "handshape": "FLAT_B",
    "handshape_non_dominant": "NONE",
    "finger_configuration": "empat jari ekstensi dan rapat, ujung membentuk satu bidang",
    "thumb_position": "ADDUCTED",
    "palm_orientation": "TOWARD_SIGNER",
    "wrist_orientation": "EXTENDED",
    "finger_state": "CLOSED"
  },
  "spatial_position": {
    "initial_location": "Z0_CHIN",
    "final_location": "Z10_NEUTRAL_SPACE",
    "body_relation": "CONTACT",
    "lateral_offset_norm": 0.08,
    "depth_relative": "IN_FRONT"
  },
  "movement": {
    "direction": "FORWARD",
    "trajectory": "ARC",
    "wrist_rotation": "SUPINATED ke NEUTRAL di akhir",
    "finger_movement": "tidak ada",
    "repetitions": 1,
    "duration_ms": 1130,
    "amplitude_norm": 0.48,
    "two_handed": false,
    "hand_coordination": "SINGLE"
  },
  "non_manual_features": {
    "facial_expression": ["SMILE"],
    "head_movement": "NOD",
    "mouth_movement": "senyum tertutup",
    "body_posture": "UPRIGHT",
    "meaning_changing": false
  },
  "temporal": {
    "movement_type": "dynamic",
    "contact_frame": 18,
    "phases": [
      { "phase": "rest_start", "start_frame": 0,   "end_frame": 12 },
      { "phase": "prep",       "start_frame": 13,  "end_frame": 18 },
      { "phase": "stroke",     "start_frame": 19,  "end_frame": 88 },
      { "phase": "recovery",   "start_frame": 89,  "end_frame": 116 },
      { "phase": "rest_end",   "start_frame": 117, "end_frame": 131 }
    ]
  },
  "validation": {
    "community_verified": false,
    "verification_status": "VERIFIED-DICT",
    "eligible_for_training": false,
    "reviewer": null,
    "review_date": null,
    "source": "DisabilitasKu (versi dagu); meenta.net (versi bibir) — varian dicatat terpisah",
    "confidence": 0.65,
    "notes": "Frame 17-21 landmark bibir bawah (17/18) hilang akibat kontak tangan; diimputasi 2 frame, ditandai di mask."
  },
  "annotator_id": "A01",
  "annotated_at": "2026-12-13T10:05:00+08:00"
}
```

### 9.5 Contoh 3 — `AIR` (belum terverifikasi, field `null` eksplisit)

```json
{
  "schema_version": "1.0",
  "dataset": "GESTUS_V1",
  "language": "BISINDO",
  "region": "Denpasar",
  "gloss": "AIR",
  "signer_id": "S03",
  "video_id": "GESTUS_S03_AIR_r01",
  "fps": 30,
  "n_frames": 78,
  "context": "elicited_response",
  "register": "peer",
  "variant": null,
  "hand_configuration": {
    "hand_count": null,
    "dominant_hand": "unknown",
    "handshape": null,
    "handshape_non_dominant": null,
    "finger_configuration": null,
    "thumb_position": null,
    "palm_orientation": null,
    "wrist_orientation": null,
    "finger_state": null
  },
  "spatial_position": {
    "initial_location": null,
    "final_location": null,
    "body_relation": null,
    "lateral_offset_norm": null,
    "depth_relative": null
  },
  "movement": {
    "direction": null,
    "trajectory": null,
    "wrist_rotation": null,
    "finger_movement": null,
    "repetitions": null,
    "duration_ms": null,
    "amplitude_norm": null,
    "two_handed": null,
    "hand_coordination": null
  },
  "non_manual_features": {
    "facial_expression": null,
    "head_movement": null,
    "mouth_movement": null,
    "body_posture": null,
    "meaning_changing": null
  },
  "temporal": {
    "movement_type": "dynamic",
    "contact_frame": null,
    "phases": [
      { "phase": "rest_start", "start_frame": 0,  "end_frame": 10 },
      { "phase": "stroke",     "start_frame": 11, "end_frame": 58 },
      { "phase": "rest_end",   "start_frame": 59, "end_frame": 77 }
    ]
  },
  "validation": {
    "community_verified": false,
    "verification_status": "NEEDS_VALIDATION",
    "eligible_for_training": false,
    "reviewer": null,
    "review_date": null,
    "source": "WL-BISINDO (kelas Air, tanpa deskripsi gerak); video Banten tersedia, belum diverifikasi untuk Denpasar",
    "confidence": 0.0,
    "notes": "Take rekaman pertama sesi elisitasi. Deskripsi gerak belum diisi karena belum ada konfirmasi penutur. DILARANG masuk training set sampai gate G2 lulus."
  },
  "annotator_id": "A02",
  "annotated_at": "2026-12-13T14:12:00+08:00"
}
```

### 9.6 Validasi record

Sebelum masuk dataset, setiap file melewati tiga cek:

1. **Schema valid** — `jsonschema.validate` terhadap §9.2.
2. **Konsistensi semantik** — `stroke` berada dalam `n_frames`; `contact_frame` berada dalam rentang `stroke`; `duration_ms ≈ (stroke_end - stroke_start) / fps × 1000 ± 100 ms`.
3. **Gate kelayakan** — `eligible_for_training: true` **hanya jika** `community_verified: true` **dan** tidak ada `null` pada field inti (`handshape`, `palm_orientation`, `initial_location`, `direction`, `trajectory`).

Aturan 3 adalah yang paling mudah dilanggar dan paling mahal akibatnya: satu kelas dengan 40% `null` akan membuat model belajar dari noise, dan akurasi agregat akan menyembunyikannya.
---

## 10. Rekomendasi Pengembangan Model

### 10.1 Pipeline acuan

```
[WebRTC kamera] → [MediaPipe Holistic] → [Fitur F1–F15] → [Temporal model] → [Softmax 16 kelas] → [Debounce] → [Teks]
      30 FPS            VIDEO mode           §5.5              GRU/LSTM           + IDLE           temporal
```

**16 kelas, bukan 15.** Kelas ke-16 adalah `IDLE` (tidak ada isyarat). Tanpa `IDLE`, sistem memaksa setiap frame menjadi salah satu dari 15 kata — sumber false positive paling umum pada demo webcam. `IDLE` dilatih dari segmen `rest` (§6.5), bukan dari data baru.

### 10.2 Konfigurasi input yang direkomendasikan

| Aspek | Nilai awal | Alasan |
|---|---|---|
| Panjang sekuens | 30 frame (± 1 s @30fps) | sesuai durasi isyarat §3; cukup untuk 2 repetisi |
| Resampling | seragam ke 30 frame | jangan bergantung pada durasi asli — itu fitur penutur |
| Fitur | F2–F9, F13–F15 (statis) + F10–F12 (temporal) | hindari F1 mentah (1659 dim) untuk dataset 450 video |
| Dimensi | ± 250–400 | realistis untuk 450–1500 sampel |
| Normalisasi | per-fitur, statistik dari **train fold saja** | mencegah kebocoran |

**Catatan realistis.** Dengan 450 video, model dengan > 1 juta parameter akan overfit. Arsitektur GRU 2 lapis × 64 unit (± 100–200 ribu parameter) adalah ukuran yang wajar. Penelitian BISINDO yang dilaporkan memakai 2 lapis GRU + BatchNorm + Dropout dengan ± 415 ribu parameter dan akurasi 86,67% memakai 300 video untuk 10 kelas — perhatikan bahwa angka itu dilaporkan **tanpa** split signer-independent yang jelas, sehingga tidak dapat dibandingkan langsung dengan target GESTUS.

### 10.3 Perbandingan opsi model

| Model | Latensi inferensi (CPU, 30 frame, ± 300 dim) | Akurasi yang diharapkan* | Generalisasi antar-penutur | Komputasi | Kompleksitas deploy | Catatan |
|---|---|---|---|---|---|---|
| GRU 2×64 | ± 3–8 ms | Baseline baik | Sedang | Sangat rendah | Rendah (ONNX) | **Rekomendasi utama**: cepat, cukup parameter untuk 450 sampel |
| LSTM 2×64 | ± 5–12 ms | Setara GRU | Sedang | Rendah | Rendah | Lebih banyak parameter dari GRU, tanpa keuntungan jelas di sini |
| Bi-GRU | ± 6–14 ms | +1–3 poin | Sedang | Rendah | **Sedang** — butuh sekuens penuh | Tidak cocok streaming; hanya untuk mode offline/evaluasi |
| Transformer Encoder (2–4 layer, d_model 128) | ± 8–20 ms | +0–4 poin bila data cukup | Baik–Sedang | Sedang | Sedang | **Eksperimen opsional**; butuh > 2.000 sampel untuk mengalahkan GRU |
| 1D-CNN + GRU | ± 6–15 ms | +0–3 poin | Sedang | Sedang | Sedang | Berguna untuk pola lokal (oscilasi cepat) |
| MediaPipe + MLP (flatten) | ± 1–2 ms | Rendah (70–80%) | Buruk | Sangat rendah | Sangat rendah | Baseline yang harus dikalahkan, bukan target |

\* Angka akurasi **tidak diklaim**; estimasi ini adalah hipotesis kerja yang harus diverifikasi dengan LOSO pada dataset GESTUS sendiri. Tidak ada angka di tabel ini yang berasal dari pengukuran pada data GESTUS.

### 10.4 Rekomendasi arsitektur konkret

```
Input: (30, D)  D ≈ 250–400
  ├─ LayerNorm
  ├─ GRU(64, return_sequences=True) + BatchNorm + Dropout(0.3)
  ├─ GRU(64)                        + BatchNorm + Dropout(0.3)
  ├─ Dense(32, relu)
  └─ Dense(16, softmax)

Loss: categorical cross-entropy + label smoothing 0.05
Optimizer: AdamW, lr 1e-3, cosine decay, 80–150 epoch
Early stopping pada val loss (patience 15)
Class weight: seimbang (repetisi per kelas sama)
```

**Mengapa bukan Transformer sebagai default.** Transformer butuh lebih banyak data untuk menyamai GRU pada sekuens pendek (30 frame) dengan dimensi rendah. Pada 450 sampel, ia akan overfit lebih cepat. Jadikan eksperimen yang dilaporkan **hanya jika** data F2 sudah tersedia.

### 10.5 Pelatihan untuk pasangan rawan

Empat pasangan di §3.16 akan mendominasi confusion matrix. Tiga strategi, dari termurah:

1. **Fitur pembeda wajib.** Pastikan F2 (sudut jari), F5 (sebaran ujung jari), F6 (jarak ke wajah), F7 (jarak ke torso), F13 (straightness) ada. Bila salah satu hilang, pasangan terkait akan selalu tertukar.
2. **Sampling berpasangan.** Pastikan setiap penutur merekam semua anggota pasangan rawan dalam sesi yang sama (§3.3, §3.12).
3. **Confusion-aware loss (opsional).** Bobot lebih tinggi pada sampel dari kelas yang sering tertukar. Hanya setelah baseline menunjukkan confusion terukur — jangan menebak sebelumnya.

### 10.6 Deploy

| Komponen | Pilihan | Alasan |
|---|---|---|
| Runtime inferensi | ONNX Runtime (CPU) | tidak butuh GPU di klien; latensi GRU kecil |
| Format | `gestus_gru_v1.onnx` + `feature_manifest.json` | manifest wajib, lihat §5.7 |
| Ekstraksi landmark | MediaPipe di **klien** | video tidak perlu keluar dari browser — penting untuk privasi (§7.5) |
| Transport | WebRTC (video lokal) + WebSocket untuk hasil klasifikasi | video tetap di klien, hanya landmark/kelas yang dikirim bila perlu |
| Kalibrasi | uji pada ≥ 3 perangkat berbeda (webcam 720p, laptop 1080p, ponsel) | latensi dan deteksi tangan berbeda drastis |
| Debounce | butuh 2 prediksi identik berurutan dengan confidence > 0.7 | mengurangi kedipan kelas |
| Mode demo | tampilkan "MENGENALI…" bukan hasil instan | kejujuran UX |

**Batas klaim untuk demo.** Sistem boleh menampilkan "GESTUS mengenali 15 kata BISINDO (varian Denpasar, kondisi terbatas)". Tidak boleh menampilkan "GESTUS memahami BISINDO". Yang terakhir adalah klaim linguistik yang tidak didukung dataset word-level.

### 10.7 Evaluasi

| Metrik | Wajib dilaporkan |
|---|---|
| Akurasi LOSO | rata-rata ± std antar 5 fold |
| Macro-F1 | lebih penting dari akurasi karena kesalahan pada kelas minoritas tersembunyi |
| Confusion matrix | 16×16, per fold digabung |
| Akurasi per kelas | tabel 15 baris; kelas < 70% ditandai |
| Latensi p50/p95 | end-to-end (kamera → prediksi) di perangkat target |
| Akurasi vs jarak | 1.6 m / 2.0 m / 2.4 m |
| Akurasi vs pencahayaan | terang / redup |
| False positive rate `IDLE` | pada 10 menit video tanpa isyarat |

Metrik terakhir yang paling sering dilupakan dan paling penting untuk produk nyata: model bisa 95% akurat dan tetap tidak bisa dipakai bila ia menebak kata acak setiap kali pengguna diam.

---

## 11. Riset dan Validasi

### 11.1 Sumber yang dipakai dan apa yang benar-benar mereka buktikan

Tabel ini adalah inti kejujuran dokumen: untuk setiap sumber, apa yang **benar-benar** didemonstrasikan.

| Sumber | Jenis | Mendemonstrasikan gerakan? | Dipakai untuk |
|---|---|---|---|
| DisabilitasKu — Kamus BISINDO (49 entri, teks + thumbnail statis) | Kamus daring komunitas | **Tidak.** Deskripsi teks satu baris + satu gambar diam | Deskripsi gerak 10 kata (§2, §3) |
| meenta.net — BISINDO (kamus daring) | Kamus daring | Tidak | Konfirmasi silang `MAAF`, `TERIMA_KASIH` |
| Kindy, Leonali & Lucky (2025) — WL-BISINDO | Dataset + paper | **Ya**, video per kelas (varian Banten) | Bukti keberadaan kelas `Air`, `Belajar`, `Makan`, `Saya`, `Terima kasih`, `Teman`, dll. |
| Wedayanti, Lintangsari & Wirawan (2021) | Artikel jurnal linguistik | Tidak (kajian variasi) | Konteks variasi BISINDO Denpasar/Bali, relasi dengan Makassar |
| Palfreyman (2019) | Buku akademik | Ya, contoh ujaran spontan (korpus) | Variasi regional, negasi gramatikal (`TIDAK`) |
| Buku Saku Bahasa Isyarat Daerah Denpasar (2018/2019) | Buku saku komunitas | Belum diakses tim | Rujukan potensial untuk varian Denpasar — **perlu diperoleh** |
| Gunaya, Kesiman & Suputra (2026) | Paper rekognisi | Tidak (data, bukan deskripsi) | Bukti dataset 100 kosakata dialek Denpasar |
| Penelitian GRU BISINDO (IEEE, 2024) | Paper rekognisi | Tidak | Perbandingan arsitektur & konfigurasi MediaPipe |
| Springer LSTM BISINDO (2024) | Paper rekognisi | Tidak | Perbandingan arsitektur |
| arxiv 2409.01975 (1DCNNTrans) | Preprint | Tidak | Perbandingan arsitektur |
| Video demonstrasi penutur Tuli (YouTube/TikTok komunitas) | Demonstrasi langsung | Ya, tetapi kualitas & konteks bervariasi | Verifikasi visual — **harus dicatat URL & tanggal akses** |

### 11.2 Apa yang masih hilang (gap yang harus ditutup)

| Gap | Dampak | Cara menutup |
|---|---|---|
| Tidak ada video BISINDO Denpasar untuk 15 kata ini | Semua status `NEEDS VALIDATION` tetap | Sesi elisitasi §3.17 + rekam (G2) |
| Buku Saku Denpasar belum diperoleh | Tidak ada rujukan tertulis lokal | Hubungi komunitas Tuli Denpasar / Bali Deaf Community |
| `AIR`, `BELAJAR`, `TEMAN` tanpa deskripsi | 3 kelas tidak dapat dilatih | Elisitasi tanpa priming (§3.13–3.15) |
| Tidak ada akses video WL-BISINDO saat dokumen ditulis | Deskripsi Banten belum dikutip | Unduh & tonton, catat timestamp per kata |
| Kontak linguist BISINDO belum ada | Gate G2 belum bisa dijadwalkan | Rekrut 1–2 konsultan Tuli |

### 11.3 Klaim yang sengaja **tidak** dibuat

Daftar ini sama pentingnya dengan daftar rujukan:

- Tidak ada klaim bahwa 15 gerakan di §3 adalah bentuk Denpasar yang benar.
- Tidak ada klaim bahwa akurasi model akan mencapai angka tertentu.
- Tidak ada klaim bahwa bentuk yang dipakai di Banten, Malaysia, atau ASL identik dengan BISINDO Denpasar.
- Tidak ada klaim bahwa MediaPipe Holistic "memahami" isyarat — ia hanya mengukur geometri.
- Tidak ada rujukan akademik yang dikutip tanpa verifikasi keberadaannya.

---

## 12. Checklist Validasi Data

Gerbang wajib, berurutan. Jangan melewati gerbang; dataset yang "dilengkapi nanti" tidak pernah dilengkapi.

### G1 — Kualitas teknis per take (otomatis, setiap take)

- [ ] Nama file sesuai §8.1 dan cocok dengan `signer_id` di `signers.csv`
- [ ] FPS = 30 konstan, resolusi sesuai sesi, durasi 3–6 s
- [ ] Wajah terdeteksi ≥ 90% frame
- [ ] Tangan dominan terdeteksi ≥ 85% frame (satu tangan) / ≥ 75% (dua tangan)
- [ ] Tidak ada lompatan `‖Δp‖ > 0.25 × S`
- [ ] Luminance wajah 90–180, clipping < 2%
- [ ] Tidak ada watermark / timestamp tertanam
- [ ] Landmark tersimpan sebagai `.npz` dengan mask

### G2 — Validasi linguistik per kelas (manual, oleh konsultan Tuli Denpasar)

- [ ] Minimal 2 penutur Tuli Denpasar memperagakan kata tersebut
- [ ] Deskripsi §3B–E dikoreksi atau disetujui tertulis
- [ ] Varian yang berbeda didokumentasikan sebagai `variant`, tidak digabung
- [ ] Titik kontak (dagu/bibir/dahi) dikonfirmasi untuk kelas yang menyentuh wajah
- [ ] `TIDAK`/`YA`: keputusan operasional tentang komponen non-manual dicatat
- [ ] `SEKOLAH`/`BELAJAR`: dikonfirmasi bukan bentuk SIBI (`register: peer`)
- [ ] `TEMAN`: bandingkan produksi Denpasar vs video Banten, catat perbedaan
- [ ] Status `validation.verification_status` diperbarui
- [ ] `community_verified: true` + nama reviewer + tanggal

### G3 — Kualitas anotasi (manual, sampel 20% per kelas)

- [ ] Schema valid (§9.6)
- [ ] Tidak ada `null` pada field inti untuk record `eligible_for_training: true`
- [ ] Batas `stroke` konsisten dengan §6.3
- [ ] `repetitions` sesuai hitungan video
- [ ] `duration_ms` cocok dengan `(stroke_end - stroke_start) / fps`
- [ ] Anotasi kedua (blind) pada 30 video: κ memenuhi ambang §4.4

### G4 — Kelayakan dataset (sebelum training)

- [ ] Setiap kelas ≥ 30 video dari ≥ 5 penutur
- [ ] Setiap kelas punya `verification_status` ≥ `VERIFIED-DICT` **dan** `community_verified: true`
- [ ] Tidak ada kelas dengan > 40% `null` pada field inti
- [ ] Split LOSO dibuat dan diverifikasi: **nol** penutur yang muncul di train dan test
- [ ] `feature_manifest.json` dan `extraction_config.json` ada dan cocok dengan data
- [ ] `DATASET_CARD.md` diperbarui
- [ ] Consent tersimpan untuk semua penutur, opsi rilis tercatat

### G5 — Etika dan rilis

- [ ] Consent tertulis/terekam untuk setiap penutur
- [ ] Pilihan rilis (video / landmark-only / tidak dirilis) dihormati
- [ ] Tidak ada nama asli penutur di nama file, anotasi, atau card
- [ ] Storage mentah terenkripsi dan akses terbatas
- [ ] Konsultan Tuli disebut sebagai kontributor (bukan "sumber data")

---

## 13. Peta Jalan

| Fase | Isi | Keluaran | Penentu selesai |
|---|---|---|---|
| **F0 — Validasi** | Sesi elisitasi §3.17 dengan 2 penutur Tuli Denpasar; peroleh Buku Saku Denpasar | 15 lembar terkoreksi, 3 deskripsi baru (`AIR`, `BELAJAR`, `TEMAN`) | G2 lulus |
| **F1 — Pilot** | 5 penutur × 6 rep × 15 kata = 450 video; ekstraksi landmark; anotasi | Dataset pilot + baseline LOSO | G1, G3 lulus |
| **F2 — Riset** | Naikkan ke 20 rep/penutur; tambah 2 penutur | 1.500 video; akurasi LOSO yang dapat dilaporkan | G4 lulus |
| **F3 — Produk** | 8–10 penutur; ONNX + WebRTC; uji lapangan | Demo publik terbatas | Metrik §10.7 terpenuhi |

Urutan ini tidak boleh dibalik. Memulai dari F3 (demo) menghasilkan produk yang meyakinkan pada 5 penutur dan gagal pada penutur ke-6.

---

## 14. Daftar Rujukan

Sumber dikelompokkan menurut jenis dan kegunaannya. Semua tautan diakses Desember 2026; kutipan akademik **tidak** disertakan kecuali penulis, judul, dan venue-nya terverifikasi.

### 14.1 Kamus dan rujukan leksikal

1. **DisabilitasKu — Kamus BISINDO.** 49 entri, deskripsi teks + thumbnail statis. `https://disabilitasku.id/isyarat`. *Kegunaan:* deskripsi gerak untuk `HALO`, `TERIMA_KASIH`, `MAAF`, `TOLONG`, `YA`, `TIDAK`, `SAYA`, `KAMU`, `NAMA`, `MAKAN`, `MINUM`, `SEKOLAH`. *Batasan:* tanpa video; tidak dapat memverifikasi arah, jumlah repetisi, atau varian Denpasar.
2. **meenta.net — Kamus BISINDO daring.** Deskripsi leksikal ringkas. *Kegunaan:* konfirmasi silang `MAAF` ("tangan 'A' pada paras dada, satu pusingan arah jam") dan `TERIMA_KASIH` (versi bibir).
3. **Buku Saku Bahasa Isyarat Daerah Denpasar** (komunitas, 2018/2019). *Kegunaan:* rujukan lokal yang paling relevan. *Status di proyek ini:* belum diperoleh; prioritas F0.

### 14.2 Dataset dan penelitian rekognisi BISINDO

4. **Kindy, A., Leonali, & Lucky, H. (2025).** *WL-BISINDO: A Word-Level Indonesian Sign Language Dataset.* Repositori: `https://github.com/AceKinnn/WL-BISINDO`. Kelas yang tumpang tindih dengan GESTUS: `Air`, `Belajar`, `Makan`, `Saya`, `Terima kasih`, `Teman` (+ `Maaf`). *Kegunaan:* bukti keberadaan kelas dan video referensi. *Batasan:* varian **Banten**, bukan Bali — tidak boleh dianggap standar Denpasar.
5. **Gunaya, Kesiman & Suputra (2026).** *Pengenalan Kosakata Dialek Denpasar…* (LSTM, sampling 15/20/25/30 frame; konfigurasi 30 frame: validation loss 7,8%, WER 13%). *Kegunaan:* bukti bahwa dataset 100 kosakata dialek Denpasar dapat dikumpulkan dan dilatih.
6. **IEEE (2024).** *Real-Time BISINDO Sign Language Recognition: A Dynamic Approach with GRU and LSTM Models Leveraging MediaPipe.* `https://ieeexplore.ieee.org/document/10467586`. *Kegunaan:* perbandingan arsitektur GRU vs LSTM pada MediaPipe.
7. **Springer, Univ. Access in the Information Society (2024).** *Empowering deaf communication: a novel LSTM model for recognizing Indonesian sign language.* `https://link.springer.com/article/10.1007/s10209-024-01095-1`. Melaporkan validation accuracy 92,857% pada metode skeleton-based. *Kegunaan:* konfigurasi LSTM + MediaPipe; perhatikan bahwa validation accuracy ≠ signer-independent accuracy.
8. **arXiv:2409.01975.** *1DCNNTrans: BISINDO Sign Language Interpreters in Improving the Inclusiveness of Public Services.* *Kegunaan:* opsi arsitektur hibrida CNN–Transformer.
9. **Penelitian GRU real-time BISINDO (2024/2025).** 1.662 keypoint, sekuens 60 frame, 300 sampel, 10 isyarat dinamis (termasuk `halo`), 2 lapis GRU, 415.946 parameter, akurasi 86,67%. *Kegunaan:* acuan ukuran model & panjang sekuens.

### 14.3 Linguistik BISINDO dan variasi regional

10. **Palfreyman, N. (2019).** *Variation in Indonesian Sign Language: A Typological and Sociolinguistic Analysis.* De Gruyter Mouton / Ishara Press. Korpus meliputi Solo, Makassar, Ambon, Padang, Pontianak, **Singaraja (Bali)**. *Kegunaan:* kerangka variasi regional; bab negasi relevan untuk `TIDAK`.
11. **Wedayanti, N. P. L., Lintangsari, A. P., & Wirawan, G. A. P. (2021).** *Perkembangan Bahasa Isyarat Daerah Denpasar.* Linguistik Indonesia. `http://ojs.linguistik-indonesia.org`. *Kegunaan:* variasi isyarat Denpasar/Bali, kemiripan dengan Makassar, perbedaan BISINDO–SIBI.
12. **Isma, S. T. P. (2012)** dan **Suwiryo, I. (2013)** — kajian awal bahasa isyarat Indonesia yang dirujuk oleh Wedayanti dkk. (2021). *Kegunaan:* latar variasi kota. *Catatan:* tidak dikutip langsung di dokumen ini; detail bibliografis harus diverifikasi sebelum digunakan di publikasi.

### 14.4 Teknis

13. **MediaPipe Holistic.** `https://ai.google.dev/edge/mediapipe/solutions/vision/holistic_landmarker`. 33 pose + 478 wajah (dengan iris) + 21+21 tangan; `pose_world_landmarks` dalam meter.
14. **MediaPipe Hands.** 21 landmark, indeks 0–20. `https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker`.
15. **MediaPipe Face Mesh.** 468 mesh + 10 iris; indeks kunci (10 dahi, 152 dagu, 61/291 sudut mulut). `https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker`.
16. **ELAN** (MPI Nijmegen). `https://archive.mpi.nl/tla/elan`. Untuk tier anotasi §4.2.
17. **ONNX Runtime.** `https://onnxruntime.ai/`. Untuk deploy §10.6.

### 14.5 Regulasi

18. **UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi.** Data biometrik wajah termasuk data pribadi yang bersifat spesifik (Pasal 4). Relevan untuk consent dan penyimpanan rekaman penutur.

### 14.6 Cara mengutip dokumen ini

```
Resman Widya Lab (2026). GESTUS — BISINDO Gesture Annotation & Dataset
Specification v1.0. GESTUS Technical Report GESTUS-SPEC-001.
```

Bila dataset GESTUS dirilis, sertakan juga kutipan untuk konsultan Tuli yang memvalidasi.

---

## Lampiran A — Template Informed Consent (ringkas)

> **Persetujuan Partisipasi Rekaman Bahasa Isyarat — Proyek GESTUS**
>
> **Tujuan.** Kami membangun sistem pengenalan BISINDO word-level. Rekaman Anda akan digunakan untuk melatih dan menguji model pengenalan isyarat.
>
> **Apa yang kami rekam.** Video dari pinggang ke atas, termasuk wajah dan kedua tangan Anda. Tidak ada audio yang dipublikasikan.
>
> **Bagaimana data disimpan.** Rekaman mentah disimpan terenkripsi, akses terbatas pada tim GESTUS. Identitas Anda hanya ada di file terpisah yang tidak dibagikan.
>
> **Pilihan publikasi (centang satu):**
> - [ ] **A.** Video penuh saya boleh dipublikasikan untuk penelitian.
> - [ ] **B.** Hanya data landmark (tanpa video) yang boleh dipublikasikan. *(disarankan)*
> - [ ] **C.** Data saya tidak boleh dipublikasikan sama sekali.
>
> **Hak Anda.** Anda dapat berhenti kapan saja tanpa konsekuensi, dan meminta penghapusan rekaman Anda kapan saja dengan menghubungi [kontak].
>
> **Kompensasi.** [nominal] untuk [durasi] sesi.
>
> **Kontak.** [nama, email, telepon]
>
> Nama: ____________  Tanggal: ____________  Tanda tangan: ____________
> (Verbal consent direkam dengan izin, untuk partisipan yang memilih tidak menandatangani.)
>
> **Untuk partisipan di bawah 18 tahun:** diperlukan persetujuan orang tua/wali + persetujuan partisipan.

---

## Lampiran B — Formulir Koreksi Isyarat (untuk konsultan Tuli)

Diisi per kata selama sesi validasi (G2).

| Field | Isi |
|---|---|
| Gloss | |
| Nama konsultan / ID | |
| Tanggal sesi | |
| **Apakah deskripsi kami benar?** | ☐ Benar ☐ Hampir benar ☐ Salah |
| Deskripsi yang benar (kata-kata konsultan sendiri) | |
| Tangan yang dipakai | ☐ Kanan ☐ Kiri ☐ Dua tangan |
| Bentuk tangan | |
| Posisi terhadap tubuh | ☐ Dahi ☐ Mata ☐ Pipi ☐ Hidung ☐ Mulut ☐ Dagu ☐ Leher ☐ Bahu ☐ Dada ☐ Perut ☐ Depan badan |
| Gerakan | ☐ Diam ☐ Naik ☐ Turun ☐ Maju ☐ Mundur ☐ Kiri ☐ Kanan ☐ Lingkaran ☐ Lain: ____ |
| Berapa kali diulang? | |
| Apakah ekspresi wajah mengubah arti? | ☐ Ya ☐ Tidak — jika ya, bagaimana: ____ |
| Apakah ini yang dipakai **dengan teman Tuli**? | ☐ Ya ☐ Tidak (yang dipakai: ____) |
| Apakah berbeda di Denpasar vs daerah lain? | ☐ Tidak tahu ☐ Ya: ____ |
| Isyarat lain untuk arti yang sama | |
| Catatan | |

---

## Lampiran C — Tabel Ringkas Referensi Cepat (untuk anotator)

| Gloss | Tangan | Handshape | Lokasi | Gerak | Repetisi | Non-manual wajib | Status |
|---|---|---|---|---|---|---|---|
| HALO | 1 R | `OPEN_5` | samping kepala | osilasi lateral | 1–3 | — | DICT |
| TERIMA_KASIH | 1 R | `FLAT_B` | dagu/bibir → depan | maju | 1 | — | DICT |
| MAAF | 1 R | `FIST_A` | dada | lingkaran | 1 | — | DICT |
| TOLONG | 1 R | `OPEN_5` | dada | lingkaran | 1–2 | — | DICT |
| YA | 1 R | `FIST_A` | dada | dorong ke depan | 1–2 | angguk | DICT |
| TIDAK | 1 R | `INDEX_1` | dada/bahu | kiri–kanan | 2–3 | geleng | DICT |
| SAYA | 1 R | `INDEX_1` | dada | sentuh dada | 1 | — | DICT |
| KAMU | 1 R | `INDEX_1` | depan torso | tunjuk keluar | 1 | kontak mata | DICT |
| NAMA | 1 R | `TWO_H` | dahi | ketuk | 2 | — | DICT |
| TEMAN | 2 | `UNKNOWN` | dada | saling mendekat | 1 | — | **VALIDASI** |
| MAKAN | 1 R | `PINCH`/`CUP_C` | → mulut | diagonal | 1–3 | — | DICT |
| MINUM | 1 R | `CUP_C` | → mulut | vertikal | 1 | mendongak | DICT |
| AIR | — | — | — | — | — | — | **VALIDASI** |
| BELAJAR | — | — | — | — | — | — | **VALIDASI** |
| SEKOLAH | 2 | `FLAT_B` | dada | buka ke samping | 1 | — | **VALIDASI** |

---

## Lampiran D — Kontrol Dokumen

| Versi | Tanggal | Perubahan |
|---|---|---|
| 1.0 | 2026-12-13 | Rilis awal. 15 lembar isyarat, schema v1.0, protokol, spesifikasi MediaPipe, checklist G1–G5. |

**Status ringkas untuk manajemen:** dokumen siap dipakai untuk **perencanaan dan perekaman**, **belum** siap dipakai untuk **pelabelan final**. 3 kelas (`AIR`, `BELAJAR`, `TEMAN`) memblokir training sampai gate G2 lulus. Tidak ada isyarat yang telah divalidasi penutur Tuli Denpasar pada saat rilis dokumen ini.

---

## Lampiran E — Status Implementasi dan Bukti Eksekusi

Bagian ini mencatat apa yang **sudah dijalankan**, bukan apa yang dirancang. Diperbarui 2026-12-13.

### E.1 Perubahan wajib terhadap §5.4

MediaPipe **1.4.0** menghapus `mp.solutions`. Implementasi lama (§5.4) tidak dapat dijalankan pada versi ini. Penggantinya:

| Hal | Nilai |
|---|---|
| API | `mediapipe.tasks.python.vision.HolisticLandmarker` |
| Mode | `RunningMode.VIDEO`, timestamp `int(i * 1000 / fps)` |
| Model | `holistic_landmarker.task` (float16, ±14 MB) dari `storage.googleapis.com/mediapipe-models` |
| Wajah | 478 landmark (iris selalu ikut di Tasks API — tidak ada opsi mematikannya) |

Versi yang benar-benar terpasang saat dokumen ini diuji: **Python 3.11.15, mediapipe 1.4.0, opencv 5.1.0, numpy 2.4.3**. Dicatat mesin-terbaca di `GESTUS_DATASET/metadata/extraction_config.json` — wajib ikut disalin ke setiap rilis dataset, karena tanpa itu landmark tidak dapat direproduksi.

Consequence: angka 553 di §5.2 tetap berlaku, tetapi **jalur kodenya berbeda** dari contoh Holistic lama. `mp.solutions` tidak lagi menjadi opsi.

### E.2 Yang sudah dieksekusi

| Uji | Hasil |
|---|---|
| `tests/test_e2e.py` (landmark sintetis → fitur → anotasi → validasi → split) | **11/11 PASS** |
| Ekstraksi video nyata (potret 30 frame, 640×480) | `face_rate 1.0`, `pose_rate 1.0`, `right_rate 0.767`, `left_rate 0.0` |
| `frame_features` pada `.npz` nyata | `(30, 81)`, 48/81 kolom berisi, NaN rate 0.60 |
| `impute(max_gap=5)` | 0 NaN tersisa, mask rate 0.533, kolom tangan kiri yang tak pernah terdeteksi bermask 0 |
| Gate anotasi | menolak `duration_ms` tak cocok, `eligible_for_training` tanpa verifikasi, dan field inti null |
| Split LOSO | 2 penutur sintetis, tanpa kebocoran |
| `tests/test_e2e.py` (versi akhir) | **41/41 PASS** — termasuk draf anotasi 15 kelas |
| `python -m gestus.pipeline` end-to-end pada video nyata | landmark → fitur `(30, 81)` → draf anotasi → `validate_errors: []` |

`gestus/pipeline.py` adalah jalur satu-perintah yang dipakai tim perekam: satu video masuk, satu `.npz` + satu JSON draf keluar, sudah tervalidasi terhadap schema. Field semantik tetap `null` dan `eligible_for_training` selalu `false` — draf bukan label. `gate_g1_pass` menolak take dengan deteksi tangan dominan di bawah 0.9.

Dua bug ditemukan oleh uji ini dan sudah diperbaiki: sudut jari hanya 10 per tangan (bukan 15; MCP butuh titik pergelangan), dan `_unit()` mengubah NaN menjadi sudut 90° palsu sehingga landmark hilang terlihat seperti tangan lurus.

### E.3 Dimensi fitur implementasi acuan

`gestus/features.py` menghasilkan **81 dimensi per frame**, bukan 1.659 (F1 mentah). Rincian: 2×32 per tangan (15 sudut, 3 normal telapak, 5 rasio ekstensi, 4 sebaran ujung jari, 3 jarak ke wajah, 1 jarak ke torso, 1 z relatif) + 1 jarak antar-tangan + 2 sudut siku + 12 kecepatan/percepatan + 2 flag kehadiran. Ini sesuai §10.2 (D ≈ 250–400 untuk model; 81 adalah versi minimum yang terbukti jalan, bukan usulan final).

### E.5 Jalur pengenalan: apa yang sudah bisa dan apa yang belum

Kode yang ada sekarang menutup seluruh rantai: `record.py` (webcam) → `pipeline.py` (landmark + fitur + draf anotasi) → `train.py` (klasifikasi + evaluasi) → `live.py` (webcam real-time). Yang belum ada hanya **datanya**.

| Kemampuan | Status | Syarat |
|---|---|---|
| Mengenali 2 kata (mis. `HALO` vs `TIDAK`) dari webcam | **bisa hari ini** | 6 take × 2 kata dari satu penutur, ~10 menit |
| Mengenali 15 kata | **belum** | 15 × 5 penutur × 6 take = 450 video + gate G2 |
| Mengenali "HALO, nama saya Ari" | **tidak** | di luar lingkup word-level; butuh model kalimat + fingerspelling |
| Mengenali nama orang | **tidak** | `NAMA` hanya kata "nama"; nama diri = *name sign* komunitas atau fingerspelling 26 huruf, kelas terpisah |

**Klasifikasi baseline.** Untuk dataset pilot, implementasi acuan memakai pooling `mean+std` atas 81 fitur (162-d) + MLP `(128, 64)`, bukan GRU 2×64. Alasan: dengan ratusan klip, GRU menghafal penutur; pooling membuang variasi temporal yang tidak stabil dan menyisakan konfigurasi tangan. GRU tetap target F2 setelah >1.000 klip (§10.4).

**Bukti eksekusi (data sintetis, 3 penutur × 2 kelas × 6 take):** LOSO **0,778** (chance 0,50; fold S01 1,00 / S02 0,83 / S03 0,50). Angka ini mengukur apakah kode evaluasi bekerja — **bukan** kemampuan BISINDO. Bahwa hasilnya tidak 1,00 justru bukti split-nya tidak bocor.

**Gate yang menolak, terverifikasi:** `video_id` tidak sesuai pola, `duration_ms` bukan integer, `eligible_for_training` tanpa verifikasi, field inti `null` tapi `eligible`, dan `gate_g1_pass` untuk take dengan deteksi tangan dominan < 0,9 (contoh nyata: 0,767 pada klip uji).

### E.6 Signer dependence: angka, bukan asumsi

Simulasi 5 penutur sintetis × 2 kelas × 6 take, rata-rata 5 seed, chance 0,500. Bias penutur sengaja dibuat lebih besar dari sinyal kelas — meniru kenyataan bahwa beda antar-orang sering melebihi beda antar-kata.

| Setup latihan | Akurasi pada penutur baru |
|---|---|
| 1 penutur | **0,511 ± 0,022** |
| 2 penutur | 0,717 ± 0,100 |
| 4 penutur | 0,967 ± 0,041 |
| split acak 5-fold (penutur tercampur) | 0,967 ± 0,024 |

Gap **0,456**. Model satu-penutur tampak sempurna pada split acak dan jatuh ke tingkat kebetulan pada penutur baru. Ini mekanisme *shortcut learning*: dengan satu penutur, pemisah termurah adalah kebiasaan orang itu, bukan bentuk isyarat.

**Hasil negatif yang penting:** kalibrasi naif (mengurangi rata-rata 3 klip tanpa label milik penutur baru) **memperburuk** akurasi 0,917 → 0,583. Ia ikut menghapus sinyal kelas yang statis (bentuk tangan). Jangan masukkan ke pipeline. Perbaikan yang benar adalah menambah penutur, bukan menormalkan per orang.

Reproduksi: `python tests/experiment_signer_gap.py`. Data sintetis: mengukur mekanisme, bukan besar efek pada BISINDO.

### E.7 Yang belum ada

| Item | Status |
|---|---|
| Video BISINDO | **tidak ada** — belum ada satu pun take |
| Model terlatih | tidak ada; tidak ada angka akurasi yang boleh diklaim |
| `AIR`, `BELAJAR`, `TEMAN` | tetap `null`, menunggu sesi penutur Tuli Denpasar |
| Validasi komunitas | 0 dari 15 kelas |

Spesifikasi ini siap dieksekusi; datasetnya belum.

### E.8 Training massal: apa yang menolong, apa yang tidak

Augmentasi fitur di `gestus/augment.py`: jitter (noise landmark), time-warp
(tempo penutur), amplitudo (ekspresivitas), time-mask (tangan keluar frame),
mirror kiri-kanan (penutur kidal). Diterapkan **hanya** pada lipatan latih.

Dataset sintetis 450 klip (15 kelas × 5 penutur × 6 take), chance 0.067:

| Konfigurasi | LOSO | gap vs split acak | waktu |
|---|---|---|---|
| tanpa augmentasi | 0.896 | 0.057 | 7.6 s |
| augmentasi ×2 | **0.976** | **0.006** | 16.8 s |
| augmentasi ×4 | 0.973 | 0.014 | 26.0 s |
| augmentasi ×2 + statistik temporal | 0.936 | 0.042 | 15.0 s |

Menaikkan jumlah klip menjadi 900:

| Cara menambah | LOSO | waktu |
|---|---|---|
| 5 penutur × 12 take | 0.986 | 23.8 s |
| 10 penutur × 6 take | 0.990 | 34.2 s |

**Kedua cara berhenti di sekitar 0.99.** Generator sintetis ini sudah mencapai
plafonnya, jadi ia **tidak bisa** menjawab "lebih baik tambah take atau tambah
penutur". Eksperimen yang bisa menjawab itu adalah E.6, di mana bias penutur
sengaja dibuat lebih besar dari sinyal kelas: di sana jumlah penutur menaikkan
akurasi dari 0.511 ke 0.967, sedangkan jumlah take per penutur tidak diuji.

Implikasi untuk protokol rekam: **jangan menambah take pada penutur yang sama
sebagai cara utama menaikkan akurasi.** Tambah penutur. Take tambahan hanya
menolong sampai variasi antar-take terkumpul (sekitar 6 per penutur); setelah
itu ia mengulang kebiasaan orang yang sama.

Catatan negatif yang harus dibawa ke data asli:

- augmentasi ×4 lebih buruk dari ×2 — salinan sintetis mulai menenggelamkan data asli
- statistik turunan temporal memperburuk (0.976 → 0.936) — varians tanpa sinyal
- mirror **wajib** menukar semua pasangan (tangan, siku, kecepatan, flag); menukar
  sebagian menghasilkan data mustahil yang tetap terlihat normal di loss
