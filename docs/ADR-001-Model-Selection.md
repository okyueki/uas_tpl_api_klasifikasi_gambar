# ADR-001: Pemilihan Model Default Klasifikasi Gambar

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Layanan HTTP klasifikasi gambar ini berjalan pada satu container CPU tanpa GPU, dengan mandat membandingkan dua model pretrained ImageNet-1K dari `torchvision` untuk menentukan kandidat default (`MODEL_NAME` dapat diganti saat startup).

| Kandidat | Weights Eksplisit | Parameter | GFLOPS | Top-1 ImageNet-1K (Acuan) |
|---|---|---:|---:|---:|
| `mobilenet_v3_large` | `MobileNet_V3_Large_Weights.IMAGENET1K_V2` | 5,5 juta | 0,22 | 75,274% |
| `efficientnet_b0` | `EfficientNet_B0_Weights.IMAGENET1K_V1` | 5,3 juta | 0,39 | 77,692% |

*Angka referensi berasal dari dokumentasi resmi torchvision; bukan hasil pengujian lokal.*

## Decision

Menetapkan **`mobilenet_v3_large`** (`MobileNet_V3_Large_Weights.IMAGENET1K_V2`) sebagai **model default**, dan tetap menyediakan **`efficientnet_b0`** (`EfficientNet_B0_Weights.IMAGENET1K_V1`) melalui variabel lingkungan `MODEL_NAME=efficientnet_b0`.

## Hasil Uji Lokal & Perbandingan

Pengukuran dilakukan berurutan **A–B lalu B–A** pada 1 container aktif per waktu (`--cpus=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch_threads=1`, 5 pemanasan + 30 permintaan per putaran dengan 3 foto CC0 identik). Host: AMD Ryzen 5 PRO 5650U (Windows 11 Pro, Docker Desktop 29.10.1 / WSL2).

| Model | Putaran | Sukses/Total | Median (ms) | p95 (ms, R7) | Max RAM Teramati (MiB) |
|---|---|---:|---:|---:|---:|
| `mobilenet_v3_large` | R1 (A) | 30/30 | 31,510 | 35,981 | 298,70 |
| `mobilenet_v3_large` | R2 (A) | 30/30 | 32,039 | 34,886 | 272,50 |
| `efficientnet_b0` | R1 (B) | 30/30 | 58,162 | 65,591 | 299,80 |
| `efficientnet_b0` | R2 (B) | 30/30 | 57,830 | 66,536 | 300,10 |

- Seluruh 120 permintaan benchmark sukses (0 gagal).
- `mobilenet_v3_large` konsisten **~1,83× lebih cepat** (~31,5–32,0 ms vs ~57,8–58,2 ms median), sedangkan selisih variasi antarputaran (<0,6 ms) jauh lebih kecil dari selisih antarmodel (~26 ms).
- Pemakaian RAM puncak hampir setara (~272,5–298,7 MiB vs ~299,8–300,1 MiB) dan keduanya berbagi satu image Docker (`1,43 GB` disk usage).

## Trade-offs & Kondisi Peninjauan Ulang

- **Keuntungan:** Respons CPU paling rendah untuk satu unggahan pada 1 vCPU, tetap memakai kelas ImageNet-1K yang identik (`golden retriever`, `cup`, `banana` pada uji lokal).
- **Konsekuensi:** Akurasi acuan ImageNet-1K 2,418 poin persentase lebih rendah dibanding `efficientnet_b0` (`75,274%` vs `77,692%`).
- **Tinjau ulang keputusan jika:** Beban kerja bergeser ke host dengan GPU atau CPU lebih cepat di mana selisih ~26 ms/request dapat diabaikan dan +2,418 pp akurasi acuan menjadi prioritas utama (cukup set `MODEL_NAME=efficientnet_b0`).
