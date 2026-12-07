# Test & Benchmark Report — Image Classification API

- **Tanggal:** 2026-12-06
- **Host Fisik & OS:** AMD Ryzen 5 PRO 5650U with Radeon Graphics (6 core / 12 logical processors), RAM 14,83 GiB (`15546816` KB), Microsoft Windows 11 Pro (Build `10.0.26200`)
- **Docker Backend:** Docker Engine `29.10.1`, Docker Desktop (Linux `overlayfs`), alokasi Docker VM: 12 vCPU, RAM `7,18 GiB` (`7705743360` byte)
- **Python Runtime:** `3.11.18` (`.venv` lokal & base image `python:3.11-slim`)
- **Versi Library Aktual:**
  - `torch==2.14.1+cpu`, `torchvision==0.29.1+cpu`
  - `fastapi==0.165.2`, `uvicorn==0.55.0`, `python-multipart==0.0.34`, `pillow==13.0.0`
  - `pydantic==2.14.4`, `starlette==1.10.0`, `numpy==2.4.6`
  - `pytest==9.2.0`, `httpx==0.29.0`
- **Ukuran Image Docker Gabungan (`uas-image-api:local`):** `1.43GB` disk usage (`324MB` content size), user non-root `appuser`.

---

## 1. Ringkasan Verifikasi Otomatis

| Pemeriksaan | Perintah | Hasil |
|---|---|---|
| Konsistensi paket | `.\.venv\Scripts\python.exe -m pip check` | `No broken requirements found.` (exit 0) |
| Unit test (gambar, model, API) | `.\.venv\Scripts\python.exe -m pytest -q -m "not integration"` | **30 passed**, 2 deselected (1 Starlette `httpx2` deprecation warning) |
| Integration test (model nyata) | `.\.venv\Scripts\python.exe -m pytest -q -s -m integration` | **2 passed** (`mobilenet_v3_large` & `efficientnet_b0`) |

---

## 2. Uji Integrasi Model Nyata & Sumber Foto

Sumber foto uji didokumentasikan di [tests/fixtures/SOURCES.md](../tests/fixtures/SOURCES.md) (seluruhnya berlisensi **CC0** dari Wikimedia Commons).

| File Uji | Harapan Konsep | `mobilenet_v3_large` (Aktual) | `efficientnet_b0` (Aktual) | Catatan |
|---|---|---|---|---|
| `golden_retriever.jpg` | `golden retriever` | `golden retriever` (`0.5905`) | `golden retriever` (`0.8515`) | Cocok |
| `coffee_mug.jpg` | `coffee mug` / `cup` | `cup` (`0.3094`) | `cup` (`0.3191`) | Memilih kelas tetangga `cup` |
| `banana.jpg` | `banana` | `banana` (`0.7579`) | `banana` (`0.6752`) | Cocok |
| `coffee_mug.png` | `coffee mug` / `cup` | `cup` (`0.3094`) | `cup` (`0.3191`) | Identik dengan versi JPEG |

*Catatan:* Uji semantik di sini hanya bersifat observasi pada 3 foto publik; ini bukan evaluasi akurasi dataset standar. Angka acuan resmi torchvision tetap berbeda dari pengukuran lokal: MobileNetV3-Large V2 (`75,274%` Top-1, 5,5M param, 0,22 GFLOPS) dan EfficientNet-B0 V1 (`77,692%` Top-1, 5,3M param, 0,39 GFLOPS).

---

## 3. Verifikasi Docker & Mode Offline (`--network none`)

*(Pada host pengujian, port `8000` dipakai proses Python lain PID `4352`, sehingga binding host memakai `127.0.0.1:18000:8000` sementara port internal container tetap `8000`, dan `curl.exe` memakai `--noproxy "*"` karena variabel `http_proxy` proxy sandbox lokal.)*

| Skenario | Startup Log (`MODEL` / `weights` / `torch_threads`) | Hasil Aktual |
|---|---|---|
| Docker Host Smoke (`MODEL_NAME` unset → default) | `model=mobilenet_v3_large weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2 categories=1000 torch_threads=6` | `/health` `200 {"status":"ok"}`; `/predict` JPEG `golden retriever` (`0.5905`), PNG `cup` (`0.3094`) |
| Docker Offline (`--network none`, default) | `model=mobilenet_v3_large ... torch_threads=6` | `OFFLINE_HEALTH: 200 {"status":"ok"}`; `OFFLINE_PREDICT: 200 {"label":"golden retriever","confidence":0.5904500484466553}` |
| Docker Host Smoke (`MODEL_NAME=efficientnet_b0`) | `model=efficientnet_b0 weights=EfficientNet_B0_Weights.IMAGENET1K_V1 categories=1000 torch_threads=6` | `/health` `200 {"status":"ok"}`; `/predict` JPEG `golden retriever` (`0.8515`), PNG `cup` (`0.3191`) |
| Docker Offline (`--network none`, `efficientnet_b0`) | `model=efficientnet_b0 ... torch_threads=6` | `OFFLINE_HEALTH: 200 {"status":"ok"}`; `OFFLINE_PREDICT: 200 {"label":"golden retriever","confidence":0.8515036702156067}` |

### Catatan deploy Debian dengan aaPanel

- HTTPS ke indeks CPU PyTorch memberi `HTTP 200` dari host dan gagal dengan `[Errno 101] Network is unreachable` dari container yang memakai jaringan default. Tes container dengan jaringan host memberi `HTTP 200`, lalu `docker build --network=host --progress=plain -t uas-image-api:local .` sukses memasang paket, mengunduh bobot untuk kedua model, dan mengekspor image.
- Peluncuran pertama gagal karena port host `127.0.0.1:5100` sudah dipakai. Panduan deploy memakai port host `5101` dengan port internal container `5100`. Penyebab spesifik gangguan jaringan default Docker belum diperiksa. [Langkah reproduksi dan penanganan error](../README.md#4-deploy-di-vps-linux--aapanel)

---

## 4. Eksperimen Benchmark CPU (Task 4b: Urutan A–B lalu B–A)

- **Konfigurasi per putaran:** 1 container aktif pada satu waktu (`--cpus=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1`), 1 worker Uvicorn, `torch.get_num_threads() = 1` terverifikasi di log startup.
- **Beban uji:** 5 pemanasan + 30 permintaan terukur (10 siklus × 3 foto identik berurutan: `golden_retriever.jpg`, `coffee_mug.jpg`, `banana.jpg`), batch 1, 1 request aktif, diukur dengan `time.perf_counter()`.
- **Metode persentil:** Interpolasi linear (Hyndman & Fan Type 7 / `linear_interpolation_R7`). Data mentah tiap request disimpan di [docs/benchmark_results.csv](benchmark_results.csv) (120 baris pengukuran).
- **Sampling memori:** `docker stats uas-image-api --format "{{.MemUsage}}"` di-stream paralel selama benchmark (interval observasi aktual ~0,51–0,52 detik, 20–23 sampel per putaran).

| Urutan | Model | Putaran | Sukses/Gagal | Median (ms) | p95 (ms) | Mean (ms) | Min–Max (ms) | Max RAM Teramati (MiB) | Sampel / Interval |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 (A) | `mobilenet_v3_large` | R1 | 30 / 0 | 31,510 | 35,981 | 32,245 | 29,541–42,692 | 298,70 | 23 / ~0,51s |
| 2 (B) | `efficientnet_b0` | R1 | 30 / 0 | 58,162 | 65,591 | 58,995 | 53,937–68,087 | 299,80 | 22 / ~0,51s |
| 3 (B) | `efficientnet_b0` | R2 | 30 / 0 | 57,830 | 66,536 | 61,436 | 51,656–155,725 | 300,10 | 22 / ~0,51s |
| 4 (A) | `mobilenet_v3_large` | R2 | 30 / 0 | 32,039 | 34,886 | 32,207 | 28,933–35,814 | 272,50 | 20 / ~0,52s |

**Perintah reproduksi (PowerShell, dari root repo):**

```powershell
$model = 'mobilenet_v3_large' # ulangi dengan 'efficientnet_b0'
docker run -d --rm --name uas-image-api --cpus=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e MODEL_NAME=$model -p 127.0.0.1:5100:5100 uas-image-api:local
.\.venv\Scripts\python.exe scripts\benchmark.py --base-url http://127.0.0.1:5100 --model-label $model --round-label R1 --warmup 5 --cycles 10 --csv-out docs\benchmark_results.csv
docker stop uas-image-api
```

---

## 5. Keterbatasan & Langkah Pengumpulan Tersisa

- Pengukuran latency dan RAM dilakukan untuk **1 request aktif berurutan** pada batas `--cpus=1` di host Windows/Docker Desktop; throughput trafik paralel dan kapasitas VPS minimum memerlukan uji beban terpisah.
- Sampling `docker stats` (~0,51s) cukup rapat untuk durasi ~11 detik per putaran, namun lonjakan memori sub-500 ms di antara tick tetap mungkin tidak tertangkap.
- **Status pengumpulan:** Repositori sudah tersedia di GitHub. Untuk pengumpulan, pastikan tautan mengarah ke branch yang memuat versi final, lalu sertakan video demo maksimal tiga menit yang bisa dibuka penilai.
