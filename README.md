# Image Classification API (UAS)

Layanan HTTP berbasis **FastAPI**, **PyTorch CPU**, dan **Docker** untuk mengklasifikasikan objek gambar (JPEG/PNG) ke dalam 1.000 kategori **ImageNet-1K** menggunakan model pretrained `torchvision`.

Untuk membuat sistem ini sendiri dari folder kosong, ikuti [panduan praktikum langkah demi langkah](docs/PANDUAN-BELAJAR.md).

## Masalah, Tujuan, dan Solusi

- **Masalah:** Aplikasi yang membutuhkan pengenalan objek dari foto memerlukan antarmuka HTTP standar untuk memanggil model AI tanpa harus melatih model dari awal.
- **Tujuan:** Menyediakan REST API sederhana (`GET /health` dan `POST /predict`) dalam satu image Docker CPU yang siap dipakai aplikasi lain.
- **Solusi:** Membungkus model pretrained `torchvision` (`mobilenet_v3_large` sebagai default dan `efficientnet_b0` sebagai kandidat pembanding via `MODEL_NAME`) dengan validasi gambar Pillow, inferensi CPU (`eval()` + `torch.inference_mode()`), dan pre-caching bobot saat build Docker agar siap berjalan offline.

## Batasan Penting

- **Cakupan ImageNet-1K:** Model hanya mengenali 1.000 kategori umum ImageNet-1K (misalnya hewan, kendaraan, benda sehari-hari). API ini **bukan** sistem diagnosis medis, penentu kematangan buah, detektor lokasi objek (bounding box), atau model khusus domain tertentu seperti BISINDO.
- **Arti Confidence:** Nilai `confidence` (`0.0`–`1.0`) adalah probabilitas **softmax** mentah dari model, **bukan** probabilitas kebenaran yang terkalibrasi secara statistik.
- **Tanpa Penyimpanan:** Gambar yang diunggah diproses langsung di memori, dibatasi maksimal **5 MiB (`5.242.880` byte)** dan **20 juta piksel**, serta tidak pernah disimpan ke disk.

## Struktur Proyek

```text
uas-image-api/
  app/
    __init__.py
    main.py          # FastAPI app, lifespan, GET /health, POST /predict
    model.py         # ImageClassifier (loader, CPU eval + inference_mode + softmax)
    images.py        # Validasi byte/piksel/MIME/EXIF & decode RGB Pillow
  tests/
    fixtures/        # 3 foto CC0 Wikimedia Commons + 1 konversi PNG + SOURCES.md
    test_images.py
    test_model.py
    test_api.py
    test_integration.py
  docs/
    ADR-001-Model-Selection.md
    ADR-002-Model-Lifecycle.md
    TEST_REPORT.md
    HANDOFF.md
    benchmark_results.csv
  scripts/
    benchmark.py     # Klien benchmark single-stream (warmup + 10x3 siklus)
  Dockerfile
  .dockerignore
  .gitignore
  requirements.txt
  requirements-dev.txt
  pytest.ini
  README.md
```

## Prasyarat

- **Mode Lokal:** Python **3.11** (atau `uv` yang otomatis mengunduh Python 3.11).
- **Mode Container (Disarankan):** Docker Engine / Docker Desktop (mendukung BuildKit).

## Cara Instalasi (Lokal)

Masuk ke folder proyek (`uas-image-api`), lalu pilih salah satu cara membuat virtual environment di bawah ini:

### Opsi A — Menggunakan `uv` (Direkomendasikan jika Python sistem bukan 3.11)

```powershell
# 1. Buat virtualenv Python 3.11 beserta pip
uv venv .venv --python 3.11 --seed

# 2. Pasang PyTorch + torchvision CPU wheels dari indeks resmi PyTorch CPU
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1

# 3. Pasang dependensi aplikasi + test/benchmark (atau ganti requirements-dev.txt -> requirements.txt untuk runtime saja)
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 4. Verifikasi tidak ada konflik dependensi
.\.venv\Scripts\python.exe -m pip check
```

### Opsi B — Menggunakan `venv` Bawaan Python 3.11

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
pip install -r requirements-dev.txt
pip check
```

**Linux / macOS (Bash):**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
pip install -r requirements-dev.txt
pip check
```

> **Catatan:** Jangan menggabungkan wheel PyTorch CPU dengan indeks default PyPI tanpa `--index-url https://download.pytorch.org/whl/cpu`, karena PyPI dapat mengunduh paket CUDA yang jauh lebih besar.

## Menjalankan Secara Lokal

```powershell
# Default: mobilenet_v3_large
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 5100
```

Untuk mengganti kandidat model secara lokal:

```powershell
$env:MODEL_NAME = "efficientnet_b0"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 5100
```

## Cara Instalasi & Menjalankan via Docker

Satu `Dockerfile` memakai `python:3.11-slim`, user non-root (`appuser`), dan menyertakan cache kedua bobot di `/opt/torch-cache` sehingga container dapat berjalan tanpa akses internet.

### 1. Pasang dan cek Docker

| Sistem operasi | Cara pemasangan |
|---|---|
| Debian | Pasang Docker Engine dan plugin Buildx dari repositori resmi. [Panduan Docker untuk Debian](https://docs.docker.com/engine/install/debian/) |
| Windows | Pasang dan buka Docker Desktop, lalu gunakan mode Linux containers dengan backend WSL 2. [Panduan Docker untuk Windows](https://docs.docker.com/desktop/setup/install/windows-install/) |
| macOS | Pasang dan buka Docker Desktop sesuai jenis prosesor, Intel atau Apple Silicon. [Panduan Docker untuk macOS](https://docs.docker.com/desktop/setup/install/mac-install/) |

Jalankan `docker version` dan pastikan bagian `Server` tampil. Jalankan juga `docker buildx version` untuk mengecek Buildx. Proses build memerlukan internet untuk mengunduh image dasar, paket, dan bobot model.

### 2. Clone Repositori dari GitHub

Jika branch `feat/uas-image-api` belum di-merge ke `main`, clone secara eksplisit dari branch `feat/uas-image-api`:

```bash
git clone -b feat/uas-image-api https://github.com/okyueki/uas_tpl_api_klasifikasi_gambar.git
cd uas_tpl_api_klasifikasi_gambar
```

*(Jika sudah di-merge ke `main`, cukup jalankan `git clone https://github.com/okyueki/uas_tpl_api_klasifikasi_gambar.git`.)*

### 3. Build dan jalankan di Debian, Windows, atau macOS

Jalankan perintah berikut dari folder yang berisi `Dockerfile` melalui PowerShell di Windows atau terminal di Debian dan macOS. Docker mengikuti arsitektur host secara default, yaitu `linux/amd64` pada Intel/AMD x86-64 dan `linux/arm64` pada Apple Silicon atau Debian ARM64.

```sh
docker build -t uas-image-api:local .
docker run --rm -d --name uas-image-api -p 127.0.0.1:5100:5100 uas-image-api:local
```

Buka <http://127.0.0.1:5100/health> dan pastikan hasilnya `{"status":"ok"}`. Untuk mencoba prediksi, buka <http://127.0.0.1:5100/docs>, pilih `POST /predict`, lalu unggah foto JPEG atau PNG. Jika API belum merespons, cek startup dengan `docker logs uas-image-api`.

Model default adalah `mobilenet_v3_large`. Untuk beralih ke `efficientnet_b0`, hentikan container yang sedang berjalan terlebih dahulu.

```sh
docker stop uas-image-api
docker run --rm -d --name uas-image-api -e MODEL_NAME=efficientnet_b0 -p 127.0.0.1:5100:5100 uas-image-api:local
```

Untuk mencoba startup tanpa akses jaringan, jalankan container terpisah dan periksa lognya.

```sh
docker run --rm -d --name uas-image-api-offline --network none uas-image-api:local
docker logs uas-image-api-offline
docker stop uas-image-api-offline
```

Gunakan `docker stop uas-image-api` untuk menghentikan API lokal saat selesai.

### 4. Deploy di VPS Linux / aaPanel

1. Pastikan **Docker** sudah terpasang di VPS (lewat menu **Docker** di aaPanel atau SSH), dan ruang disk cukup (ukuran image gabungan sekitar `1,43 GB`). Jika RAM VPS terbatas (`1 GB`), siapkan swap `1–2 GB` terlebih dahulu.
2. Masuk ke folder proyek hasil `git clone`, lalu build dengan BuildKit aktif dan jalankan container agar otomatis hidup kembali saat VPS reboot:

```bash
# 1. Build image dengan BuildKit (dibutuhkan oleh --mount cache/bind di Dockerfile)
DOCKER_BUILDKIT=1 docker build -t uas-image-api:local .

# 2. Jalankan container (bind ke localhost untuk dipakai di belakang Reverse Proxy aaPanel)
docker run -d --restart unless-stopped --name uas-image-api \
  -p 127.0.0.1:5100:5100 uas-image-api:local

# 3. Verifikasi service aktif
curl -f http://127.0.0.1:5100/health
```

3. **Integrasi Reverse Proxy aaPanel (Direkomendasikan):**
   - Buat website/domain di menu **Website** aaPanel → buka **Reverse proxy** → **Add reverse proxy** dengan Target URL `http://127.0.0.1:5100`.
   - Pada konfigurasi Nginx site tersebut, pastikan `client_max_body_size` minimal `10M;` agar unggahan gambar hingga batas API (`5 MiB`) tidak tertahan oleh Nginx.
   - Aktifkan SSL (Let's Encrypt) pada tab **SSL** bila menggunakan domain publik.
4. **Akses langsung tanpa domain (opsional):** ganti `-p 127.0.0.1:5100:5100` menjadi `-p 5100:5100`, lalu buka port `5100` pada menu **Security** aaPanel dan firewall provider VPS.

### Troubleshooting Umum

- **Port `5100` sudah terpakai di host:** Ganti port host menjadi misalnya `5101` (`-p 127.0.0.1:5101:5100` atau `--port 5101`), lalu akses `http://127.0.0.1:5101`.
- **Error `curl` ke `127.0.0.1` saat memakai proxy:** Tambahkan `--noproxy "*"` pada perintah `curl.exe` agar trafik localhost tidak dilewatkan ke HTTP proxy.
- **`docker build` gagal karena `http_proxy` lokal (`127.0.0.1:...`):** Hapus sementara variabel `http_proxy`/`https_proxy` di shell sebelum menjalankan `docker build`.

## Contoh Penggunaan & Swagger UI

- **Swagger UI:** Buka `http://127.0.0.1:5100/docs` di browser untuk menguji endpoint secara interaktif.
- **Health check:**

```powershell
curl.exe -f http://127.0.0.1:5100/health
```

- **Prediksi JPEG & PNG:**

```powershell
curl.exe -f -F "file=@tests/fixtures/golden_retriever.jpg;type=image/jpeg" http://127.0.0.1:5100/predict
curl.exe -f -F "file=@tests/fixtures/coffee_mug.png;type=image/png" http://127.0.0.1:5100/predict
```

**Contoh ilustratif format respons JSON (200 OK):**

```json
{"label":"golden retriever","confidence":0.9342}
```

**Contoh hasil ukur aktual lokal (`mobilenet_v3_large` pada Docker/Uvicorn):**

- `golden_retriever.jpg` → `{"label":"golden retriever","confidence":0.5904500484466553}`
- `coffee_mug.png` → `{"label":"cup","confidence":0.30935990810394287}`

**Ringkasan status error API:** `400` (file kosong/rusak/truncated/MIME mismatch), `413` (>5 MiB atau >20 juta piksel), `415` (format/Content-Type bukan JPEG/PNG), `422` (field `file` tidak ada), `503` (model belum siap), `500` (kegagalan inferensi generik).

## Pengujian & Benchmark

```powershell
# Unit test cepat (tanpa mengunduh bobot)
python -m pytest -q -m "not integration"

# Integration test dengan model nyata & foto CC0
python -m pytest -q -s -m integration

# Benchmark klien (membutuhkan httpx dari requirements-dev.txt)
python scripts/benchmark.py --base-url http://127.0.0.1:5100 --model-label mobilenet_v3_large --round-label R1 --warmup 5 --cycles 10 --csv-out docs/benchmark_results.csv
```

## Dokumentasi Keputusan & Laporan

- [ADR-001: Pemilihan Model Default](docs/ADR-001-Model-Selection.md)
- [ADR-002: Siklus Hidup Model](docs/ADR-002-Model-Lifecycle.md)
- [Laporan Pengujian & Benchmark (TEST_REPORT.md)](docs/TEST_REPORT.md)
- [Sumber & Lisensi Foto Uji](tests/fixtures/SOURCES.md)

## Sumber Resmi

- Torchvision Models: https://docs.pytorch.org/vision/stable/models.html
- MobileNetV3-Large: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html
- EfficientNet-B0: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html
- PyTorch Previous Versions: https://pytorch.org/get-started/previous-versions/
- FastAPI Request Files: https://fastapi.tiangolo.com/tutorial/request-files/
- FastAPI Lifespan Events: https://fastapi.tiangolo.com/advanced/events/
- Docker Documentation: https://docs.docker.com/
