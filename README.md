# Image Classification API (UAS)

Layanan HTTP berbasis **FastAPI**, **PyTorch CPU**, dan **Docker** untuk mengklasifikasikan objek gambar (JPEG/PNG) ke dalam 1.000 kategori **ImageNet-1K** menggunakan model pretrained `torchvision`.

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

## Instalasi & Menjalankan Secara Lokal

Prasyarat: **Python 3.11**.

```powershell
# 1. Buat & aktifkan virtualenv Python 3.11
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Pasang PyTorch + torchvision CPU wheels dari indeks resmi PyTorch CPU
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1

# 3. Pasang dependensi web & validasi gambar (atau requirements-dev.txt untuk test & benchmark)
pip install -r requirements-dev.txt

# 4. Verifikasi konsistensi dependensi
pip check

# 5. Jalankan server lokal (default: mobilenet_v3_large)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Untuk mengganti kandidat model secara lokal:

```powershell
$env:MODEL_NAME = "efficientnet_b0"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Menjalankan dengan Docker

Satu `Dockerfile` memakai `python:3.11-slim`, user non-root (`appuser`), dan menyertakan cache kedua bobot di `/opt/torch-cache` sehingga container dapat berjalan tanpa akses internet.

```powershell
# Build image
docker build -t uas-image-api:local .

# Jalankan default (mobilenet_v3_large)
docker run --rm -d --name uas-image-api -p 127.0.0.1:8000:8000 uas-image-api:local

# Atau jalankan kandidat kedua (efficientnet_b0)
docker run --rm -d --name uas-image-api -e MODEL_NAME=efficientnet_b0 -p 127.0.0.1:8000:8000 uas-image-api:local
```

*(Catatan: jika port host `8000` dipakai proses lain, gunakan mapping seperti `-p 127.0.0.1:18000:8000`. Jika terminal memakai `http_proxy`, tambahkan `--noproxy "*"` pada `curl.exe` untuk localhost.)*

## Contoh Penggunaan & Swagger UI

- **Swagger UI:** Buka `http://127.0.0.1:8000/docs` di browser untuk menguji endpoint secara interaktif.
- **Health check:**

```powershell
curl.exe -f http://127.0.0.1:8000/health
```

- **Prediksi JPEG & PNG:**

```powershell
curl.exe -f -F "file=@tests/fixtures/golden_retriever.jpg;type=image/jpeg" http://127.0.0.1:8000/predict
curl.exe -f -F "file=@tests/fixtures/coffee_mug.png;type=image/png" http://127.0.0.1:8000/predict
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
python scripts/benchmark.py --base-url http://127.0.0.1:8000 --model-label mobilenet_v3_large --round-label R1 --warmup 5 --cycles 10 --csv-out docs/benchmark_results.csv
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
