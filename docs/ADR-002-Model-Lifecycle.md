# ADR-002: Siklus Hidup Model (Startup Load & Build-Time Weight Caching)

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Layanan dikemas menggunakan FastAPI + satu `Dockerfile` pada satu proses Uvicorn CPU (`--workers 1`), harus fail-fast apabila model gagal dimuat, wajib berjalan tanpa akses internet saat runtime (`--network none`), dan tidak boleh menyimpan gambar unggahan pengguna.

## Decision

1. **Startup loading via FastAPI `lifespan`:** `ImageClassifier.load()` dipanggil tepat satu kali saat aplikasi startup dan disimpan di `app.state.classifier` (dapat di-inject saat unit test via `create_app(loader=...)`). Bobot tidak dimuat saat impor modul.
2. **Pre-caching bobot saat `docker build`:** Kedua bobot resmi (`MobileNet_V3_Large_Weights.IMAGENET1K_V2` dan `EfficientNet_B0_Weights.IMAGENET1K_V1`) diunduh ke `TORCH_HOME=/opt/torch-cache` pada tahap build image dengan izin baca untuk user non-root (`appuser`, UID 1001). Variabel `MODEL_NAME` tidak dipatenkan di `ENV` saat build.
3. **Fail-fast & health check akurat:** Jika `MODEL_NAME` tidak valid atau load gagal saat startup, proses berhenti dan tidak menerima trafik HTTP. `GET /health` mengembalikan `503` jika `app.state.classifier` belum tersedia dan `200` hanya bila model siap.

## Alternatives Considered

### Memuat model setiap request
- **Ditolak:** Mengakibatkan latensi ekstra ratusan milidetik hingga detik per request serta lonjakan alokasi memori pada CPU.

### Mengunduh bobot saat container startup (runtime)
- **Ditolak:** Membutuhkan akses internet saat container dijalankan (gagal pada uji `--network none`), memperlambat cold start, dan rentan kegagalan jaringan eksternal.

## Consequences & Trade-offs

- **Reliabilitas offline:** Container lulus uji `--network none` untuk kedua nilai `MODEL_NAME` tanpa mengunduh ulang bobot.
- **Ukuran image vs efisiensi runtime:** Image gabungan berukuran `1,43 GB` (`324 MB` content size) karena menyimpan Python 3.11 slim, PyTorch CPU + torchvision, serta cache kedua bobot; menghindari kebutuhan Docker Compose atau volume eksternal.
- **Isolasi satu model per proses:** Setiap proses Uvicorn memuat tepat satu model aktif sesuai `MODEL_NAME`, menjaga RAM puncak tetap di kisaran ~273–300 MiB pada `--cpus=1`.
