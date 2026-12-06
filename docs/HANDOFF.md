# Handoff — Image Classification API (UAS)

- **Tanggal:** 2026-12-06
- **Branch:** `feat/uas-image-api`
- **Tahap terakhir terverifikasi:**
  - Review ponytail & optimasi diterapkan (`app/images.py`, `app/model.py`, `app/main.py`, `Dockerfile`, `scripts/benchmark.py`); 30/30 unit test lulus.
  - Task 4 selesai: `uas-image-api:local` (`1.43GB` disk / `324MB` content size, non-root `appuser`), smoke test host (`127.0.0.1:18000->8000`) dan uji offline `--network none` lulus untuk `mobilenet_v3_large` (default) dan `efficientnet_b0`.
- **File yang dibuat/berubah:**
  - `Dockerfile`, `scripts/benchmark.py`, `app/images.py`, `app/model.py`, `app/main.py`, `docs/HANDOFF.md`
- **Perintah verifikasi terakhir:**
  - `.\.venv\Scripts\python.exe -m pytest -q -m "not integration"` -> `30 passed, 2 deselected`
  - Docker host smoke + `--network none` offline tests -> 200 OK `/health` dan `/predict` untuk kedua model.
- **Masalah terbuka:** Belum ada.
- **Langkah berikutnya:** Jalankan eksperimen benchmark Task 4b urutan A–B lalu B–A (`--cpus=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) + sampling memori `docker stats`.
