# Handoff — Image Classification API (UAS)

- **Tanggal:** 2026-12-06
- **Branch:** `feat/uas-image-api` (dari `main` `6a4b67a`)
- **Tahap terakhir terverifikasi:**
  - Task 1–5 (implementasi TDD, unit & integration tests, Dockerfile, smoke & `--network none` offline tests untuk kedua model, eksperimen benchmark Task 4b A–B–B–A + `docker stats`, `ADR-001`, `ADR-002`, `README.md`, `TEST_REPORT.md`) selesai.
- **Keputusan arsitektur:**
  - Model default tetap `mobilenet_v3_large` (`MobileNet_V3_Large_Weights.IMAGENET1K_V2`), median ~31,5–32,0 ms vs `efficientnet_b0` ~57,8–58,2 ms pada `--cpus=1` (`torch_threads=1`).
- **Perintah verifikasi final (dijalankan setelah edit terakhir):**
  - `pip check` -> `No broken requirements found.`
  - `pytest -q -m "not integration"` -> `30 passed, 2 deselected`
  - `pytest -q -m integration` -> `2 passed`
  - Docker host smoke + `--network none` offline tests -> lulus untuk kedua `MODEL_NAME`.
- **Langkah pengumpulan yang masih tertunda (butuh pemilik akun):**
  - Buat & push ke repositori GitHub terverifikasi (atau merge ke `main` sesuai preferensi).
  - Rekam video demo maksimal 3 menit (0:00–0:30 tujuan + container aktif, 0:30–1:30 `/health` & `/predict` via `/docs`, 1:30–2:30 hasil ukur ADR-001 & lifecycle ADR-002, sisakan waktu tunjukkan repo).
