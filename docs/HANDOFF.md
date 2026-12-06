# Handoff — Image Classification API (UAS)

- **Tanggal:** 2026-12-06
- **Branch:** `feat/uas-image-api`
- **Tahap terakhir terverifikasi:**
  - Task 3 selesai: `app/main.py` diimplementasikan via TDD (`tests/test_api.py` gagal sebelum implementasi, lalu seluruh 30 unit test pada `pytest -q -m "not integration"` lulus). Smoke test Uvicorn lokal (`127.0.0.1:18000`, karena port host `8000` dipakai PID 4352) mengembalikan `{"status":"ok"}` untuk `/health` dan prediksi valid untuk JPEG & PNG.
- **File yang dibuat/berubah:**
  - `app/main.py`, `tests/test_api.py`, `docs/HANDOFF.md`
- **Perintah verifikasi terakhir:**
  - `.\.venv\Scripts\python.exe -m pytest -q -m "not integration"` -> `30 passed, 2 deselected`
  - Uvicorn live curl (`--noproxy "*"` pada `127.0.0.1:18000`): `/health` 200, `/predict` JPEG & PNG 200.
- **Masalah terbuka:** Port host `8000` dipakai proses Python lain (PID 4352); di host pengujian port binding memakai `18000:8000` sementara internal container tetap `8000`.
- **Langkah berikutnya:** Buat `Dockerfile`, build `uas-image-api:local`, dan jalankan smoke test serta uji offline (`--network none`) untuk kedua nilai `MODEL_NAME`.
