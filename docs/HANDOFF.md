# Handoff — Image Classification API (UAS)

- **Tanggal:** 2026-12-06
- **Branch:** `feat/uas-image-api`
- **Tahap terakhir terverifikasi:**
  - Task 2 selesai: `app/model.py` diimplementasikan via TDD (`tests/test_model.py` 7/7 lulus); `tests/test_integration.py` untuk kedua model nyata (`mobilenet_v3_large` & `efficientnet_b0`) dengan 3 foto berlisensi CC0 Wikimedia Commons + 1 varian PNG lulus (2/2).
- **File yang dibuat/berubah:**
  - `app/model.py`, `tests/test_model.py`, `tests/test_integration.py`, `tests/fixtures/*`, `docs/HANDOFF.md`
- **Perintah verifikasi terakhir:**
  - `.\.venv\Scripts\python.exe -m pytest tests/test_model.py -q` -> `7 passed`
  - `.\.venv\Scripts\python.exe -m pytest tests/test_integration.py -q -s -m integration` -> `2 passed`
- **Masalah terbuka:** Belum ada.
- **Langkah berikutnya:** Verifikasi `tests/test_api.py` gagal (RED), lalu implementasikan `app/main.py` (GREEN).
