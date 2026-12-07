# Image Classification API — Implementation Plan (UAS)

> Untuk Codex Agent: gunakan superpowers:executing-plans bila tersedia. Kerjakan bertahap, test sebelum implementasi lalu ulangi test. Jangan menandai pekerjaan selesai tanpa bukti aktual.

**Goal:** Membangun API klasifikasi objek gambar dengan FastAPI dan satu Dockerfile. Bandingkan dua kandidat pretrained, MobileNetV3-Large dan EfficientNet-B0, untuk menentukan model default. Kumpulkan repo GitHub dan video demo maksimal 3 menit.

**Architecture:** Satu layanan CPU menerima JPEG/PNG, melakukan validasi, preprocessing sesuai weights resmi, inference, dan mengembalikan label top-1 serta confidence. Model dimuat sekali saat startup; bobot disertakan saat build Docker.

**Tech Stack:** Python 3.11, PyTorch CPU, torchvision, FastAPI, Uvicorn, Pillow, pytest, httpx.

**Spec:** Ketentuan UAS pada bagian 1 dokumen ini. Dokumen ini berdiri sendiri dan menggantikan rencana lama.

## 1. Masalah, tujuan, solusi dan ketentuan
- Masalah: aplikasi yang membutuhkan pengenalan objek dari foto memerlukan antarmuka standar untuk menggunakan model AI, tanpa harus membuat model sendiri.
- Tujuan: menyediakan layanan HTTP yang dapat dipanggil aplikasi lain untuk klasifikasi gambar.
- Solusi: model pretrained ImageNet dengan 1.000 kategori, dibungkus FastAPI dan Docker.
- Wajib: POST /predict (unggah gambar → label dan confidence), GET /health, satu Dockerfile, README cara menjalankan, dua ADR maksimal satu halaman masing-masing, repo GitHub dan video demo maksimal 3 menit.
- Contoh demo: foto anjing, kendaraan, atau benda sehari-hari yang kategorinya tersedia di ImageNet. Ini API umum, bukan sistem diagnosis, kematangan buah, deteksi posisi objek, atau model khusus BISINDO. Studi kasus khusus belum diputuskan; jangan membuat klaim manfaat domain yang belum diuji.
- Dilarang menambah training, fine-tuning, dataset training, database, UI khusus, autentikasi, microservices, Kubernetes, GPU wajib, atau Docker Compose. Swagger UI bawaan cukup.
- Tidak perlu akurasi minimum yang dibuat-buat. Confidence adalah probabilitas softmax model, bukan probabilitas kebenaran yang terkalibrasi.

## 2. Keputusan global
| Komponen | Keputusan |
|---|---|
| Kandidat A | MODEL_NAME=mobilenet_v3_large (default awal) |
| Kandidat B | MODEL_NAME=efficientnet_b0, torchvision.models.efficientnet_b0 dengan EfficientNet_B0_Weights.IMAGENET1K_V1 |
| Bobot kandidat A | MobileNet_V3_Large_Weights.IMAGENET1K_V2 (eksplisit, bukan DEFAULT) |
| Preprocessing | weights.transforms() |
| Label | weights.meta["categories"] (jangan ubah spasi/nama) |
| Inference | CPU, eval(), torch.inference_mode(), softmax(dim=1), argmax |
| Deployment | Python 3.11 slim, satu proses Uvicorn, port 5100, user non-root |
| Batas input | JPEG/PNG, maksimal 5 MiB (5242880 byte) dan 20 juta piksel |
| Penyimpanan | tidak menyimpan gambar pengguna |
| Dependensi | versi exact yang kompatibel dan teruji; torch/torchvision CPU dari indeks resmi |
| Konfigurasi | Baca MODEL_NAME saat startup, terima dua nilai di atas. Nilai lain menggagalkan startup dengan pesan jelas. Satu proses memuat satu model aktif. Log nama dan bobot saat startup. |

### Pertanyaan keputusan

Pada CPU tempat demo, model mana memberi waktu respons yang lebih sesuai untuk satu unggahan, dan berapa memori yang dipakainya? Dua kandidat menyelesaikan tugas ImageNet-1K yang sama dan jumlah parameternya berdekatan. Nilai referensi dari [tabel resmi torchvision](https://docs.pytorch.org/vision/stable/models.html) berikut berlaku untuk bobot yang ditentukan di atas.

| Kandidat | Parameter | GFLOPS | Top-1 ImageNet-1K |
|---|---:|---:|---:|
| MobileNetV3-Large V2 | 5,5 juta | 0,22 | 75,274% |
| EfficientNet-B0 V1 | 5,3 juta | 0,39 | 77,692% |

B0 unggul 2,418 poin persentase pada tolok ukur tersebut. Latency API dan RAM container diukur pada tahap 4. Akurasi lokal, kapasitas VPS minimum, dan throughput trafik paralel memerlukan eksperimen tersendiri.

## 3. Kontrak API
### GET /health
- HTTP 200: {"status":"ok"} hanya bila model sudah siap.
- HTTP 503: {"detail":"Model not ready"} jika aplikasi berjalan tetapi model belum siap.
- Kegagalan load awal menggagalkan startup (fail fast); tidak mengembalikan status palsu. Dalam keadaan startup gagal, server tidak menerima HTTP.

### POST /predict
Content-Type: multipart/form-data; field wajib: file.
HTTP 200, contoh ilustratif (bukan hasil eksperimen):
```json
{"label":"golden retriever","confidence":0.9342}
```
- label: string nonkosong dari daftar kategori weights.
- confidence: float finite antara 0 dan 1; bukan persen.
- HTTP 413: file melampaui 5 MiB atau gambar melampaui 20 juta piksel.
- HTTP 415: format gambar yang dapat diidentifikasi bukan JPEG/PNG, atau Content-Type part tidak didukung.
- HTTP 400: file kosong, rusak, tidak dapat didekode atau MIME JPEG/PNG tidak cocok dengan format aktual.
- HTTP 422: field file tidak ada (validasi FastAPI).
- HTTP 503: model belum siap; HTTP 500: inference gagal, pesan generik, log internal tidak mengandung gambar pengguna.
- Semua error custom memakai {"detail":"pesan"}; 422 memakai format validasi standar FastAPI.
- Terima image/jpeg dan image/png; periksa isi aktual dengan Pillow, bukan hanya ekstensi. Batasi pembacaan file sampai limit+1; batas ini mengatur payload file aplikasi, bukan perlindungan penuh dari upload multipart besar di jaringan.
- EXIF orientation disesuaikan, konversi RGB untuk grayscale/RGBA; tangani decompression bomb dan gambar truncated; tutup file dalam finally.

## 4. Struktur dan antarmuka
```text
image-classification-api/
  app/
    __init__.py
    main.py
    model.py
    images.py
  tests/
    test_images.py
    test_model.py
    test_api.py
    test_integration.py
  docs/
    ADR-001-Model-Selection.md
    ADR-002-Model-Lifecycle.md
    TEST_REPORT.md
    HANDOFF.md
  scripts/
    benchmark.py
  Dockerfile
  .dockerignore
  .gitignore
  requirements.txt
  requirements-dev.txt
  pytest.ini
  README.md
```
- images.py: decode_image(data: bytes, content_type: str) -> PIL.Image.Image; MAX_BYTES=5242880, MAX_PIXELS=20000000; ImageValidationError dengan status_code dan detail.
- model.py: ImageClassifier.load() -> ImageClassifier (classmethod); predict(image: PIL.Image.Image) -> dict dengan label dan confidence. Simpan model, transforms, categories pada instance.
- main.py: create_app(loader: Callable[[], ImageClassifier] = ImageClassifier.load) -> FastAPI; app=create_app(). Lifespan memuat classifier ke app.state.classifier. Dependency injection memungkinkan fake classifier pada unit test. Route predict menggunakan def (threadpool) dengan UploadFile.file.read(MAX_BYTES+1), sehingga inference CPU tidak memblokir event loop.
- Unit test tidak mengunduh pretrained weights; integration test secara eksplisit menggunakan model nyata.

## 5. Tahapan pengerjaan (TDD)

### Task 1 — Setup dan validasi gambar
- [ ] Periksa folder/repo existing, git status, Python, Docker dan arsitektur host; jangan menimpa pekerjaan yang sudah ada.
- [ ] Buat struktur minimal, virtualenv, requirements exact runtime/dev; verifikasi pasangan torch/vision resmi dan install CPU wheels menggunakan indeks CPU khusus, paket web dari PyPI. Tulis perintah instalasi yang sama di README/Dockerfile. Catat hasil pip check dan versi aktual.
- [ ] Tulis pytest tests/test_images.py: valid JPEG/RGB, PNG/RGBA, grayscale → RGB; empty/corrupt/truncated → 400; MIME mismatch → 400; GIF → 415; batas byte tepat vs limit+1; gambar > pixel limit → 413 (gunakan fixture/mocking aman, tidak membuat gambar raksasa).
- [ ] Jalankan python -m pytest tests/test_images.py -q; catat gagal sebelum implementasi.
- [ ] Implementasikan decode_image sesuai kontrak. Periksa ukuran piksel sebelum decode penuh; jangan menonaktifkan Pillow bomb protection.
- [ ] Ulangi perintah; semua test lulus. Commit lokal jika repo dan izin tersedia.

### Task 2 — Classifier
- [ ] Tulis tests/test_model.py dengan fake model/logits dan kategori; assert top-1 label benar, confidence mendekati softmax yang dihitung, shape batch benar, inference mode aktif, eval dipanggil pada loader. Parametrisasi untuk kedua nama model, mock kedua constructor dan pastikan loader hanya membangun kandidat terpilih. Uji nama tak dikenal dan default.
- [ ] Jalankan python -m pytest tests/test_model.py -q, verifikasi gagal.
- [ ] Implementasikan ImageClassifier; load weights eksplisit, preprocessing weights.transforms(), unsqueeze batch, model eval di CPU, skor hasil softmax; label dari metadata.
- [ ] Jalankan ulang test. Commit lokal jika tersedia.
- [ ] Buat test_integration.py untuk kedua model nyata secara bergantian, marker integration (daftarkan marker pada pytest.ini), assert panjang kategori 1000, output valid untuk JPEG dan PNG. Gunakan minimal tiga foto berlabel yang lisensinya jelas atau foto milik sendiri, catat sumber dan label harapan. Jangan menggunakan gambar pasien atau data privat. Bila foto belum tersedia, test interface dengan gambar sintetis dan tandai uji semantik belum dilakukan.
- [ ] Jalankan python -m pytest tests/test_integration.py -q -m integration setelah weights tersedia. Rekam prediksi nyata dan kesalahan; jangan memaksa semua label cocok atau menggunakan angka contoh sebagai hasil.

### Task 3 — FastAPI
- [ ] Tulis tests/test_api.py memakai TestClient dalam context manager dengan fake loader: health 200, predict 200 JPEG/PNG, label dan confidence sama dengan fake, loader dipanggil sekali pada beberapa request, file hilang 422, empty/corrupt/MIME mismatch 400, format lain 415, oversize 413, model unavailable 503, inferensi exception 500 generik, startup load failure benar-benar gagal.
- [ ] Jalankan python -m pytest tests/test_api.py -q; verifikasi gagal.
- [ ] Implementasikan lifespan, GET /health, POST /predict dengan response model Pydantic (confidence 0..1), validation error handling dan logging sesuai kontrak. Jangan memuat bobot saat import. Tidak ada upload tersimpan.
- [ ] Jalankan python -m pytest -q -m "not integration"; semua lulus. Jalankan uvicorn app.main:app --host 127.0.0.1 --port 5100, lalu curl health dan upload foto nyata. Catat output. Commit lokal jika tersedia.

### Task 4 — Docker
- [ ] Buat satu Dockerfile dengan Python 3.11 slim, instalasi tepat versi CPU, TORCH_HOME tetap (mis. /opt/torch-cache); cache kedua bobot resmi saat build secara eksplisit; pastikan proses build tidak meninggalkan MODEL_NAME yang memaksa kandidat terakhir; set izin baca untuk non-root. Runtime tidak membutuhkan internet untuk download ulang.
- [ ] Buat .dockerignore dan .gitignore: kecualikan virtualenv, cache, .git (Docker), secrets, model checkpoints dan gambar pribadi. Jangan mengecualikan file yang diperlukan.
- [ ] docker build -t uas-image-api:local .
- [ ] docker run --rm -d --name uas-image-api -p 127.0.0.1:5100:5100 uas-image-api:local
- [ ] curl -f http://127.0.0.1:5100/health
- [ ] curl -f -F "file=@path/to/test.jpg;type=image/jpeg" http://127.0.0.1:5100/predict (ganti path dengan fixture aktual).
- [ ] Uji ulang container dengan --network none, tanpa publikasi port; gunakan docker exec dengan Python urllib ke localhost di dalam container untuk health dan satu prediksi multipart. Ini membuktikan cache weights tersedia offline.
- [ ] Ulangi smoke test dan uji offline untuk kedua nilai MODEL_NAME. Rekam log, docker image ls, hasil request dan stop container milik proyek saja. Jangan menghapus container lain. Commit lokal jika tersedia.
- [ ] Jika Docker daemon atau akses download tidak tersedia, catat BLOCKED dengan error nyata, jangan klaim lulus.

### Task 4b — Eksperimen yang dapat diulang

- [ ] Gunakan satu image Docker, versi dependensi sama, satu worker, satu thread inferensi PyTorch dan batas CPU sama (misalnya `--cpus=1`). Jalankan satu container pada satu waktu. Catat host fisik, OS, backend Docker, alokasi RAM dan versi. Batas CPU eksperimen bukan spesifikasi VPS minimum.
- [ ] Di PowerShell Windows, mulai dari folder yang memuat Dockerfile. Jalankan perintah berikut untuk kandidat pertama. Ganti nilai `$model` untuk kandidat kedua setelah menghentikan container pertama. Gunakan thread setting yang sama untuk keduanya dan catat nilai aktual `torch.get_num_threads()` saat startup.

```powershell
Set-Location 'D:\Kuliah\UAS\uas-image-api'
docker build -t uas-image-api:local .
$model = 'mobilenet_v3_large'
docker run -d --rm --name uas-image-api --cpus=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e MODEL_NAME=$model -p 127.0.0.1:5100:5100 uas-image-api:local
curl.exe -f http://127.0.0.1:5100/health
# Setelah pengukuran selesai:
docker stop uas-image-api
```

- [ ] Buat `scripts/benchmark.py` untuk mengirim gambar multipart ke endpoint lokal dari host. Sediakan contoh perintah lengkap di README, termasuk instalasi dependensi klien bila perlu. Gunakan tiga foto yang sama, byte identik dalam urutan yang sama, batch satu gambar, satu request aktif. Pertahankan transform resmi tiap bobot.
- [ ] Setelah health siap, lakukan 5 pemanasan, lalu 30 permintaan terukur (10 siklus × 3 foto) per putaran. Jalankan masing-masing kandidat dua putaran dengan urutan A–B lalu B–A. Ukur dari sebelum POST hingga respons selesai dengan monotonic timer. Laporkan jumlah sukses/gagal, median dan p95 per putaran. Simpan metode persentil, waktu tiap request serta nama fixture di laporan atau CSV pendamping. Catat kegagalan dan diagnosis sebelum mengambil keputusan.
- [ ] Selama pengukuran, ambil sampel memori container dengan metode dan interval sama, misalnya lewat stream Docker stats. Laporkan **maksimum yang teramati** dan interval sampling. Cantumkan bila pembacaan terlalu jarang. Ukuran image Docker gabungan berlaku untuk kedua kandidat.
- [ ] Pilih default berdasarkan keberhasilan endpoint dan latency pada CPU target, dengan memori sebagai pertimbangan kedua. Jika selisih latency sebanding dengan variasi antarputaran, nyatakan hasil belum membedakan kecepatan kedua model. B0 dapat dipilih bila pemakaian sumber daya sesuai kebutuhan dan akurasi acuannya lebih diutamakan. Selaraskan default di kode, tes, README dan ADR. Jika pengukuran terblokir, pertahankan default awal sebagai keputusan sementara.

### Task 5 — Dokumentasi dan finalisasi
- [ ] ADR-001 (maks 1 halaman): catat kandidat terpilih dan alternatifnya, tabel referensi kedua bobot, hasil uji lokal beserta perangkat, trade-off dan kondisi untuk meninjau keputusan. Jika pengukuran belum tersedia, tandai ADR sebagai usulan.
- [ ] ADR-002 (maks 1 halaman): pilih model dimuat sekali saat startup dan bobot disertakan saat Docker build vs memuat setiap request atau download saat runtime; trade-off startup, ukuran image, reliabilitas/offline, satu worker dan CPU. FastAPI dan Docker adalah mandat soal, bukan alternatif bebas.
- [ ] README: masalah–tujuan–solusi, batasan ImageNet dan confidence, instalasi CPU exact versions, perintah lokal/Docker, Swagger /docs, curl JPEG/PNG, hasil ilustratif vs nyata, cara test, struktur proyek, link 2 ADR dan sumber.
- [ ] TEST_REPORT.md: tanggal, OS/CPU/Python, versi library, perintah, jumlah pass/fail/skip, contoh output aktual, sumber gambar, hasil Docker dan offline, keterbatasan. Sertakan hasil tahap 4b dan perintah reproduksi. Tandai angka acuan dan hasil pengukuran lokal secara terpisah.
- [ ] Jalankan pip check, python -m pytest -q -m "not integration", python -m pytest -q -m integration, Docker smoke test. Periksa git diff dan git status, pastikan tidak ada secrets atau file besar yang tidak diperlukan.
- [ ] Commit hasil final jika diizinkan. Jangan push ke remote tanpa otorisasi eksplisit dan remote terverifikasi. Bila belum ada repo GitHub, siapkan source lengkap dan laporkan langkah pengumpulan yang tersisa.

- [ ] Siapkan demo maksimal 3 menit. Contoh urutan: 0:00–0:30 jelaskan tujuan dan tunjukkan container aktif; 0:30–1:30 tampilkan /health dan unggah satu foto ke /predict melalui /docs; 1:30–2:30 jelaskan pemilihan model dengan satu hasil ukur serta keputusan lifecycle; sisakan waktu untuk menunjukkan repo. Periksa durasi video aktual dan akses tautan repo/video sebelum pengumpulan. Jika perekaman atau publikasi membutuhkan pemilik akun, catat sebagai langkah pengumpulan tertunda.

## 6. Review focus dan acceptance criteria
| Risiko | Bukti wajib |
|---|---|
| Salah preprocessing/label | metadata weights konsisten; unit test dan inference nyata |
| Model terunduh setiap request | fake loader call count = 1; Docker offline |
| Gambar invalid atau besar | test 400/413/415/422 |
| Health palsu | test ready/unavailable/startup failure |
| Angka confidence palsu | softmax unit test dan output nyata |
| Proyek tidak reproducible | pin versi, pip check, build dan start container |
| Dokumentasi berlebihan | tepat dua ADR, maksimal satu halaman masing-masing |

Definition of Done: seluruh syarat wajib terpenuhi, tes lokal dan integrasi model nyata lulus, Docker smoke + offline lulus, README dapat diikuti, dua ADR lengkap, hasil perbandingan tercatat dan repository siap dikumpulkan. Catat status pengumpulan secara terpisah: tautan GitHub dan video yang bisa dibuka, durasi maksimal 3 menit. Jika langkah tidak dapat dilakukan, statusnya BLOCKED/PARTIAL bukan DONE.

## 7. Sumber resmi
- Torchvision models: https://docs.pytorch.org/vision/stable/models.html
- MobileNet V3 Large: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html
- EfficientNet-B0: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html
- PyTorch compatible versions: https://pytorch.org/get-started/previous-versions/
- FastAPI request files: https://fastapi.tiangolo.com/tutorial/request-files/
- FastAPI lifespan: https://fastapi.tiangolo.com/advanced/events/
- Docker: https://docs.docker.com/

## 8. Melanjutkan dari Codex ke Antigravity

Pakai folder proyek yang sama di Windows, `D:\Kuliah\UAS\uas-image-api`. Dokumen ini adalah rencana. Centang tugas hanya setelah ada bukti aktual.

1. Saat mulai, baca rencana, periksa file yang sudah ada, lalu buat atau perbarui `docs/HANDOFF.md`. Setelah setiap tahap kecil, simpan perubahan ke disk dan perbarui handoff. Langkah ini menjaga progres meski sesi berhenti tiba-tiba.
2. Isi handoff dengan tahap dan checkbox terakhir yang terverifikasi, file yang berubah, perintah tes terakhir beserta hasilnya, masalah yang masih terbuka, serta satu langkah berikutnya yang konkret. Cantumkan branch dan commit jika tersedia. Perubahan lokal yang belum di-commit juga perlu dicatat.
3. Jika kuota Codex habis, buka folder proyek yang sama di Antigravity. Jika berpindah mesin, transfer folder kerja terkini beserta perubahan lokal terlebih dahulu. Hentikan agen pertama sebelum agen kedua mulai menulis.
4. Agen penerus membaca rencana dan handoff, memeriksa kondisi file serta git diff bila tersedia, lalu menjalankan pemeriksaan yang relevan. Jika checkpoint tertinggal karena kuota habis mendadak, cocokkan progres dengan kode dan hasil tes. Teruskan dari tugas pertama yang belum terverifikasi.

**Prompt untuk Codex atau Antigravity**

> Kerjakan UAS_Image_Classification_API_Plan_Revisi.md di folder proyek ini. Baca docs/HANDOFF.md jika ada. Cocokkan checkpoint dengan file aktual. Kerjakan tugas berikutnya hingga selesai, perbarui bukti tiap tahap, dan simpan handoff secara berkala. Bedakan angka dokumentasi dari hasil ukur. Laporkan cara menjalankan, hasil pengujian, serta status repo dan video. Jika suatu alat tidak tersedia, catat kendala spesifik dan lanjutkan pekerjaan independen yang masih bisa dilakukan.
