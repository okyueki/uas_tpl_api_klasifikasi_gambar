# Praktikum membuat API klasifikasi gambar dari nol

Panduan ini untuk mahasiswa yang baru belajar Python, HTTP API, dan Docker. Siapkan satu folder latihan kosong. Di akhir praktikum, kalian bisa mengunggah JPEG atau PNG, menerima label dan skor prediksi, menjalankan pengujian, serta mengemas API agar dapat melakukan prediksi tanpa internet saat container berjalan.

Kerjakan langkah sesuai urutan. Setiap kali melihat **Hasil yang diharapkan**, periksa hasilnya sebelum melanjutkan. Semua file kode ada di [lampiran](#lampiran-kode-lengkap). Buka judul file, gunakan tombol salin pada blok kode, lalu simpan sesuai nama dan lokasi yang disebut. Untuk membaca lampiran yang dapat dilipat, buka file ini dalam tampilan Markdown, misalnya di GitHub.

[Persiapan](#2-pasang-alat-dan-periksa-terminal) · [Implementasi](#5-buat-dan-uji-validator-gambar) · [Docker](#10-kemas-api-ke-satu-image-docker) · [Benchmark](#12-bandingkan-model-dengan-benchmark-yang-bisa-diulang) · [Pemecahan masalah](#cara-mencari-penyebab-error)

## 1. Pahami sistem yang akan dibuat

```mermaid
flowchart LR
    A[Browser atau curl] -->|JPEG atau PNG| B[FastAPI POST /predict]
    B --> C[Pillow memeriksa dan membaca gambar]
    C --> D[Preprocessing dari bobot torchvision]
    D --> E[Model PyTorch berjalan di CPU]
    E --> F[JSON berisi label dan confidence]
```

- **FastAPI** mendefinisikan endpoint dan format respons. **Uvicorn** menjalankan server HTTP.
- **Pillow** memeriksa isi gambar, memperbaiki orientasi menurut EXIF, dan mengubah gambar ke RGB.
- **PyTorch dan torchvision** menjalankan model yang sudah dilatih. Satu proses memuat satu model saat startup.
- **Docker** membungkus Python, dependensi, aplikasi, dan bobot kedua model dalam satu image. Container adalah instance dari image tersebut.

| Permintaan | Masukan | Hasil sukses |
|---|---|---|
| `GET /health` | Tanpa body | HTTP 200 dan `{"status":"ok"}` saat model siap |
| `POST /predict` | `multipart/form-data` dengan field `file` | HTTP 200 dengan `label` dan `confidence` |
| `GET /docs` | Dibuka di browser | Swagger UI untuk mencoba endpoint |

Respons prediksi memuat satu dari 1.000 kelas ImageNet. Contoh berikut memakai angka ilustratif. Confidence adalah skor softmax untuk kelas yang dipilih. Nilainya bisa tinggi walau tebakan model keliru. Satu gambar berisi beberapa objek tetap menghasilkan satu label.

```json
{"label":"golden retriever","confidence":0.59}
```

## 2. Pasang alat dan periksa terminal

1. Pasang Git. Jalankan `git --version` di terminal. [Instalasi Git](https://git-scm.com/install/)
2. Siapkan editor teks yang bisa menyimpan file UTF-8. Tampilkan ekstensi file agar nama seperti `Dockerfile.txt` mudah terlihat.
3. Pasang [uv](https://docs.astral.sh/uv/getting-started/installation/), buka ulang terminal, lalu jalankan `uv --version`. Python 3.11 akan disiapkan lewat uv pada langkah 4.
4. Untuk bagian Docker, ikuti pemasangan sesuai sistem operasi.

| Sistem operasi | Terminal | Docker |
|---|---|---|
| Windows | PowerShell | Pasang dan buka Docker Desktop. Aktifkan backend WSL 2 dan mode Linux containers. [Panduan Windows](https://docs.docker.com/desktop/setup/install/windows-install/) |
| Debian | Bash | Pasang Docker Engine dan plugin Buildx dari repositori resmi. Jika instalasi kalian mewajibkan hak admin, gunakan `sudo` sesuai petunjuk Docker. [Panduan Debian](https://docs.docker.com/engine/install/debian/) |
| macOS | Terminal, biasanya Zsh | Pasang dan buka Docker Desktop untuk Intel atau Apple Silicon sesuai jenis Mac. [Panduan macOS](https://docs.docker.com/desktop/setup/install/mac-install/) |

Di Windows, cek `wsl --version` dan ikuti langkah pemasangan atau pembaruan WSL pada panduan Docker jika belum tersedia. Di Debian, cek rilis lewat `cat /etc/os-release` sebelum mengikuti langkah repositori APT. Di Mac, pilih installer berdasarkan bagian **Chip** atau **Processor** pada **About This Mac**.

Untuk Docker, jalankan perintah ini setelah engine aktif. Kalian boleh melanjutkan langkah Python terlebih dahulu jika Docker belum tersedia.

```sh
docker version
docker buildx version
docker run --rm hello-world
```

**Hasil yang diharapkan.** `docker version` menampilkan Client dan Server, dan percobaan menampilkan `Hello from Docker!`. Build pertama butuh internet untuk mengunduh image dasar, paket, dan bobot model.

## 3. Buat folder proyek dan file dasar

Buka terminal di direktori tempat menyimpan tugas. Buat folder baru. Perintah setelah `cd` pada panduan ini dijalankan dari folder tersebut, kecuali jika disuruh membuka terminal kedua. Terminal kedua juga harus diarahkan ke folder proyek.

```powershell
# PowerShell
mkdir belajar-klasifikasi-gambar
cd belajar-klasifikasi-gambar
New-Item -ItemType Directory -Path app, tests, scripts, docs
New-Item -ItemType Directory -Path tests/fixtures
New-Item -ItemType File app/__init__.py
git init -b main
Get-Location
```

```sh
# Bash atau Zsh
mkdir belajar-klasifikasi-gambar
cd belajar-klasifikasi-gambar
mkdir -p app tests/fixtures scripts docs
touch app/__init__.py
git init -b main
pwd
```

Kalau Git lama tidak mengenali `-b`, jalankan `git init`, buat commit pertama setelah langkah 7, lalu jalankan `git branch -M main`.

Buat empat file di root dari lampiran `requirements.txt`, `requirements-dev.txt`, `pytest.ini`, serta `.gitignore`. Salin isi `.gitignore` yang ada di panduan ini agar folder tes dan foto yang dipilih untuk praktikum dapat masuk Git. Simpan kunci, file konfigurasi rahasia, bobot model, dan foto pribadi di luar arsip yang akan dikumpulkan.

Struktur yang akan terbentuk setelah semua tahap:

```text
belajar-klasifikasi-gambar/
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
├── app/
│   ├── __init__.py
│   ├── images.py
│   ├── model.py
│   └── main.py
├── docs/
│   ├── ADR-001-Model-Selection.md
│   ├── ADR-002-Model-Lifecycle.md
│   ├── TEST_REPORT.md
│   └── benchmark_results.csv
├── scripts/
│   ├── benchmark.py
│   └── check_offline.py
├── tests/
│   ├── fixtures/                     # Empat gambar dan SOURCES.md
│   ├── test_images.py
│   ├── test_model.py
│   ├── test_api.py
│   └── test_integration.py
├── pytest.ini
├── requirements-dev.txt
└── requirements.txt
```

## 4. Buat virtual environment dan pasang dependensi

Jalankan dua perintah ini dari root proyek. Opsi `--seed` menyiapkan pip di virtual environment. [Instalasi Python dengan uv](https://docs.astral.sh/uv/guides/install-python/)

```sh
uv python install 3.11
uv venv .venv --python 3.11 --seed
```

Buat variabel penunjuk interpreter pada tiap terminal baru. Panduan memakai cara ini agar perintah selalu menggunakan Python proyek tanpa perlu mengaktifkan virtual environment.

```powershell
$py = "./.venv/Scripts/python.exe"
& $py --version
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
& $py -m pip install -r requirements-dev.txt
& $py -m pip check
& $py -c "import fastapi, PIL, torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda)"
```

```sh
py=./.venv/bin/python
"$py" --version
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
"$py" -m pip install -r requirements-dev.txt
"$py" -m pip check
"$py" -c "import fastapi, PIL, torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda)"
```

**Hasil yang diharapkan.** Python melaporkan `3.11.x`, pip menampilkan `No broken requirements found.`, dan impor berhasil. Pada wheel Linux/Windows CPU, versi PyTorch biasanya berakhiran `+cpu` dan nilai CUDA `None`. PyTorch dipasang dari indeks CPU, sedangkan paket web dipasang dari indeks pip standar. [Indeks PyTorch](https://download.pytorch.org/whl/cpu/torch/) · [Indeks TorchVision](https://download.pytorch.org/whl/cpu/torchvision/)

Pada Mac Intel atau platform lain yang tidak mendapat wheel Python host untuk versi ini, ikuti [jalur pengembangan dalam container](#jalur-pengembangan-dalam-container). Semua tahap dapat dijalankan di Linux di dalam Docker.

## 5. Buat dan uji validator gambar

1. Salin `tests/test_images.py` dari lampiran ke `tests/`. Sebelum ada `app/images.py`, perintah berikut akan gagal mencari modul. Ini memastikan pytest mencoba mengambil tes yang benar.

   - PowerShell memakai `& $py -m pytest -q tests/test_images.py`.
   - Bash/Zsh memakai `"$py" -m pytest -q tests/test_images.py`.

2. Buat `app/images.py` dari lampiran. Baca fungsi `decode_image` mengikuti inputnya.
   - Periksa byte kosong dan batas file 5 MiB atau 5.242.880 byte.
   - Cocokkan tipe MIME `image/jpeg` atau `image/png` dengan format yang Pillow kenali dari byte.
   - Batasi hasil perkalian lebar dan tinggi hingga 20 juta piksel, sebelum mendekode piksel penuh.
   - Panggil `load()` untuk mendeteksi data terpotong, terapkan orientasi EXIF, lalu konversi ke RGB.
   - Tutup stream sementara dan biarkan pemanggil menutup gambar RGB yang dikembalikan.
3. Jalankan lagi perintah tes yang sama. Ubah sementara konstanta atau assertion di salinan latihan jika ingin mengamati bagaimana pytest melaporkan kegagalan, lalu kembalikan nilainya.

**Hasil yang diharapkan.** Tes JPEG, PNG, grayscale, orientasi, format palsu, gambar rusak, serta batas byte dan piksel lulus. Aturan MIME dan batas ukuran berlaku pada file yang diproses. Untuk akses publik, batas body server atau reverse proxy perlu dikonfigurasi juga.

## 6. Buat dan uji classifier PyTorch

1. Salin `tests/test_model.py` dari lampiran. Jalankan `& $py -m pytest -q tests/test_model.py` di PowerShell atau `"$py" -m pytest -q tests/test_model.py` di Bash/Zsh. Modul model masih belum ada pada percobaan awal.
2. Buat `app/model.py` dari lampiran. Perhatikan dua tahap di kelas `ImageClassifier`.
   - `load()` memilih bobot yang eksplisit. Defaultnya MobileNetV3-Large dengan `IMAGENET1K_V2`. Opsi kedua EfficientNet-B0 dengan `IMAGENET1K_V1`. Keduanya berjalan di CPU dan masuk mode `eval()`.
   - `predict()` memakai preprocessing bawaan bobot, menambah dimensi batch, menjalankan forward dalam `torch.inference_mode()`, lalu memakai softmax untuk memilih label dengan skor tertinggi. Urutan label berasal dari metadata bobot yang sama.
3. Jalankan ulang tes. Tes menggunakan model atau logits buatan sehingga belum mengunduh bobot. Baca batasan dan pemilihan bobot di dokumentasi model. [Model TorchVision](https://docs.pytorch.org/vision/stable/models.html)

**Hasil yang diharapkan.** Tes membuktikan pilihan model, bentuk batch, mode inferensi, label top-1, dan skor bisa diperiksa tanpa menjalankan model sungguhan.

## 7. Buat API FastAPI dan tes endpoint

1. Salin `tests/test_api.py` dari lampiran. Jalankan `& $py -m pytest -q tests/test_api.py` di PowerShell atau `"$py" -m pytest -q tests/test_api.py` di Bash/Zsh. Modul aplikasi masih belum ada.
2. Buat `app/main.py` dari lampiran. Baca dari bagian `create_app`.
   - `lifespan` mengisi `app.state.classifier` sekali saat server mulai. Jika pemuatan gagal, server berhenti sebelum menerima HTTP. Tes memberikan loader palsu melalui `create_app(loader=...)`.
   - `GET /health` memberi 200 setelah classifier siap, atau 503 jika state classifier kosong saat aplikasi sedang melayani request.
   - `POST /predict` menerima file dari form multipart, membaca paling banyak `MAX_BYTES + 1` agar kelebihan ukuran bisa dideteksi, lalu memanggil validator dan classifier. Respons memakai skema Pydantic dan stream ditutup setelah dipakai.
   - FastAPI menggunakan paket `python-multipart` untuk membaca unggahan. [Unggah file](https://fastapi.tiangolo.com/tutorial/request-files/) · [Lifespan](https://fastapi.tiangolo.com/advanced/events/)
3. Ulangi tes endpoint dan jalankan semua unit test.

```powershell
& $py -m pytest -q tests/test_api.py
& $py -m pytest -q -m "not integration"
```

```sh
"$py" -m pytest -q tests/test_api.py
"$py" -m pytest -q -m "not integration"
```

**Hasil yang diharapkan.** `30 passed` untuk unit test lampiran ini. Tes mencakup kasus sukses, file kosong/rusak, format tidak didukung, file terlalu besar, file tidak dikirim, model belum siap, dan pesan generik saat inferensi gagal.

## 8. Siapkan gambar dan jalankan integrasi model asli

1. Masukkan tiga foto berlisensi sesuai penggunaan ke `tests/fixtures/`. Kalian bisa memakai salinan yang sudah tersedia di folder `tests/fixtures/` proyek rujukan atau memilih berkas asli dari Wikimedia Commons. Simpan atau ekspor foto dalam format JPEG dengan nama berikut. Jika foto terlalu besar, kecilkan di editor gambar hingga memenuhi batas file dan piksel. Mengganti ekstensi saja tidak mengonversi format.

   | Nama file | Foto rujukan |
   |---|---|
   | `golden_retriever.jpg` | [Golden Retriever 88.JPG](https://commons.wikimedia.org/wiki/File:Golden_Retriever_88.JPG) |
   | `coffee_mug.jpg` | [Coffee steaming in a mug.jpg](https://commons.wikimedia.org/wiki/File:Coffee_steaming_in_a_mug.jpg) |
   | `banana.jpg` | [Hainan local yellow banana fruit](https://commons.wikimedia.org/wiki/File:HK_food_%E6%B5%B7%E5%8D%97%E6%9C%AC%E5%9C%B0%E9%A6%99%E8%95%89_Hainan_local_yellow_banana_fruit_October_2026_N13P_01.jpg) |

   Catatan lisensi dan modifikasi tiap foto tersedia di [daftar sumber proyek](../tests/fixtures/SOURCES.md).
2. Buat salinan cangkir dalam format PNG. Jalankan salah satu perintah berikut.

```powershell
& $py -c "from PIL import Image; im=Image.open('tests/fixtures/coffee_mug.jpg'); im.save('tests/fixtures/coffee_mug.png'); im.close()"
```

```sh
"$py" -c "from PIL import Image; im=Image.open('tests/fixtures/coffee_mug.jpg'); im.save('tests/fixtures/coffee_mug.png'); im.close()"
```

3. Buat `tests/fixtures/SOURCES.md`. Untuk tiap gambar, catat nama file, URL halaman sumber atau keterangan foto sendiri, lisensi/izin, modifikasi, dan label yang diperkirakan. Untuk memakai foto lain, sesuaikan nama dan perkiraan label di `LABELED_IMAGES` pada tes, serta daftar foto pada benchmark bila nama berubah.
4. Salin `tests/test_integration.py` dari lampiran. Jalankan `& $py -m pytest -q -s -m integration` di PowerShell atau `"$py" -m pytest -q -s -m integration` di Bash/Zsh. TorchVision dapat mengunduh bobot kedua model pada pemakaian pertama.

**Hasil yang diharapkan.** `2 passed`, satu kasus untuk tiap model. Baca log prediksi untuk tiap foto. Tes memastikan label valid dan skor berada pada rentang 0–1. Catat kecocokan atau perbedaan dengan label dugaan. Empat file ini digunakan untuk mengecek perilaku sistem dan mendemokan hasil.

## 9. Jalankan API lokal dan coba permintaan HTTP

Jalankan server dari root. Perintah akan terus berjalan. Biarkan terminal ini terbuka dan tunggu log `Application startup complete`.

```powershell
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 5100
```

```sh
"$py" -m uvicorn app.main:app --host 127.0.0.1 --port 5100
```

1. Buka [health](http://127.0.0.1:5100/health) di browser. Periksa `{"status":"ok"}`.
2. Buka [Swagger UI](http://127.0.0.1:5100/docs). Buka `POST /predict` → **Try it out** → **Choose File** → pilih JPEG di `tests/fixtures` → **Execute**. Ulangi dengan PNG.
3. Untuk menguji lewat terminal kedua, jalankan contoh berikut dari root. `-i` menampilkan status dan header. Kutip seluruh argumen `-F` agar shell meneruskan tanda titik koma sebagai bagian dari argumen.

```powershell
curl.exe --noproxy "*" -i http://127.0.0.1:5100/health
curl.exe --noproxy "*" -i -F "file=@tests/fixtures/golden_retriever.jpg;type=image/jpeg" http://127.0.0.1:5100/predict
curl.exe --noproxy "*" -i -F "file=@tests/fixtures/coffee_mug.png;type=image/png" http://127.0.0.1:5100/predict
curl.exe --noproxy "*" -i -X POST http://127.0.0.1:5100/predict
```

```sh
curl --noproxy "*" -i http://127.0.0.1:5100/health
curl --noproxy "*" -i -F "file=@tests/fixtures/golden_retriever.jpg;type=image/jpeg" http://127.0.0.1:5100/predict
curl --noproxy "*" -i -F "file=@tests/fixtures/coffee_mug.png;type=image/png" http://127.0.0.1:5100/predict
curl --noproxy "*" -i -X POST http://127.0.0.1:5100/predict
```

**Hasil yang diharapkan.** Tiga permintaan pertama mendapat 200, dan permintaan tanpa file mendapat 422. Jika ingin mencoba model lain, hentikan server dengan **Ctrl+C**, lalu set `MODEL_NAME` sebelum menjalankan ulang.

```powershell
$env:MODEL_NAME = "efficientnet_b0"
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 5100
# Sesudah berhenti dengan Ctrl+C, pulihkan default untuk terminal ini.
Remove-Item Env:MODEL_NAME
```

```sh
MODEL_NAME=efficientnet_b0 "$py" -m uvicorn app.main:app --host 127.0.0.1 --port 5100
```

Hentikan server lokal sebelum memakai port host yang sama untuk Docker.

## 10. Kemas API ke satu image Docker

1. Salin `.dockerignore` dan `Dockerfile` dari lampiran ke root. `.dockerignore` mencegah file yang tidak dipakai ikut masuk konteks build. Di Dockerfile, tahap build menginstal paket dan menyimpan kedua bobot di `/opt/torch-cache`. Tahap runtime menyalin hasil build dan menjalankan Uvicorn sebagai `appuser`.
2. Cek engine, pastikan sedang di folder Dockerfile, lalu build. Titik terakhir berarti konteksnya direktori saat ini.

```sh
docker version
docker buildx version
docker build -t uas-image-api:belajar .
docker image ls uas-image-api
docker image inspect uas-image-api:belajar --format '{{.Os}}/{{.Architecture}} user={{.Config.User}}'
```

3. Jalankan satu container di port lokal 5100. Selama praktikum, biarkan nama container tetap agar perintah log, inspeksi, dan stop mudah dilakukan.

```sh
docker run -d --name uas-belajar -p 127.0.0.1:5100:5100 uas-image-api:belajar
docker ps
docker logs uas-belajar
```

4. Tunggu log startup selesai, lalu ulangi health dan prediksi dari langkah 9. Uvicorn memakai `0.0.0.0` di dalam container agar bisa menerima koneksi dari pemetaan Docker. Bagian `127.0.0.1:5100:5100` membatasi akses ke host lokal dan memetakan port kiri ke port container di kanan. [Pemetaan port Docker](https://docs.docker.com/engine/network/port-publishing/)
5. Hentikan dan hapus container latihan, lalu lakukan tes yang sama pada EfficientNet-B0.

```sh
docker stop uas-belajar
docker rm uas-belajar
docker run -d --name uas-belajar -e MODEL_NAME=efficientnet_b0 -p 127.0.0.1:5100:5100 uas-image-api:belajar
docker logs uas-belajar
```

6. Cek kembali `/health` dan satu unggahan. Setelah selesai, jalankan `docker stop uas-belajar` dan `docker rm uas-belajar`. Keduanya hanya menargetkan container bernama `uas-belajar`. Image masih tersedia untuk latihan offline dan benchmark.

**Hasil yang diharapkan.** Image berhasil dibuat sebagai `linux/amd64` atau `linux/arm64` dengan user `appuser`. Kedua konfigurasi model menampilkan log bobot yang sesuai dan melayani prediksi. Saat build di mesin masing-masing, platform dipilih dari lingkungan Docker. Untuk membagikan satu tag registry ke mesin dengan arsitektur berbeda, buat kedua varian dengan Buildx dan uji masing-masing. [Build multi-platform](https://docs.docker.com/build/building/multi-platform/)

Jika build pada Debian/aaPanel gagal dengan `Network is unreachable` saat memasang PyTorch, bandingkan akses dari host dengan akses dari container. Jika hanya jaringan default container yang gagal, coba jaringan host untuk build seperti pada panduan aaPanel. [Langkah diagnosis dan build di aaPanel](../README.md#jika-build-gagal-mengakses-pytorch-di-aapanel)

## 11. Buktikan prediksi berjalan offline

1. Buat `scripts/check_offline.py` dari lampiran. Skrip latihan ini memakai pustaka standar Python dan menguji HTTP dari dalam container. Buat container tanpa akses jaringan dan tanpa pemetaan port.

```sh
docker run -d --name uas-offline --network none uas-image-api:belajar
docker inspect uas-offline --format '{{.HostConfig.NetworkMode}}'
docker logs uas-offline
```

2. Tunggu startup selesai, salin skrip dan foto ke lokasi sementara, lalu jalankan skrip dengan `docker exec`. Docker menyalin file melalui engine. Permintaan HTTP skrip berjalan lewat loopback di dalam container.

```sh
docker cp scripts/check_offline.py uas-offline:/tmp/check_offline.py
docker cp tests/fixtures/golden_retriever.jpg uas-offline:/tmp/sample.jpg
docker exec uas-offline python /tmp/check_offline.py /tmp/sample.jpg
docker stop uas-offline
docker rm uas-offline
```

3. Ulangi perintah langkah ini dengan perintah awal `docker run -d --name uas-offline --network none -e MODEL_NAME=efficientnet_b0 uas-image-api:belajar`.

**Hasil yang diharapkan.** Mode yang diperiksa adalah `none`. Skrip mencetak `HEALTH 200` dan `PREDICT 200` dengan label dan skor untuk masing-masing model. Ini membuktikan startup dan inferensi bisa berjalan memakai bobot dari image. [Jaringan Docker](https://docs.docker.com/engine/network/)

## 12. Bandingkan model dengan benchmark yang bisa diulang

1. Buat `scripts/benchmark.py` dari lampiran. Siapkan tiga JPEG dari langkah 8. Gunakan virtual environment dengan `httpx`.
2. Siapkan folder `docs/` yang sudah dibuat dan pilih nama CSV baru untuk setiap eksperimen penuh. Skrip menambah baris jika file sudah ada, jadi gunakan nama baru jika mengulang dari awal.
3. Jalankan container untuk satu putaran. Selama benchmark, biarkan hanya satu container benchmark berjalan pada port 5100. Cek nama model, bobot, dan `torch_threads=1` di log.

```sh
docker run -d --name uas-benchmark --cpus=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e MODEL_NAME=mobilenet_v3_large -p 127.0.0.1:5100:5100 uas-image-api:belajar
docker logs uas-benchmark
```

4. Setelah startup, jalankan `docker stats uas-benchmark` pada satu terminal terpisah agar penggunaan RAM bisa diamati selama request. Catat nilai tertinggi yang terlihat beserta cara/interval pengamatan. Jika pengambilan sampel singkat, ulangi secara konsisten pada seluruh putaran dan laporkan keterbatasannya.
5. Jalankan benchmark dari root pada terminal lain. Perintah ini untuk putaran pertama A. Script menunggu health, mengirim lima request pemanasan, lalu 10 siklus × 3 foto. Tiap request diukur dari sisi klien.

```powershell
& $py scripts/benchmark.py --base-url http://127.0.0.1:5100 --model-label mobilenet_v3_large --round-label R1 --warmup 5 --cycles 10 --csv-out docs/benchmark_results.csv
```

```sh
"$py" scripts/benchmark.py --base-url http://127.0.0.1:5100 --model-label mobilenet_v3_large --round-label R1 --warmup 5 --cycles 10 --csv-out docs/benchmark_results.csv
```

6. Akhiri `docker stats` dengan **Ctrl+C**. Simpan ringkasan benchmark, kemudian jalankan `docker stop uas-benchmark` dan `docker rm uas-benchmark`.
7. Ulangi langkah 3–6 mengikuti tabel. Ganti `MODEL_NAME` pada `docker run`, `--model-label`, dan label putarannya. Pakai file foto, CPU, jumlah thread, dan image yang sama.

| Urutan | `MODEL_NAME` dan `--model-label` | `--round-label` |
|---|---|---|
| 1 (A) | `mobilenet_v3_large` | `R1` |
| 2 (B) | `efficientnet_b0` | `R1` |
| 3 (B) | `efficientnet_b0` | `R2` |
| 4 (A) | `mobilenet_v3_large` | `R2` |

8. Catat CPU, OS, alokasi Docker, model, versi paket, jumlah sukses/gagal, median, p95, dan RAM teramati. Median menggambarkan request tipikal. p95 menggambarkan batas yang berada di sekitar 95% hasil ukur dengan interpolasi linear pada skrip. Jika banyak request gagal atau variasi antarputaran sebesar selisih antarmodel, tulis hasil itu sebelum mengambil keputusan.

**Hasil yang diharapkan.** Empat putaran lengkap menghasilkan 120 baris pengukuran di CSV. Hasil proyek rujukan menunjukkan median MobileNetV3-Large sekitar 31,5–32,0 ms dan EfficientNet-B0 sekitar 57,8–58,2 ms pada mesin pengujian dan setelan CPU yang tercatat. Angkanya dapat berbeda di komputer kalian. [Laporan benchmark proyek rujukan](TEST_REPORT.md)

## 13. Dokumentasikan dan siapkan hasil latihan

1. Buat `README.md` di root. Isi tujuan API, struktur file, instalasi Docker sesuai OS, cara build/run, model yang tersedia, contoh health dan prediksi, batas gambar, perintah tes, dan tautan dua ADR berikut. [Contoh README](../README.md)
2. Buat `docs/ADR-001-Model-Selection.md` dengan masalah yang diputuskan, dua alternatif, hasil pengukuran sendiri dan host pengujian, pilihan model, serta kondisi untuk meninjau pilihan itu. Cantumkan angka referensi ImageNet beserta sumber jika dipakai. [Contoh ADR pemilihan model](ADR-001-Model-Selection.md)
3. Buat `docs/ADR-002-Model-Lifecycle.md` dengan alasan memuat satu model saat startup, menyertakan dua bobot saat build, dan kompromi ukuran image serta waktu startup. Untuk format UAS rujukan, jaga tiap ADR maksimal satu halaman. [Contoh ADR siklus hidup](ADR-002-Model-Lifecycle.md)
4. Buat `docs/TEST_REPORT.md` dengan versi sistem, perintah yang betul-betul dijalankan, hasil lulus/gagal, contoh output, sumber foto, dan batasan. Sebutkan OS serta arsitektur yang sudah diuji. Tulis kendala secara eksplisit jika sebuah pengujian belum bisa dijalankan.
5. Ulangi `pip check`, unit test, integrasi, Docker smoke test, dan prediksi offline. Jalankan `git status --short` dari root untuk meninjau berkas.
6. Buat commit lokal. Jika Git meminta identitas, isi nama dan email yang ingin digunakan untuk repo latihan lewat `git config user.name "Nama Kalian"` dan `git config user.email "email-kalian@example.com"`, lalu ulangi commit. Gunakan alamat noreply GitHub milik kalian bila ingin menjaga privasi email.

```sh
git add .gitignore .dockerignore Dockerfile README.md app docs scripts tests pytest.ini requirements.txt requirements-dev.txt
git diff --cached --check
git diff --cached --name-only
git commit -m "Build CPU image classification API"
git status --short
```

7. Jika tugas perlu GitHub, buat repositori kosong lewat **New repository** tanpa README tambahan. Salin URL HTTPS milik kalian, ganti placeholder berikut, lalu push. Jika `origin` sudah ada, periksa dulu dengan `git remote -v` dan gunakan URL yang sudah sesuai. [Panduan GitHub](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)

```sh
git remote add origin https://github.com/USERNAME/REPOSITORY.git
git push -u origin main
```

8. Untuk format UAS proyek ini, siapkan video maksimal tiga menit. Tunjukkan tujuan dan container aktif, health dan satu unggahan lewat Swagger, hasil perbandingan model dan alasan model dimuat saat startup, lalu tunjukkan repo. Periksa durasi dan pastikan tautan repo serta video bisa dibuka oleh penilai.

## Jalur pengembangan dalam container

Gunakan jalur ini jika pemasangan Python host terhalang, misalnya karena wheel PyTorch versi proyek tidak tersedia di Mac Intel. Buat dulu folder dan file dependensi di langkah 3. Docker harus berjalan. Direktori proyek dipasang ke `/src` sehingga kode yang diedit di host langsung terlihat di container. `uas-belajar-dev-deps` menyimpan virtual environment dan bobot setelah container pengembangan berhenti.

```powershell
docker run --rm -it --name uas-belajar-dev -p 127.0.0.1:5100:5100 --mount "type=bind,source=$($PWD.Path),target=/src" --mount type=volume,source=uas-belajar-dev-deps,target=/opt/learn -w /src python:3.11-slim bash
```

```sh
docker run --rm -it --name uas-belajar-dev -p 127.0.0.1:5100:5100 --mount "type=bind,source=$PWD,target=/src" --mount type=volume,source=uas-belajar-dev-deps,target=/opt/learn -w /src python:3.11-slim bash
```

Di dalam container, jalankan perintah Linux berikut pada penggunaan pertama. Pada sesi lanjutan, jalankan lagi baris `py=...` dan `export TORCH_HOME=...` sebelum menggunakan perintah tes.

```sh
python -m venv /opt/learn/venv
py=/opt/learn/venv/bin/python
export TORCH_HOME=/opt/learn/weights
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
"$py" -m pip install -r requirements-dev.txt
"$py" -m pip check
```

Ikuti perintah Python untuk Bash/Zsh dari langkah 5–9 di dalam container, termasuk konversi PNG. Khusus perintah server, ganti `--host 127.0.0.1` dengan `--host 0.0.0.0` agar bisa diakses melalui port yang dipetakan. Buka browser atau jalankan `curl` dari host. Sesudah selesai, **Ctrl+C** untuk menghentikan Uvicorn dan `exit` untuk menutup container. Langkah build image aplikasi memakai Docker CLI di host.

Jika hanya punya Python di container pengembangan, jalankan klien benchmark dari terminal container itu. Buat dulu jaringan dengan `docker network create uas-belajar-net`, tambahkan `--network uas-belajar-net` pada kedua perintah `docker run`, dan hilangkan opsi `-p` dari container pengembangan saat benchmark agar port tidak bentrok. Container benchmark tetap bernama `uas-benchmark`. Gunakan `--base-url http://uas-benchmark:5100` dari dalam container pengembangan.

## Cara mencari penyebab error

Mulai dari perintah pertama yang gagal. Catat nama perintah, lokasi kerja, bagian bawah error, dan sistem operasi. Ulangi pemeriksaan kecil yang terkait sebelum mengganti sesuatu.

| Gejala | Yang perlu dicek dan langkah perbaikan |
|---|---|
| `git`, `uv`, `docker` atau `curl` tidak dikenali | Pasang alatnya dan buka ulang terminal sesudah instalasi. Di PowerShell, pakai `curl.exe` agar memanggil program curl. Swagger bisa menggantikan curl untuk uji manual. |
| `No module named pytest`, `fastapi`, atau `app` | Jalankan dari root proyek dan cek `$py` menunjuk interpreter yang dipakai saat instalasi. Pastikan `app/__init__.py` serta file modul sudah ada. Cek `-m pip check` dan pasang ulang dari `requirements-dev.txt` bila paket belum terpasang. |
| `uv trampoline ... permission denied` | Jalankan dari terminal pengguna yang memiliki akses ke Python dan folder proyek. Jika virtual environment disalin dari komputer lain, buat ulang `.venv` di mesin sendiri. Jika akses tetap dibatasi, gunakan jalur pengembangan Docker. |
| Build pip menampilkan `Network is unreachable` | Jika host bisa membuka indeks PyTorch dan container default gagal, coba build dengan jaringan host setelah tes koneksinya berhasil. Saat menjalankan API, pakai pemetaan port biasa. [Diagnosis di aaPanel](../README.md#jika-build-gagal-mengakses-pytorch-di-aapanel) |
| `No matching distribution found` untuk torch atau torchvision | Periksa Python 3.11 64-bit, arsitektur, versi kedua paket, dan indeks CPU. Periksa dengan `python -c "import platform; print(platform.machine())"` memakai interpreter proyek. Jika wheel host memang tidak tersedia, gunakan Docker. |
| `operator torchvision::nms does not exist` atau DLL gagal dimuat | Cek bahwa torch dan torchvision berasal dari indeks CPU yang sama dan dipasang pada interpreter yang sama. Buat ulang environment latihan yang bersih jika sebelumnya tercampur dengan paket lain. |
| FastAPI meminta `python-multipart` | Instal dependensi pada interpreter yang menjalankan Uvicorn. Jika paket lain bernama `multipart` ikut terpasang di environment latihan, hapus paket tersebut dari environment itu dan pasang kembali `python-multipart` sesuai versi proyek. |
| Tes integrasi atau build berhenti saat mengunduh bobot | Cek URL yang disebut di log, internet, proxy kampus, izin tulis cache dan ruang disk. Gunakan host berjaringan untuk build pertama. Jika cache bobot terpotong, unduh ulang file checkpoint yang dilaporkan bermasalah. |
| `Unsupported MODEL_NAME` | Nilai yang sah hanya `mobilenet_v3_large` dan `efficientnet_b0`. Hapus variabel untuk memakai default. Lihat konfigurasi di log saat startup. |
| `Connection refused` atau browser gagal tersambung | Cek log startup. Untuk container, cek `docker ps -a`, `docker logs NAMA_CONTAINER` dan `docker port NAMA_CONTAINER`. Cek pemetaan host/container dan bahwa server di dalam container memakai `0.0.0.0`. |
| HTTP 404 di alamat dasar | API menyediakan `/docs`, `/health`, dan `/predict`. Buka path dan port host yang sesuai. Jika container gagal bind port, respons dari port lama bisa berasal dari layanan lain. |
| `address already in use` atau `port is already allocated` | Hentikan proses latihan lama atau ubah port host menjadi 5101. Untuk Docker gunakan `-p 127.0.0.1:5101:5100`; untuk Uvicorn lokal gunakan `--port 5101`. Sesuaikan tautan Swagger, health, dan `--base-url` benchmark. |
| `curl: (26)` saat unggah gambar | Pastikan file ada, path mengarah ke file dari root proyek, dan argumen `-F` dikutip. Di PowerShell gunakan `Test-Path tests/fixtures/golden_retriever.jpg`. Di Bash/Zsh gunakan `ls tests/fixtures`. |
| HTTP 400 | File kosong, rusak/terpotong, atau tipe MIME yang dikirim tidak cocok dengan format asli gambar. Ekspor ulang lewat editor dan gunakan `type=image/jpeg` atau `type=image/png` sesuai hasil ekspor. |
| HTTP 413 | Kurangi ukuran file di bawah atau tepat 5 MiB dan jaga lebar × tinggi paling banyak 20 juta piksel. Jika ada reverse proxy, cek juga batas request body di sana. |
| HTTP 415 | Kirim JPEG/PNG asli dan tipe MIME yang cocok. Konversi GIF atau WebP lewat editor sebelum mengunggah. |
| HTTP 422 | Pastikan metode `POST`, field bernama `file`, dan request multipart. Saat memakai curl, biarkan `-F` menyiapkan header boundary sendiri. |
| HTTP 500 atau 503 | Baca log server. Pada 500, periksa error inferensi dengan foto uji kecil. Pada 503, periksa apakah model dimuat dan apakah proses startup pernah gagal. |
| `Cannot connect to the Docker daemon` atau Docker Server tidak muncul | Buka Docker Desktop dan tunggu engine siap. Di Debian dengan systemd, cek `sudo systemctl status docker` dan ikuti panduan instalasi bila service belum aktif. Jika masalahnya akses socket, gunakan cara yang didokumentasikan untuk akun kalian. |
| `failed to read dockerfile` atau `unknown flag: mount` | Jalankan build dari folder yang memuat `Dockerfile` dengan nama tepat. Periksa plugin Buildx dan gunakan builder yang mendukung BuildKit. |
| `container name ... is already in use` | Cek `docker ps -a`. Pilih nama lain atau stop dan hapus container latihan lama yang sudah dipastikan milik kalian. |
| `exec format error` atau `no matching manifest` | Gunakan image atau build yang sesuai dengan arsitektur engine. Cek dengan `docker image inspect`. Pada Docker Desktop, pastikan mode Linux containers. |
| Prediksi offline gagal karena mencoba unduh | Cek bahwa bobot dipanaskan saat build, disalin ke tahap runtime, `TORCH_HOME` tetap sama, dan cache terbaca oleh `appuser`. Cek log dan rebuild image setelah memperbaiki Dockerfile. |
| Benchmark `Service ... not ready` | Cek health secara manual dan pastikan base URL menunjuk port yang dipetakan. Di jaringan Docker khusus, gunakan nama container benchmark yang berada pada jaringan yang sama. Jika startup memang lambat dan log menunjukkan progres, tambah `--health-timeout`. |
| Foto menghasilkan label yang tidak diduga | Gunakan objek yang mudah terlihat dan kelas yang tersedia di ImageNet. Bandingkan log antar-model. Catat prediksi sebenarnya walau berbeda dari tebakan awal. |
| File tes tidak muncul di `git status` | Jalankan `git check-ignore -v tests/test_api.py`. Hapus aturan ignore seluruh `/tests/` dari repo latihan bila ada. Aturan `tests/` pada `.dockerignore` masih sesuai karena tes berjalan di luar image runtime. |
| `git push` gagal karena autentikasi atau `repository not found` | Periksa URL dengan `git remote -v`, hak akses akun, dan metode autentikasi GitHub. Jangan menaruh token di URL atau README. |

## Merekam ulang demo di aaPanel

1. List container dari folder proyek di SSH agar nama, image, status, dan portnya terlihat.

```bash
docker ps -a --format '{{.Names}} {{.Image}} {{.Status}} {{.Ports}}'
ss -ltn '( sport = :5100 or sport = :5101 )'
```

2. Jika ingin mulai dengan container kosong, pastikan `uas-image-api-5101` memang container tugas kalian. Jika statusnya `Up`, hentikan, lalu hapus dengan dua perintah berikut. Jika sudah berhenti, cukup jalankan `docker rm`. Image dan cache build masih tersedia untuk rekaman berikutnya.

```bash
docker stop uas-image-api-5101
docker rm uas-image-api-5101
```

3. Rekam build dari folder yang berisi Dockerfile. Pada server aaPanel yang koneksi default containernya gagal, perintah yang berhasil adalah `docker build --network=host --progress=plain -t uas-image-api:local .`. Docker bisa menampilkan `CACHED` pada tahap yang sudah pernah selesai. Jika ingin menampilkan ulang semua tahapan instalasi di video, tambahkan `--no-cache`. Paket yang tersimpan di cache pip masih bisa dipakai ulang.
4. Jalankan container seperti pada langkah deploy README dengan `-p 127.0.0.1:5101:5100`. Port `5101` berada di host, sementara `5100` berada di dalam container. Tunggu log `Application startup complete`, lalu tampilkan hasil `curl -fsS http://127.0.0.1:5101/health`. [Perintah menjalankan di aaPanel](../README.md#4-deploy-di-vps-linux--aapanel)
5. Untuk membuka Swagger dari laptop tanpa memublikasikan port API, buka terminal di laptop dan jalankan perintah berikut. Ganti `USER` dan `IP_SERVER` dengan akun SSH serta alamat server kalian. Biarkan sesi SSH terbuka, lalu kunjungi <http://127.0.0.1:15101/docs> di browser laptop. Jika sudah memakai HTTPS reverse proxy, gunakan `/docs` pada domain tersebut.

```bash
ssh -L 15101:127.0.0.1:5101 USER@IP_SERVER
```

6. Tampilkan satu prediksi yang kelasnya tersedia, misalnya `golden retriever` atau `banana`. Untuk menjelaskan batasan, tampilkan durian atau semangka sebagai contoh opsional. Kedua nama buah tersebut tidak tersedia sebagai label ImageNet pada model proyek. API tetap mengembalikan kelas dengan skor paling tinggi dari label yang tersedia. [Label TorchVision](https://github.com/pytorch/vision/blob/main/torchvision/models/_meta.py#L954-L963)
7. Jaga durasi demo UAS maksimal tiga menit. Jika build berlangsung lama, rekam pembukaan dan hasil akhirnya, lalu potong bagian menunggu. Sediakan waktu untuk hasil health, satu unggahan, dan alasan pemilihan model.

## Latihan untuk mengecek pemahaman

1. Kirim PNG dengan tipe MIME `image/jpeg`. Catat status HTTP dan tunjukkan baris kode yang membandingkan kedua format.
2. Pindahkan port host Docker ke 5101 sambil mempertahankan port container 5100. Buktikan pemetaan baru dengan health check dan jelaskan bagian perintah yang diubah.
3. Jalankan foto yang sama pada kedua model, lalu catat label dan confidence. Jelaskan mengapa dua confidence yang berbeda belum cukup untuk menentukan model mana yang lebih akurat.
4. Tunjukkan tes yang memeriksa jumlah pemanggilan loader. Jelaskan hubungan tes itu dengan `lifespan` dan cara kerja container offline.

## Lampiran kode lengkap

Buka setiap bagian, buat file dengan nama yang sama, lalu salin isi blok kode. `app/__init__.py` boleh kosong. Versi dalam lampiran diselaraskan dengan proyek UAS, dengan ignore Git yang sesuai untuk latihan serta tambahan skrip pemeriksaan offline.

<details>
<summary><code>requirements.txt</code></summary>

```text
# Install PyTorch CPU wheels first from the official PyTorch CPU index:
# pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
fastapi==0.165.2
uvicorn==0.55.0
python-multipart==0.0.34
pillow==13.0.0
```

</details>

<details>
<summary><code>requirements-dev.txt</code></summary>

```text
-r requirements.txt
pytest==9.2.0
httpx==0.29.0
```

</details>

<details>
<summary><code>pytest.ini</code></summary>

```ini
[pytest]
testpaths = tests
pythonpath = .
markers =
    integration: marks tests that load real pretrained torchvision weights (deselect with '-m "not integration"')
```

</details>

<details>
<summary><code>.gitignore</code></summary>

```gitignore
# Virtual environments
.venv/
venv/
env/

# Python caches & tool outputs
__pycache__/
*.py[cod]
*$py.class
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage
htmlcov/
*.egg-info/
dist/
build/
*.log

# Git worktrees
.worktrees/
worktrees/

# Secrets & environment
.env
.env.*
!.env.example
*.pem
*.key

# Model checkpoints & local torch cache
*.pt
*.pth
*.ckpt
*.safetensors
.torch-cache/

# OS / IDE
.DS_Store
Thumbs.db
desktop.ini
.vscode/
.idea/

# Private / ad-hoc images
*.local.jpg
*.local.jpeg
*.local.png
private_images/
```

</details>

<details>
<summary><code>app/images.py</code></summary>

```python
"""Image validation and decoding utilities."""

from __future__ import annotations

import io

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 5_242_880  # 5 MiB
MAX_PIXELS = 20_000_000  # 20 million pixels

SUPPORTED_CONTENT_TYPES: dict[str, str] = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
}


class ImageValidationError(Exception):
    """Raised when uploaded image bytes fail HTTP contract validation."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def decode_image(data: bytes, content_type: str | None) -> Image.Image:
    """Validate uploaded bytes and decode into an EXIF-corrected RGB PIL image."""
    if not data:
        raise ImageValidationError(400, "Empty image file.")

    if len(data) > MAX_BYTES:
        raise ImageValidationError(
            413,
            f"File size exceeds maximum limit of {MAX_BYTES} bytes.",
        )

    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    expected_format = SUPPORTED_CONTENT_TYPES.get(media_type)
    if expected_format is None:
        raise ImageValidationError(
            415,
            "Unsupported Content-Type. Only image/jpeg and image/png are supported.",
        )

    buf = io.BytesIO(data)
    img: Image.Image | None = None
    transposed: Image.Image | None = None
    result: Image.Image | None = None
    try:
        img = Image.open(buf)

        width, height = img.size
        if width <= 0 or height <= 0:
            raise ImageValidationError(400, "Invalid image dimensions.")
        if width * height > MAX_PIXELS:
            raise ImageValidationError(
                413,
                f"Image pixel count exceeds maximum limit of {MAX_PIXELS} pixels.",
            )

        actual_format = (img.format or "").upper()
        if actual_format not in SUPPORTED_CONTENT_TYPES.values():
            raise ImageValidationError(
                415,
                f"Unsupported image format: {actual_format or 'unknown'}.",
            )
        if actual_format != expected_format:
            raise ImageValidationError(
                400,
                f"Content-Type '{media_type}' does not match actual format '{actual_format}'.",
            )

        # Force full pixel stream decode so truncated streams fail and buf can close safely.
        img.load()
        transposed = ImageOps.exif_transpose(img)
        result = transposed if transposed.mode == "RGB" else transposed.convert("RGB")
        return result
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            413,
            f"Image pixel count exceeds safety limit of {MAX_PIXELS} pixels.",
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(400, "Invalid, corrupt, or truncated image file.") from exc
    finally:
        if transposed is not None and transposed is not img and transposed is not result:
            transposed.close()
        if img is not None and img is not result:
            img.close()
        buf.close()
```

</details>

<details>
<summary><code>app/model.py</code></summary>

```python
"""Pretrained ImageNet classifier wrapper for CPU inference."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable, Sequence
from typing import Any

import torch
from PIL import Image
from torchvision import models

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "mobilenet_v3_large"

MODEL_SPECS: dict[str, tuple[str, str, str]] = {
    "mobilenet_v3_large": (
        "mobilenet_v3_large",
        "MobileNet_V3_Large_Weights",
        "IMAGENET1K_V2",
    ),
    "efficientnet_b0": (
        "efficientnet_b0",
        "EfficientNet_B0_Weights",
        "IMAGENET1K_V1",
    ),
}


class ImageClassifier:
    """CPU ImageNet classifier holding a single active model and its transforms."""

    def __init__(
        self,
        model: torch.nn.Module,
        transforms: Callable[[Image.Image], torch.Tensor],
        categories: Sequence[str],
        model_name: str = DEFAULT_MODEL_NAME,
        weights_name: str = "",
    ) -> None:
        self.model = model
        self.transforms = transforms
        self.categories = list(categories)
        self.model_name = model_name
        self.weights_name = weights_name

    @classmethod
    def load(cls, model_name: str | None = None) -> ImageClassifier:
        """Load the configured pretrained torchvision model onto CPU in eval mode."""
        raw_name = model_name if model_name is not None else os.environ.get("MODEL_NAME")
        selected = DEFAULT_MODEL_NAME if raw_name is None else raw_name.strip()

        spec = MODEL_SPECS.get(selected)
        if spec is None:
            allowed = ", ".join(MODEL_SPECS.keys())
            raise ValueError(
                f"Unsupported MODEL_NAME: {raw_name!r}. Expected one of: {allowed}."
            )

        builder_attr, weights_enum_attr, weights_member = spec
        weights_enum = getattr(models, weights_enum_attr)
        weights: Any = getattr(weights_enum, weights_member)
        builder = getattr(models, builder_attr)

        model = builder(weights=weights).to("cpu")
        model.eval()

        categories = list(weights.meta["categories"])
        transforms = weights.transforms()
        weights_label = f"{weights_enum_attr}.{weights_member}"

        logger.info(
            "Loaded model=%s weights=%s categories=%d torch_threads=%d",
            selected,
            weights_label,
            len(categories),
            torch.get_num_threads(),
        )
        return cls(
            model=model,
            transforms=transforms,
            categories=categories,
            model_name=selected,
            weights_name=weights_label,
        )

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Run single-image CPU inference and return top-1 label and softmax confidence."""
        tensor = self.transforms(image).unsqueeze(0).to("cpu")
        with torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)
            confidence_tensor, idx_tensor = torch.max(probs, dim=1)

        idx = int(idx_tensor.item())
        confidence = float(confidence_tensor.item())
        if not math.isfinite(confidence):
            raise RuntimeError("Model produced non-finite confidence score.")

        return {
            "label": self.categories[idx],
            "confidence": confidence,
        }
```

</details>

<details>
<summary><code>app/main.py</code></summary>

```python
"""FastAPI application for CPU ImageNet image classification."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.images import MAX_BYTES, ImageValidationError, decode_image
from app.model import ImageClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str


class PredictionResponse(BaseModel):
    """Top-1 image classification response schema."""

    label: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


def get_classifier(request: Request) -> ImageClassifier | None:
    """Retrieve the loaded classifier instance from application state."""
    return getattr(request.app.state, "classifier", None)


ClassifierDep = Annotated[ImageClassifier | None, Depends(get_classifier)]


def create_app(
    loader: Callable[[], ImageClassifier] = ImageClassifier.load,
) -> FastAPI:
    """Create and configure the FastAPI application with an injectable model loader."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.classifier = None
        application.state.classifier = loader()
        try:
            yield
        finally:
            application.state.classifier = None

    application = FastAPI(
        title="Image Classification API",
        version="1.0.0",
        description="Pretrained ImageNet CPU image classification API.",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health(classifier: ClassifierDep) -> HealthResponse:
        if classifier is None:
            raise HTTPException(status_code=503, detail="Model not ready")
        return HealthResponse(status="ok")

    @application.post("/predict")
    def predict(
        file: Annotated[UploadFile, File()],
        classifier: ClassifierDep,
    ) -> PredictionResponse:
        try:
            if classifier is None:
                raise HTTPException(status_code=503, detail="Model not ready")

            data = file.file.read(MAX_BYTES + 1)
            content_type = file.content_type
        finally:
            file.file.close()

        try:
            image = decode_image(data, content_type)
        except ImageValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

        try:
            result = classifier.predict(image)
        except Exception as exc:
            logger.exception(
                "Image inference failed for model=%s",
                getattr(classifier, "model_name", "unknown"),
            )
            raise HTTPException(status_code=500, detail="Inference failed") from exc
        finally:
            image.close()

        return PredictionResponse(
            label=result["label"],
            confidence=result["confidence"],
        )

    return application


app = create_app()
```

</details>

<details>
<summary><code>tests/test_images.py</code></summary>

```python
import io
from unittest.mock import patch

import pytest
from PIL import Image

from app.images import MAX_BYTES, MAX_PIXELS, ImageValidationError, decode_image


def _make_image_bytes(
    fmt: str,
    mode: str = "RGB",
    size: tuple[int, int] = (32, 24),
    color: tuple[int, ...] | int = (255, 0, 0),
    exif_orientation: int | None = None,
) -> bytes:
    buf = io.BytesIO()
    img = Image.new(mode, size, color)
    save_kwargs: dict = {}
    if exif_orientation is not None:
        exif = img.getexif()
        exif[274] = exif_orientation  # 274 = Orientation
        save_kwargs["exif"] = exif.tobytes()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def test_decode_valid_jpeg_rgb():
    data = _make_image_bytes("JPEG", mode="RGB", size=(40, 30))
    result = decode_image(data, "image/jpeg")
    assert isinstance(result, Image.Image)
    assert result.mode == "RGB"
    assert result.size == (40, 30)


def test_decode_valid_png_rgba_converts_to_rgb():
    data = _make_image_bytes("PNG", mode="RGBA", size=(20, 20), color=(10, 20, 30, 128))
    result = decode_image(data, "image/png")
    assert result.mode == "RGB"
    assert result.size == (20, 20)


def test_decode_grayscale_png_converts_to_rgb():
    data = _make_image_bytes("PNG", mode="L", size=(16, 16), color=128)
    result = decode_image(data, "image/png")
    assert result.mode == "RGB"
    assert result.size == (16, 16)


def test_decode_exif_orientation_transposes_image():
    # Orientation 6 rotates 90 degrees CW (or 270 CCW), swapping width and height.
    data = _make_image_bytes("JPEG", mode="RGB", size=(40, 20), exif_orientation=6)
    result = decode_image(data, "image/jpeg")
    assert result.mode == "RGB"
    assert result.size == (20, 40)


def test_decode_empty_bytes_raises_400():
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(b"", "image/jpeg")
    assert exc_info.value.status_code == 400


def test_decode_corrupt_bytes_raises_400():
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(b"not-a-valid-image-stream", "image/jpeg")
    assert exc_info.value.status_code == 400


def test_decode_truncated_jpeg_raises_400():
    data = _make_image_bytes("JPEG", mode="RGB", size=(64, 64))
    truncated = data[: len(data) // 2]
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(truncated, "image/jpeg")
    assert exc_info.value.status_code == 400


def test_decode_truncated_png_raises_400():
    data = _make_image_bytes("PNG", mode="RGB", size=(64, 64))
    truncated = data[: len(data) // 2]
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(truncated, "image/png")
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    ("actual_fmt", "declared_mime"),
    [
        ("PNG", "image/jpeg"),
        ("JPEG", "image/png"),
    ],
)
def test_decode_mime_mismatch_raises_400(actual_fmt: str, declared_mime: str):
    data = _make_image_bytes(actual_fmt)
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(data, declared_mime)
    assert exc_info.value.status_code == 400


def test_decode_gif_content_type_raises_415():
    data = _make_image_bytes("GIF", mode="P", color=1)
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(data, "image/gif")
    assert exc_info.value.status_code == 415


def test_decode_gif_payload_disguised_as_jpeg_raises_415():
    data = _make_image_bytes("GIF", mode="P", color=1)
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(data, "image/jpeg")
    assert exc_info.value.status_code == 415


def test_decode_exact_max_bytes_succeeds_and_limit_plus_one_raises_413():
    assert MAX_BYTES == 5242880
    base_jpeg = _make_image_bytes("JPEG", mode="RGB", size=(16, 16))
    # JPEG decoders ignore trailing bytes after EOI (0xFF 0xD9), allowing an exact-size fixture.
    exact_payload = base_jpeg + b"\x00" * (MAX_BYTES - len(base_jpeg))
    assert len(exact_payload) == MAX_BYTES

    result = decode_image(exact_payload, "image/jpeg")
    assert result.mode == "RGB"
    assert result.size == (16, 16)

    oversized_payload = exact_payload + b"\x00"
    assert len(oversized_payload) == MAX_BYTES + 1
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(oversized_payload, "image/jpeg")
    assert exc_info.value.status_code == 413


def test_decode_pixel_limit_exceeded_raises_413():
    assert MAX_PIXELS == 20000000
    data = _make_image_bytes("PNG", mode="RGB", size=(16, 16))

    class FakeLargeImage:
        format = "PNG"
        size = (5000, 4001)  # 20,005,000 > 20,000,000
        width = 5000
        height = 4001
        closed = False

        def close(self):
            self.closed = True

        def load(self):
            raise AssertionError("Full decode should not happen over pixel limit")

    fake_img = FakeLargeImage()
    with patch("app.images.Image.open", return_value=fake_img):
        with pytest.raises(ImageValidationError) as exc_info:
            decode_image(data, "image/png")
    assert exc_info.value.status_code == 413
    assert fake_img.closed is True


def test_decode_decompression_bomb_raises_413():
    data = _make_image_bytes("PNG", mode="RGB", size=(16, 16))
    with patch(
        "app.images.Image.open",
        side_effect=Image.DecompressionBombError("Image size exceeds limit"),
    ):
        with pytest.raises(ImageValidationError) as exc_info:
            decode_image(data, "image/png")
    assert exc_info.value.status_code == 413
```

</details>

<details>
<summary><code>tests/test_model.py</code></summary>

```python
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image

import app.model as model_module
from app.model import DEFAULT_MODEL_NAME, ImageClassifier


def _make_dummy_image() -> Image.Image:
    return Image.new("RGB", (32, 32), color=(120, 40, 200))


def test_predict_returns_top1_label_confidence_batch_shape_and_inference_mode():
    categories = ["tench", "golden retriever", "tabby cat"]
    logits = torch.tensor([[0.2, 2.5, -0.5]], dtype=torch.float32)
    expected_probs = torch.softmax(logits, dim=1)
    expected_confidence = float(expected_probs[0, 1].item())

    observed: dict = {}

    class FakeModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            observed["shape"] = tuple(x.shape)
            observed["device"] = x.device.type
            observed["inference_mode"] = torch.is_inference_mode_enabled()
            return logits

    def fake_transform(img: Image.Image) -> torch.Tensor:
        assert img.mode == "RGB"
        return torch.zeros((3, 224, 224), dtype=torch.float32)

    classifier = ImageClassifier(
        model=FakeModel().eval(),
        transforms=fake_transform,
        categories=categories,
        model_name="mobilenet_v3_large",
    )

    result = classifier.predict(_make_dummy_image())

    assert observed["shape"] == (1, 3, 224, 224)
    assert observed["device"] == "cpu"
    assert observed["inference_mode"] is True
    assert result["label"] == "golden retriever"
    assert isinstance(result["confidence"], float)
    assert result["confidence"] == pytest.approx(expected_confidence, rel=1e-6)


@pytest.mark.parametrize(
    ("env_value", "expected_ctor_attr", "expected_weights_attr"),
    [
        (
            "mobilenet_v3_large",
            "mobilenet_v3_large",
            "MobileNet_V3_Large_Weights",
        ),
        (
            "efficientnet_b0",
            "efficientnet_b0",
            "EfficientNet_B0_Weights",
        ),
    ],
)
def test_load_constructs_only_selected_model_and_calls_eval(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
    expected_ctor_attr: str,
    expected_weights_attr: str,
):
    monkeypatch.setenv("MODEL_NAME", env_value)

    fake_mobilenet_model = MagicMock()
    fake_mobilenet_model.to.return_value = fake_mobilenet_model
    fake_mobilenet_model.eval.return_value = fake_mobilenet_model

    fake_efficientnet_model = MagicMock()
    fake_efficientnet_model.to.return_value = fake_efficientnet_model
    fake_efficientnet_model.eval.return_value = fake_efficientnet_model

    fake_weights_v2 = MagicMock()
    fake_weights_v2.transforms.return_value = lambda img: torch.zeros((3, 224, 224))
    fake_weights_v2.meta = {"categories": ["cat A", "dog B"]}

    fake_weights_b0 = MagicMock()
    fake_weights_b0.transforms.return_value = lambda img: torch.zeros((3, 224, 224))
    fake_weights_b0.meta = {"categories": ["bird C", "car D"]}

    mock_mobilenet_ctor = MagicMock(return_value=fake_mobilenet_model)
    mock_efficientnet_ctor = MagicMock(return_value=fake_efficientnet_model)

    with (
        patch.object(model_module.models, "mobilenet_v3_large", mock_mobilenet_ctor),
        patch.object(model_module.models, "efficientnet_b0", mock_efficientnet_ctor),
        patch.object(
            model_module.models,
            "MobileNet_V3_Large_Weights",
            SimpleNamespace(IMAGENET1K_V2=fake_weights_v2),
        ),
        patch.object(
            model_module.models,
            "EfficientNet_B0_Weights",
            SimpleNamespace(IMAGENET1K_V1=fake_weights_b0),
        ),
    ):
        classifier = ImageClassifier.load()

    if expected_ctor_attr == "mobilenet_v3_large":
        mock_mobilenet_ctor.assert_called_once_with(weights=fake_weights_v2)
        mock_efficientnet_ctor.assert_not_called()
        fake_mobilenet_model.eval.assert_called_once()
        assert classifier.categories == ["cat A", "dog B"]
    else:
        mock_efficientnet_ctor.assert_called_once_with(weights=fake_weights_b0)
        mock_mobilenet_ctor.assert_not_called()
        fake_efficientnet_model.eval.assert_called_once()
        assert classifier.categories == ["bird C", "car D"]


def test_load_uses_default_model_when_env_unset(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MODEL_NAME", raising=False)
    assert DEFAULT_MODEL_NAME == "mobilenet_v3_large"

    fake_model = MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.eval.return_value = fake_model

    fake_weights = MagicMock()
    fake_weights.transforms.return_value = lambda img: torch.zeros((3, 224, 224))
    fake_weights.meta = {"categories": ["tench"]}

    mock_mobilenet = MagicMock(return_value=fake_model)
    mock_efficientnet = MagicMock()

    with (
        patch.object(model_module.models, "mobilenet_v3_large", mock_mobilenet),
        patch.object(model_module.models, "efficientnet_b0", mock_efficientnet),
        patch.object(
            model_module.models,
            "MobileNet_V3_Large_Weights",
            SimpleNamespace(IMAGENET1K_V2=fake_weights),
        ),
    ):
        classifier = ImageClassifier.load()

    mock_mobilenet.assert_called_once_with(weights=fake_weights)
    mock_efficientnet.assert_not_called()
    assert classifier.model_name == "mobilenet_v3_large"


@pytest.mark.parametrize("bad_name", ["", "resnet50", "mobilenet_v3_small"])
def test_load_rejects_unknown_model_name(
    monkeypatch: pytest.MonkeyPatch,
    bad_name: str,
):
    monkeypatch.setenv("MODEL_NAME", bad_name)
    with pytest.raises(ValueError, match="Unsupported MODEL_NAME"):
        ImageClassifier.load()
```

</details>

<details>
<summary><code>tests/test_api.py</code></summary>

```python
import io
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.images import MAX_BYTES
from app.main import create_app


def _make_bytes(fmt: str = "JPEG", mode: str = "RGB", size: tuple[int, int] = (24, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, (10, 120, 200)).save(buf, format=fmt)
    return buf.getvalue()


class FakeClassifier:
    def __init__(self, label: str = "golden retriever", confidence: float = 0.875) -> None:
        self.label = label
        self.confidence = confidence
        self.predict_calls = 0

    def predict(self, image: Image.Image) -> dict:
        self.predict_calls += 1
        assert image.mode == "RGB"
        return {"label": self.label, "confidence": self.confidence}


def test_health_and_predict_jpeg_png_call_loader_once():
    load_count = 0
    fake_classifier = FakeClassifier(label="tabby", confidence=0.9125)

    def fake_loader():
        nonlocal load_count
        load_count += 1
        return fake_classifier

    app = create_app(loader=fake_loader)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        jpg_resp = client.post(
            "/predict",
            files={"file": ("sample.jpg", _make_bytes("JPEG"), "image/jpeg")},
        )
        assert jpg_resp.status_code == 200
        assert jpg_resp.json() == {"label": "tabby", "confidence": 0.9125}

        png_resp = client.post(
            "/predict",
            files={"file": ("sample.png", _make_bytes("PNG", mode="RGBA"), "image/png")},
        )
        assert png_resp.status_code == 200
        assert png_resp.json() == {"label": "tabby", "confidence": 0.9125}

    assert load_count == 1
    assert fake_classifier.predict_calls == 2


def test_predict_missing_file_returns_422():
    app = create_app(loader=lambda: FakeClassifier())
    with TestClient(app) as client:
        resp = client.post("/predict")
        assert resp.status_code == 422


def test_predict_empty_corrupt_and_mime_mismatch_return_400():
    app = create_app(loader=lambda: FakeClassifier())
    with TestClient(app) as client:
        empty_resp = client.post(
            "/predict",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        assert empty_resp.status_code == 400
        assert "detail" in empty_resp.json()

        corrupt_resp = client.post(
            "/predict",
            files={"file": ("bad.jpg", b"corrupted-bytes", "image/jpeg")},
        )
        assert corrupt_resp.status_code == 400
        assert "detail" in corrupt_resp.json()

        mismatch_resp = client.post(
            "/predict",
            files={"file": ("wrong.jpg", _make_bytes("PNG"), "image/jpeg")},
        )
        assert mismatch_resp.status_code == 400
        assert "detail" in mismatch_resp.json()


def test_predict_unsupported_format_returns_415():
    app = create_app(loader=lambda: FakeClassifier())
    with TestClient(app) as client:
        gif_resp = client.post(
            "/predict",
            files={"file": ("anim.gif", _make_bytes("GIF", mode="P"), "image/gif")},
        )
        assert gif_resp.status_code == 415
        assert "detail" in gif_resp.json()

        disguised_gif = client.post(
            "/predict",
            files={"file": ("fake.jpg", _make_bytes("GIF", mode="P"), "image/jpeg")},
        )
        assert disguised_gif.status_code == 415
        assert "detail" in disguised_gif.json()


def test_predict_oversize_bytes_and_pixels_return_413():
    app = create_app(loader=lambda: FakeClassifier())
    with TestClient(app) as client:
        oversized = _make_bytes("JPEG") + b"\x00" * (MAX_BYTES + 1)
        resp_bytes = client.post(
            "/predict",
            files={"file": ("huge.jpg", oversized, "image/jpeg")},
        )
        assert resp_bytes.status_code == 413
        assert "detail" in resp_bytes.json()

        with patch("app.images.MAX_PIXELS", 100):
            resp_pixels = client.post(
                "/predict",
                files={"file": ("big_dims.png", _make_bytes("PNG", size=(20, 20)), "image/png")},
            )
        assert resp_pixels.status_code == 413
        assert "detail" in resp_pixels.json()


def test_model_unavailable_returns_503_on_health_and_predict():
    app = create_app(loader=lambda: None)  # type: ignore[arg-type]
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json() == {"detail": "Model not ready"}

        predict = client.post(
            "/predict",
            files={"file": ("sample.jpg", _make_bytes("JPEG"), "image/jpeg")},
        )
        assert predict.status_code == 503
        assert predict.json() == {"detail": "Model not ready"}


def test_inference_exception_returns_generic_500():
    class ExplodingClassifier:
        def predict(self, image: Image.Image) -> dict:
            raise RuntimeError("sensitive internal tensor failure")

    app = create_app(loader=lambda: ExplodingClassifier())
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("sample.jpg", _make_bytes("JPEG"), "image/jpeg")},
        )
        assert resp.status_code == 500
        body = resp.json()
        assert body == {"detail": "Inference failed"}
        assert "sensitive" not in body["detail"]


def test_startup_load_failure_fails_fast():
    def failing_loader():
        raise RuntimeError("Failed to load weights")

    app = create_app(loader=failing_loader)
    with pytest.raises(RuntimeError, match="Failed to load weights"):
        with TestClient(app):
            pass
```

</details>

<details>
<summary><code>tests/test_integration.py</code></summary>

```python
import math
from pathlib import Path

import pytest

from app.images import decode_image
from app.model import ImageClassifier

FIXTURES_DIR = Path(__file__).parent / "fixtures"

LABELED_IMAGES = [
    ("golden_retriever.jpg", "image/jpeg", "golden retriever"),
    ("coffee_mug.jpg", "image/jpeg", "coffee mug / cup / espresso"),
    ("banana.jpg", "image/jpeg", "banana"),
    ("coffee_mug.png", "image/png", "coffee mug / cup / espresso"),
]


@pytest.mark.integration
@pytest.mark.parametrize("model_name", ["mobilenet_v3_large", "efficientnet_b0"])
def test_real_model_inference_on_jpeg_and_png(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
):
    monkeypatch.setenv("MODEL_NAME", model_name)
    classifier = ImageClassifier.load()

    assert len(classifier.categories) == 1000

    for filename, content_type, expected_hint in LABELED_IMAGES:
        image_bytes = (FIXTURES_DIR / filename).read_bytes()
        image = decode_image(image_bytes, content_type)
        result = classifier.predict(image)

        label = result["label"]
        confidence = result["confidence"]

        assert isinstance(label, str) and len(label) > 0
        assert label in classifier.categories
        assert isinstance(confidence, float)
        assert math.isfinite(confidence)
        assert 0.0 <= confidence <= 1.0

        print(
            f"[integration] model={model_name} file={filename} "
            f"expected=({expected_hint}) predicted={label!r} confidence={confidence:.4f}"
        )
```

</details>

<details>
<summary><code>.dockerignore</code></summary>

```text
# Git & IDE
.git/
.gitignore
.vscode/
.idea/

# Virtual environments & caches
.venv/
venv/
__pycache__/
*.py[cod]
.pytest_cache/

# Secrets & env
.env
.env.*
*.pem
*.key

# Checkpoints & local data
*.pt
*.pth
*.ckpt
*.safetensors
private_images/

# Non-runtime files
tests/
docs/
scripts/
*.md
pytest.ini
requirements-dev.txt
```

</details>

<details>
<summary><code>Dockerfile</code></summary>

```dockerfile
# syntax=docker/dockerfile:1

FROM python:3.11-slim AS build

WORKDIR /src

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/opt/torch-cache

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-compile --index-url https://download.pytorch.org/whl/cpu \
        torch==2.14.1 torchvision==0.29.1

RUN --mount=type=bind,source=requirements.txt,target=requirements.txt \
    --mount=type=cache,target=/root/.cache/pip \
    pip install --no-compile -r requirements.txt

# Pre-cache both official ImageNet weights at build time without setting MODEL_NAME in ENV.
RUN python -c "\
from torchvision import models; \
models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2); \
models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1); \
print('Cached MobileNetV3-Large V2 and EfficientNet-B0 V1')" \
    && chmod -R a+rX /opt/torch-cache

FROM python:3.11-slim AS runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    TORCH_HOME=/opt/torch-cache

RUN addgroup --system --gid 1001 appgroup && \
    adduser --system --uid 1001 --ingroup appgroup appuser

COPY --from=build --chown=appuser:appgroup /opt/venv /opt/venv
COPY --from=build --chown=appuser:appgroup /opt/torch-cache /opt/torch-cache
COPY --chown=appuser:appgroup app ./app

USER appuser

EXPOSE 5100

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "5100"]
```

</details>

<details>
<summary><code>scripts/benchmark.py</code></summary>

```python
"""Repeatable single-stream HTTP benchmark client for /predict."""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import httpx

DEFAULT_FIXTURES = [
    ("tests/fixtures/golden_retriever.jpg", "image/jpeg"),
    ("tests/fixtures/coffee_mug.jpg", "image/jpeg"),
    ("tests/fixtures/banana.jpg", "image/jpeg"),
]


def percentile_linear(sorted_values: list[float], q: float) -> float:
    """Compute percentile using linear interpolation (Hyndman & Fan type 7)."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty sequence")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def wait_for_health(client: httpx.Client, base_url: str, timeout_s: float) -> None:
    """Poll GET /health until HTTP 200 is returned or timeout expires."""
    deadline = time.monotonic() + timeout_s
    last_error = "timeout"
    while time.monotonic() < deadline:
        try:
            resp = client.get(f"{base_url}/health")
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                return
            last_error = f"HTTP {resp.status_code}: {resp.text}"
        except httpx.HTTPError as exc:
            last_error = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"Service at {base_url}/health not ready within {timeout_s}s ({last_error})")


def run_benchmark(
    base_url: str,
    model_label: str,
    round_label: str,
    warmup: int,
    cycles: int,
    fixtures: list[tuple[str, str]],
    csv_out: Path | None,
    health_timeout: float,
) -> dict[str, object]:
    """Run warm-up and measured cycles sequentially against /predict."""
    loaded_fixtures: list[tuple[str, bytes, str]] = []
    for rel_path, mime in fixtures:
        path = Path(rel_path)
        loaded_fixtures.append((path.name, path.read_bytes(), mime))

    rows: list[dict[str, object]] = []
    latencies_ms: list[float] = []
    success_count = 0
    failure_count = 0

    with httpx.Client(trust_env=False, timeout=30.0) as client:
        wait_for_health(client, base_url, health_timeout)

        # Warm-up requests using the exact fixture sequence.
        for i in range(warmup):
            name, payload, mime = loaded_fixtures[i % len(loaded_fixtures)]
            resp = client.post(
                f"{base_url}/predict",
                files={"file": (name, payload, mime)},
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Warmup {i + 1} failed: HTTP {resp.status_code} {resp.text}")

        # Measured cycles: 1 active request at a time, batch size 1.
        for cycle in range(1, cycles + 1):
            for name, payload, mime in loaded_fixtures:
                t0 = time.perf_counter()
                status_code = 0
                pred_label = ""
                pred_conf = ""
                error_msg = ""
                ok = False
                try:
                    resp = client.post(
                        f"{base_url}/predict",
                        files={"file": (name, payload, mime)},
                    )
                    status_code = resp.status_code
                    if status_code == 200:
                        body = resp.json()
                        pred_label = str(body.get("label", ""))
                        pred_conf = f"{float(body.get('confidence', 0.0)):.6f}"
                        ok = True
                    else:
                        error_msg = resp.text
                except httpx.HTTPError as exc:
                    error_msg = str(exc)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                if ok:
                    success_count += 1
                    latencies_ms.append(elapsed_ms)
                else:
                    failure_count += 1

                rows.append(
                    {
                        "model": model_label,
                        "round": round_label,
                        "cycle": cycle,
                        "fixture": name,
                        "status_code": status_code,
                        "ok": ok,
                        "latency_ms": f"{elapsed_ms:.3f}",
                        "predicted_label": pred_label,
                        "confidence": pred_conf,
                        "error": error_msg,
                    }
                )

    if csv_out is not None and rows:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_out.exists()
        with csv_out.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

    sorted_lat = sorted(latencies_ms)
    median_ms = statistics.median(sorted_lat) if sorted_lat else float("nan")
    p95_ms = percentile_linear(sorted_lat, 95.0) if sorted_lat else float("nan")
    mean_ms = statistics.fmean(sorted_lat) if sorted_lat else float("nan")
    min_ms = sorted_lat[0] if sorted_lat else float("nan")
    max_ms = sorted_lat[-1] if sorted_lat else float("nan")

    summary = {
        "model": model_label,
        "round": round_label,
        "requests_total": success_count + failure_count,
        "success": success_count,
        "failure": failure_count,
        "median_ms": round(median_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "mean_ms": round(mean_ms, 3),
        "min_ms": round(min_ms, 3),
        "max_ms": round(max_ms, 3),
        "percentile_method": "linear_interpolation_R7",
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark /predict endpoint latency.")
    parser.add_argument("--base-url", default="http://127.0.0.1:5100")
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--round-label", default="R1")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--csv-out", type=Path, default=None)
    parser.add_argument("--health-timeout", type=float, default=30.0)
    args = parser.parse_args()

    summary = run_benchmark(
        base_url=args.base_url.rstrip("/"),
        model_label=args.model_label,
        round_label=args.round_label,
        warmup=args.warmup,
        cycles=args.cycles,
        fixtures=DEFAULT_FIXTURES,
        csv_out=args.csv_out,
        health_timeout=args.health_timeout,
    )
    print(summary)


if __name__ == "__main__":
    main()
```

</details>

<details>
<summary><code>scripts/check_offline.py</code></summary>

```python
import json
import sys
import uuid
from pathlib import Path
from urllib.request import Request, urlopen


def read_json(request: str | Request) -> tuple[int, dict]:
    with urlopen(request, timeout=30) as response:
        return response.status, json.load(response)


def main() -> None:
    photo = Path(sys.argv[1])
    base_url = "http://127.0.0.1:5100"
    status, health = read_json(f"{base_url}/health")
    if status != 200 or health != {"status": "ok"}:
        raise RuntimeError(f"Unexpected health response: {status} {health}")
    print("HEALTH", status, health)

    boundary = uuid.uuid4().hex
    header = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="sample.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode("ascii")
    footer = f"\r\n--{boundary}--\r\n".encode("ascii")
    request = Request(
        f"{base_url}/predict",
        data=header + photo.read_bytes() + footer,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    status, prediction = read_json(request)
    if status != 200 or not prediction["label"] or not 0 <= prediction["confidence"] <= 1:
        raise RuntimeError(f"Unexpected prediction response: {status} {prediction}")
    print("PREDICT", status, prediction)


if __name__ == "__main__":
    main()
```

</details>
