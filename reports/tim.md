# Laporan Tim 20 (Neuron) — Sprint 2

**Status tim: L3** — Data arsip Sprint 1 tidak menjawab pertanyaan kasus karena berkas IMU ponsel (`imu-P0x.csv`) tidak tersedia pada sesi 24 November 2026; seluruh angka dari `results/*/metrics.json` dan `reports/hasil_komparasi.md` (`python run_all.py --seeds 1 2 3`) disajikan secara jujur beserta batas berlakunya.

---

## Ringkasan

- **Kasus:** Klasifikasi 8 gestur dinamis pergelangan tangan dari sensor IMU ponsel (~100 Hz, 6 kanal: `ax, ay, az, gx, gy, gz`) dengan kamera meja sebagai acuan.
- **Temuan utama Sprint 2:** Arsip sesi Sprint 1 (24 Nov 2026) tidak memuat `imu-P0x.csv` ponsel melainkan hanya ESP32 stasioner di meja dan kamera `1,01 fps` sehingga seluruh model setara tebakan acak; setelah berkas `data/imu_ponsel_windows.npz` (rekaman `phyphox` 8 Des 2026 yang dipangkas simetris tanpa penanda sinkronisasi independen) digunakan pada protokol LOPO, pembanding non-DL `baseline_rf` mencapai `val_macro_f1 = 0,1749` (`val_acc = 0,2000`) sedangkan model DL tertinggi adalah jalur **`rnn` (`123450022`)** dengan rerata 3 seed `val_acc = 0,1667 ± 0,0773` dan `val_macro_f1 = 0,1459 ± 0,0739` — seluruhnya masih belum stabil melampaui batas tebakan acak (`0,1250`).

---

## Protokol

- **Mengapa Sprint 1 gagal menjawab pertanyaan kasus:**
  1. **Modalitas utama hilang:** Berkas `imu-P0x.csv` dari ponsel peserta tidak ada dalam arsip sesi 24 Nov 2026. Berkas `data/imu.csv` yang tersedia hanya merekam satu kanal `imu='k'` (sensor ESP32 stasioner di meja, ~500 Hz, hanya `171/240` kondisi lolos filter kualitas).
  2. **Kamera fallback terlalu lambat:** Kamera meja hanya merekam pada laju median `1,01 fps` (`1.168` bingkai), sehingga tiap jendela gestur 3 detik hanya memiliki ~2–3 bingkai dan tidak mampu menangkap dinamika gerakan cepat.
  3. **Uji geser label datar:** Uji geser label (`+0..+3`) dengan model sederhana pada data Sprint 1 menghasilkan kurva datar di sekitar tebakan acak (`0,0435–0,1250`), membuktikan masalahnya bukan pergeseran indeks melainkan ketiadaan sinyal gestur.
- **Protokol evaluasi Sprint 2:**
  - **Dataset:** `data/imu_ponsel_windows.npz` (`240 × 200 × 6` @ `100 Hz`, 2 detik per jendela, `data_hash` di `metrics.json`: `b3866322255e51c44021e9ef74d84b2f`).
  - **Split beku (LOPO — *Leave-One-Participant-Out*):** `P01–P04` latih (`160`), `P05` validasi (`40`), `P06` uji (`40`). Normalisasi *z-score* dihitung dari data latih saja.
  - **Metrik utama:** `val_macro_f1` dan `val_acc` (rerata ± simpangan baku dari 3 seed: `1, 2, 3`).
  - **Aturan data uji:** `--final` (`P06`) **tidak dijalankan** di Sprint 2 sesuai arahan pembimbing karena keselarasan waktu dan generalisasi lintas partisipan belum memadai.

---

## Hasil

### 1. Fakta Diagnostik Sprint 1 vs Data Sprint 2 (`I0` vs `I1`, `S0` vs `S1`)

| Pemeriksaan | Fakta Terukur | Sumber |
|---|---|---|
| `I0` (Arsip 24 Nov — ESP32 meja) | `kanal=['k']`, `171/240` kondisi lolos (`118/23/30`); kamera `1,01 fps` (`1.168` bingkai) | `ablation_sprint2.py` (`123450060`), `CATATAN-SESI.md` |
| `I1` (IMU ponsel `phyphox` 8 Des) | `240/240` jendela `200×6` (`160/40/40`), `std_acc=[2.597, 1.952, 2.408]`, tanpa `imu-P0x.csv` 24 Nov & tanpa penanda sinkronisasi independen | `imu_ponsel_windows.npz`, `123450022`, `123450023` |
| Uji geser label (`G0` vs `G1`: `+0..+3`) | `LogReg` (`123450060`): `+0` `0,0918`, `+1` `0,0690`, **`+2` `0,1361`**, `+3` `0,1015` · `RF` (`123450095`): `+0` `0,0679`, `+1` `0,0817`, **`+2` `0,1880`**, `+3` `0,1468` | `models/123450060/catatan.md`, `models/123450095/catatan.md` |
| Split acak (`S0`) vs LOPO (`S1`) | CNN (`123450060`, seed 1): `S1=0,0284` vs `S0=0,1422` · LogReg: `S1=0,0918` vs `S0=0,2262` · TL (`123450095`, seed 1): `S1 acc=0,1250` vs `S0 acc=0,1500` | `models/123450060/catatan.md`, `models/123450095/catatan.md` |

### 2. Tabel Komparasi Lima Jalur + Pembanding Non-DL (`run_all.py --seeds 1 2 3`)

Angka ditarik langsung dari `reports/hasil_komparasi.md` (`n_val = 40`, `test_acc` tidak dievaluasi):

| NIM / Pembanding | Jalur / Model | Seed | `val_acc` (rerata ± sb) | `val_macro_f1` (rerata ± sb) | Rerata Durasi (s) |
|---|---|---|---|---|---|
| `baseline` | Baseline MLP dosen | `1` | `0.1500 ± 0.0000` | `0.1415 ± 0.0000` | `0.1` |
| `baseline_rf` | Non-DL (Random Forest + FFT) | `1` | **`0.2000 ± 0.0000`** | **`0.1749 ± 0.0000`** | `2.3` |
| `123450022` | `rnn` (`BiGRU h=32`) | `1, 2, 3` | **`0.1667 ± 0.0773`** *(maks `0.2750`)* | **`0.1459 ± 0.0739`** *(maks `0.2495`)* | `77.1` |
| `123450023` | `trf` (`Transformer Encoder`) | `1, 2, 3` | `0.1000 ± 0.0354` *(maks `0.1500`)* | `0.0893 ± 0.0424` *(maks `0.1484`)* | `50.4` |
| `123450057` | `ae` (`1D Conv Autoencoder`) | `1, 2, 3` | `0.1167 ± 0.0118` | `0.0722 ± 0.0200` | `2.3` |
| `123450095` | `tl` (`MobileNetV2 STFT`) | `1, 2, 3` | `0.1417 ± 0.0236` *(maks `0.1750`)* | `0.0882 ± 0.0041` *(maks `0.0931`)* | `45.2` |
| `123450060` | `cnn` (`1D ResCNN`) | `1, 2, 3` | `0.1167 ± 0.0118` | `0.0382 ± 0.0143` | `33.1` |

### 3. Ringkasan Ablation Tiap Jalur (Minimal 2 Varian per Jalur, `seed=1`)

| Jalur (NIM) | Ringkasan Ablation (Fakta Terukur) |
|---|---|
| `cnn` (`123450060`) | (1) `I0` ESP32 vs `I1` ponsel + `G0/G1` LogReg (`+2` puncak `0,1361`); (2) `S1` LOPO (`0,0284`) vs `S0` acak (`0,1422`); (3) Varian CNN: `M1` akhir (`0,1250 / 0,0284`), `M2` tanpa aug (`0,1250 / 0,0291`), `M3` tanpa dropout & LS (`0,1000 / 0,0244`), `M4` kapasitas kecil (`0,1250 / 0,0284`). |
| `tl` (`123450095`) | (1) Modalitas: `3ch Acc` (`0,1500 / 0,1183`), `6ch Acc+Gyro` (`0,1250 / 0,0896`), **`3ch Gyro` (`0,2250 / 0,1670`)**; (2) Pralatih vs acak: *pretrained* (`0,1250 / 0,0896`) vs `weights=None` (`0,0750 / 0,0635`) & *frozen all* (`0,1000 / 0,0476`); (3) Geser `G1 (+2)` RF `0,1842 / 0,1880`. |
| `rnn` (`123450022`) | (1) **`M1` BiGRU `h=32` (`0,2750 / 0,2495`)** mengungguli `M2` UniGRU (`0,1750 / 0,1475`), `M3` BiLSTM (`0,1250 / 0,0862`), `M4` Last-Pool (`0,1250 / 0,1078`), dan `M5` tanpa LS & jitter (`0,2500 / 0,2369`); (2) `G0` (`0,2000`) > `G1 +1/+2/+3` (`0,0750–0,1500`). |
| `trf` (`123450023`) | (1) Pooling: **Mean pooling (`0,1500 / 0,1484`)** vs Max pooling (`0,0250 / 0,0227`); (2) Dropout: `0,1` (`0,1500 / 0,1484`) vs `0,0` (`0,1500 / 0,1480`). |
| `ae` (`123450057`) | (1) Dropout encoder: `0,0` (`0,1000 / 0,0542`) vs **`0,2` (`0,1750 / 0,1439`)**; (2) Dimensi laten (tanpa dropout): `latent=8` (`0,1000 / 0,0542`) vs `latent=16` (`0,1000 / 0,0914`). |

---

## Analisis

- **Fakta eksperimen vs interpretasi:**
  - *Fakta:* Pada `imu_ponsel_windows.npz`, model non-DL berfitur agregat (`baseline_rf`, `0,1749`) dan `rnn` berkapasitas kecil (`BiGRU h=32`, `27.784` parameter, `0,1459 ± 0,0739`) memperoleh skor lebih tinggi daripada model berkapasitas besar seperti `cnn` (`969.928` parameter, `0,0382 ± 0,0143`) dan `tl` (`2.388.872` parameter, `0,0882 ± 0,0041`). Pada `S0` (split acak), skor `cnn` dan `LogReg` naik tajam dibanding `S1` (LOPO).
  - *Interpretasi:* Pada jumlah data latih terbatas (`160` jendela dari 4 partisipan), arsitektur dengan jumlah parameter jauh melampaui jumlah sampel (`cnn`, `tl`) lebih rentan kolaps atau menghafal artefak partisipan, sedangkan model ringan (`rnn` `h=32`) dan fitur domain frekuensi (`baseline_rf`) lebih tahan terhadap *overfitting*.
  - *Mengapa kamera 1 fps gagal untuk gestur dinamis:* Gestur dinamis berdurasi 3 detik (dengan 1 detik awal dibuang) hanya menyisakan ~2 bingkai pada laju `1,01 fps`, sehingga urutan lintasan gerak dan kecepatan rotasi hilang seluruhnya.
  - *Dugaan:* Puncak skor non-DL pada geseran `+2` kondisi (`0,1361` pada LogReg dan `0,1880` pada RF) mengindikasikan **dugaan kuat** adanya pergeseran (*offset*) batas waktu akibat pemangkasan simetris 720 detik pada `imu_ponsel_windows.npz` tanpa penanda ketukan sinkronisasi independen; hal ini turut menjelaskan tingginya varians antar-seed pada `rnn` (`0,2495` di seed 1 turun ke `0,0826` di seed 3).

---

## Rekomendasi

- **Artefak Purwarupa B-min (`#28`):** Jalur **`rnn` (`123450022`, BiGRU `h=32, lr=3e-4`, seed 1)** diekspor ke [`purwarupa/model_bmin.joblib`](../purwarupa/model_bmin.joblib) dan dijalankan melalui [`purwarupa/inferensi.py`](../purwarupa/inferensi.py).
  - **Alasan (akurasi + ukuran + latensi):** Memperoleh skor validasi DL tertinggi (`val_acc = 0,2750`, `val_macro_f1 = 0,2495` pada seed 1; rerata 3 seed `0,1667 ± 0,0773 / 0,1459 ± 0,0739`) dengan ukuran berkas **`103,04 KB`** dan latensi CPU **`4,05 ms/sampel`**.
- **Status kelayakan & syarat sebelum uji final (`--final`):** Model dan purwarupa B-min **belum layak** digunakan untuk mengendalikan aktuator Meja 5 Volt nyata. Syarat wajib sebelum uji final:
  1. Verifikasi sinkronisasi absolut antara rekaman `phyphox` dan penanda ketukan kamera/audio agar tidak terjadi pergeseran label (`+2` kondisi).
  2. Konsistensi performa LOPO lintas 3 seed di atas tebakan acak (`0,1250`) dan melampaui `baseline_rf` (`0,1749`) sebelum mengevaluasi set uji `P06` (`--final`).

---

## Pembagian Kerja

| Anggota | NIM | Jalur | Tugas Sampingan | Ablation Utama | Bagian Laporan yang Ditulis |
|---|---|---|---|---|---|
| Ridho Benedictus Togi Manik | `123450060` | `cnn` | Koordinator | `I0` vs `I1`, geser `G0/G1` (LogReg), `S0` vs `S1`, variasi ResCNN (`M1–M4`) | Ringkasan, Protokol, Hasil (`I0/I1` & tabel komparasi), Analisis, Laporan individu `123450060.md`, Koordinator `#30` |
| Fathya Intami Gusda | `123450095` | `tl` | Integrator | `I0` vs `I1`, geser `G0/G1` (RF), `S0` vs `S1`, Acc vs Gyro vs 6ch & pretrained (`T1–T5`) | Jalur `tl` (`models/123450095/catatan.md`), integrasi `run_all.py` & `README.md` |
| Vany Salsabila Putri | `123450022` | `rnn` | Reproduksi & Demo (`#28` B-min) | `I0` vs `I1`, geser `G0/G1`, `S0` vs `S1`, BiGRU vs UniGRU vs BiLSTM vs Last-Pool (`M1–M5`) | Jalur `rnn` (`models/123450022/catatan.md`), Rekomendasi B-min, `purwarupa/`, `reports/individu/123450022.md` |
| Dharu Cahyoaji Sasongko | `123450023` | `trf` | Penjaga Data & Evaluasi | Dropout (`0,1` vs `0,0`), Pooling (`Mean` vs `Max`) | Jalur `trf` (`models/123450023/catatan.md`), protokol `data.py` & `mutu.py`, `reports/individu/123450023.md` |
| Sarah Wasti | `123450057` | `ae` | Analisis Utama | Dropout encoder (`0,0` vs `0,2`), Dimensi laten (`8` vs `16`) | Jalur `ae` (`models/123450057/catatan.md`), `baseline_rf_sprint2.py`, `reports/individu/123450057.md` |

- **Komponen yang belum tersedia:** Baris `AI_LOG.md` untuk NIM `123450057` belum terisi pada saat laporan ini disusun; selain itu, `data_hash` di `data/MANIFEST.json` masih mengacu pada berkas arsip sesi awal (`b3866322255e51c44021e9ef74d84b2f`) sebelum `imu_ponsel_windows.npz` ditambahkan.
