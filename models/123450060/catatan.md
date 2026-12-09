# Catatan model 123450060 — Jalur CNN (1D-ResConvNet)

## Alasan optimizer

Dipilih **Adam** dengan `lr=3e-4` dan `weight_decay=1e-4`.

- Adam lebih cepat konvergen dibandingkan SGD biasa pada dataset kecil (`n_train=160`)
  karena estimasi momen adaptif mengurangi sensitivitas terhadap skala gradien.
- Eksperimen awal Sprint 1 dengan `lr=1e-3` menunjukkan konvergensi kurang stabil;
  `lr=3e-4` dipadukan dengan `CosineAnnealingLR` memberikan penurunan loss yang lebih halus.
- Alternatif AdamW tidak dipilih karena regularisasi L2 melalui `weight_decay=1e-4` pada Adam
  sudah memadai pada skala parameter model ini (`969.928` parameter).

## Regularisasi

1. **Dropout (`p=0.4`)** di dalam `ResConvBlock` dan pada head linear.
2. **L2 / `weight_decay=1e-4`** melalui optimizer Adam.
3. **BatchNorm1d** setelah setiap `Conv1d` pada blok residual.
4. **Label Smoothing (`0.1`)** pada `CrossEntropyLoss` (penyempurnaan Sprint 2) untuk mencegah
   prediksi terlalu percaya diri pada data latih kecil dan berderau.
5. **Early stopping (`patience=25`)** berdasarkan `val_loss` terendah (menggantikan *checkpoint* berbasis `val_f1` yang mudah berfluktuasi pada `n_val=40`).
6. **CosineAnnealingLR (`T_max=150, eta_min=1e-6`)** dan **Gradient clipping (`max_norm=1.0`)**.
7. **Augmentasi data** (hanya saat latih): Gaussian jitter (`std=0.05`) + random time-shift (`±10` sampel).

## Penyempurnaan Sprint 2 dari temuan Sprint 1

1. Mengubah `ConvBlock` polos menjadi **`ResConvBlock`** (dua lapisan `Conv1d` + *skip connection* `1×1`) agar aliran gradien lebih stabil.
2. Menambahkan **`label_smoothing=0.1`** dan mengganti kriteria *checkpoint* terbaik ke **`val_loss` terendah**.
3. Memperbarui skrip [`ablation_sprint2.py`](ablation_sprint2.py) agar menguji dataset tim terbaru (`data/imu_ponsel_windows.npz`) beserta pembanding arsip ESP32 (`muat_esp32()`).

## Ablation Sprint 2 (≥ 2)

Semua eksperimen di bawah dijalankan secara reproduksibel lewat `python models/123450060/ablation_sprint2.py`.

### 1. Bukti modalitas: arsip ESP32 (`I0`) vs IMU ponsel `phyphox` (`I1`) [Utama]

| Varian | Berkas | Kanal | Laju median | Cakupan kondisi & statistik |
|---|---|---|---|---|
| `I0` (Arsip 24 Nov — IMU meja) | `data/imu.csv` (`muat_esp32()`) | `['k']` (ESP32 stasioner) | 500,0 Hz | `171/240` lolos filter (`118/23/30`) |
| `I0` (Arsip 24 Nov — Kamera fallback) | `data/kamera/*.jpg` | RGB `640×480` | 1,01 fps (`1.168` bingkai) | ~2–3 bingkai per kondisi 3 detik |
| `I1` (IMU ponsel `phyphox` 8 Des) | `data/imu_ponsel_windows.npz` (`muat()`) | 6 kanal SI (`ax..gz`) | 100,0 Hz | `240/240` jendela `200×6` (`160/40/40`), `std=[2.597, 1.952, 2.408, 0.691, 0.490, 0.514]` |

**Kesimpulan:** `I1` (`imu_ponsel_windows.npz`) benar-benar memuat sinyal gerak 6 kanal dibanding ESP32 stasioner `I0`, namun berkas `imu-P0x.csv` tidak ada di arsip Sprint 1 (24 Nov) dan `I1` dibentuk dari rekaman 8 Des tanpa penanda sinkronisasi perangkat keras independen.

### 2. Uji geser label: kondisi `k` vs geser `+1/+2/+3` (`G0` vs `G1`) [Non-DL LogReg, seed=2026]

| Geser | `n_train` | `n_val` | `val_acc` | `val_macro_f1` |
|---|---|---|---|---|
| `G0` (+0) | 160 | 40 | 0.1250 | 0.0918 |
| `G1` (+1) | 159 | 40 | 0.1000 | 0.0690 |
| `G1` (+2) | 158 | 40 | **0.1500** | **0.1361** |
| `G1` (+3) | 157 | 40 | 0.1250 | 0.1015 |

**Kesimpulan:** Skor validasi `LogisticRegression` sedikit memuncak pada geseran `+2` kondisi (`val_macro_f1=0.1361` vs `0.0918` pada `+0`), menandakan adanya ketidakpastian *alignment* waktu pada pemangkasan simetris `imu_ponsel_windows.npz`.

### 3. Split acak per contoh (`S0`) vs per partisipan / LOPO (`S1`) [seed=1]

| Varian Split | Model | `val_acc` | `val_macro_f1` |
|---|---|---|---|
| `S1` — LOPO (`P01–P04` latih, `P05` val) | CNN (`IMUConvNet`) | 0.1250 | 0.0284 |
| `S0` — Acak stratifikasi 80/20 per contoh | CNN (`IMUConvNet`) | **0.1875** | **0.1422** |
| `S1` — LOPO (`P01–P04` latih, `P05` val) | Non-DL (`LogisticRegression`) | 0.1250 | 0.0918 |
| `S0` — Acak stratifikasi 80/20 per contoh | Non-DL (`LogisticRegression`) | **0.2083** | **0.2262** |

**Kesimpulan:** Split acak (`S0`) menaikkan skor secara semu pada kedua model (`0.0284 → 0.1422` untuk CNN dan `0.0918 → 0.2262` untuk LogReg) karena kebocoran identitas partisipan, sedangkan protokol LOPO (`S1`) membuktikan generalisasi lintas partisipan masih setara tebakan acak.

### 4. Variasi komponen CNN pada protokol tim (`imu_ponsel_windows.npz`, `seed=1`)

| ID | Varian | `val_acc` | `val_macro_f1` | Parameter (`fp32` KB) | Latensi CPU (ms/sampel) |
|---|---|---|---|---|---|
| `M1` | **Konfigurasi akhir** (`ResCNN + LS 0.1 + Drop 0.4 + Aug`) | 0.1250 | 0.0284 | 969.928 (3788,8 KB) | 0.539 |
| `M2` | Tanpa Augmentasi (`jitter=0, shift=0`) | 0.1250 | **0.0291** | 969.928 (3788,8 KB) | 0.540 |
| `M3` | Tanpa Dropout & Label Smoothing | 0.1000 | 0.0244 | 969.928 (3788,8 KB) | 2.293 |
| `M4` | Kapasitas kecil (`[32,64,128], k=5`) | 0.1250 | 0.0284 | 189.224 (739,2 KB) | 0.412 |

**Kesimpulan:** Menghilangkan Dropout & Label Smoothing (`M3`) menurunkan performa (`val_acc=0.1000`), namun seluruh varian (`M1–M4`) tetap berada di sekitar tebakan acak (`0.1250`) pada protokol LOPO sehingga arsitektur konvolusional berkapasitas besar (`969.928` parameter) cenderung kolaps ke kelas mayoritas.

## Hasil 3 seed konfigurasi akhir (`run_all.py --seeds 1 2 3`)

Dievaluasi pada `data/imu_ponsel_windows.npz` (`n_train=160`, `n_val=40`, tanpa `--final`, `data_hash=b3866322255e51c44021e9ef74d84b2f`):

| Konfigurasi | seed | `val_acc` | `val_macro_f1` | durasi (s) |
|---|---|---|---|---|
| CNN akhir (`ResCNN`) | 1 | 0.1250 | 0.0284 | 27 |
| CNN akhir (`ResCNN`) | 2 | 0.1000 | 0.0584 | 33 |
| CNN akhir (`ResCNN`) | 3 | 0.1250 | 0.0278 | 39 |
| **Rerata ± Simpangan Baku** | **1–3** | **0.1167 ± 0.0118** | **0.0382 ± 0.0143** | **33.1** |

- **Batas berlaku & diagnostik:** Performa CNN 1D masih setara tebakan acak 8 kelas (`0.1250`) dan berada di bawah pembanding non-DL `baseline_rf` (`0.2000` acc / `0.1749` macro-F1). Faktor penyebabnya adalah ketidakpastian *alignment* waktu pada pemangkasan simetris `imu_ponsel_windows.npz` serta ukuran CNN (`969.928` parameter) yang terlalu besar untuk `160` jendela latih LOPO.
