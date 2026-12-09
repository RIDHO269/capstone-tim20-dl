# Catatan Analis: Non-DL Baseline Sprint 2

## 1. Metode

Baseline non-DL menggunakan Random Forest untuk klasifikasi gestur berdasarkan fitur hasil ekstraksi dari data IMU ponsel.

Enam kanal IMU yang digunakan adalah ax, ay, az, gx, gy, dan gz.

Ekstraksi fitur terdiri dari:
- RMS (Root Mean Square).
- Nilai puncak absolut.
- Kurtosis.
- Energi spektrum FFT pada empat pita frekuensi: 0–5 Hz, 5–15 Hz, 15–25 Hz, dan 25–50 Hz.

Model Random Forest menggunakan 300 estimator, class_weight="balanced", dan random_state sesuai seed eksperimen.

## 2. Ablation Fitur

Ablation dilakukan menggunakan seed 1 untuk membandingkan dua konfigurasi fitur.

| Varian | Fitur | Jumlah fitur | Val accuracy | Val macro-F1 |
|---|---|---:|---:|---:|
| Full | Statistik + FFT | 42 | 0.125000 | 0.099209 |
| Stats | Statistik saja | 18 | 0.100000 | 0.092668 |

Varian full memperoleh macro-F1 lebih tinggi dibandingkan varian statistik saja. Oleh karena itu, varian full dipilih sebagai konfigurasi akhir.

## 3. Evaluasi Tiga Seed

Konfigurasi full dievaluasi menggunakan tiga seed.

| Seed | Val accuracy | Val macro-F1 |
|---|---:|---:|
| 1 | 0.125000 | 0.099209 |
| 2 | 0.100000 | 0.100149 |
| 3 | 0.100000 | 0.089394 |
| **Rata-rata** | **0.108333** | **0.096251** |

Rata-rata macro-F1 dari tiga seed adalah 0.096251 dengan standar deviasi sampel 0.005957.

## 4. Protokol dan Reproduksibilitas

- Sumber data: data/imu_ponsel_windows.npz.
- Total kondisi: 240.
- Data train: 160.
- Data validasi: 40 (P05).
- Data test: 40 (P06).
- Split partisipan: P01–P04 untuk train, P05 untuk validasi, dan P06 untuk test.
- Normalisasi: train-only.
- Data hash: b3866322255e51c44021e9ef74d84b2f.
- Perangkat: CPU laptop.
- Evaluasi test tidak dilakukan.

File hasil eksperimen tersimpan pada:
- results/baseline/feature_full_seed_1/
- results/baseline/feature_full_seed_2/
- results/baseline/feature_full_seed_3/
- results/baseline/feature_stats_seed_1/

Setiap folder berisi prediksi validasi dan metrics.json.

## 5. Kesimpulan

Varian full dipilih sebagai konfigurasi akhir karena menghasilkan macro-F1 validasi lebih tinggi daripada varian statistik saja pada eksperimen ablation. Hasil tiga seed menunjukkan rata-rata macro-F1 sebesar 0.096251.

Baseline ini digunakan sebagai pembanding non-DL untuk melihat performa jalur deep learning pada data validasi dan protokol yang sama.
