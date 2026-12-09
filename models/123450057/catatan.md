# Catatan Model Autoencoder - 123450057

## 1. Alasan Optimizer

Optimizer yang digunakan adalah Adam dengan learning rate 0,001.

Adam dipilih karena mengadaptasi learning rate setiap parameter berdasarkan estimasi momentum dan kuadrat gradien. Optimizer ini sesuai untuk proses pelatihan jaringan neural dengan jumlah data yang relatif terbatas.

Pada eksperimen ini, Adam digunakan untuk melatih Autoencoder dan classifier secara terpisah.

Loss function:
- Autoencoder: Mean Squared Error (MSE).
- Classifier: Cross Entropy Loss.

## 2. Regularisasi

Regularisasi yang diuji adalah Dropout dengan probabilitas 0,2 pada bagian encoder.

Dropout menonaktifkan sebagian neuron secara acak selama training sehingga model tidak terlalu bergantung pada neuron tertentu. Tujuannya adalah mengurangi risiko overfitting.

Pada konfigurasi baseline, dropout tidak digunakan.

## 3. Pencarian Hyperparameter

Pencarian hyperparameter dilakukan dengan membandingkan tiga konfigurasi menggunakan seed 1.

Pengaturan yang dipertahankan:
- Optimizer: Adam.
- Learning rate: 0,001.
- Batch size: 32.
- Epoch Autoencoder: 30.
- Epoch classifier: 50.
- Hidden dimension: 32.

| Konfigurasi | Latent Dimension | Dropout | Val Accuracy | Val Macro-F1 |
|---|---:|---:|---:|---:|
| Baseline | 8 | 0,0 | 0,100 | 0,054180 |
| Dropout | 8 | 0,2 | 0,175 | 0,143873 |
| Latent 16 | 16 | 0,0 | 0,100 | 0,091441 |

Berdasarkan validation macro-F1, konfigurasi dropout 0,2 memperoleh hasil terbaik dan dipilih sebagai kandidat konfigurasi akhir.

## 4. Ablation

Dua ablation dilakukan untuk menguji pengaruh regularisasi dan ukuran representasi laten.

### Ablation 1: Dropout

Konfigurasi latent dimension 8 dibandingkan antara tanpa dropout dan dropout 0,2.

Hasil menunjukkan bahwa dropout 0,2 meningkatkan validation macro-F1 dari 0,054180 menjadi 0,143873 pada seed 1.

### Ablation 2: Latent Dimension

Ukuran latent dimension dibandingkan antara 8 dan 16 tanpa dropout.

Hasil menunjukkan bahwa latent dimension 16 memperoleh validation macro-F1 sebesar 0,091441, lebih tinggi daripada baseline sebesar 0,054180, tetapi masih lebih rendah daripada konfigurasi dropout.

## 5. Hasil 3 Seed Konfigurasi Akhir

Konfigurasi yang dipilih:
- Latent dimension: 8.
- Dropout: 0,2.
- Optimizer: Adam.
- Learning rate: 0,001.
- Epoch Autoencoder: 30.
- Epoch classifier: 50.

| Seed | Val Accuracy | Val Macro-F1 |
|---:|---:|---:|
| 1 | 0,175 | 0,143873 |
| 2 | 0,125 | 0,100000 |
| 3 | 0,125 | 0,082702 |
| **Rata-rata** | **0,1417** | **0,108858** |
| **Standar deviasi** | **0,0289** | **0,031533** |

Standar deviasi dihitung menggunakan standar deviasi sampel (ddof=1).

Hasil menunjukkan adanya variasi performa antar-seed. Konfigurasi dropout memberikan hasil validasi terbaik dibandingkan dua konfigurasi pembanding, tetapi performanya masih perlu dievaluasi lebih lanjut.

## 6. Protokol dan Batasan Eksperimen

Seluruh eksperimen menggunakan:
- Dataset: `data/imu_ponsel_windows.npz`.
- Jumlah window: 240.
- Train: 160 window (P01-P04).
- Validasi: 40 window (P05).
- Test: 40 window (P06).
- Normalisasi: statistik data train saja.
- Data hash: `b3866322255e51c44021e9ef74d84b2f`.

Data test tidak digunakan dalam pemilihan hyperparameter maupun ablation. Seluruh hasil yang dilaporkan merupakan hasil validasi.
