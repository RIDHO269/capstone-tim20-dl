from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from src.protokol import data
from src.common import manifest

AKAR = manifest.AKAR


def ekstrak_fitur(X: np.ndarray, gunakan_fft: bool = True) -> np.ndarray:
    """Ekstraksi fitur statistik, dengan FFT opsional."""
    hasil = []

    for jendela in X:
        fitur = []

        for kanal in range(jendela.shape[1]):
            sinyal = jendela[:, kanal].astype(np.float64)

            rms = np.sqrt(np.mean(sinyal ** 2))
            puncak = np.max(np.abs(sinyal))
            kurtosis = (
                np.mean((sinyal - sinyal.mean()) ** 4)
                / (np.var(sinyal) ** 2 + 1e-12)
            )

            fitur.extend([rms, puncak, kurtosis])

            if gunakan_fft:
                spektrum = np.abs(np.fft.rfft(sinyal)) ** 2
                frekuensi = np.fft.rfftfreq(len(sinyal), d=0.01)
                batas_pita = [(0, 5), (5, 15), (15, 25), (25, 50)]

                energi_pita = [
                    spektrum[
                        (frekuensi >= bawah) & (frekuensi < atas)
                    ].sum()
                    for bawah, atas in batas_pita
                ]

                fitur.extend(energi_pita)

        hasil.append(fitur)

    return np.asarray(hasil, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--variant",
        choices=["full", "stats"],
        required=True,
    )
    args = parser.parse_args()

    mulai = time.time()

    X_train, y_train, X_val, _, _, _ = data.muat()

    gunakan_fft = args.variant == "full"

    fitur_train = ekstrak_fitur(X_train, gunakan_fft)
    fitur_val = ekstrak_fitur(X_val, gunakan_fft)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=args.seed,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(fitur_train, y_train)
    pred_val = model.predict(fitur_val)

    durasi = time.time() - mulai

    nama_varian = "feature_full" if gunakan_fft else "feature_stats"
    folder = (
        AKAR / "results" / "baseline"
        / f"{nama_varian}_seed_{args.seed}"
    )
    folder.mkdir(parents=True, exist_ok=True)

    path_prediksi = folder / "pred_val.npy"
    path_metrik = folder / "metrics.json"

    np.save(path_prediksi, pred_val)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.common.evaluate",
            "--nim", "baseline",
            "--model", "baseline_rf",
            "--seed", str(args.seed),
            "--pred-val", str(path_prediksi),
            "--durasi", f"{durasi:.2f}",
            "--perangkat", "cpu laptop",
            "--out", str(path_metrik),
        ],
        check=True,
        cwd=AKAR,
    )

    print(f"Varian       : {args.variant}")
    print(f"Jumlah fitur : {fitur_train.shape[1]}")
    print(f"Seed         : {args.seed}")
    print(f"Hasil        : {folder}")


if __name__ == "__main__":
    main()
