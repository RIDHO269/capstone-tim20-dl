
"""Autoencoder anggota 123450057."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data

NIM = Path(__file__).resolve().parent.name


class Autoencoder(nn.Module):
    def __init__(self, jumlah_fitur, latent_dim=8, dropout=0.0):
        super().__init__()

        lapisan_encoder = [
            nn.Linear(jumlah_fitur, 32),
            nn.ReLU(),
        ]

        if dropout > 0:
            lapisan_encoder.append(nn.Dropout(dropout))

        lapisan_encoder.extend([
            nn.Linear(32, latent_dim),
            nn.ReLU(),
        ])

        self.encoder = nn.Sequential(*lapisan_encoder)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, jumlah_fitur),
        )

    def forward(self, x):
        fitur = self.encoder(x)
        return self.decoder(fitur)


class Penaksir(nn.Module):
    def __init__(self, latent_dim, jumlah_kelas):
        super().__init__()
        self.layer = nn.Linear(latent_dim, jumlah_kelas)

    def forward(self, x):
        return self.layer(x)


KONFIGURASI = {
    "baseline": {
        "latent_dim": 8,
        "dropout": 0.0,
    },
    "dropout": {
        "latent_dim": 8,
        "dropout": 0.2,
    },
    "latent16": {
        "latent_dim": 16,
        "dropout": 0.0,
    },
}


def latih_dan_prediksi(seed, variant):
    torch.manual_seed(seed)
    np.random.seed(seed)

    config = KONFIGURASI[variant]
    latent_dim = config["latent_dim"]
    dropout = config["dropout"]

    Xtr, ytr, Xva, _, _, _ = data.muat()

    Xtr = np.asarray(Xtr, dtype=np.float32).reshape(len(Xtr), -1)
    Xva = np.asarray(Xva, dtype=np.float32).reshape(len(Xva), -1)
    ytr = np.asarray(ytr, dtype=np.int64).ravel()

    X_train = torch.tensor(Xtr)
    X_validasi = torch.tensor(Xva)
    y_train = torch.tensor(ytr)

    jumlah_kelas = len(np.unique(ytr))

    model_ae = Autoencoder(
        jumlah_fitur=Xtr.shape[1],
        latent_dim=latent_dim,
        dropout=dropout,
    )

    optimizer_ae = torch.optim.Adam(
        model_ae.parameters(),
        lr=0.001,
    )

    loss_rekonstruksi = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(X_train),
        batch_size=32,
        shuffle=True,
    )

    print(f"\nEksperimen: {variant}")
    print(f"Seed: {seed}")
    print(f"Latent dimension: {latent_dim}")
    print(f"Dropout: {dropout}")

    model_ae.train()

    for epoch in range(30):
        total_loss = 0.0

        for (batch,) in loader:
            optimizer_ae.zero_grad()

            hasil = model_ae(batch)
            loss = loss_rekonstruksi(hasil, batch)

            loss.backward()
            optimizer_ae.step()

            total_loss += loss.item()

        rata_loss = total_loss / len(loader)

        print(
            f"AE Epoch {epoch + 1}/30 "
            f"- Loss: {rata_loss:.6f}"
        )

    # Ekstraksi fitur laten
    model_ae.eval()

    with torch.no_grad():
        fitur_train = model_ae.encoder(X_train)
        fitur_val = model_ae.encoder(X_validasi)

    # Klasifikasi menggunakan fitur laten
    model_penaksir = Penaksir(latent_dim, jumlah_kelas)

    optimizer_penaksir = torch.optim.Adam(
        model_penaksir.parameters(),
        lr=0.001,
    )

    loss_klasifikasi = nn.CrossEntropyLoss()

    model_penaksir.train()

    for epoch in range(50):
        optimizer_penaksir.zero_grad()

        prediksi = model_penaksir(fitur_train)
        loss = loss_klasifikasi(prediksi, y_train)

        loss.backward()
        optimizer_penaksir.step()

    model_penaksir.eval()

    with torch.no_grad():
        pred_val = (
            model_penaksir(fitur_val)
            .argmax(dim=1)
            .numpy()
        )

    return model_ae, model_penaksir, pred_val


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--variant",
        choices=KONFIGURASI.keys(),
        required=True,
    )

    parser.add_argument(
        "--perangkat",
        default="cpu laptop",
    )

    args = parser.parse_args()

    waktu_mulai = time.time()

    model_ae, model_penaksir, pred_val = latih_dan_prediksi(
        args.seed,
        args.variant,
    )

    durasi = time.time() - waktu_mulai

    nama_eksperimen = f"ae_{args.variant}_seed_{args.seed}"

    out = AKAR / "results" / NIM / nama_eksperimen
    out.mkdir(parents=True, exist_ok=True)

    file_prediksi = out / "pred_val.npy"
    file_model = out / "model_ae.pt"
    file_metrics = out / "metrics.json"

    np.save(file_prediksi, pred_val)

    torch.save(
        {
            "autoencoder": model_ae.state_dict(),
            "penaksir": model_penaksir.state_dict(),
            "variant": args.variant,
            "seed": args.seed,
            "latent_dim": KONFIGURASI[args.variant]["latent_dim"],
            "dropout": KONFIGURASI[args.variant]["dropout"],
        },
        file_model,
    )

    perintah = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim", NIM,
        "--model", "ae",
        "--seed", str(args.seed),
        "--pred-val", str(file_prediksi),
        "--durasi", f"{durasi:.2f}",
        "--perangkat", args.perangkat,
        "--out", str(file_metrics),
    ]

    subprocess.run(
        perintah,
        check=True,
        cwd=AKAR,
    )

    print(f"\nHasil tersimpan di: {out.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
