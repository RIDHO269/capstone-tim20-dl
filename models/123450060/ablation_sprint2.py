"""Skrip diagnostik & ablation Sprint 2 — NIM 123450060 (Jalur CNN).

Menjalankan 4 eksperimen ablation pada dataset tim terbaru (data/imu_ponsel_windows.npz
dan pembanding arsip ESP32 data/imu.csv):
1. Bukti modalitas (I0 arsip ESP32 + kamera 1 fps vs I1 imu_ponsel_windows.npz).
2. Uji geser label (G0 vs G1: geser +1/+2/+3 kondisi) dengan Non-DL LogisticRegression (seed=2026).
3. Split acak per contoh (S0) vs per partisipan / LOPO (S1) pada CNN & LogisticRegression (seed=1).
4. Variasi arsitektur/regularisasi CNN (M1..M4) pada protokol resmi tim (data/imu_ponsel_windows.npz, seed=1).

Jalankan:
    python models/123450060/ablation_sprint2.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch  # impor torch lebih dulu sebelum numpy/sklearn untuk menghindari konflik DLL Windows
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.common.evaluate import akurasi, macro_f1  # noqa: E402
from src.protokol import data as protokol_data  # noqa: E402
from run import HYPERPARAMS, latih_dan_prediksi  # noqa: E402


def _ekstrak_fitur_imu(X: np.ndarray) -> np.ndarray:
    """Fitur statistik sederhana (mean, std, min, max, rms) per kanal -> [N, 30]."""
    mu = X.mean(axis=1)
    sd = X.std(axis=1)
    mn = X.min(axis=1)
    mx = X.max(axis=1)
    rms = np.sqrt((X ** 2).mean(axis=1))
    return np.hstack([mu, sd, mn, mx, rms]).astype(np.float32)


def _muat_ponsel_mentah() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Muat X, y, partisipan mentah dari data/imu_ponsel_windows.npz."""
    npz = np.load(AKAR / "data" / "imu_ponsel_windows.npz")
    y_raw = npz["y"]
    if y_raw.dtype.kind in {"U", "S", "O"}:
        y = np.array([protokol_data.LABEL_GESTUR[str(g).strip().lower()] for g in y_raw], dtype=np.int64)
    else:
        y = y_raw.astype(np.int64)
    return npz["X"].astype(np.float32), y, npz["partisipan"]


def ablation_1_bukti_modalitas() -> None:
    print("\n=== ABLATION 1 (UTAMA): BUKTI MODALITAS (I0 ESP32 vs I1 IMU PONSEL) ===")
    data_dir = AKAR / "data"
    imu_ponsel_csv = sorted(data_dir.rglob("imu-P*.csv"))
    print(f"Berkas imu-P0x.csv terpisah: {len(imu_ponsel_csv)}")

    # I0: Arsip ESP32 (muat_esp32)
    Xtr0, _, Xva0, _, Xte0, _ = protokol_data.muat_esp32()
    with open(data_dir / "imu.csv", newline="", encoding="utf-8-sig") as f:
        kanal_unik = sorted({r["imu"] for r in csv.DictReader(f)})
    with open(data_dir / "kamera_index.csv", newline="", encoding="utf-8-sig") as f:
        cam_rows = list(csv.DictReader(f))
    t_cam = np.array([float(r["t_host"]) for r in cam_rows])
    cam_fps = 1.0 / np.median(np.diff(t_cam))
    print(f"I0 (ESP32 imu.csv) : kanal={kanal_unik}, lolos={len(Xtr0)+len(Xva0)+len(Xte0)}/240 (tr={len(Xtr0)}, va={len(Xva0)}, te={len(Xte0)})")
    print(f"I0 (Kamera)        : {len(cam_rows)} bingkai, laju_median={cam_fps:.2f} fps")

    # I1: imu_ponsel_windows.npz
    X1, y1, p1 = _muat_ponsel_mentah()
    print(f"I1 (imu_ponsel_windows.npz): shape={X1.shape}, kelas={len(np.unique(y1))}, partisipan={sorted(set(p1.tolist()))}")
    print(f"  std per kanal (ax..gz): {np.round(X1.std(axis=(0, 1)), 3).tolist()}")


def ablation_2_geser_label() -> None:
    print("\n=== ABLATION 2 (UTAMA): UJI GESER LABEL (G0 vs G1: +1/+2/+3) [Non-DL LogReg, seed=2026] ===")
    X, y, parts = _muat_ponsel_mentah()
    F = _ekstrak_fitur_imu(X)

    for shift in [0, 1, 2, 3]:
        if shift > 0:
            F_s, y_s, p_s = F[:-shift], y[shift:], parts[:-shift]
        else:
            F_s, y_s, p_s = F, y, parts
        m_tr = np.isin(p_s, ["P01", "P02", "P03", "P04"])
        m_va = p_s == "P05"
        sc = StandardScaler()
        Xtr = sc.fit_transform(F_s[m_tr])
        Xva = sc.transform(F_s[m_va])
        clf = LogisticRegression(max_iter=1000, random_state=2026)
        clf.fit(Xtr, y_s[m_tr])
        pred = clf.predict(Xva)
        print(f"  geser=+{shift}: n_tr={m_tr.sum()}, n_va={m_va.sum()}, val_acc={akurasi(y_s[m_va], pred):.4f}, val_macro_f1={macro_f1(y_s[m_va], pred):.4f}")


def ablation_3_split_acak_vs_lopo() -> None:
    print("\n=== ABLATION 3: SPLIT ACAK PER CONTOH (S0) VS LOPO (S1) [seed=1] ===")
    X, y, parts = _muat_ponsel_mentah()

    # S1: LOPO (P01-P04 train, P05 val)
    m_tr = np.isin(parts, ["P01", "P02", "P03", "P04"])
    m_va = parts == "P05"
    Xtr1, ytr1, Xva1, yva1 = X[m_tr], y[m_tr], X[m_va], y[m_va]
    mu1, sd1 = Xtr1.mean((0, 1), keepdims=True), Xtr1.std((0, 1), keepdims=True) + 1e-6
    pred_cnn_s1, _ = latih_dan_prediksi(1, False, HYPERPARAMS, ((Xtr1 - mu1) / sd1, ytr1, (Xva1 - mu1) / sd1, yva1, None, None))
    sc1 = StandardScaler()
    clf1 = LogisticRegression(max_iter=1000, random_state=2026).fit(sc1.fit_transform(_ekstrak_fitur_imu(Xtr1)), ytr1)
    pred_lr_s1 = clf1.predict(sc1.transform(_ekstrak_fitur_imu(Xva1)))
    print(f"  S1 (LOPO P05)    : CNN acc={akurasi(yva1, pred_cnn_s1):.4f}, f1={macro_f1(yva1, pred_cnn_s1):.4f} | LogReg acc={akurasi(yva1, pred_lr_s1):.4f}, f1={macro_f1(yva1, pred_lr_s1):.4f}")

    # S0: Acak per contoh (80/20 stratified, mencampur P01-P06)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=2026)
    tr_idx, va_idx = next(sss.split(X, y))
    Xtr0, ytr0, Xva0, yva0 = X[tr_idx], y[tr_idx], X[va_idx], y[va_idx]
    mu0, sd0 = Xtr0.mean((0, 1), keepdims=True), Xtr0.std((0, 1), keepdims=True) + 1e-6
    pred_cnn_s0, _ = latih_dan_prediksi(1, False, HYPERPARAMS, ((Xtr0 - mu0) / sd0, ytr0, (Xva0 - mu0) / sd0, yva0, None, None))
    sc0 = StandardScaler()
    clf0 = LogisticRegression(max_iter=1000, random_state=2026).fit(sc0.fit_transform(_ekstrak_fitur_imu(Xtr0)), ytr0)
    pred_lr_s0 = clf0.predict(sc0.transform(_ekstrak_fitur_imu(Xva0)))
    print(f"  S0 (Acak contoh) : CNN acc={akurasi(yva0, pred_cnn_s0):.4f}, f1={macro_f1(yva0, pred_cnn_s0):.4f} | LogReg acc={akurasi(yva0, pred_lr_s0):.4f}, f1={macro_f1(yva0, pred_lr_s0):.4f}")


def ablation_4_varian_cnn() -> None:
    print("\n=== ABLATION 4: VARIASI KOMPONEN CNN PADA PROTOKOL TIM (imu_ponsel_windows.npz) [seed=1] ===")
    dataset = protokol_data.muat()
    _, _, _, yva, _, _ = dataset
    varian = [
        ("M1 (Akhir: ResCNN + LS0.1 + Drop0.4 + Aug)", dict(HYPERPARAMS)),
        ("M2 (Tanpa Augmentasi)", {**HYPERPARAMS, "jitter_std": 0.0, "shift_max": 0}),
        ("M3 (Tanpa Dropout & Label Smoothing)", {**HYPERPARAMS, "dropout": 0.0, "label_smoothing": 0.0}),
        ("M4 (Kapasitas kecil [32,64,128], k=5)", {**HYPERPARAMS, "channels": [32, 64, 128], "kernel_size": 5}),
    ]
    for nama, hp in varian:
        pred, _ = latih_dan_prediksi(1, False, hp, dataset)
        print(f"  {nama}: val_acc={akurasi(yva, pred):.4f}, val_macro_f1={macro_f1(yva, pred):.4f}")


if __name__ == "__main__":
    ablation_1_bukti_modalitas()
    ablation_2_geser_label()
    ablation_3_split_acak_vs_lopo()
    ablation_4_varian_cnn()
