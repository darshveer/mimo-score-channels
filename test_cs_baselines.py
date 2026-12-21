import sys
import time
from pathlib import Path
import scipy.io
import scipy.linalg
import numpy as np
import torch

# Load the exact test channel from RIS_Channels.mat
PROJECT_ROOT = Path(r"c:\Users\Darsh Veer Singh\OneDrive - iiit-b\Sem 7\COM801 - Reading Elective\mimo-score-channels")
mat_path = PROJECT_ROOT / 'RIS_Channels.mat'
mat = scipy.io.loadmat(str(mat_path))

D = np.transpose(mat['D'], (2, 0, 1))
G = np.transpose(mat['G'], (2, 0, 1))
H = np.transpose(mat['H'], (2, 0, 1))
channels = (D + np.matmul(G, H)).astype(np.complex64)

np.random.seed(1234)
perm = np.random.permutation(len(channels))
train_std = np.std(channels[perm[:9000]])
eval_channel = channels[perm[9000:9001]] / train_std

# H_true shape: (64, 16)
H_true = np.conj(np.transpose(eval_channel[0], (1, 0))) # shape (64, 16)
denom = np.sum(np.abs(H_true)**2)

Nt, Nr, num_pilots = 64, 16, 38

# Pilot matrix P: (64, 38)
np.random.seed(4321)
P = (1/np.sqrt(2)) * (
    (2 * np.random.binomial(1, 0.5, size=(Nt, num_pilots)) - 1) +
    1j * (2 * np.random.binomial(1, 0.5, size=(Nt, num_pilots)) - 1)
).astype(np.complex64)

# P_h is (38, 64)
P_h = P.conj().T

# 2D Beamspace channel
H_beam = np.fft.fft2(H_true, norm='ortho')

# Unitary DFT matrices
F_Nt = scipy.linalg.dft(Nt) / np.sqrt(Nt)
F_Nr = scipy.linalg.dft(Nr) / np.sqrt(Nr)

# Effective sensing matrix in 2D beamspace: A = P^H @ F_Nt^H
# Since H = F_Nt^H @ H_beam @ F_Nr.conj(),
# Y = P_h @ H + N
# If Y_beam = Y @ F_Nr, then Y_beam = (P_h @ F_Nt^H) @ H_beam + N @ F_Nr
A_beam = P_h @ F_Nt.conj().T # (38, 64)

snr = 20.0
noise_var = 10 ** (-snr / 10.0) * Nt

# Generate noisy measurement
Y_clean = P_h @ H_true # (38, 16)
np.random.seed(int(snr * 10 + 1000))
meas_noise = np.sqrt(noise_var / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
Y = Y_clean + meas_noise

# 1. Least Squares (ML)
H_ml, *_ = np.linalg.lstsq(P_h, Y, rcond=None)
ml_nmse = 10 * np.log10(np.sum(np.abs(H_ml - H_true)**2) / denom)

# 2. Linear MMSE
A_mmse = P_h.conj().T @ P_h + noise_var * np.eye(Nt)
H_mmse = np.linalg.solve(A_mmse, P_h.conj().T @ Y)
mmse_nmse = 10 * np.log10(np.sum(np.abs(H_mmse - H_true)**2) / denom)

print(f"=== Baseline Results @ SNR={snr} dB ===")
print(f"Least Squares (ML) NMSE: {ml_nmse:.2f} dB")
print(f"Linear MMSE        NMSE: {mmse_nmse:.2f} dB")

# 3. OMP in 2D Beamspace
def run_omp_beamspace(A, Y, F_Nr, max_iter=10):
    # Y_beam = Y @ F_Nr: shape (38, 16)
    # For each column k: Y_beam[:, k] = A @ H_beam[:, k]
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    H_b_est = np.zeros((N, L), dtype=np.complex64)
    
    for k in range(L):
        y_k = Y_b[:, k]
        res = y_k.copy()
        supp = []
        for it in range(max_iter):
            proj = np.abs(A.conj().T @ res)
            best_idx = np.argmax(proj)
            if best_idx in supp:
                break
            supp.append(best_idx)
            A_sub = A[:, supp]
            # Least squares on support
            h_sub, *_ = np.linalg.lstsq(A_sub, y_k, rcond=None)
            res = y_k - A_sub @ h_sub
            if np.linalg.norm(res)**2 < 1e-6:
                break
        H_b_est[supp, k] = h_sub
        
    H_est = np.fft.ifft2(H_b_est, norm='ortho')
    return H_est

for K in [2, 4, 6, 8, 10, 14, 18, 22]:
    H_omp = run_omp_beamspace(A_beam, Y, F_Nr, max_iter=K)
    omp_nmse = 10 * np.log10(np.sum(np.abs(H_omp - H_true)**2) / denom)
    print(f"OMP (K={K:2d}) NMSE: {omp_nmse:.2f} dB")

# 4. Simultaneous OMP (SOMP)
def run_somp_beamspace(A, Y, F_Nr, max_iter=10):
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    H_b_est = np.zeros((N, L), dtype=np.complex64)
    res = Y_b.copy()
    supp = []
    
    for it in range(max_iter):
        # Joint correlation across all columns
        proj = np.sum(np.abs(A.conj().T @ res)**2, axis=1)
        best_idx = np.argmax(proj)
        if best_idx in supp:
            break
        supp.append(best_idx)
        A_sub = A[:, supp]
        H_sub, *_ = np.linalg.lstsq(A_sub, Y_b, rcond=None)
        res = Y_b - A_sub @ H_sub
        if np.linalg.norm(res)**2 < 1e-6:
            break
    H_b_est[supp, :] = H_sub
    H_est = np.fft.ifft2(H_b_est, norm='ortho')
    return H_est

for K in [2, 4, 6, 8, 10, 14, 18, 22]:
    H_somp = run_somp_beamspace(A_beam, Y, F_Nr, max_iter=K)
    somp_nmse = 10 * np.log10(np.sum(np.abs(H_somp - H_true)**2) / denom)
    print(f"SOMP (K={K:2d}) NMSE: {somp_nmse:.2f} dB")
