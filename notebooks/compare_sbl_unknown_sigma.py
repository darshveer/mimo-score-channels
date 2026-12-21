import sys
import numpy as np
import scipy.io
import scipy.linalg
from pathlib import Path

PROJECT_ROOT = Path(r"c:\Users\Darsh Veer Singh\OneDrive - iiit-b\Sem 7\COM801 - Reading Elective\mimo-score-channels")
mat = scipy.io.loadmat(str(PROJECT_ROOT / 'RIS_Channels.mat'))
D = np.transpose(mat['D'], (2, 0, 1))
G = np.transpose(mat['G'], (2, 0, 1))
H = np.transpose(mat['H'], (2, 0, 1))
channels = (D + np.matmul(G, H)).astype(np.complex64)

np.random.seed(1234)
perm = np.random.permutation(len(channels))
train_std = np.std(channels[perm[:9000]])
eval_channel = channels[perm[9000:9001]] / train_std
H_true = np.conj(np.transpose(eval_channel[0], (1, 0))) # shape (64, 16)
denom = np.sum(np.abs(H_true)**2)

Nt, Nr, num_pilots = 64, 16, 38
np.random.seed(4321)
P = (1/np.sqrt(2)) * (
    (2 * np.random.binomial(1, 0.5, size=(Nt, num_pilots)) - 1) +
    1j * (2 * np.random.binomial(1, 0.5, size=(Nt, num_pilots)) - 1)
).astype(np.complex64)
P_h = P.conj().T

F_Nt = scipy.linalg.dft(Nt) / np.sqrt(Nt)
F_Nr = scipy.linalg.dft(Nr) / np.sqrt(Nr)
A_beam = P_h @ F_Nt.conj().T # (38, 64)

# 1. SBL with known noise variance (current baseline)
def run_msbl_known_sigma(A, Y, F_Nr, noise_var, max_iter=150, tol=1e-5):
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    gamma = np.ones(N, dtype=np.float64)
    sigma2 = float(noise_var)
    
    for it in range(max_iter):
        gamma_old = gamma.copy()
        AG = A * gamma[None, :]
        Phi_y = AG @ A.conj().T + sigma2 * np.eye(M)
        try:
            Phi_inv = np.linalg.pinv(Phi_y)
        except Exception:
            break
        mu = (A.conj().T @ Phi_inv @ Y_b) * gamma[:, None]
        AH_Phi_A = np.sum(A.conj() * (Phi_inv @ A), axis=0).real
        diag_Sigma = np.maximum(gamma - (gamma**2) * AH_Phi_A, 0.0)
        
        gamma = np.mean(np.abs(mu)**2, axis=1) + diag_Sigma
        gamma = np.maximum(gamma, 1e-12)
        if np.max(np.abs(gamma - gamma_old)) / (np.max(gamma_old) + 1e-12) < tol:
            break
            
    return np.fft.ifft2(mu, norm='ortho'), it

# 2. SBL with unknown noise variance (EM update of sigma^2)
def run_msbl_unknown_sigma(A, Y, F_Nr, max_iter=150, tol=1e-5):
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    gamma = np.ones(N, dtype=np.float64)
    sigma2 = float(np.var(Y_b) * 0.1)
    
    for it in range(max_iter):
        gamma_old = gamma.copy()
        AG = A * gamma[None, :]
        Phi_y = AG @ A.conj().T + sigma2 * np.eye(M)
        try:
            Phi_inv = np.linalg.pinv(Phi_y)
        except Exception:
            break
        mu = (A.conj().T @ Phi_inv @ Y_b) * gamma[:, None]
        AH_Phi_A = np.sum(A.conj() * (Phi_inv @ A), axis=0).real
        diag_Sigma = np.maximum(gamma - (gamma**2) * AH_Phi_A, 0.0)
        
        # EM update for gamma
        gamma = np.mean(np.abs(mu)**2, axis=1) + diag_Sigma
        gamma = np.maximum(gamma, 1e-12)
        
        # Standard EM update for sigma^2:
        res = Y_b - A @ mu
        tr_term = np.maximum(M - sigma2 * np.trace(Phi_inv).real, 0.0)
        sigma2 = (np.sum(np.abs(res)**2) + L * sigma2 * tr_term) / (M * L)
        sigma2 = np.maximum(sigma2, 1e-8)
        
        if np.max(np.abs(gamma - gamma_old)) / (np.max(gamma_old) + 1e-12) < tol:
            break
            
    return np.fft.ifft2(mu, norm='ortho'), it, sigma2

# 3. Fixed point / MacKay update for sigma^2 (often more robust than EM)
def run_msbl_mackay_sigma(A, Y, F_Nr, max_iter=150, tol=1e-5):
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    gamma = np.ones(N, dtype=np.float64)
    sigma2 = float(np.var(Y_b) * 0.1)
    
    for it in range(max_iter):
        gamma_old = gamma.copy()
        AG = A * gamma[None, :]
        Phi_y = AG @ A.conj().T + sigma2 * np.eye(M)
        try:
            Phi_inv = np.linalg.pinv(Phi_y)
        except Exception:
            break
        mu = (A.conj().T @ Phi_inv @ Y_b) * gamma[:, None]
        AH_Phi_A = np.sum(A.conj() * (Phi_inv @ A), axis=0).real
        diag_Sigma = np.maximum(gamma - (gamma**2) * AH_Phi_A, 0.0)
        
        gamma = np.mean(np.abs(mu)**2, axis=1) + diag_Sigma
        gamma = np.maximum(gamma, 1e-12)
        
        # MacKay update: sigma2 = ||Y - A mu||_F^2 / (L * (M - sum(1 - gamma_i^{-1} Sigma_ii)))
        # Here sum(1 - gamma_i^{-1} Sigma_ii) = M - sigma2 * Tr(Phi_inv)
        # So denominator = L * sigma2 * Tr(Phi_inv) -> sigma2 = ||Y - A mu||_F^2 / (L * Tr(Phi_inv * (sigma2_old * ...)))
        # Standard MacKay fixed point:
        gamma_sum = np.sum(AH_Phi_A * gamma) # = M - sigma2 * Tr(Phi_inv)
        dof = max(M - gamma_sum, 1e-4)
        res = Y_b - A @ mu
        sigma2 = np.sum(np.abs(res)**2) / (L * dof)
        sigma2 = np.clip(sigma2, 1e-8, 100.0)
        
        if np.max(np.abs(gamma - gamma_old)) / (np.max(gamma_old) + 1e-12) < tol:
            break
            
    return np.fft.ifft2(mu, norm='ortho'), it, sigma2

snr_list = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
print(f"{'SNR':>6} | {'True sigma2':>12} | {'SBL Known':>10} | {'SBL EM':>10} | {'SBL MacKay':>10} | {'Beamspace':>10}")
print("-" * 75)

import json
with open(PROJECT_ROOT / 'notebook_outputs' / 'ncsnv2_ris' / 'cs_benchmark_full_snr.json') as f:
    bench = json.load(f)
beam_raw = bench['beamspace_ncsnv2_raw']

for i, snr in enumerate(snr_list):
    noise_var = 10 ** (-snr / 10.0) * Nt
    Y_clean = P_h @ H_true
    np.random.seed(int(snr * 10 + 1000))
    meas_noise = np.sqrt(noise_var / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
    Y = Y_clean + meas_noise
    
    H_known, it_k = run_msbl_known_sigma(A_beam, Y, F_Nr, noise_var)
    err_known = 10 * np.log10(np.sum(np.abs(H_known - H_true)**2) / denom)
    
    H_em, it_em, s2_em = run_msbl_unknown_sigma(A_beam, Y, F_Nr)
    err_em = 10 * np.log10(np.sum(np.abs(H_em - H_true)**2) / denom)

    H_mk, it_mk, s2_mk = run_msbl_mackay_sigma(A_beam, Y, F_Nr)
    err_mk = 10 * np.log10(np.sum(np.abs(H_mk - H_true)**2) / denom)
    
    print(f"{snr:6.1f} | {noise_var:12.4e} | {err_known:8.2f} dB | {err_em:8.2f} dB | {err_mk:8.2f} dB | {beam_raw[i]:8.2f} dB")
