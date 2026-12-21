import sys
import time
import json
from pathlib import Path
import scipy.io
import scipy.linalg
import numpy as np
import matplotlib.pyplot as plt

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

# Algorithms
def run_omp(A, Y, F_Nr, max_iter=6):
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
            h_sub, *_ = np.linalg.lstsq(A_sub, y_k, rcond=None)
            res = y_k - A_sub @ h_sub
        H_b_est[supp, k] = h_sub
    return np.fft.ifft2(H_b_est, norm='ortho')

def run_somp(A, Y, F_Nr, max_iter=6):
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    H_b_est = np.zeros((N, L), dtype=np.complex64)
    res = Y_b.copy()
    supp = []
    for it in range(max_iter):
        proj = np.sum(np.abs(A.conj().T @ res)**2, axis=1)
        best_idx = np.argmax(proj)
        if best_idx in supp:
            break
        supp.append(best_idx)
        A_sub = A[:, supp]
        H_sub, *_ = np.linalg.lstsq(A_sub, Y_b, rcond=None)
        res = Y_b - A_sub @ H_sub
    H_b_est[supp, :] = H_sub
    return np.fft.ifft2(H_b_est, norm='ortho')

def run_msbl(A, Y, F_Nr, noise_var, max_iter=150, tol=1e-5):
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
            
    return np.fft.ifft2(mu, norm='ortho')

snr_list = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]

# Load existing diffusion & classical results
with open(PROJECT_ROOT / 'notebook_outputs' / 'ncsnv2_ris' / 'batched_snr_sweep_results.json', 'r') as f:
    existing_res = json.load(f)

omp_results = []
somp_results = []
msbl_results = []

print("Running CS Benchmark across SNRs [-10, -5, 0, 5, 10, 15, 20, 25, 30] dB...")
for snr in snr_list:
    noise_var = 10 ** (-snr / 10.0) * Nt
    Y_clean = P_h @ H_true
    np.random.seed(int(snr * 10 + 1000))
    meas_noise = np.sqrt(noise_var / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
    Y = Y_clean + meas_noise
    
    # OMP (K=6)
    H_omp = run_omp(A_beam, Y, F_Nr, max_iter=6)
    err_omp = 10 * np.log10(np.sum(np.abs(H_omp - H_true)**2) / denom)
    omp_results.append(err_omp)
    
    # SOMP (K=6)
    H_somp = run_somp(A_beam, Y, F_Nr, max_iter=6)
    err_somp = 10 * np.log10(np.sum(np.abs(H_somp - H_true)**2) / denom)
    somp_results.append(err_somp)
    
    # MSBL
    H_msbl = run_msbl(A_beam, Y, F_Nr, noise_var)
    err_msbl = 10 * np.log10(np.sum(np.abs(H_msbl - H_true)**2) / denom)
    msbl_results.append(err_msbl)
    
    print(f"SNR {snr:5.1f} dB | OMP: {err_omp:6.2f} dB | SOMP: {err_somp:6.2f} dB | MSBL: {err_msbl:6.2f} dB")

# Compile full comparison dictionary
cs_benchmark = {
    'snr': snr_list,
    'least_squares': existing_res['ml'],
    'linear_mmse': existing_res['mmse'],
    'omp': omp_results,
    'somp': somp_results,
    'msbl': msbl_results,
    'spatial_ncsnv2': existing_res['spatial_ald'],
    'beamspace_ncsnv2_raw': existing_res['beamspace_ald_raw'],
    'beamspace_ncsnv2_thresh': existing_res['beamspace_ald_post']
}

out_path = PROJECT_ROOT / 'notebook_outputs' / 'ncsnv2_ris' / 'cs_benchmark_full_snr.json'
with open(out_path, 'w') as f:
    json.dump(cs_benchmark, f, indent=2)

print(f"\nSaved CS Benchmark JSON to: {out_path}")

# Generate Comparison Plot
plt.figure(figsize=(11, 6.5), dpi=150)
plt.plot(snr_list, cs_benchmark['least_squares'], 'k--', label='Least Squares (ML)', marker='x', linewidth=1.5)
plt.plot(snr_list, cs_benchmark['linear_mmse'], 'b-.', label='Linear MMSE', marker='s', linewidth=1.5)
plt.plot(snr_list, cs_benchmark['omp'], color='orange', linestyle='--', label='OMP (K=6)', marker='v', linewidth=1.5)
plt.plot(snr_list, cs_benchmark['somp'], color='purple', linestyle='--', label='Simultaneous OMP (SOMP, K=6)', marker='d', linewidth=1.8)
plt.plot(snr_list, cs_benchmark['msbl'], color='brown', linestyle='-', label='Sparse Bayesian Learning (MMV-SBL)', marker='p', linewidth=2.0)
plt.plot(snr_list, cs_benchmark['spatial_ncsnv2'], 'g-', label='Spatial NCSNv2 ALD (400 epochs)', marker='^', linewidth=1.8)
plt.plot(snr_list, cs_benchmark['beamspace_ncsnv2_raw'], 'm-', label='Beamspace NCSNv2 ALD (180 epochs, in-loop shrink)', marker='o', linewidth=2.2)
plt.plot(snr_list, cs_benchmark['beamspace_ncsnv2_thresh'], 'r-', label='Beamspace NCSNv2 ALD + Post-Thresh (Ours)', marker='*', linewidth=2.5)

plt.xlabel('SNR (dB)', fontsize=12)
plt.ylabel('NMSE (dB)', fontsize=12)
plt.title('RIS-Assisted Massive MIMO Channel Estimation (Nt=64, Nr=16, Pilots=38, alpha=0.60)\nCompressed Sensing (OMP, SOMP, SBL) vs Score-Based Diffusion Priors', fontsize=13)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=9.5, loc='lower left')
plt.tight_layout()
plot_path = PROJECT_ROOT / 'notebook_outputs' / 'ncsnv2_ris' / 'cs_vs_diffusion_full_snr.png'
plt.savefig(plot_path)
plt.close()
print(f"Saved CS vs Diffusion benchmark plot to: {plot_path}")
