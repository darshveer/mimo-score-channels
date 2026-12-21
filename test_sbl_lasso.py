import sys
import time
from pathlib import Path
import scipy.io
import scipy.linalg
import numpy as np

# Load the test channel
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

snr = 20.0
noise_var = 10 ** (-snr / 10.0) * Nt

Y_clean = P_h @ H_true # (38, 16)
np.random.seed(int(snr * 10 + 1000))
meas_noise = np.sqrt(noise_var / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
Y = Y_clean + meas_noise

# Function for MMV Sparse Bayesian Learning (MMV-SBL / MSBL)
def run_msbl_beamspace(A, Y, F_Nr, noise_var, max_iter=200, tol=1e-5):
    # Y_beam: (38, 16)
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    
    # Initialize gamma
    gamma = np.ones(N, dtype=np.float64)
    sigma2 = float(noise_var)
    
    t0 = time.time()
    for it in range(max_iter):
        gamma_old = gamma.copy()
        
        # Phi_y = sigma2 * I_M + A @ diag(gamma) @ A^H
        # Shape: (M, M) = (38, 38)
        AG = A * gamma[None, :] # (M, N)
        Phi_y = AG @ A.conj().T + sigma2 * np.eye(M) # (M, M)
        
        # Invert Phi_y (small 38x38 matrix)
        try:
            Phi_inv = np.linalg.pinv(Phi_y)
        except Exception:
            break
            
        # Posterior mean: mu = diag(gamma) @ A^H @ Phi_inv @ Y_b  -> shape (N, L)
        mu = (A.conj().T @ Phi_inv @ Y_b) * gamma[:, None]
        
        # Posterior covariance diagonal: Sigma_ii = gamma_i - gamma_i^2 * (A^H @ Phi_inv @ A)_ii
        # diag(A^H @ Phi_inv @ A):
        AH_Phi_A = np.sum(A.conj() * (Phi_inv @ A), axis=0).real # (N,)
        diag_Sigma = gamma - (gamma**2) * AH_Phi_A
        diag_Sigma = np.maximum(diag_Sigma, 0.0)
        
        # EM update for gamma:
        # gamma_new = 1/L * sum_{l=1}^L |mu_i,l|^2 + diag_Sigma_i
        mu_pwr = np.mean(np.abs(mu)**2, axis=1) # (N,)
        gamma = mu_pwr + diag_Sigma
        
        # Pruning very small gamma to avoid numerical issues
        gamma = np.maximum(gamma, 1e-12)
        
        if np.max(np.abs(gamma - gamma_old)) / (np.max(gamma_old) + 1e-12) < tol:
            break
            
    H_b_est = mu
    H_est = np.fft.ifft2(H_b_est, norm='ortho')
    elapsed = time.time() - t0
    return H_est, it, elapsed

# Function for Independent SMV-SBL per column
def run_smv_sbl_beamspace(A, Y, F_Nr, noise_var, max_iter=150, tol=1e-5):
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    H_b_est = np.zeros((N, L), dtype=np.complex64)
    
    t0 = time.time()
    for l in range(L):
        y_l = Y_b[:, l]
        gamma = np.ones(N, dtype=np.float64)
        sigma2 = float(noise_var)
        
        for it in range(max_iter):
            gamma_old = gamma.copy()
            AG = A * gamma[None, :]
            Phi_y = AG @ A.conj().T + sigma2 * np.eye(M)
            Phi_inv = np.linalg.pinv(Phi_y)
            mu = (A.conj().T @ Phi_inv @ y_l) * gamma
            AH_Phi_A = np.sum(A.conj() * (Phi_inv @ A), axis=0).real
            diag_Sigma = np.maximum(gamma - (gamma**2) * AH_Phi_A, 0.0)
            
            gamma = np.abs(mu)**2 + diag_Sigma
            gamma = np.maximum(gamma, 1e-12)
            if np.max(np.abs(gamma - gamma_old)) / (np.max(gamma_old) + 1e-12) < tol:
                break
        H_b_est[:, l] = mu
        
    H_est = np.fft.ifft2(H_b_est, norm='ortho')
    elapsed = time.time() - t0
    return H_est, elapsed

H_msbl, it_m, t_m = run_msbl_beamspace(A_beam, Y, F_Nr, noise_var)
msbl_nmse = 10 * np.log10(np.sum(np.abs(H_msbl - H_true)**2) / denom)
print(f"MMV-SBL (MSBL) NMSE: {msbl_nmse:.2f} dB (Iterations: {it_m}, Time: {t_m:.3f}s)")

H_sbl, t_s = run_smv_sbl_beamspace(A_beam, Y, F_Nr, noise_var)
sbl_nmse = 10 * np.log10(np.sum(np.abs(H_sbl - H_true)**2) / denom)
print(f"SMV-SBL (Per-col) NMSE: {sbl_nmse:.2f} dB (Time: {t_s:.3f}s)")

# Also test LASSO / BPDN with FISTA
def run_fista_lasso_beamspace(A, Y, F_Nr, alpha=0.01, max_iter=300):
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    
    # Lipschitz constant of gradient: L_grad = max eigenvalue of A^H A
    L_grad = np.linalg.norm(A, 2)**2
    step = 1.0 / L_grad
    
    X = np.zeros((N, L), dtype=np.complex64)
    Z = X.copy()
    t = 1.0
    
    for it in range(max_iter):
        X_old = X.copy()
        # Gradient of 0.5 * ||Y_b - A @ Z||_F^2 w.r.t Z:
        grad = A.conj().T @ (A @ Z - Y_b)
        
        # Gradient step
        X_temp = Z - step * grad
        
        # Soft thresholding (prox of L1 norm)
        mag = np.abs(X_temp)
        thresh = alpha * step
        scale = np.maximum(mag - thresh, 0.0) / (mag + 1e-12)
        X = X_temp * scale
        
        # Momentum acceleration
        t_next = (1.0 + np.sqrt(1.0 + 4.0 * t**2)) / 2.0
        Z = X + ((t - 1.0) / t_next) * (X - X_old)
        t = t_next
        
    H_est = np.fft.ifft2(X, norm='ortho')
    return H_est

for alpha in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]:
    H_fista = run_fista_lasso_beamspace(A_beam, Y, F_Nr, alpha=alpha)
    fista_nmse = 10 * np.log10(np.sum(np.abs(H_fista - H_true)**2) / denom)
    print(f"FISTA LASSO (alpha={alpha:5.3f}) NMSE: {fista_nmse:.2f} dB")
