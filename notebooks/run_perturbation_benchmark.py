import os
import sys
import time
import json
from pathlib import Path
import scipy.io
import scipy.linalg
import numpy as np
import torch

PROJECT_ROOT = Path(r"c:\Users\Darsh Veer Singh\OneDrive - iiit-b\Sem 7\COM801 - Reading Elective\mimo-score-channels")
sys.path.append(str(PROJECT_ROOT))

from ncsnv2.models.ncsnv2 import NCSNv2Deepest

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Load data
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
H_clean = np.conj(np.transpose(eval_channel[0], (1, 0))) # shape (64, 16)

Nt, Nr, num_pilots = 64, 16, 38
np.random.seed(4321)
P = (1/np.sqrt(2)) * (
    (2 * np.random.binomial(1, 0.5, size=(1, Nt, num_pilots)) - 1) +
    1j * (2 * np.random.binomial(1, 0.5, size=(1, Nt, num_pilots)) - 1)
).astype(np.complex64)
P_mat = P[0]
P_h = P_mat.conj().T

F_Nt = scipy.linalg.dft(Nt) / np.sqrt(Nt)
F_Nr = scipy.linalg.dft(Nr) / np.sqrt(Nr)
A_beam = P_h @ F_Nt.conj().T

# Load models
spatial_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Total' / 'final_model.pt'
s_ckpt = torch.load(spatial_ckpt_path, map_location=device)
spatial_model = NCSNv2Deepest(s_ckpt['config']).to(device)
spatial_model.load_state_dict(s_ckpt['model_state'])
spatial_model.eval()

beam_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace' / 'final_model.pt'
b_ckpt = torch.load(beam_ckpt_path, map_location=device)
beam_model = NCSNv2Deepest(b_ckpt['config']).to(device)
beam_model.load_state_dict(b_ckpt['model_state'])
beam_model.eval()

sigmas = beam_model.sigmas
sigma_end = b_ckpt['config'].model.sigma_end

# SBL implementations
def run_msbl(A, Y, F_Nr, noise_var, estimate_sigma=False, max_iter=150, tol=1e-5):
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    gamma = np.ones(N, dtype=np.float64)
    sigma2 = float(noise_var) if not estimate_sigma else float(np.var(Y_b) * 0.1)
    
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
        
        if estimate_sigma:
            res = Y_b - A @ mu
            tr_term = np.maximum(M - sigma2 * np.trace(Phi_inv).real, 0.0)
            sigma2 = (np.sum(np.abs(res)**2) + L * sigma2 * tr_term) / (M * L)
            sigma2 = np.maximum(sigma2, 1e-8)
            
        if np.max(np.abs(gamma - gamma_old)) / (np.max(gamma_old) + 1e-12) < tol:
            break
            
    return np.fft.ifft2(mu, norm='ortho')

def run_diffusion_eval(H_test, snr, w_mode='beam_only', w_fixed=0.5):
    B = 1
    P_gpu = torch.tensor(P, device=device)
    P_h_gpu = torch.conj(torch.transpose(P_gpu, -1, -2))
    H_gpu = torch.tensor(H_test, device=device, dtype=torch.complex64).unsqueeze(0)
    
    noise_var = 10 ** (-snr / 10.0) * Nt
    noise_vars = torch.tensor([[noise_var]], device=device, dtype=torch.float32).view(1, 1, 1)
    
    np.random.seed(int(snr * 10 + 1000))
    Y_clean = P_mat.conj().T @ H_test
    noise = np.sqrt(noise_var / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
    Y_meas = Y_clean + noise
    Y_batch = torch.tensor(Y_meas, device=device, dtype=torch.complex64).unsqueeze(0)
    
    num_sigmas = len(sigmas)
    torch.manual_seed(100)
    cur_beam = (torch.randn_like(H_gpu) + 1j * torch.randn_like(H_gpu)) / np.sqrt(2)
    
    alpha_step = 3e-11
    beta_noise = 0.01
    steps_each = 3
    lambda_shrink = 1.0
    
    for s_idx in range(num_sigmas):
        sig = sigmas[s_idx].item()
        lab = torch.full((1,), s_idx, device=device, dtype=torch.long)
        a = alpha_step * (sig / sigma_end) ** 2
        w_beam = 1.0 if w_mode == 'beam_only' else w_fixed
        
        for _ in range(steps_each):
            if w_beam > 0.0:
                cr_beam = torch.view_as_real(cur_beam).permute(0, 3, 1, 2).contiguous()
                with torch.no_grad():
                    sr_beam = beam_model(cr_beam, lab)
                sc_beam = torch.view_as_complex(sr_beam.permute(0, 2, 3, 1).contiguous())
            else:
                sc_beam = torch.zeros_like(cur_beam)
                
            if w_beam < 1.0:
                cur_sp = torch.fft.ifft2(cur_beam, norm='ortho')
                cr_sp = torch.view_as_real(cur_sp).permute(0, 3, 1, 2).contiguous()
                with torch.no_grad():
                    sr_sp = spatial_model(cr_sp, lab)
                sc_sp = torch.view_as_complex(sr_sp.permute(0, 2, 3, 1).contiguous())
                sc_sp_in_beam = torch.fft.fft2(sc_sp, norm='ortho')
            else:
                sc_sp_in_beam = torch.zeros_like(cur_beam)
                
            sc_fused = w_beam * sc_beam + (1.0 - w_beam) * sc_sp_in_beam
            
            cur_sp = torch.fft.ifft2(cur_beam, norm='ortho')
            meas_res = torch.matmul(P_h_gpu, cur_sp) - Y_batch
            sp_grad = torch.matmul(P_gpu, meas_res)
            beam_grad = torch.fft.fft2(sp_grad, norm='ortho')
            
            grad_noise = np.sqrt(2 * a * beta_noise) * (
                (torch.randn_like(cur_beam) + 1j * torch.randn_like(cur_beam)) / np.sqrt(2)
            )
            cur_beam = cur_beam + a * (sc_fused - beam_grad / (noise_vars / 2.0 + sig**2)) + grad_noise
            
            effective_shrink = lambda_shrink * w_beam
            if effective_shrink > 0.0:
                thresh_val = effective_shrink * a
                mag = torch.abs(cur_beam)
                scale = torch.clamp(mag - thresh_val, min=0.0) / (mag + 1e-12)
                cur_beam = cur_beam * scale
                
    denom = np.sum(np.abs(H_test)**2)
    final_sp = torch.fft.ifft2(cur_beam, norm='ortho').squeeze(0).cpu().numpy()
    err = np.sum(np.abs(final_sp - H_test)**2)
    return 10 * np.log10(err / denom)

def evaluate_scenario(name, H_target, snrs=[10.0, 20.0]):
    print(f"\n=======================================================")
    print(f"Scenario: {name}")
    print(f"=======================================================")
    denom = np.sum(np.abs(H_target)**2)
    
    for snr in snrs:
        noise_var = 10 ** (-snr / 10.0) * Nt
        np.random.seed(int(snr * 10 + 1000))
        Y_clean = P_mat.conj().T @ H_target
        noise = np.sqrt(noise_var / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
        Y_meas = Y_clean + noise
        
        # SBL known
        H_sbl_k = run_msbl(A_beam, Y_meas, F_Nr, noise_var, estimate_sigma=False)
        nmse_sbl_k = 10 * np.log10(np.sum(np.abs(H_sbl_k - H_target)**2) / denom)
        
        # SBL unknown
        H_sbl_u = run_msbl(A_beam, Y_meas, F_Nr, noise_var, estimate_sigma=True)
        nmse_sbl_u = 10 * np.log10(np.sum(np.abs(H_sbl_u - H_target)**2) / denom)
        
        # Diffusion (Beamspace)
        nmse_beam = run_diffusion_eval(H_target, snr, w_mode='beam_only')
        
        # Diffusion (Fused Dual-Domain w=0.5)
        nmse_fused = run_diffusion_eval(H_target, snr, w_mode='fixed', w_fixed=0.5)
        
        print(f"SNR {snr:4.1f} dB | SBL (Known s2): {nmse_sbl_k:6.2f} dB | SBL (Unk s2): {nmse_sbl_u:6.2f} dB | Beamspace: {nmse_beam:6.2f} dB | Dual-Fused: {nmse_fused:6.2f} dB")

# 1. Clean Channel
evaluate_scenario("1. Clean SimRIS Channel", H_clean, snrs=[10.0, 20.0])

# 2. Channel with 5% Diffuse Multipath Background
np.random.seed(999)
H_diffuse = (np.random.randn(*H_clean.shape) + 1j * np.random.randn(*H_clean.shape)) / np.sqrt(2)
H_diffuse = H_diffuse * np.sqrt(np.mean(np.abs(H_clean)**2))
rho = 0.05 # 5% diffuse energy
H_perturbed_diffuse = np.sqrt(1.0 - rho) * H_clean + np.sqrt(rho) * H_diffuse
evaluate_scenario("2. Realistic Diffuse Multipath (5% background scattering)", H_perturbed_diffuse, snrs=[10.0, 20.0])

# 3. Channel with Antenna Phase Calibration Jitter (sigma_phase = 8 degrees)
np.random.seed(888)
deg8_rad = np.deg2rad(8.0)
phase_tx = np.random.normal(0, deg8_rad, size=(Nt,))
phase_rx = np.random.normal(0, deg8_rad, size=(Nr,))
H_perturbed_phase = (np.exp(1j * phase_tx)[:, None]) * H_clean * (np.exp(-1j * phase_rx)[None, :])
evaluate_scenario("3. Antenna Calibration Jitter (8 deg phase error)", H_perturbed_phase, snrs=[10.0, 20.0])
