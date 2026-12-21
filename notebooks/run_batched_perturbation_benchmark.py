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

# Create 3 Scenarios
# 1. Clean
H_scenarios = [('Clean', H_clean)]

# 2. Diffuse Multipath (5% background scattering)
np.random.seed(999)
H_diff = (np.random.randn(*H_clean.shape) + 1j * np.random.randn(*H_clean.shape)) / np.sqrt(2)
H_diff = H_diff * np.sqrt(np.mean(np.abs(H_clean)**2))
rho = 0.05
H_diffuse = np.sqrt(1.0 - rho) * H_clean + np.sqrt(rho) * H_diff
H_scenarios.append(('Diffuse_5pct', H_diffuse))

# 3. Antenna Calibration Jitter (8 deg phase error)
np.random.seed(888)
deg8_rad = np.deg2rad(8.0)
phase_tx = np.random.normal(0, deg8_rad, size=(Nt,))
phase_rx = np.random.normal(0, deg8_rad, size=(Nr,))
H_phase = (np.exp(1j * phase_tx)[:, None]) * H_clean * (np.exp(-1j * phase_rx)[None, :])
H_scenarios.append(('Phase_8deg', H_phase))

# SBL Algorithms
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

# Build the 6 test cases: (scenario_name, snr, H_target, Y_meas, noise_var)
test_cases = []
snrs = [10.0, 20.0]
for s_name, H_target in H_scenarios:
    for snr in snrs:
        nv = 10 ** (-snr / 10.0) * Nt
        np.random.seed(int(snr * 10 + 1000))
        Y_clean = P_mat.conj().T @ H_target
        noise = np.sqrt(nv / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
        Y_meas = Y_clean + noise
        test_cases.append({
            'scenario': s_name,
            'snr': snr,
            'H_target': H_target,
            'Y_meas': Y_meas,
            'noise_var': nv
        })

print(f"Running SBL on {len(test_cases)} cases...", flush=True)
sbl_known_results = []
sbl_unk_results = []
for tc in test_cases:
    H_tgt = tc['H_target']
    denom = np.sum(np.abs(H_tgt)**2)
    # Known sigma
    H_k = run_msbl(A_beam, tc['Y_meas'], F_Nr, tc['noise_var'], estimate_sigma=False)
    nmse_k = 10 * np.log10(np.sum(np.abs(H_k - H_tgt)**2) / denom)
    sbl_known_results.append(nmse_k)
    # Unknown sigma
    H_u = run_msbl(A_beam, tc['Y_meas'], F_Nr, tc['noise_var'], estimate_sigma=True)
    nmse_u = 10 * np.log10(np.sum(np.abs(H_u - H_tgt)**2) / denom)
    sbl_unk_results.append(nmse_u)

print("SBL evaluations complete. Now setting up batched GPU diffusion...", flush=True)

# Prepare Batched GPU Tensors
B = len(test_cases)
H_batch = torch.tensor(np.stack([tc['H_target'] for tc in test_cases], axis=0), device=device, dtype=torch.complex64)
Y_batch = torch.tensor(np.stack([tc['Y_meas'] for tc in test_cases], axis=0), device=device, dtype=torch.complex64)
P_batch = torch.tensor(P, device=device).repeat(B, 1, 1)
P_h_batch = torch.conj(torch.transpose(P_batch, -1, -2))
noise_vars = torch.tensor([tc['noise_var'] for tc in test_cases], device=device, dtype=torch.float32).view(B, 1, 1)

# Load Models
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

def run_batched_ald(w_mode='beam_only', w_fixed=0.5):
    num_sigmas = len(sigmas)
    torch.manual_seed(100)
    cur_beam = (torch.randn_like(H_batch) + 1j * torch.randn_like(H_batch)) / np.sqrt(2)
    
    alpha_step = 3e-11
    beta_noise = 0.01
    steps_each = 3
    lambda_shrink = 1.0
    
    t0 = time.time()
    for s_idx in range(num_sigmas):
        sig = sigmas[s_idx].item()
        lab = torch.full((B,), s_idx, device=device, dtype=torch.long)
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
            meas_res = torch.matmul(P_h_batch, cur_sp) - Y_batch
            sp_grad = torch.matmul(P_batch, meas_res)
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
                
        if (s_idx + 1) % 500 == 0:
            print(f"  [{w_mode}] Step {s_idx+1:4d}/{num_sigmas} completed...", flush=True)
            
    final_sp = torch.fft.ifft2(cur_beam, norm='ortho')
    denom = torch.sum(torch.abs(H_batch)**2, dim=(-2, -1)).cpu().numpy()
    raw_err = torch.sum(torch.abs(final_sp - H_batch)**2, dim=(-2, -1)).cpu().numpy()
    raw_nmse = 10 * np.log10(raw_err / denom)
    return raw_nmse.tolist(), time.time() - t0

print("\n--- Running Batched Beamspace Diffusion (B=6) ---", flush=True)
beam_results, dt_b = run_batched_ald(w_mode='beam_only')
print(f"Beamspace Diffusion finished in {dt_b:.1f}s", flush=True)

print("\n--- Running Batched Dual-Domain Fused Diffusion (B=6, w=0.5) ---", flush=True)
fused_results, dt_f = run_batched_ald(w_mode='fixed', w_fixed=0.5)
print(f"Dual-Domain Fused Diffusion finished in {dt_f:.1f}s", flush=True)

# Format Final Results Table
print("\n" + "="*85)
print(f"{'Scenario':<15} | {'SNR':>5} | {'SBL (Known s2)':>14} | {'SBL (Unk s2)':>12} | {'Beamspace':>10} | {'Dual-Fused':>11}")
print("="*85)
for i, tc in enumerate(test_cases):
    print(f"{tc['scenario']:<15} | {tc['snr']:5.1f} | {sbl_known_results[i]:12.2f} dB | {sbl_unk_results[i]:10.2f} dB | {beam_results[i]:8.2f} dB | {fused_results[i]:9.2f} dB")
print("="*85)

# Save to JSON
res_summary = []
for i, tc in enumerate(test_cases):
    res_summary.append({
        'scenario': tc['scenario'],
        'snr': tc['snr'],
        'sbl_known': sbl_known_results[i],
        'sbl_unknown': sbl_unk_results[i],
        'beamspace': beam_results[i],
        'dual_fused': fused_results[i]
    })

with open(PROJECT_ROOT / 'notebook_outputs' / 'ncsnv2_ris' / 'perturbation_benchmark_results.json', 'w') as f:
    json.dump(res_summary, f, indent=2)
print("Saved to perturbation_benchmark_results.json")
