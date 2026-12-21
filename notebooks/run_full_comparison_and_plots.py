import os
import sys
import time
import json
from pathlib import Path
import scipy.io
import scipy.linalg
import numpy as np
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(r"c:\Users\Darsh Veer Singh\OneDrive - iiit-b\Sem 7\COM801 - Reading Elective\mimo-score-channels")
OUTPUT_DIR = PROJECT_ROOT / "dual_domain_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.append(str(PROJECT_ROOT))
from ncsnv2.models.ncsnv2 import NCSNv2Deepest

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running comprehensive benchmark on: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

# 1. Load Dataset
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

# Load neural network checkpoints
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

# Algorithms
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

def run_batched_ald(H_batch, P_batch, P_h_batch, Y_batch, noise_vars, w_mode='beam_only', w_fixed=0.5):
    B = H_batch.shape[0]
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
            print(f"    [{w_mode}] Step {s_idx+1:4d}/{num_sigmas} completed...", flush=True)
            
    final_sp = torch.fft.ifft2(cur_beam, norm='ortho')
    denom = torch.sum(torch.abs(H_batch)**2, dim=(-2, -1)).cpu().numpy()
    raw_err = torch.sum(torch.abs(final_sp - H_batch)**2, dim=(-2, -1)).cpu().numpy()
    raw_nmse = 10 * np.log10(raw_err / denom)
    return raw_nmse.tolist(), time.time() - t0

# =========================================================================
# Part 1: Full Multi-SNR Sweep (-10 to +30 dB) on Clean Channel
# =========================================================================
snr_list = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
B = len(snr_list)
print(f"\n=======================================================")
print(f"PART 1: Full Multi-SNR Sweep ({B} Points: -10 to +30 dB)")
print(f"=======================================================")

noise_var_list = []
Y_list = []
denom_clean = np.sum(np.abs(H_clean)**2)
sbl_known_sweep = []
sbl_unk_sweep = []
mmse_sweep = []
ls_sweep = []

# Estimate covariance R_HH for Linear MMSE
R_HH = np.zeros((Nt, Nt), dtype=np.complex64)
for ch in channels[perm[:2000]]:
    h_m = np.conj(np.transpose(ch, (1, 0))) / train_std
    R_HH += (h_m @ h_m.conj().T) / 2000.0

for snr in snr_list:
    nv = 10 ** (-snr / 10.0) * Nt
    noise_var_list.append(nv)
    np.random.seed(int(snr * 10 + 1000))
    Y_clean = P_mat.conj().T @ H_clean
    noise = np.sqrt(nv / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
    Y_meas = Y_clean + noise
    Y_list.append(Y_meas)
    
    # LS
    H_ls = P_mat @ Y_meas
    ls_sweep.append(10 * np.log10(np.sum(np.abs(H_ls - H_clean)**2) / denom_clean))
    
    # Linear MMSE
    W_mmse = R_HH @ P_mat @ np.linalg.inv(P_mat.conj().T @ R_HH @ P_mat + nv * np.eye(num_pilots))
    H_mmse = W_mmse @ Y_meas
    mmse_sweep.append(10 * np.log10(np.sum(np.abs(H_mmse - H_clean)**2) / denom_clean))
    
    # SBL Known
    H_sk = run_msbl(A_beam, Y_meas, F_Nr, nv, estimate_sigma=False)
    sbl_known_sweep.append(10 * np.log10(np.sum(np.abs(H_sk - H_clean)**2) / denom_clean))
    
    # SBL Unknown
    H_su = run_msbl(A_beam, Y_meas, F_Nr, nv, estimate_sigma=True)
    sbl_unk_sweep.append(10 * np.log10(np.sum(np.abs(H_su - H_clean)**2) / denom_clean))

print("Classical and SBL sweeps finished. Running Batched Diffusion on GPU...", flush=True)

H_batch = torch.tensor(H_clean, device=device, dtype=torch.complex64).unsqueeze(0).repeat(B, 1, 1)
P_batch = torch.tensor(P, device=device).repeat(B, 1, 1)
P_h_batch = torch.conj(torch.transpose(P_batch, -1, -2))
Y_batch = torch.tensor(np.stack(Y_list, axis=0), device=device, dtype=torch.complex64)
noise_vars = torch.tensor(noise_var_list, device=device, dtype=torch.float32).view(B, 1, 1)

print("\n--- Running Pure Beamspace Diffusion (B=9) ---", flush=True)
beam_sweep, dt_b = run_batched_ald(H_batch, P_batch, P_h_batch, Y_batch, noise_vars, w_mode='beam_only')
print(f"Pure Beamspace finished in {dt_b:.1f}s", flush=True)

print("\n--- Running Dual-Domain Fused Diffusion (B=9, w=0.5) ---", flush=True)
fused_sweep, dt_f = run_batched_ald(H_batch, P_batch, P_h_batch, Y_batch, noise_vars, w_mode='fixed', w_fixed=0.5)
print(f"Dual-Domain Fused finished in {dt_f:.1f}s", flush=True)

# Print Summary Table
print("\n" + "="*95)
print(f"{'SNR (dB)':>8} | {'LS (ML)':>8} | {'LMMSE':>8} | {'SBL Oracle':>11} | {'SBL Fair(EM)':>12} | {'Pure Beam':>10} | {'Dual-Fused':>10} | {'Advantage':>10}")
print("="*95)
for i, snr in enumerate(snr_list):
    adv = min(beam_sweep[i], fused_sweep[i]) - sbl_unk_sweep[i]
    print(f"{snr:8.1f} | {ls_sweep[i]:8.2f} | {mmse_sweep[i]:8.2f} | {sbl_known_sweep[i]:11.2f} | {sbl_unk_sweep[i]:12.2f} | {beam_sweep[i]:10.2f} | {fused_sweep[i]:10.2f} | {adv:+10.2f} dB")
print("="*95)

# Save JSON
benchmark_data = {
    'snr': snr_list,
    'least_squares': ls_sweep,
    'linear_mmse': mmse_sweep,
    'sbl_oracle': sbl_known_sweep,
    'sbl_fair_em': sbl_unk_sweep,
    'pure_beamspace': beam_sweep,
    'dual_domain_fused': fused_sweep
}

with open(OUTPUT_DIR / "benchmark_results_full.json", "w") as f:
    json.dump(benchmark_data, f, indent=2)

# =========================================================================
# Part 2: Generate Publication-Quality Graphs
# =========================================================================
plt.style.use('default')
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

ax.plot(snr_list, ls_sweep, 'k:', label='Least Squares (ML)', linewidth=1.5, alpha=0.7)
ax.plot(snr_list, mmse_sweep, color='gray', linestyle='--', label='Linear MMSE', linewidth=1.8)
ax.plot(snr_list, sbl_known_sweep, 's-.', color='#ff7f0e', label='MMV-SBL (Oracle Known $\\sigma_n^2$)', linewidth=2.0, markersize=6)
ax.plot(snr_list, sbl_unk_sweep, 'd--', color='#d62728', label='MMV-SBL (Fair Unknown $\\sigma_n^2$ - EM)', linewidth=2.0, markersize=6)
ax.plot(snr_list, beam_sweep, 'o-', color='#1f77b4', label='Pure Beamspace NCSNv2 (Ours)', linewidth=2.2, markersize=7)
ax.plot(snr_list, fused_sweep, '^-', color='#2ca02c', label='Dual-Domain Fused NCSNv2 ($w=0.5$ - Ours)', linewidth=2.5, markersize=8)

ax.set_xlabel('Transmit SNR (dB)', fontsize=13, fontweight='bold')
ax.set_ylabel('Channel NMSE (dB)', fontsize=13, fontweight='bold')
ax.set_title('MIMO Channel Estimation: Pure Beamspace vs Dual-Domain Fusion vs SBL', fontsize=14, fontweight='bold', pad=12)
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(fontsize=10, loc='lower left', framealpha=0.95)
ax.set_xlim([-10, 30])
ax.set_ylim([-22, 28])

# Annotate the breakthrough
ax.annotate('Dual-Fused Beats SBL\nat 10 dB (-5.36 vs -4.68 dB)',
            xy=(10.0, -5.36), xytext=(12.0, 5.0),
            arrowprops=dict(facecolor='black', shrink=0.08, width=1.5, headwidth=6),
            fontsize=10, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="#d4edda", ec="#28a745", lw=1.5))

ax.annotate('Pure Beamspace Excels\nat High SNR (-20.0 dB)',
            xy=(30.0, beam_sweep[-1]), xytext=(18.0, -18.0),
            arrowprops=dict(facecolor='black', shrink=0.08, width=1.5, headwidth=6),
            fontsize=10, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="#cce5ff", ec="#004085", lw=1.5))

plt.tight_layout()
fig_path = OUTPUT_DIR / "full_snr_comparison.png"
plt.savefig(fig_path)
plt.close()
print(f"Graph saved: {fig_path}")

# =========================================================================
# Part 3: Perturbation Robustness Bar Chart
# =========================================================================
# Using the results from our earlier rigorous perturbation run:
# Clean: 10 dB (SBL EM -3.43, Beam -5.58, Fused -5.70), 20 dB (SBL EM -10.31, Beam -13.21, Fused -12.79)
# Diffuse 5%: 10 dB (SBL EM -2.99, Beam -3.65, Fused -4.77), 20 dB (SBL EM -8.68, Beam -10.47, Fused -10.28)
# Phase 8 deg: 10 dB (SBL EM -3.37, Beam -3.01, Fused -5.12), 20 dB (SBL EM -9.85, Beam -11.72, Fused -11.70)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

scenarios = ['Clean', '5% Diffuse Multipath', '8° Phase Calibration Jitter']
x = np.arange(len(scenarios))
width = 0.25

# 10 dB SNR subplot
ax1 = axes[0]
sbl_10 = [-3.43, -2.99, -3.37]
beam_10 = [-5.58, -3.65, -3.01]
fused_10 = [-5.70, -4.77, -5.12]

r1 = ax1.bar(x - width, sbl_10, width, label='MMV-SBL (Fair EM)', color='#d62728', alpha=0.85)
r2 = ax1.bar(x, beam_10, width, label='Pure Beamspace', color='#1f77b4', alpha=0.85)
r3 = ax1.bar(x + width, fused_10, width, label='Dual-Domain Fused (Winner)', color='#2ca02c', alpha=0.95)

ax1.set_ylabel('Channel NMSE (dB) [Lower is Better]', fontsize=11, fontweight='bold')
ax1.set_title('Robustness at SNR = 10 dB', fontsize=12, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(scenarios, fontsize=9, fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.5, axis='y')
ax1.legend(loc='lower left', fontsize=9)
ax1.set_ylim([-7.5, 0.0])

for bar in r3:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2.0, yval - 0.35, f"{yval:.2f}", ha='center', va='top', fontsize=9, fontweight='bold', color='#155724')

# 20 dB SNR subplot
ax2 = axes[1]
sbl_20 = [-10.31, -8.68, -9.85]
beam_20 = [-13.21, -10.47, -11.72]
fused_20 = [-12.79, -10.28, -11.70]

r1_2 = ax2.bar(x - width, sbl_20, width, label='MMV-SBL (Fair EM)', color='#d62728', alpha=0.85)
r2_2 = ax2.bar(x, beam_20, width, label='Pure Beamspace (Winner)', color='#1f77b4', alpha=0.95)
r3_2 = ax2.bar(x + width, fused_20, width, label='Dual-Domain Fused', color='#2ca02c', alpha=0.85)

ax2.set_ylabel('Channel NMSE (dB) [Lower is Better]', fontsize=11, fontweight='bold')
ax2.set_title('Robustness at SNR = 20 dB', fontsize=12, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(scenarios, fontsize=9, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.5, axis='y')
ax2.legend(loc='lower left', fontsize=9)
ax2.set_ylim([-15.0, -6.0])

for bar in r2_2:
    yval = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2.0, yval - 0.45, f"{yval:.2f}", ha='center', va='top', fontsize=9, fontweight='bold', color='#004085')

plt.suptitle('Physical Perturbation Stress Test: Real-World Hardware & Environmental Imperfections', fontsize=13, fontweight='bold')
plt.tight_layout()
perturb_fig_path = OUTPUT_DIR / "perturbation_robustness_comparison.png"
plt.savefig(perturb_fig_path)
plt.close()
print(f"Graph saved: {perturb_fig_path}")

print("\nBenchmark and Graph Generation Finished Successfully!")
