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
print(f"Running Kink-Free Perturbation Experiments on: {device} ({torch.cuda.get_device_name(0)})", flush=True)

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
H_clean = np.conj(np.transpose(eval_channel[0], (1, 0)))

Nt, Nr, num_pilots = 64, 16, 38
np.random.seed(4321)
P = (1/np.sqrt(2)) * (
    (2 * np.random.binomial(1, 0.5, size=(1, Nt, num_pilots)) - 1) +
    1j * (2 * np.random.binomial(1, 0.5, size=(1, Nt, num_pilots)) - 1)
).astype(np.complex64)
P_mat = P[0]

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

# Helper to apply antenna phase jitter
def apply_phase_jitter(H_in, jitter_deg):
    if jitter_deg <= 0.0:
        return H_in.copy()
    np.random.seed(100 + int(jitter_deg * 10))
    rad = np.deg2rad(jitter_deg)
    tx_phase = np.random.normal(0, rad, size=(Nt,))
    rx_phase = np.random.normal(0, rad, size=(Nr,))
    return (np.exp(1j * tx_phase)[:, None]) * H_in * (np.exp(-1j * rx_phase)[None, :])

# Helper to apply diffuse multipath background
def apply_diffuse_multipath(H_in, rho):
    if rho <= 0.0:
        return H_in.copy()
    np.random.seed(999)
    H_diff = (np.random.randn(*H_in.shape) + 1j * np.random.randn(*H_in.shape)) / np.sqrt(2)
    H_diff = H_diff * np.sqrt(np.mean(np.abs(H_in)**2))
    return np.sqrt(1.0 - rho) * H_in + np.sqrt(rho) * H_diff

# Generic Batched Langevin Sampler
def run_batched_experiment(test_cases, mode='kink_free_beam'):
    # test_cases is a list of dicts: {'H_target': ..., 'Y_meas': ..., 'noise_var': ..., 'snr': ...}
    B = len(test_cases)
    H_batch = torch.tensor(np.stack([tc['H_target'] for tc in test_cases], axis=0), device=device, dtype=torch.complex64)
    Y_batch = torch.tensor(np.stack([tc['Y_meas'] for tc in test_cases], axis=0), device=device, dtype=torch.complex64)
    P_batch = torch.tensor(P, device=device).repeat(B, 1, 1)
    P_h_batch = torch.conj(torch.transpose(P_batch, -1, -2))
    noise_vars = torch.tensor([tc['noise_var'] for tc in test_cases], device=device, dtype=torch.float32).view(B, 1, 1)
    snr_list = [tc['snr'] for tc in test_cases]
    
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
        
        if mode == 'kink_free_beam':
            w_beam = torch.ones((B, 1, 1), device=device)
        elif mode == 'kink_free_fused':
            # Adaptive w: 1.0 at <= 0 dB, 0.5 at >= 5 dB
            w_list = [1.0 if s <= 0.0 else 0.5 for s in snr_list]
            w_beam = torch.tensor(w_list, device=device, dtype=torch.float32).view(B, 1, 1)
            
        for _ in range(steps_each):
            # Beam score
            cr_beam = torch.view_as_real(cur_beam).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                sr_beam = beam_model(cr_beam, lab)
            sc_beam = torch.view_as_complex(sr_beam.permute(0, 2, 3, 1).contiguous())
            
            # Spatial score if any w_beam < 1.0
            if torch.any(w_beam < 1.0):
                cur_sp = torch.fft.ifft2(cur_beam, norm='ortho')
                cr_sp = torch.view_as_real(cur_sp).permute(0, 3, 1, 2).contiguous()
                with torch.no_grad():
                    sr_sp = spatial_model(cr_sp, lab)
                sc_sp = torch.view_as_complex(sr_sp.permute(0, 2, 3, 1).contiguous())
                sc_sp_beam = torch.fft.fft2(sc_sp, norm='ortho')
            else:
                sc_sp_beam = torch.zeros_like(cur_beam)
                
            sc_fused = w_beam * sc_beam + (1.0 - w_beam) * sc_sp_beam
            
            # Measurement gradient with correct Wirtinger denominator
            cur_sp = torch.fft.ifft2(cur_beam, norm='ortho')
            meas_res = torch.matmul(P_h_batch, cur_sp) - Y_batch
            sp_grad = torch.matmul(P_batch, meas_res)
            beam_grad = torch.fft.fft2(sp_grad, norm='ortho')
            meas_term = beam_grad / (noise_vars + sig**2)
            
            grad_noise = np.sqrt(2 * a * beta_noise) * (
                (torch.randn_like(cur_beam) + 1j * torch.randn_like(cur_beam)) / np.sqrt(2)
            )
            cur_beam = cur_beam + a * (sc_fused - meas_term) + grad_noise
            
            thresh_val = lambda_shrink * a * w_beam
            mag = torch.abs(cur_beam)
            scale = torch.clamp(mag - thresh_val, min=0.0) / (mag + 1e-12)
            cur_beam = cur_beam * scale
            
        if (s_idx + 1) % 500 == 0:
            print(f"  [{mode}] Step {s_idx+1:4d}/{num_sigmas} completed...", flush=True)
            
    final_sp = torch.fft.ifft2(cur_beam, norm='ortho')
    denom = torch.sum(torch.abs(H_batch)**2, dim=(-2, -1)).cpu().numpy()
    err = torch.sum(torch.abs(final_sp - H_batch)**2, dim=(-2, -1)).cpu().numpy()
    return 10 * np.log10(err / denom), time.time() - t0

# =========================================================================
# EXPERIMENT 1: Antenna Phase Jitter (10 deg) vs SNR [-10, 0, 10, 20, 30] dB
# =========================================================================
print("\n" + "="*80, flush=True)
print("EXPERIMENT 1: 10° Phase Jitter Across SNR Range", flush=True)
print("="*80, flush=True)

H_jitter_10deg = apply_phase_jitter(H_clean, 10.0)
exp1_snrs = [-10.0, 0.0, 10.0, 20.0, 30.0]
exp1_cases = []
for snr in exp1_snrs:
    nv = 10 ** (-snr / 10.0) * Nt
    np.random.seed(int(snr * 10 + 2000))
    Y_clean = P_mat.conj().T @ H_jitter_10deg
    noise = np.sqrt(nv / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
    exp1_cases.append({
        'H_target': H_jitter_10deg,
        'Y_meas': Y_clean + noise,
        'noise_var': nv,
        'snr': snr
    })

print("Running Pure Beamspace (10° Jitter)...", flush=True)
exp1_beam_nmse, t1_b = run_batched_experiment(exp1_cases, 'kink_free_beam')
print(f"Pure Beamspace finished in {t1_b:.1f}s: {np.round(exp1_beam_nmse, 2)} dB", flush=True)

print("Running Dual-Domain Fused (10° Jitter)...", flush=True)
exp1_fused_nmse, t1_f = run_batched_experiment(exp1_cases, 'kink_free_fused')
print(f"Dual-Domain Fused finished in {t1_f:.1f}s: {np.round(exp1_fused_nmse, 2)} dB", flush=True)

# =========================================================================
# EXPERIMENT 2: Jitter Angle Sweep [0, 4, 8, 12, 16, 20] deg at SNR = 15 dB
# =========================================================================
print("\n" + "="*80, flush=True)
print("EXPERIMENT 2: Jitter Angle Sweep [0°, 4°, 8°, 12°, 16°, 20°] at SNR = 15 dB", flush=True)
print("="*80, flush=True)

jitter_angles = [0.0, 4.0, 8.0, 12.0, 16.0, 20.0]
target_snr = 15.0
nv_15 = 10 ** (-target_snr / 10.0) * Nt
exp2_cases = []
for j_deg in jitter_angles:
    H_j = apply_phase_jitter(H_clean, j_deg)
    np.random.seed(int(j_deg * 100 + 3000))
    Y_clean = P_mat.conj().T @ H_j
    noise = np.sqrt(nv_15 / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
    exp2_cases.append({
        'H_target': H_j,
        'Y_meas': Y_clean + noise,
        'noise_var': nv_15,
        'snr': target_snr
    })

print("Running Pure Beamspace (Jitter Angle Sweep)...", flush=True)
exp2_beam_nmse, t2_b = run_batched_experiment(exp2_cases, 'kink_free_beam')
print(f"Pure Beamspace finished in {t2_b:.1f}s: {np.round(exp2_beam_nmse, 2)} dB", flush=True)

print("Running Dual-Domain Fused (Jitter Angle Sweep)...", flush=True)
exp2_fused_nmse, t2_f = run_batched_experiment(exp2_cases, 'kink_free_fused')
print(f"Dual-Domain Fused finished in {t2_f:.1f}s: {np.round(exp2_fused_nmse, 2)} dB", flush=True)

# =========================================================================
# EXPERIMENT 3: 5% Diffuse Multipath Background Across SNR Range
# =========================================================================
print("\n" + "="*80, flush=True)
print("EXPERIMENT 3: 5% Diffuse Multipath Background Across SNR Range", flush=True)
print("="*80, flush=True)

H_diffuse_5pct = apply_diffuse_multipath(H_clean, 0.05)
exp3_snrs = [-10.0, 0.0, 10.0, 20.0, 30.0]
exp3_cases = []
for snr in exp3_snrs:
    nv = 10 ** (-snr / 10.0) * Nt
    np.random.seed(int(snr * 10 + 4000))
    Y_clean = P_mat.conj().T @ H_diffuse_5pct
    noise = np.sqrt(nv / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
    exp3_cases.append({
        'H_target': H_diffuse_5pct,
        'Y_meas': Y_clean + noise,
        'noise_var': nv,
        'snr': snr
    })

print("Running Pure Beamspace (5% Diffuse)...", flush=True)
exp3_beam_nmse, t3_b = run_batched_experiment(exp3_cases, 'kink_free_beam')
print(f"Pure Beamspace finished in {t3_b:.1f}s: {np.round(exp3_beam_nmse, 2)} dB", flush=True)

print("Running Dual-Domain Fused (5% Diffuse)...", flush=True)
exp3_fused_nmse, t3_f = run_batched_experiment(exp3_cases, 'kink_free_fused')
print(f"Dual-Domain Fused finished in {t3_f:.1f}s: {np.round(exp3_fused_nmse, 2)} dB", flush=True)

# =========================================================================
# Print Full Comprehensive Summary Tables
# =========================================================================
print("\n" + "="*80, flush=True)
print("SUMMARY RESULTS: POST-KINK-REMOVAL PERTURBATION TESTS", flush=True)
print("="*80, flush=True)

print("\n--- Exp 1: 10° Phase Jitter Across SNRs ---", flush=True)
print(f"{'SNR (dB)':>8} | {'Pure Beamspace':>16} | {'Dual-Domain Fused':>18} | {'Advantage':>12}", flush=True)
print("-" * 60, flush=True)
for i, snr in enumerate(exp1_snrs):
    diff = exp1_fused_nmse[i] - exp1_beam_nmse[i]
    print(f"{snr:8.1f} | {exp1_beam_nmse[i]:14.2f} dB | {exp1_fused_nmse[i]:16.2f} dB | {diff:+10.2f} dB", flush=True)

print("\n--- Exp 2: Jitter Angle Sweep @ 15 dB SNR ---", flush=True)
print(f"{'Jitter (deg)':>12} | {'Pure Beamspace':>16} | {'Dual-Domain Fused':>18} | {'Advantage':>12}", flush=True)
print("-" * 65, flush=True)
for i, deg in enumerate(jitter_angles):
    diff = exp2_fused_nmse[i] - exp2_beam_nmse[i]
    print(f"{deg:12.1f} | {exp2_beam_nmse[i]:14.2f} dB | {exp2_fused_nmse[i]:16.2f} dB | {diff:+10.2f} dB", flush=True)

print("\n--- Exp 3: 5% Diffuse Multipath Across SNRs ---", flush=True)
print(f"{'SNR (dB)':>8} | {'Pure Beamspace':>16} | {'Dual-Domain Fused':>18} | {'Advantage':>12}", flush=True)
print("-" * 60, flush=True)
for i, snr in enumerate(exp3_snrs):
    diff = exp3_fused_nmse[i] - exp3_beam_nmse[i]
    print(f"{snr:8.1f} | {exp3_beam_nmse[i]:14.2f} dB | {exp3_fused_nmse[i]:16.2f} dB | {diff:+10.2f} dB", flush=True)

# Save JSON Data
data_out = {
    'exp1_phase_jitter_10deg': {
        'snrs': exp1_snrs,
        'pure_beamspace': exp1_beam_nmse.tolist(),
        'dual_fused': exp1_fused_nmse.tolist()
    },
    'exp2_jitter_angle_sweep_15db': {
        'jitter_angles': jitter_angles,
        'pure_beamspace': exp2_beam_nmse.tolist(),
        'dual_fused': exp2_fused_nmse.tolist()
    },
    'exp3_diffuse_5pct': {
        'snrs': exp3_snrs,
        'pure_beamspace': exp3_beam_nmse.tolist(),
        'dual_fused': exp3_fused_nmse.tolist()
    }
}
with open(OUTPUT_DIR / "kink_free_perturbation_results.json", "w") as f:
    json.dump(data_out, f, indent=2)

# =========================================================================
# Generate High-Resolution 3-Panel Plot
# =========================================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)

# Panel 1: 10 deg Phase Jitter vs SNR
ax1 = axes[0]
ax1.plot(exp1_snrs, exp1_beam_nmse, 'o-', color='#1f77b4', linewidth=2.2, label='Kink-Free Pure Beamspace')
ax1.plot(exp1_snrs, exp1_fused_nmse, '^-', color='#2ca02c', linewidth=2.5, label='Kink-Free Dual-Fused')
ax1.set_xlabel('Transmit SNR (dB)', fontsize=11, fontweight='bold')
ax1.set_ylabel('Channel NMSE (dB)', fontsize=11, fontweight='bold')
ax1.set_title('10° Antenna Phase Jitter vs SNR', fontsize=12, fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(fontsize=9, loc='lower left')

# Panel 2: Jitter Angle Sweep at 15 dB SNR
ax2 = axes[1]
ax2.plot(jitter_angles, exp2_beam_nmse, 'o-', color='#1f77b4', linewidth=2.2, label='Kink-Free Pure Beamspace')
ax2.plot(jitter_angles, exp2_fused_nmse, '^-', color='#2ca02c', linewidth=2.5, label='Kink-Free Dual-Fused')
ax2.set_xlabel('Antenna Phase Jitter Std Dev (Degrees)', fontsize=11, fontweight='bold')
ax2.set_ylabel('Channel NMSE (dB)', fontsize=11, fontweight='bold')
ax2.set_title('Degradation vs Phase Jitter Angle (at 15 dB SNR)', fontsize=12, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(fontsize=9, loc='upper left')

# Panel 3: 5% Diffuse Multipath vs SNR
ax3 = axes[2]
ax3.plot(exp3_snrs, exp3_beam_nmse, 'o-', color='#1f77b4', linewidth=2.2, label='Kink-Free Pure Beamspace')
ax3.plot(exp3_snrs, exp3_fused_nmse, '^-', color='#2ca02c', linewidth=2.5, label='Kink-Free Dual-Fused')
ax3.set_xlabel('Transmit SNR (dB)', fontsize=11, fontweight='bold')
ax3.set_ylabel('Channel NMSE (dB)', fontsize=11, fontweight='bold')
ax3.set_title('5% Diffuse Multipath Background vs SNR', fontsize=12, fontweight='bold')
ax3.grid(True, linestyle='--', alpha=0.6)
ax3.legend(fontsize=9, loc='lower left')

plt.suptitle('Empirical Rigor: Pure Beamspace vs Dual-Domain Fused Under Physical Non-Idealities (Post-Kink-Removal)', fontsize=13, fontweight='bold')
plt.tight_layout()
graph_path = OUTPUT_DIR / "kink_free_non_ideal_scenarios_comparison.png"
plt.savefig(graph_path)
plt.close()
print(f"Graph saved: {graph_path}", flush=True)

print("All non-ideal experiments and graphs completed successfully!", flush=True)
