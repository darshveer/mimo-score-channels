import os
import sys
import time
import json
from pathlib import Path
import scipy.io
import numpy as np
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(r"c:\Users\Darsh Veer Singh\OneDrive - iiit-b\Sem 7\COM801 - Reading Elective\mimo-score-channels")
sys.path.append(str(PROJECT_ROOT))

from ncsnv2.models.ncsnv2 import NCSNv2Deepest

def run_fused_dual_domain_ald(
    beam_model,
    spatial_model,
    H_batch,
    P_batch,
    P_h_batch,
    Y_batch,
    noise_vars,
    sigmas,
    sigma_end,
    w_mode='adaptive', # 'beam_only', 'spatial_only', 'fixed_0.5', 'adaptive'
    alpha_step=3e-11,
    beta_noise=0.01,
    steps_each=3,
    lambda_shrink=1.0,
    w_fixed=0.5
):
    device = H_batch.device
    B = H_batch.shape[0]
    num_sigmas = len(sigmas)
    
    torch.manual_seed(100)
    cur_beam = (torch.randn_like(H_batch) + 1j * torch.randn_like(H_batch)) / np.sqrt(2)
    
    t0 = time.time()
    for s_idx in range(num_sigmas):
        sig = sigmas[s_idx].item()
        lab = torch.full((B,), s_idx, device=device, dtype=torch.long)
        a = alpha_step * (sig / sigma_end) ** 2
        
        # Determine fusion weight w_beam in [0, 1]
        # w_beam = 1.0 means pure beamspace, w_beam = 0.0 means pure spatial
        if w_mode == 'beam_only':
            w_beam = 1.0
        elif w_mode == 'spatial_only':
            w_beam = 0.0
        elif w_mode == 'fixed':
            w_beam = w_fixed
        elif w_mode == 'adaptive':
            # Adaptive schedule:
            # For coarse scales (s_idx < 1500, sig > 0.05): pure beamspace (w_beam = 1.0) to safely capture clusters without spatial low-SNR collapse.
            # For fine scales (s_idx >= 1500): linearly transition to w_beam = 0.5 to incorporate spatial antenna phase coherence and eliminate DFT leakage.
            if s_idx < 1400:
                w_beam = 1.0
            else:
                progress = (s_idx - 1400) / (num_sigmas - 1400)
                w_beam = 1.0 - 0.5 * progress # transitions from 1.0 down to 0.5
        else:
            w_beam = 0.5
            
        for _ in range(steps_each):
            # 1. Beamspace score
            if w_beam > 0.0:
                cr_beam = torch.view_as_real(cur_beam).permute(0, 3, 1, 2).contiguous()
                with torch.no_grad():
                    sr_beam = beam_model(cr_beam, lab)
                sc_beam = torch.view_as_complex(sr_beam.permute(0, 2, 3, 1).contiguous())
            else:
                sc_beam = torch.zeros_like(cur_beam)
                
            # 2. Spatial score (mapped to beamspace)
            if w_beam < 1.0:
                cur_sp = torch.fft.ifft2(cur_beam, norm='ortho')
                cr_sp = torch.view_as_real(cur_sp).permute(0, 3, 1, 2).contiguous()
                with torch.no_grad():
                    sr_sp = spatial_model(cr_sp, lab)
                sc_sp = torch.view_as_complex(sr_sp.permute(0, 2, 3, 1).contiguous())
                # Transform spatial score to beamspace via unitary 2D-DFT:
                # By Parseval/unitary chain rule: score_beam = F_2(score_spatial)
                sc_sp_in_beam = torch.fft.fft2(sc_sp, norm='ortho')
            else:
                sc_sp_in_beam = torch.zeros_like(cur_beam)
                
            # Fused score
            sc_fused = w_beam * sc_beam + (1.0 - w_beam) * sc_sp_in_beam
            
            # Adjoint measurement gradient in beamspace
            cur_sp = torch.fft.ifft2(cur_beam, norm='ortho')
            meas_res = torch.matmul(P_h_batch, cur_sp) - Y_batch
            sp_grad = torch.matmul(P_batch, meas_res)
            beam_grad = torch.fft.fft2(sp_grad, norm='ortho')
            
            grad_noise = np.sqrt(2 * a * beta_noise) * (
                (torch.randn_like(cur_beam) + 1j * torch.randn_like(cur_beam)) / np.sqrt(2)
            )
            
            cur_beam = cur_beam + a * (sc_fused - beam_grad / (noise_vars / 2.0 + sig**2)) + grad_noise
            
            # In-loop proximal soft-thresholding
            # When spatial score is active, we can soften shrinkage slightly or keep it on inactive bins
            effective_shrink = lambda_shrink * w_beam
            if effective_shrink > 0.0:
                thresh_val = effective_shrink * a
                mag = torch.abs(cur_beam)
                scale = torch.clamp(mag - thresh_val, min=0.0) / (mag + 1e-12)
                cur_beam = cur_beam * scale
                
        if (s_idx + 1) % 500 == 0:
            print(f"    [Step {s_idx+1:4d}/{num_sigmas}] (w_beam={w_beam:.2f})...", flush=True)
            
    denom = torch.sum(torch.abs(H_batch)**2, dim=(-2, -1)).cpu().numpy()
    final_sp = torch.fft.ifft2(cur_beam, norm='ortho')
    raw_err = torch.sum(torch.abs(final_sp - H_batch)**2, dim=(-2, -1)).cpu().numpy()
    raw_nmse = 10 * np.log10(raw_err / denom)
    
    return raw_nmse.tolist(), time.time() - t0

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=== Evaluating Dual-Domain (Beamspace + Spatial) Diffusion Fusion ===", flush=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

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

    # Load channel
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
    H_true = torch.tensor(np.conj(np.transpose(eval_channel, (0, 2, 1))), device=device, dtype=torch.complex64)

    Nt, num_pilots = 64, 38
    np.random.seed(4321)
    P = (1/np.sqrt(2)) * (
        (2 * np.random.binomial(1, 0.5, size=(1, Nt, num_pilots)) - 1) +
        1j * (2 * np.random.binomial(1, 0.5, size=(1, Nt, num_pilots)) - 1)
    ).astype(np.complex64)
    P_gpu = torch.tensor(P, device=device)
    P_h_gpu = torch.conj(torch.transpose(P_gpu, -1, -2))

    # Test key SNRs: 0, 5, 10, 15, 20 dB
    test_snrs = [0.0, 5.0, 10.0, 15.0, 20.0]
    B = len(test_snrs)
    H_batch = H_true.repeat(B, 1, 1)
    P_batch = P_gpu.repeat(B, 1, 1)
    P_h_batch = P_h_gpu.repeat(B, 1, 1)

    noise_var_list = []
    Y_list = []
    for snr in test_snrs:
        nv = 10 ** (-snr / 10.0) * Nt
        noise_var_list.append(nv)
        np.random.seed(int(snr * 10 + 1000))
        H_np = eval_channel[0].conj().T
        Y_clean = P[0].conj().T @ H_np
        noise = np.sqrt(nv / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
        Y_list.append(Y_clean + noise)

    noise_vars = torch.tensor(noise_var_list, device=device, dtype=torch.float32).view(B, 1, 1)
    Y_batch = torch.tensor(np.stack(Y_list, axis=0), device=device, dtype=torch.complex64)

    # 1. Pure Beamspace Baseline
    print("\n--- Running Pure Beamspace Model (w=1.0) ---", flush=True)
    nmse_beam, dt_beam = run_fused_dual_domain_ald(
        beam_model, spatial_model, H_batch, P_batch, P_h_batch, Y_batch, noise_vars, sigmas, sigma_end,
        w_mode='beam_only', lambda_shrink=1.0
    )
    print(f"Pure Beamspace NMSE: {np.round(nmse_beam, 2)} dB in {dt_beam:.1f}s", flush=True)

    # 2. Fixed Fusion w=0.5
    print("\n--- Running Fixed Fusion (w=0.5) ---", flush=True)
    nmse_fused_half, dt_half = run_fused_dual_domain_ald(
        beam_model, spatial_model, H_batch, P_batch, P_h_batch, Y_batch, noise_vars, sigmas, sigma_end,
        w_mode='fixed', w_fixed=0.5, lambda_shrink=1.0
    )
    print(f"Fixed Fusion (w=0.5) NMSE: {np.round(nmse_fused_half, 2)} dB in {dt_half:.1f}s", flush=True)

    # 3. Adaptive Coarse-to-Fine Fusion (w: 1.0 -> 0.5)
    print("\n--- Running Adaptive Schedule Fusion (w: 1.0 -> 0.5) ---", flush=True)
    nmse_adapt, dt_adapt = run_fused_dual_domain_ald(
        beam_model, spatial_model, H_batch, P_batch, P_h_batch, Y_batch, noise_vars, sigmas, sigma_end,
        w_mode='adaptive', lambda_shrink=1.0
    )
    print(f"Adaptive Fusion NMSE: {np.round(nmse_adapt, 2)} dB in {dt_adapt:.1f}s", flush=True)

    # Summary table
    print("\n" + "="*70)
    print(f"{'SNR':>6} | {'Beamspace Only':>15} | {'Fixed Fused (0.5)':>18} | {'Adaptive Fused':>16}")
    print("="*70)
    for i, snr in enumerate(test_snrs):
        print(f"{snr:6.1f} | {nmse_beam[i]:13.2f} dB | {nmse_fused_half[i]:16.2f} dB | {nmse_adapt[i]:14.2f} dB")
    print("="*70)

if __name__ == '__main__':
    main()
