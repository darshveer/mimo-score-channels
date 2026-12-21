import os
import sys
import time
import json
from pathlib import Path
import scipy.io
import numpy as np
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from ncsnv2.models.ncsnv2 import NCSNv2Deepest

def run_batched_spatial_ald(spatial_model, H_batch, P_batch, P_h_batch, Y_batch, noise_vars, sigmas, sigma_end,
                            alpha_step=3e-11, beta_noise=0.01, steps_each=3):
    device = H_batch.device
    B = H_batch.shape[0]
    num_sigmas = len(sigmas)
    
    torch.manual_seed(100)
    cur_spatial = (torch.randn_like(H_batch) + 1j * torch.randn_like(H_batch)) / np.sqrt(2)
    
    t0 = time.time()
    for s_idx in range(num_sigmas):
        sig = sigmas[s_idx].item()
        lab = torch.full((B,), s_idx, device=device, dtype=torch.long)
        a = alpha_step * (sig / sigma_end) ** 2
        
        for _ in range(steps_each):
            cr = torch.view_as_real(cur_spatial).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                sr = spatial_model(cr, lab)
            sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
            
            meas_res = torch.matmul(P_h_batch, cur_spatial) - Y_batch
            sp_grad = torch.matmul(P_batch, meas_res)
            
            grad_noise = np.sqrt(2 * a * beta_noise) * (
                (torch.randn_like(cur_spatial) + 1j * torch.randn_like(cur_spatial)) / np.sqrt(2)
            )
            
            cur_spatial = cur_spatial + a * (sc - sp_grad / (noise_vars / 2.0 + sig**2)) + grad_noise
            
        if (s_idx + 1) % 500 == 0:
            print(f"  [Spatial ALD] Step {s_idx+1:4d}/{num_sigmas} completed...", flush=True)
            
    denom = torch.sum(torch.abs(H_batch)**2, dim=(-2, -1)).cpu().numpy()
    err_pwr = torch.sum(torch.abs(cur_spatial - H_batch)**2, dim=(-2, -1)).cpu().numpy()
    nmse_db = 10 * np.log10(err_pwr / denom)
    return nmse_db.tolist(), time.time() - t0

def run_batched_beamspace_ald(beam_model, H_batch, P_batch, P_h_batch, Y_batch, noise_vars, sigmas, sigma_end,
                              alpha_step=3e-11, beta_noise=0.01, steps_each=3, lambda_shrink=1.0):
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
        
        for _ in range(steps_each):
            cr = torch.view_as_real(cur_beam).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                sr = beam_model(cr, lab)
            sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
            
            # Adjoint measurement gradient in beamspace
            cur_sp = torch.fft.ifft2(cur_beam, norm='ortho')
            meas_res = torch.matmul(P_h_batch, cur_sp) - Y_batch
            sp_grad = torch.matmul(P_batch, meas_res)
            beam_grad = torch.fft.fft2(sp_grad, norm='ortho')
            
            grad_noise = np.sqrt(2 * a * beta_noise) * (
                (torch.randn_like(cur_beam) + 1j * torch.randn_like(cur_beam)) / np.sqrt(2)
            )
            
            cur_beam = cur_beam + a * (sc - beam_grad / (noise_vars / 2.0 + sig**2)) + grad_noise
            
            # In-loop proximal soft-thresholding
            if lambda_shrink > 0.0:
                thresh_val = lambda_shrink * a
                mag = torch.abs(cur_beam)
                scale = torch.clamp(mag - thresh_val, min=0.0) / (mag + 1e-12)
                cur_beam = cur_beam * scale
                
        if (s_idx + 1) % 500 == 0:
            print(f"  [Beamspace ALD] Step {s_idx+1:4d}/{num_sigmas} completed...", flush=True)
                
    denom = torch.sum(torch.abs(H_batch)**2, dim=(-2, -1)).cpu().numpy()
    final_sp = torch.fft.ifft2(cur_beam, norm='ortho')
    raw_err = torch.sum(torch.abs(final_sp - H_batch)**2, dim=(-2, -1)).cpu().numpy()
    raw_nmse = 10 * np.log10(raw_err / denom)
    
    # Post-thresholding check (tau = 0.05)
    cb = cur_beam.clone()
    cb[torch.abs(cb) < 0.05] = 0.0
    post_sp = torch.fft.ifft2(cb, norm='ortho')
    post_err = torch.sum(torch.abs(post_sp - H_batch)**2, dim=(-2, -1)).cpu().numpy()
    post_nmse = 10 * np.log10(post_err / denom)
    
    return raw_nmse.tolist(), post_nmse.tolist(), time.time() - t0

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=== Batched Multi-SNR Benchmark: Spatial vs Beamspace Prior ===", flush=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    # 1. Load Models
    spatial_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Total' / 'final_model.pt'
    print(f"Loading Spatial Model (400 Ep): {spatial_ckpt_path.name}", flush=True)
    s_ckpt = torch.load(spatial_ckpt_path, map_location=device)
    spatial_model = NCSNv2Deepest(s_ckpt['config']).to(device)
    spatial_model.load_state_dict(s_ckpt['model_state'])
    spatial_model.eval()

    beam_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace' / 'final_model.pt'
    print(f"Loading Beamspace Model (180 Ep): {beam_ckpt_path.name}", flush=True)
    b_ckpt = torch.load(beam_ckpt_path, map_location=device)
    beam_model = NCSNv2Deepest(b_ckpt['config']).to(device)
    beam_model.load_state_dict(b_ckpt['model_state'])
    beam_model.eval()

    sigmas = beam_model.sigmas
    sigma_end_spatial = s_ckpt['config'].model.sigma_end
    sigma_end_beam = b_ckpt['config'].model.sigma_end

    # 2. Load Dataset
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

    snr_list = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    B = len(snr_list)
    print(f"\nBatching {B} SNR points: {snr_list} dB into simultaneous GPU execution...", flush=True)

    noise_var_list = [10 ** (-s / 10.0) * Nt for s in snr_list]
    noise_vars = torch.tensor(noise_var_list, device=device, dtype=torch.float32).view(B, 1, 1)

    H_batch = H_true.repeat(B, 1, 1)
    P_batch = P_gpu.repeat(B, 1, 1)
    P_h_batch = P_h_gpu.repeat(B, 1, 1)

    Y_clean = torch.matmul(P_h_batch, H_batch)
    torch.manual_seed(9999)
    meas_noise = torch.sqrt(noise_vars / 2.0) * (
        torch.randn_like(Y_clean) + 1j * torch.randn_like(Y_clean)
    )
    Y_batch = Y_clean + meas_noise

    # Classical Baselines
    ml_list, mmse_list = [], []
    P_np = P_h_gpu.cpu().numpy()[0]
    H_np = H_true.cpu().numpy()[0]
    for b in range(B):
        Yb_np = Y_batch[b].cpu().numpy()
        nv = noise_var_list[b]
        
        H_ml, *_ = np.linalg.lstsq(P_np, Yb_np, rcond=None)
        ml_nmse = 10 * np.log10(np.sum(np.abs(H_ml - H_np)**2) / np.sum(np.abs(H_np)**2))
        ml_list.append(float(ml_nmse))
        
        A_mmse = P_np.conj().T @ P_np + nv * np.eye(64)
        H_mmse = np.linalg.solve(A_mmse, P_np.conj().T @ Yb_np)
        mmse_nmse = 10 * np.log10(np.sum(np.abs(H_mmse - H_np)**2) / np.sum(np.abs(H_np)**2))
        mmse_list.append(float(mmse_nmse))

    print("\n--- Running Batched Spatial NCSNv2 ALD (400 epochs) ---", flush=True)
    spatial_nmse_list, t_sp = run_batched_spatial_ald(
        spatial_model, H_batch, P_batch, P_h_batch, Y_batch, noise_vars, sigmas, sigma_end_spatial
    )
    print(f"Spatial ALD Batch finished in {t_sp:.1f}s", flush=True)

    print("\n--- Running Batched Beamspace NCSNv2 ALD (180 epochs, in-loop lambda=1.0) ---", flush=True)
    beam_raw_list, beam_post_list, t_bm = run_batched_beamspace_ald(
        beam_model, H_batch, P_batch, P_h_batch, Y_batch, noise_vars, sigmas, sigma_end_beam,
        lambda_shrink=1.0
    )
    print(f"Beamspace ALD Batch finished in {t_bm:.1f}s", flush=True)

    print("\n" + "="*80, flush=True)
    print(f"{'SNR (dB)':>10} | {'ML (dB)':>10} | {'MMSE (dB)':>10} | {'Spatial ALD':>12} | {'Beamspace ALD':>14} | {'Beam Post-Th':>14} | {'Gain vs Spat':>12}", flush=True)
    print("="*80, flush=True)
    for i, s in enumerate(snr_list):
        gain = spatial_nmse_list[i] - beam_post_list[i]
        print(f"{s:10.1f} | {ml_list[i]:10.2f} | {mmse_list[i]:10.2f} | {spatial_nmse_list[i]:12.2f} | {beam_raw_list[i]:14.2f} | {beam_post_list[i]:14.2f} | {gain:+12.2f} dB", flush=True)
    print("="*80, flush=True)

    results = {
        'snr': snr_list,
        'ml': ml_list,
        'mmse': mmse_list,
        'spatial_ald': spatial_nmse_list,
        'beamspace_ald_raw': beam_raw_list,
        'beamspace_ald_post': beam_post_list
    }

    out_dir = PROJECT_ROOT / 'notebook_outputs' / 'ncsnv2_ris'
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'batched_snr_sweep_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Publication-grade plot
    plt.figure(figsize=(10, 6), dpi=150)
    plt.plot(snr_list, ml_list, 'k--', label='Least Squares (ML)', marker='x', linewidth=1.5)
    plt.plot(snr_list, mmse_list, 'b-.', label='Linear MMSE', marker='s', linewidth=1.5)
    plt.plot(snr_list, spatial_nmse_list, 'g-', label='Spatial NCSNv2 ALD (400 epochs)', marker='^', linewidth=2.0)
    plt.plot(snr_list, beam_raw_list, 'm-', label='Beamspace NCSNv2 ALD (180 epochs, lambda=1.0)', marker='o', linewidth=2.0)
    plt.plot(snr_list, beam_post_list, 'r-', label='Beamspace NCSNv2 ALD + Post-Thresh (tau=0.05)', marker='*', linewidth=2.5)

    plt.xlabel('SNR (dB)', fontsize=12)
    plt.ylabel('NMSE (dB)', fontsize=12)
    plt.title('RIS-Assisted Channel Estimation (Nt=64, Nr=16, Pilots=38, alpha=0.60)\nSpatial vs Beamspace Score Prior Benchmark', fontsize=13)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=10, loc='lower left')
    plt.tight_layout()
    plot_path = out_dir / 'beamspace_vs_spatial_full_snr.png'
    plt.savefig(plot_path)
    plt.close()
    print(f"\nSaved full SNR benchmark plot to: {plot_path}", flush=True)

if __name__ == '__main__':
    main()
