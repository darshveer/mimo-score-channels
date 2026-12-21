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

def run_batched_spatial_ald(spatial_model, H_true, P_gpu, P_h_gpu, Y, noise_var, sigmas, sigma_end,
                            alpha_step=3e-11, beta_noise=0.01, steps_each=3):
    device = H_true.device
    B = H_true.shape[0]
    num_sigmas = len(sigmas)
    
    torch.manual_seed(100)
    cur_spatial = (torch.randn_like(H_true) + 1j * torch.randn_like(H_true)) / np.sqrt(2)
    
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
            
            # Measurement residual & gradient: P @ (P^H @ H - Y)
            meas_res = torch.matmul(P_h_gpu, cur_spatial) - Y
            sp_grad = torch.matmul(P_gpu, meas_res)
            
            grad_noise = np.sqrt(2 * a * beta_noise) * (
                (torch.randn_like(cur_spatial) + 1j * torch.randn_like(cur_spatial)) / np.sqrt(2)
            )
            
            cur_spatial = cur_spatial + a * (sc - sp_grad / (noise_var / 2.0 + sig**2)) + grad_noise
            
    denom = torch.sum(torch.abs(H_true)**2).item()
    err_pwr = torch.sum(torch.abs(cur_spatial - H_true)**2).item()
    nmse_db = 10 * np.log10(err_pwr / denom)
    return nmse_db, time.time() - t0

def run_batched_beamspace_ald(beam_model, H_true, P_gpu, P_h_gpu, Y, noise_var, sigmas, sigma_end,
                              alpha_step=3e-11, beta_noise=0.01, steps_each=3, lambda_shrink=1.0):
    device = H_true.device
    B = H_true.shape[0]
    num_sigmas = len(sigmas)
    
    torch.manual_seed(100)
    cur_beam = (torch.randn_like(H_true) + 1j * torch.randn_like(H_true)) / np.sqrt(2)
    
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
            meas_res = torch.matmul(P_h_gpu, cur_sp) - Y
            sp_grad = torch.matmul(P_gpu, meas_res)
            beam_grad = torch.fft.fft2(sp_grad, norm='ortho')
            
            grad_noise = np.sqrt(2 * a * beta_noise) * (
                (torch.randn_like(cur_beam) + 1j * torch.randn_like(cur_beam)) / np.sqrt(2)
            )
            
            cur_beam = cur_beam + a * (sc - beam_grad / (noise_var / 2.0 + sig**2)) + grad_noise
            
            # In-loop proximal soft-thresholding
            if lambda_shrink > 0.0:
                thresh_val = lambda_shrink * a
                mag = torch.abs(cur_beam)
                scale = torch.clamp(mag - thresh_val, min=0.0) / (mag + 1e-12)
                cur_beam = cur_beam * scale
                
    denom = torch.sum(torch.abs(H_true)**2).item()
    final_sp = torch.fft.ifft2(cur_beam, norm='ortho')
    raw_nmse = 10 * np.log10(torch.sum(torch.abs(final_sp - H_true)**2).item() / denom)
    
    # Post-thresholding check (tau = 0.10)
    cb = cur_beam.clone()
    cb[torch.abs(cb) < 0.10] = 0.0
    post_sp = torch.fft.ifft2(cb, norm='ortho')
    post_nmse = 10 * np.log10(torch.sum(torch.abs(post_sp - H_true)**2).item() / denom)
    
    return raw_nmse, post_nmse, time.time() - t0

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=== Multi-SNR Channel Estimation Benchmark: Spatial vs Beamspace Prior ===", flush=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    # 1. Load Models
    spatial_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Total' / 'final_model.pt'
    print(f"Loading Spatial Model: {spatial_ckpt_path}", flush=True)
    s_ckpt = torch.load(spatial_ckpt_path, map_location=device)
    spatial_model = NCSNv2Deepest(s_ckpt['config']).to(device)
    spatial_model.load_state_dict(s_ckpt['model_state'])
    spatial_model.eval()

    beam_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace' / 'final_model.pt'
    print(f"Loading Beamspace Model (180 Epochs): {beam_ckpt_path}", flush=True)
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
    
    results = {
        'snr': snr_list,
        'ml': [],
        'mmse': [],
        'spatial_ald': [],
        'beamspace_ald_raw': [],
        'beamspace_ald_thresh': []
    }

    P_np = P_h_gpu.cpu().numpy()[0]
    H_np = H_true.cpu().numpy()[0]

    print("\nStarting SNR Sweep across [-10, -5, 0, 5, 10, 15, 20, 25, 30] dB...", flush=True)

    for snr in snr_list:
        noise_var = 10 ** (-snr / 10.0) * Nt
        Y_clean = torch.matmul(P_h_gpu, H_true)
        torch.manual_seed(int(snr * 10 + 1000))
        meas_noise = np.sqrt(noise_var / 2.0) * (torch.randn_like(Y_clean) + 1j * torch.randn_like(Y_clean))
        Y = Y_clean + meas_noise
        Y_np = Y.cpu().numpy()[0]

        # 1. Least Squares (ML)
        H_ml, *_ = np.linalg.lstsq(P_np, Y_np, rcond=None)
        ml_nmse = float(10 * np.log10(np.sum(np.abs(H_ml - H_np)**2) / np.sum(np.abs(H_np)**2)))
        results['ml'].append(ml_nmse)

        # 2. Linear MMSE
        A_mmse = P_np.conj().T @ P_np + noise_var * np.eye(64)
        H_mmse = np.linalg.solve(A_mmse, P_np.conj().T @ Y_np)
        mmse_nmse = float(10 * np.log10(np.sum(np.abs(H_mmse - H_np)**2) / np.sum(np.abs(H_np)**2)))
        results['mmse'].append(mmse_nmse)

        # 3. Spatial ALD
        sp_nmse, t_sp = run_batched_spatial_ald(
            spatial_model, H_true, P_gpu, P_h_gpu, Y, noise_var, sigmas, sigma_end_spatial
        )
        results['spatial_ald'].append(float(sp_nmse))

        # 4. Beamspace ALD with in-loop shrinkage (lambda=1.0)
        bm_raw, bm_thresh, t_bm = run_batched_beamspace_ald(
            beam_model, H_true, P_gpu, P_h_gpu, Y, noise_var, sigmas, sigma_end_beam,
            lambda_shrink=1.0
        )
        results['beamspace_ald_raw'].append(float(bm_raw))
        results['beamspace_ald_thresh'].append(float(bm_thresh))

        print(f"SNR {snr:5.1f} dB | ML: {ml_nmse:6.2f} dB | MMSE: {mmse_nmse:6.2f} dB | Spatial ALD: {sp_nmse:6.2f} dB | Beam ALD: {bm_raw:6.2f} dB (Thresh: {bm_thresh:6.2f} dB)", flush=True)

    # Save results JSON
    out_dir = PROJECT_ROOT / 'notebook_outputs' / 'ncsnv2_ris'
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'full_snr_sweep_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Plot
    plt.figure(figsize=(10, 6), dpi=150)
    plt.plot(snr_list, results['ml'], 'k--', label='Least Squares (ML)', marker='x', linewidth=1.5)
    plt.plot(snr_list, results['mmse'], 'b-.', label='Linear MMSE', marker='s', linewidth=1.5)
    plt.plot(snr_list, results['spatial_ald'], 'g-', label='Spatial NCSNv2 ALD (400 epochs)', marker='^', linewidth=2.0)
    plt.plot(snr_list, results['beamspace_ald_raw'], 'm-', label='Beamspace NCSNv2 ALD (180 epochs, in-loop shrink)', marker='o', linewidth=2.0)
    plt.plot(snr_list, results['beamspace_ald_thresh'], 'r-', label='Beamspace NCSNv2 ALD + Post-Threshold', marker='*', linewidth=2.5)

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
