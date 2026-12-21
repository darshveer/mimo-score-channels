import os
import sys
import time
from pathlib import Path
import scipy.io
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from ncsnv2.models.ncsnv2 import NCSNv2Deepest

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=== Testing Beamspace Sparsity Thresholding & Noise-Floor Elimination ===", flush=True)

    # 1. Load Beamspace Model
    beam_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace' / 'final_model.pt'
    b_ckpt = torch.load(beam_ckpt_path, map_location=device)
    beam_model = NCSNv2Deepest(b_ckpt['config']).to(device)
    beam_model.load_state_dict(b_ckpt['model_state'])
    beam_model.eval()
    sigmas = beam_model.sigmas
    num_sigmas = len(sigmas)
    sigma_end = sigmas[-1].item()

    # 2. Load Channel Data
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
    denom = torch.sum(torch.abs(H_true)**2).item()
    H_true_beam = torch.fft.fft2(H_true, norm='ortho')

    Nt, num_pilots = 64, 38
    np.random.seed(4321)
    P = (1/np.sqrt(2)) * (
        (2 * np.random.binomial(1, 0.5, size=(1, Nt, num_pilots)) - 1) +
        1j * (2 * np.random.binomial(1, 0.5, size=(1, Nt, num_pilots)) - 1)
    ).astype(np.complex64)
    P_gpu = torch.tensor(P, device=device)
    P_h_gpu = torch.conj(torch.transpose(P_gpu, -1, -2))

    snr = 20.0
    noise_var = 10 ** (-snr / 10.0) * Nt
    Y_clean = torch.matmul(P_h_gpu, H_true)
    torch.manual_seed(42)
    meas_noise = np.sqrt(noise_var / 2.0) * (torch.randn_like(Y_clean) + 1j * torch.randn_like(Y_clean))
    Y = Y_clean + meas_noise

    # Baselines
    P_np = P_h_gpu.cpu().numpy()[0]
    Y_np = Y.cpu().numpy()[0]
    H_np = H_true.cpu().numpy()[0]
    A_mmse = P_np.conj().T @ P_np + noise_var * np.eye(64)
    H_mmse_np = np.linalg.solve(A_mmse, P_np.conj().T @ Y_np)
    mmse_nmse = 10 * np.log10(np.sum(np.abs(H_mmse_np - H_np)**2) / np.sum(np.abs(H_np)**2))
    print(f"Linear MMSE NMSE: {mmse_nmse:.2f} dB", flush=True)

    # Run Beamspace ALD (alpha=3e-11)
    print("Running Beamspace ALD...", flush=True)
    alpha_step = 3e-11
    beta_noise = 0.01
    torch.manual_seed(100)
    cur_beam = (torch.randn_like(H_true) + 1j * torch.randn_like(H_true)) / np.sqrt(2)
    t0 = time.time()
    for s_idx in range(num_sigmas):
        sig = sigmas[s_idx].item()
        lab = torch.zeros(1, device=device, dtype=torch.long) + s_idx
        a = alpha_step * (sig / sigma_end) ** 2
        for _ in range(3):
            cr = torch.view_as_real(cur_beam).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                sr = beam_model(cr, lab)
            sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
            
            cur_spatial = torch.fft.ifft2(cur_beam, norm='ortho')
            meas_res = torch.matmul(P_h_gpu, cur_spatial) - Y
            spatial_grad = torch.matmul(P_gpu, meas_res)
            beam_grad = torch.fft.fft2(spatial_grad, norm='ortho')
            
            # Stochastic noise in Langevin
            grad_noise = np.sqrt(2 * a * beta_noise) * (
                (torch.randn_like(cur_beam) + 1j * torch.randn_like(cur_beam)) / np.sqrt(2)
            )
            cur_beam = cur_beam + a * (sc - beam_grad / (noise_var / 2.0 + sig**2)) + grad_noise

        if (s_idx + 1) % 500 == 0:
            sp_tmp = torch.fft.ifft2(cur_beam, norm='ortho')
            err_tmp = 10 * np.log10(torch.sum(torch.abs(sp_tmp - H_true)**2).item() / denom)
            print(f"  ALD step {s_idx+1}/{num_sigmas}: Current NMSE = {err_tmp:6.2f} dB", flush=True)

    raw_spatial = torch.fft.ifft2(cur_beam, norm='ortho')
    raw_nmse = 10 * np.log10(torch.sum(torch.abs(raw_spatial - H_true)**2).item() / denom)
    print(f"Raw Beamspace ALD NMSE: {raw_nmse:.2f} dB (took {time.time()-t0:.1f}s)", flush=True)

    # Dissect error in Beamspace: Signal support vs Inactive Subspace
    beam_mags = torch.abs(cur_beam).cpu().numpy().flatten()
    true_beam_mags = torch.abs(H_true_beam).cpu().numpy().flatten()
    
    # Sort true beamspace coefficients by power
    sorted_indices = np.argsort(true_beam_mags**2)[::-1]
    top_22 = sorted_indices[:22]
    rest_1002 = sorted_indices[22:]
    
    est_flat = cur_beam.cpu().numpy().flatten()
    true_flat = H_true_beam.cpu().numpy().flatten()
    
    err_total = np.sum(np.abs(est_flat - true_flat)**2)
    err_top22 = np.sum(np.abs(est_flat[top_22] - true_flat[top_22])**2)
    err_rest1002 = np.sum(np.abs(est_flat[rest_1002] - true_flat[rest_1002])**2)
    
    print("\n--- Error Power Dissection in Beamspace ---", flush=True)
    print(f"  Total Error Power:               {err_total:.4f} (100.0%)", flush=True)
    print(f"  Error in Top 22 Active Paths:    {err_top22:.4f} ({err_top22/err_total*100:.1f}%)", flush=True)
    print(f"  Error in 1002 Inactive Bins:     {err_rest1002:.4f} ({err_rest1002/err_total*100:.1f}%)", flush=True)

    # Test Hard Thresholding on Inactive Bins
    print("\n--- Sweeping Beamspace Threshold tau ---", flush=True)
    tau_list = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    for tau in tau_list:
        cur_thresh = cur_beam.clone()
        cur_thresh[torch.abs(cur_thresh) < tau] = 0.0
        sp_thresh = torch.fft.ifft2(cur_thresh, norm='ortho')
        nmse_thresh = 10 * np.log10(torch.sum(torch.abs(sp_thresh - H_true)**2).item() / denom)
        print(f"  tau = {tau:4.2f}: NMSE = {nmse_thresh:6.2f} dB (Gain vs raw: {raw_nmse - nmse_thresh:+.2f} dB)", flush=True)

if __name__ == '__main__':
    main()
