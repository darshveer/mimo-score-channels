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
    print("=== Beamspace vs Spatial Diffusion Head-to-Head Benchmark ===", flush=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    # 1. Load Spatial Model
    spatial_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Total' / 'final_model.pt'
    print(f"Loading Spatial Model: {spatial_ckpt_path.name}", flush=True)
    s_ckpt = torch.load(spatial_ckpt_path, map_location=device)
    spatial_model = NCSNv2Deepest(s_ckpt['config']).to(device)
    spatial_model.load_state_dict(s_ckpt['model_state'])
    spatial_model.eval()

    # 2. Load Beamspace Model
    beam_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace' / 'final_model.pt'
    print(f"Loading Beamspace Model: {beam_ckpt_path.name}", flush=True)
    b_ckpt = torch.load(beam_ckpt_path, map_location=device)
    beam_model = NCSNv2Deepest(b_ckpt['config']).to(device)
    beam_model.load_state_dict(b_ckpt['model_state'])
    beam_model.eval()

    # 3. Load Test Channel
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
    H_ml, *_ = np.linalg.lstsq(P_np, Y_np, rcond=None)
    ml_nmse = 10 * np.log10(np.sum(np.abs(H_ml - H_np)**2) / np.sum(np.abs(H_np)**2))
    
    A_mmse = P_np.conj().T @ P_np + noise_var * np.eye(64)
    H_mmse = np.linalg.solve(A_mmse, P_np.conj().T @ Y_np)
    mmse_nmse = 10 * np.log10(np.sum(np.abs(H_mmse - H_np)**2) / np.sum(np.abs(H_np)**2))
    
    print(f"\n--- Baselines @ SNR={snr} dB ---", flush=True)
    print(f"  ML   NMSE: {ml_nmse:6.2f} dB", flush=True)
    print(f"  MMSE NMSE: {mmse_nmse:6.2f} dB", flush=True)

    sigmas = spatial_model.sigmas
    num_sigmas = len(sigmas)
    alpha_step = 3e-11
    beta_noise = 0.01

    # 4. Spatial Diffusion (ALD)
    print(f"\n--- Running Spatial Diffusion Prior (2311 noise scales) ---", flush=True)
    torch.manual_seed(100)
    cur_spatial = torch.randn_like(H_true)
    t0 = time.time()
    for s_idx in range(num_sigmas):
        sig = sigmas[s_idx].item()
        lab = torch.zeros(1, device=device, dtype=torch.long) + s_idx
        a = alpha_step * (sig / s_ckpt['config'].model.sigma_end) ** 2
        for _ in range(3):
            cr = torch.view_as_real(cur_spatial).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                sr = spatial_model(cr, lab)
            sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
            mg = torch.matmul(P_gpu, torch.matmul(P_h_gpu, cur_spatial) - Y)
            cur_spatial = cur_spatial + a * (sc - mg / (noise_var / 2.0 + sig**2)) + np.sqrt(2*a*beta_noise) * torch.randn_like(cur_spatial)
        if (s_idx + 1) % 500 == 0 or s_idx == num_sigmas - 1:
            err = 10 * np.log10(torch.sum(torch.abs(cur_spatial - H_true)**2).item() / denom)
            print(f"  Spatial step {s_idx+1:4d}/{num_sigmas}: NMSE = {err:6.2f} dB", flush=True)
    spatial_nmse = 10 * np.log10(torch.sum(torch.abs(cur_spatial - H_true)**2).item() / denom)
    print(f"  => Final Spatial ALD: {spatial_nmse:6.2f} dB (took {time.time()-t0:.1f}s)", flush=True)

    # 5. Beamspace Diffusion (ALD with Exact 2D-DFT Adjoint Gradient)
    print(f"\n--- Running Beamspace Diffusion Prior (2311 noise scales) ---", flush=True)
    torch.manual_seed(100)
    # Initialize in beamspace: H_beam ~ CN(0, I)
    cur_beam = torch.randn_like(H_true)
    t0 = time.time()
    for s_idx in range(num_sigmas):
        sig = sigmas[s_idx].item()
        lab = torch.zeros(1, device=device, dtype=torch.long) + s_idx
        a = alpha_step * (sig / b_ckpt['config'].model.sigma_end) ** 2
        for _ in range(3):
            cr = torch.view_as_real(cur_beam).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                sr = beam_model(cr, lab)
            sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
            
            # 1. Transform current beamspace estimate to spatial
            cur_spatial_from_beam = torch.fft.ifft2(cur_beam, norm='ortho')
            
            # 2. Compute spatial measurement gradient: P @ (P^H @ H - Y)
            meas_res = torch.matmul(P_h_gpu, cur_spatial_from_beam) - Y
            spatial_grad = torch.matmul(P_gpu, meas_res)
            
            # 3. Exact adjoint back to beamspace: F2( spatial_grad )
            beam_grad = torch.fft.fft2(spatial_grad, norm='ortho')
            
            # 4. Langevin update in Beamspace
            grad_noise = np.sqrt(2 * a * beta_noise) * torch.randn_like(cur_beam)
            cur_beam = cur_beam + a * (sc - beam_grad / (noise_var / 2.0 + sig**2)) + grad_noise
            
        if (s_idx + 1) % 500 == 0 or s_idx == num_sigmas - 1:
            est_spatial = torch.fft.ifft2(cur_beam, norm='ortho')
            err = 10 * np.log10(torch.sum(torch.abs(est_spatial - H_true)**2).item() / denom)
            print(f"  Beamspace step {s_idx+1:4d}/{num_sigmas}: NMSE = {err:6.2f} dB", flush=True)
            
    final_est_spatial = torch.fft.ifft2(cur_beam, norm='ortho')
    beam_nmse = 10 * np.log10(torch.sum(torch.abs(final_est_spatial - H_true)**2).item() / denom)
    print(f"  => Final Beamspace ALD: {beam_nmse:6.2f} dB (took {time.time()-t0:.1f}s)", flush=True)

    print("\n" + "="*55, flush=True)
    print(f"HEAD-TO-HEAD COMPARISON @ SNR=20 dB:", flush=True)
    print(f"  Least Squares (ML):            {ml_nmse:6.2f} dB", flush=True)
    print(f"  Linear MMSE:                   {mmse_nmse:6.2f} dB", flush=True)
    print(f"  Spatial Diffusion (ALD):       {spatial_nmse:6.2f} dB  (Gain vs MMSE: {mmse_nmse - spatial_nmse:+.2f} dB)", flush=True)
    print(f"  Beamspace Diffusion (Phase 2): {beam_nmse:6.2f} dB  (Gain vs Spatial: {spatial_nmse - beam_nmse:+.2f} dB)", flush=True)
    print("="*55, flush=True)

if __name__ == '__main__':
    main()
