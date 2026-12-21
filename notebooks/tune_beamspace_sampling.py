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

def run_beamspace_ald(beam_model, H_true, P_gpu, P_h_gpu, Y, noise_var, sigmas, 
                      alpha_step=3e-11, beta_noise=0.01, steps_each=3, 
                      init_mode='cold', H_mmse_beam=None):
    device = H_true.device
    num_sigmas = len(sigmas)
    sigma_end = sigmas[-1].item()
    denom = torch.sum(torch.abs(H_true)**2).item()
    
    if init_mode == 'cold':
        torch.manual_seed(100)
        cur_beam = (torch.randn_like(H_true) + 1j * torch.randn_like(H_true)) / np.sqrt(2)
    elif init_mode == 'warm':
        # Start at MMSE + noise at level sigma_0
        torch.manual_seed(100)
        sig0 = sigmas[0].item()
        noise = (torch.randn_like(H_true) + 1j * torch.randn_like(H_true)) / np.sqrt(2)
        cur_beam = H_mmse_beam + noise * sig0
    else:
        raise ValueError(f"Unknown init_mode {init_mode}")
        
    t0 = time.time()
    for s_idx in range(num_sigmas):
        sig = sigmas[s_idx].item()
        lab = torch.zeros(1, device=device, dtype=torch.long) + s_idx
        a = alpha_step * (sig / sigma_end) ** 2
        
        for _ in range(steps_each):
            cr = torch.view_as_real(cur_beam).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                sr = beam_model(cr, lab)
            sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
            
            # Adjoint gradient
            cur_spatial = torch.fft.ifft2(cur_beam, norm='ortho')
            meas_res = torch.matmul(P_h_gpu, cur_spatial) - Y
            spatial_grad = torch.matmul(P_gpu, meas_res)
            beam_grad = torch.fft.fft2(spatial_grad, norm='ortho')
            
            grad_noise = np.sqrt(2 * a * beta_noise) * (
                (torch.randn_like(cur_beam) + 1j * torch.randn_like(cur_beam)) / np.sqrt(2)
            )
            
            cur_beam = cur_beam + a * (sc - beam_grad / (noise_var / 2.0 + sig**2)) + grad_noise
            
        if (s_idx + 1) % 500 == 0:
            cur_sp = torch.fft.ifft2(cur_beam, norm='ortho')
            err = 10 * np.log10(torch.sum(torch.abs(cur_sp - H_true)**2).item() / denom)
            print(f"    Step {s_idx+1}/{num_sigmas}: Current NMSE = {err:6.2f} dB", flush=True)
            
    final_spatial = torch.fft.ifft2(cur_beam, norm='ortho')
    nmse_db = 10 * np.log10(torch.sum(torch.abs(final_spatial - H_true)**2).item() / denom)
    elapsed = time.time() - t0
    return nmse_db, elapsed

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=== Hyperparameter & Calibration Tuning for Beamspace Diffusion ===", flush=True)
    print(f"Device: {device}", flush=True)
    
    beam_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace' / 'final_model.pt'
    b_ckpt = torch.load(beam_ckpt_path, map_location=device)
    beam_model = NCSNv2Deepest(b_ckpt['config']).to(device)
    beam_model.load_state_dict(b_ckpt['model_state'])
    beam_model.eval()
    sigmas = beam_model.sigmas
    
    # Load test channel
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
    
    # MMSE solution in spatial & beamspace
    P_np = P_h_gpu.cpu().numpy()[0]
    Y_np = Y.cpu().numpy()[0]
    H_np = H_true.cpu().numpy()[0]
    A_mmse = P_np.conj().T @ P_np + noise_var * np.eye(64)
    H_mmse_np = np.linalg.solve(A_mmse, P_np.conj().T @ Y_np)
    mmse_nmse = 10 * np.log10(np.sum(np.abs(H_mmse_np - H_np)**2) / np.sum(np.abs(H_np)**2))
    print(f"Linear MMSE NMSE: {mmse_nmse:.2f} dB", flush=True)
    
    H_mmse_tensor = torch.tensor(H_mmse_np[None, ...], device=device, dtype=torch.complex64)
    H_mmse_beam = torch.fft.fft2(H_mmse_tensor, norm='ortho')
    
    alpha_candidates = [1e-11, 3e-11, 1e-10, 3e-10, 1e-9]
    print("\n--- Sweeping alpha_step on Beamspace ALD (Cold Start) ---", flush=True)
    for a_val in alpha_candidates:
        nmse, elap = run_beamspace_ald(
            beam_model, H_true, P_gpu, P_h_gpu, Y, noise_var, sigmas,
            alpha_step=a_val, beta_noise=0.01, steps_each=3, init_mode='cold'
        )
        print(f"  alpha_step = {a_val:.1e}: NMSE = {nmse:6.2f} dB (took {elap:.1f}s)", flush=True)

    print("\n--- Sweeping alpha_step on Beamspace ALD (Warm Start at MMSE + Noise) ---", flush=True)
    for a_val in [3e-11, 1e-10, 3e-10]:
        nmse, elap = run_beamspace_ald(
            beam_model, H_true, P_gpu, P_h_gpu, Y, noise_var, sigmas,
            alpha_step=a_val, beta_noise=0.01, steps_each=3, init_mode='warm',
            H_mmse_beam=H_mmse_beam
        )
        print(f"  Warm Start (alpha = {a_val:.1e}): NMSE = {nmse:6.2f} dB (took {elap:.1f}s)", flush=True)

if __name__ == '__main__':
    main()
