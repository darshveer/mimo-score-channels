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

def run_ald_with_shrinkage(beam_model, H_true, P_gpu, P_h_gpu, Y, noise_var, sigmas,
                           alpha_step=3e-11, beta_noise=0.01, steps_each=3, lambda_shrink=0.0):
    device = H_true.device
    num_sigmas = len(sigmas)
    sigma_end = sigmas[-1].item()
    denom = torch.sum(torch.abs(H_true)**2).item()
    
    torch.manual_seed(100)
    cur_beam = (torch.randn_like(H_true) + 1j * torch.randn_like(H_true)) / np.sqrt(2)
    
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
            
            # Measurement gradient in beamspace
            cur_sp = torch.fft.ifft2(cur_beam, norm='ortho')
            meas_res = torch.matmul(P_h_gpu, cur_sp) - Y
            sp_grad = torch.matmul(P_gpu, meas_res)
            beam_grad = torch.fft.fft2(sp_grad, norm='ortho')
            
            grad_noise = np.sqrt(2 * a * beta_noise) * (
                (torch.randn_like(cur_beam) + 1j * torch.randn_like(cur_beam)) / np.sqrt(2)
            )
            
            # Langevin update
            cur_beam = cur_beam + a * (sc - beam_grad / (noise_var / 2.0 + sig**2)) + grad_noise
            
            # In-loop proximal soft-thresholding shrinkage
            if lambda_shrink > 0.0:
                thresh_val = lambda_shrink * a
                mag = torch.abs(cur_beam)
                scale = torch.clamp(mag - thresh_val, min=0.0) / (mag + 1e-12)
                cur_beam = cur_beam * scale
                
        if (s_idx + 1) % 500 == 0:
            sp_tmp = torch.fft.ifft2(cur_beam, norm='ortho')
            err_tmp = 10 * np.log10(torch.sum(torch.abs(sp_tmp - H_true)**2).item() / denom)
            print(f"    Step {s_idx+1:4d}/{num_sigmas}: Current NMSE = {err_tmp:6.2f} dB", flush=True)
            
    final_sp = torch.fft.ifft2(cur_beam, norm='ortho')
    final_nmse = 10 * np.log10(torch.sum(torch.abs(final_sp - H_true)**2).item() / denom)
    
    # Also evaluate post-thresholding
    best_tau, best_nmse = 0.0, final_nmse
    for tau in [0.05, 0.10, 0.15, 0.20, 0.25]:
        cb = cur_beam.clone()
        cb[torch.abs(cb) < tau] = 0.0
        sp = torch.fft.ifft2(cb, norm='ortho')
        n = 10 * np.log10(torch.sum(torch.abs(sp - H_true)**2).item() / denom)
        if n < best_nmse:
            best_nmse, best_tau = n, tau
            
    return final_nmse, best_nmse, best_tau, time.time() - t0

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=== Testing In-Loop Proximal Shrinkage for Beamspace Diffusion ===", flush=True)

    beam_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace' / 'final_model.pt'
    b_ckpt = torch.load(beam_ckpt_path, map_location=device)
    beam_model = NCSNv2Deepest(b_ckpt['config']).to(device)
    beam_model.load_state_dict(b_ckpt['model_state'])
    beam_model.eval()
    sigmas = beam_model.sigmas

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

    snr = 20.0
    noise_var = 10 ** (-snr / 10.0) * Nt
    Y_clean = torch.matmul(P_h_gpu, H_true)
    torch.manual_seed(42)
    meas_noise = np.sqrt(noise_var / 2.0) * (torch.randn_like(Y_clean) + 1j * torch.randn_like(Y_clean))
    Y = Y_clean + meas_noise

    lambda_candidates = [0.5, 1.0]
    for lam in lambda_candidates:
        print(f"\n--- Testing In-Loop Shrinkage lambda = {lam:.1f} ---", flush=True)
        raw_nmse, post_nmse, best_tau, elap = run_ald_with_shrinkage(
            beam_model, H_true, P_gpu, P_h_gpu, Y, noise_var, sigmas,
            alpha_step=3e-11, beta_noise=0.01, steps_each=3, lambda_shrink=lam
        )
        print(f"  Result (lambda={lam:.1f}): Raw NMSE = {raw_nmse:6.2f} dB | Post-Thresh (tau={best_tau:.2f}) = {post_nmse:6.2f} dB (took {elap:.1f}s)", flush=True)

if __name__ == '__main__':
    main()
