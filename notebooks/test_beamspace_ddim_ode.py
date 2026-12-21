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
    print("=== Testing Deterministic Probability Flow ODE / DDIM in Beamspace ===", flush=True)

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

    # Deterministic Probability Flow ODE / DDIM in Beamspace
    # Subsample noise schedule to N_steps (e.g. 290, 580, 1150 steps)
    step_stride_options = [8, 4, 2]
    
    for stride in step_stride_options:
        sub_indices = list(range(0, num_sigmas, stride))
        if sub_indices[-1] != num_sigmas - 1:
            sub_indices.append(num_sigmas - 1)
            
        N_steps = len(sub_indices)
        torch.manual_seed(100)
        # Cold start from standard normal in beamspace
        cur_beam = (torch.randn_like(H_true) + 1j * torch.randn_like(H_true)) / np.sqrt(2)
        
        # Scaling factor for deterministic ODE drift
        # In probability flow ODE: dx = - 0.5 * d(sigma^2)/dt * score
        # Discrete step: delta_x = 0.5 * (sigma_i^2 - sigma_{i+1}^2) * score
        t0 = time.time()
        for idx in range(len(sub_indices) - 1):
            s_curr_idx = sub_indices[idx]
            s_next_idx = sub_indices[idx + 1]
            
            sig_curr = sigmas[s_curr_idx].item()
            sig_next = sigmas[s_next_idx].item()
            
            lab = torch.zeros(1, device=device, dtype=torch.long) + s_curr_idx
            cr = torch.view_as_real(cur_beam).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                sr = beam_model(cr, lab)
            sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
            
            # Measurement gradient in beamspace
            cur_sp = torch.fft.ifft2(cur_beam, norm='ortho')
            meas_res = torch.matmul(P_h_gpu, cur_sp) - Y
            sp_grad = torch.matmul(P_gpu, meas_res)
            beam_grad = torch.fft.fft2(sp_grad, norm='ortho')
            
            # Combined score: prior + likelihood
            eff_noise = noise_var / 2.0 + sig_curr**2
            total_score = sc - beam_grad / eff_noise
            
            # Deterministic ODE step: delta = 0.5 * (sig_curr^2 - sig_next^2) * score
            # With step damping gamma
            delta_sigma_sq = (sig_curr**2 - sig_next**2)
            cur_beam = cur_beam + 0.5 * delta_sigma_sq * total_score
            
            if (idx + 1) % (max(1, N_steps // 4)) == 0:
                cur_sp_tmp = torch.fft.ifft2(cur_beam, norm='ortho')
                err_tmp = 10 * np.log10(torch.sum(torch.abs(cur_sp_tmp - H_true)**2).item() / denom)
                print(f"  [Stride {stride} ({N_steps} steps)] Step {idx+1}/{N_steps}: NMSE = {err_tmp:6.2f} dB", flush=True)
                
        final_sp = torch.fft.ifft2(cur_beam, norm='ortho')
        ode_nmse = 10 * np.log10(torch.sum(torch.abs(final_sp - H_true)**2).item() / denom)
        elapsed = time.time() - t0
        print(f"==> Stride {stride} ({N_steps} steps): Raw ODE NMSE = {ode_nmse:6.2f} dB (took {elapsed:.1f}s)", flush=True)
        
        # Test thresholding on final ODE result
        best_t, best_nmse = 0.0, ode_nmse
        for tau in [0.05, 0.10, 0.15, 0.20, 0.25]:
            cb = cur_beam.clone()
            cb[torch.abs(cb) < tau] = 0.0
            sp = torch.fft.ifft2(cb, norm='ortho')
            n = 10 * np.log10(torch.sum(torch.abs(sp - H_true)**2).item() / denom)
            if n < best_nmse:
                best_nmse, best_t = n, tau
        print(f"    Post-threshold (tau={best_t:.2f}): NMSE = {best_nmse:6.2f} dB (Gain: {ode_nmse - best_nmse:+.2f} dB)\n", flush=True)

if __name__ == '__main__':
    main()
