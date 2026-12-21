import os
import sys
import time
from pathlib import Path
import numpy as np
import scipy.io
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
from ncsnv2.models.ncsnv2 import NCSNv2Deepest

def run_evaluation():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"=== Single-Channel Rigorous Sampler Benchmark ===", flush=True)
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    # 1. Load model checkpoint
    ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Total' / 'final_model.pt'
    print(f"Loading checkpoint: {ckpt_path.name}", flush=True)
    score_ckpt = torch.load(ckpt_path, map_location=device)
    config = score_ckpt['config']
    config.device = str(device)
    
    diffuser = NCSNv2Deepest(config).to(device)
    diffuser.load_state_dict(score_ckpt['model_state'])
    diffuser.eval()

    # 2. Load channel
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

    sigmas = diffuser.sigmas
    num_sigmas = len(sigmas)
    alpha_step = 3e-11
    beta_noise = 0.01

    # 1. Baseline ALD
    print(f"\n--- Running Baseline ALD ({num_sigmas} noise scales) ---", flush=True)
    torch.manual_seed(100)
    cur = torch.randn_like(H_true)
    t0 = time.time()
    for s_idx in range(num_sigmas):
        sig = sigmas[s_idx].item()
        lab = torch.zeros(1, device=device, dtype=torch.long) + s_idx
        a = alpha_step * (sig / config.model.sigma_end) ** 2
        for _ in range(3):
            cr = torch.view_as_real(cur).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                sr = diffuser(cr, lab)
            sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
            mg = torch.matmul(P_gpu, torch.matmul(P_h_gpu, cur) - Y)
            cur = cur + a * (sc - mg / (noise_var / 2.0 + sig**2)) + np.sqrt(2*a*beta_noise) * torch.randn_like(cur)
        if (s_idx + 1) % 500 == 0 or s_idx == num_sigmas - 1:
            err = 10 * np.log10(torch.sum(torch.abs(cur - H_true)**2).item() / denom)
            print(f"  ALD  step {s_idx+1:4d}/{num_sigmas}: NMSE = {err:6.2f} dB", flush=True)
    ald_nmse = 10 * np.log10(torch.sum(torch.abs(cur - H_true)**2).item() / denom)
    print(f"  => Final Baseline ALD: {ald_nmse:6.2f} dB (took {time.time()-t0:.1f}s)", flush=True)

    # 2. Tweedie DPS
    print(f"\n--- Running Tweedie DPS ({num_sigmas} noise scales) ---", flush=True)
    torch.manual_seed(100)
    cur = torch.randn_like(H_true)
    t0 = time.time()
    for s_idx in range(num_sigmas):
        sig = sigmas[s_idx].item()
        lab = torch.zeros(1, device=device, dtype=torch.long) + s_idx
        a = alpha_step * (sig / config.model.sigma_end) ** 2
        scale = 1.0 / (noise_var / 2.0 + sig**2)
        for _ in range(3):
            cr = torch.view_as_real(cur).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                sr = diffuser(cr, lab)
            sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
            x0 = cur + (sig**2) * sc
            dps_g = torch.matmul(P_gpu, torch.matmul(P_h_gpu, x0) - Y)
            cur = cur + a * (sc - scale * dps_g) + np.sqrt(2*a*beta_noise) * torch.randn_like(cur)
        if (s_idx + 1) % 500 == 0 or s_idx == num_sigmas - 1:
            err = 10 * np.log10(torch.sum(torch.abs(cur - H_true)**2).item() / denom)
            print(f"  DPS  step {s_idx+1:4d}/{num_sigmas}: NMSE = {err:6.2f} dB", flush=True)
    dps_nmse = 10 * np.log10(torch.sum(torch.abs(cur - H_true)**2).item() / denom)
    print(f"  => Final Tweedie DPS:  {dps_nmse:6.2f} dB (took {time.time()-t0:.1f}s)", flush=True)

    # 3. Proximal PnP
    print(f"\n--- Running Proximal PnP ({num_sigmas} noise scales) ---", flush=True)
    torch.manual_seed(100)
    cur = torch.randn_like(H_true)
    ptp = torch.matmul(P_gpu, P_h_gpu)
    eye_nt = torch.eye(Nt, device=device, dtype=torch.complex64).unsqueeze(0)
    t0 = time.time()
    for s_idx in range(num_sigmas):
        sig = sigmas[s_idx].item()
        lab = torch.zeros(1, device=device, dtype=torch.long) + s_idx
        a = alpha_step * (sig / config.model.sigma_end) ** 2
        lam = float(noise_var / 2.0 / (sig**2 + 1e-7))
        for _ in range(3):
            cr = torch.view_as_real(cur).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                sr = diffuser(cr, lab)
            sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
            prop = cur + a * sc + np.sqrt(2*a*beta_noise) * torch.randn_like(cur)
            cur = torch.linalg.solve(ptp + lam * eye_nt, torch.matmul(P_gpu, Y) + lam * prop)
        if (s_idx + 1) % 500 == 0 or s_idx == num_sigmas - 1:
            err = 10 * np.log10(torch.sum(torch.abs(cur - H_true)**2).item() / denom)
            print(f"  PnP  step {s_idx+1:4d}/{num_sigmas}: NMSE = {err:6.2f} dB", flush=True)
    pnp_nmse = 10 * np.log10(torch.sum(torch.abs(cur - H_true)**2).item() / denom)
    print(f"  => Final Proximal PnP: {pnp_nmse:6.2f} dB (took {time.time()-t0:.1f}s)", flush=True)

    print("\n" + "="*50, flush=True)
    print(f"SUMMARY @ SNR=20 dB:", flush=True)
    print(f"  Least Squares (ML):        {ml_nmse:6.2f} dB", flush=True)
    print(f"  Linear MMSE:               {mmse_nmse:6.2f} dB", flush=True)
    print(f"  Baseline Langevin (ALD):   {ald_nmse:6.2f} dB  (Gain vs MMSE: {mmse_nmse - ald_nmse:+.2f} dB)", flush=True)
    print(f"  Tweedie DPS:               {dps_nmse:6.2f} dB  (Gain vs ALD:  {ald_nmse - dps_nmse:+.2f} dB)", flush=True)
    print(f"  Proximal PnP:              {pnp_nmse:6.2f} dB  (Gain vs ALD:  {ald_nmse - pnp_nmse:+.2f} dB)", flush=True)
    print("="*50, flush=True)

if __name__ == '__main__':
    run_evaluation()
