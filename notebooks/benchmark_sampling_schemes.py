import os
import sys
import time
from pathlib import Path
import numpy as np
import scipy.io
import torch
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from ncsnv2.models.ncsnv2 import NCSNv2Deepest
from src.score_based_channels.samplers import (
    annealed_langevin_sampler,
    tweedie_dps_sampler,
    proximal_pnp_sampler
)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"=== RIS Sampling Schemes Benchmark ===")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1. Load model checkpoint
    ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Total' / 'final_model.pt'
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
        
    print(f"Loading checkpoint: {ckpt_path}")
    score_ckpt = torch.load(ckpt_path, map_location=device)
    config = score_ckpt['config']
    config.device = str(device)
    
    diffuser = NCSNv2Deepest(config).to(device)
    diffuser.load_state_dict(score_ckpt['model_state'])
    diffuser.eval()

    # 2. Load and prepare test channels
    mat_path = PROJECT_ROOT / 'RIS_Channels.mat'
    print(f"Loading SimRIS dataset: {mat_path}")
    mat = scipy.io.loadmat(str(mat_path))
    D = np.transpose(mat['D'], (2, 0, 1))
    G = np.transpose(mat['G'], (2, 0, 1))
    H = np.transpose(mat['H'], (2, 0, 1))
    channels = (D + np.matmul(G, H)).astype(np.complex64)

    # Deterministic split: first 9,000 train, remaining 1,000 test
    np.random.seed(1234)
    perm = np.random.permutation(len(channels))
    train_idx = perm[:9000]
    test_idx = perm[9000:]
    
    train_std = np.std(channels[train_idx])
    
    # Evaluate on 25 held-out test channels for benchmark balance between statistical power and speed
    eval_count = 25
    eval_channels = channels[test_idx[:eval_count]] / train_std
    
    Nt, Nr = 64, 16
    alpha = 0.60
    num_pilots = int(np.floor(Nt * alpha)) # 38 pilots
    
    np.random.seed(4321)
    P = (1/np.sqrt(2)) * (
        (2 * np.random.binomial(1, 0.5, size=(eval_count, Nt, num_pilots)) - 1) +
        1j * (2 * np.random.binomial(1, 0.5, size=(eval_count, Nt, num_pilots)) - 1)
    ).astype(np.complex64)
    
    P_gpu = torch.tensor(P, device=device, dtype=torch.complex64) # (B, 64, 38)
    P_h_gpu = torch.conj(torch.transpose(P_gpu, -1, -2))          # (B, 38, 64)
    
    H_true = np.conj(np.transpose(eval_channels, (0, 2, 1)))       # (B, 64, 16)
    H_true_gpu = torch.tensor(H_true, device=device, dtype=torch.complex64)
    denom = torch.sum(torch.abs(H_true_gpu) ** 2, dim=(-1, -2)) + 1e-12

    snr_range = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0], dtype=float)
    noise_range = 10 ** (-snr_range / 10.0) * Nt

    samplers = {
        'Baseline ALD': annealed_langevin_sampler,
        'Tweedie DPS': tweedie_dps_sampler,
        'Proximal PnP': proximal_pnp_sampler
    }
    
    results = {
        'snr_range': snr_range,
        'Baseline ALD': [],
        'Tweedie DPS': [],
        'Proximal PnP': [],
        'MMSE': [],
        'ML': []
    }

    print(f"\nStarting benchmark across {len(snr_range)} SNR points ({snr_range.tolist()} dB)...")
    total_start_time = time.time()
    
    # Pre-generate noise for reproducible comparisons across samplers
    for s_idx, snr_val in enumerate(snr_range):
        local_noise = noise_range[s_idx]
        print(f"\n--- SNR = {snr_val:4.1f} dB (noise_var = {local_noise:.2f}) ---")
        
        # Clean received signal Y = P_h @ H
        Y_clean = torch.matmul(P_h_gpu, H_true_gpu)
        torch.manual_seed(100 + s_idx)
        meas_noise = np.sqrt(local_noise / 2.0) * (
            torch.randn_like(Y_clean) + 1j * torch.randn_like(Y_clean)
        )
        Y_gpu = Y_clean + meas_noise
        
        # 1. Classical Baselines (ML & MMSE)
        P_np = P_h_gpu.cpu().numpy()
        Y_np = Y_gpu.cpu().numpy()
        H_np = H_true_gpu.cpu().numpy()
        
        ml_errs, mmse_errs = [], []
        for i in range(eval_count):
            Pi, Yi, Hi = P_np[i], Y_np[i], H_np[i]
            H_ml, *_ = np.linalg.lstsq(Pi, Yi, rcond=None)
            A = Pi.conj().T @ Pi + local_noise * np.eye(Pi.shape[1])
            B = Pi.conj().T @ Yi
            H_mmse = np.linalg.solve(A, B)
            d_i = np.sum(np.abs(Hi) ** 2) + 1e-12
            ml_errs.append(np.sum(np.abs(H_ml - Hi) ** 2) / d_i)
            mmse_errs.append(np.sum(np.abs(H_mmse - Hi) ** 2) / d_i)
            
        results['ML'].append(float(np.mean(ml_errs)))
        results['MMSE'].append(float(np.mean(mmse_errs)))
        print(f"  ML   NMSE: {10*np.log10(results['ML'][-1]):6.2f} dB")
        print(f"  MMSE NMSE: {10*np.log10(results['MMSE'][-1]):6.2f} dB")
        
        # Initial point for Langevin/Diffusion samplers (identical for all methods)
        torch.manual_seed(200 + s_idx)
        init_x = torch.randn_like(H_true_gpu)
        
        # 2. Diffusion Samplers
        for s_name, s_fn in samplers.items():
            t0 = time.time()
            H_est = s_fn(
                score_model=diffuser,
                y=Y_gpu,
                p=P_gpu,
                sigmas=diffuser.sigmas,
                sigma_end=config.model.sigma_end,
                noise_var=local_noise,
                steps_each=3,
                alpha_step=3e-11,
                beta_noise=0.01,
                init_x=init_x,
                device=device
            )
            elapsed = time.time() - t0
            
            err = torch.sum(torch.abs(H_est - H_true_gpu) ** 2, dim=(-1, -2)) / denom
            nmse_db = 10 * np.log10(torch.mean(err).item())
            results[s_name].append(torch.mean(err).item())
            print(f"  {s_name:<14} NMSE: {nmse_db:6.2f} dB  (took {elapsed:.1f}s)")
            
    total_elapsed = time.time() - total_start_time
    print(f"\nBenchmark completed in {total_elapsed / 60:.2f} minutes.")

    # Convert to numpy arrays
    for k in results:
        results[k] = np.array(results[k])

    # 3. Plotting comparison
    out_dir = PROJECT_ROOT / 'notebook_outputs' / 'ncsnv2_ris'
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / 'sampler_comparison.png'

    plt.figure(figsize=(9, 6.5))
    plt.plot(snr_range, 10 * np.log10(results['Baseline ALD']), linewidth=2.5, marker='o', color='blue', label='Baseline ALD (Current)')
    plt.plot(snr_range, 10 * np.log10(results['Tweedie DPS']), linewidth=2.5, marker='s', linestyle='--', color='purple', label='Tweedie DPS (Denoised Grad)')
    plt.plot(snr_range, 10 * np.log10(results['Proximal PnP']), linewidth=3.0, marker='^', color='red', label='Proximal PnP (Manifold Solve)')
    plt.plot(snr_range, 10 * np.log10(results['MMSE']), linewidth=2.0, linestyle=':', color='orange', label='Linear MMSE')
    plt.plot(snr_range, 10 * np.log10(results['ML']), linewidth=2.0, linestyle='-.', color='green', label='Linear ML')

    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xlabel('SNR [dB]', fontsize=13)
    plt.ylabel('NMSE [dB]', fontsize=13)
    plt.title('RIS Channel Estimation: Posterior Sampling Algorithms Comparison\n(Trained Model Checkpoint: models/score/RIS-Total/final_model.pt)', fontsize=13, fontweight='bold')
    plt.legend(fontsize=11, loc='best')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved comparison figure to: {plot_path}")

    # Copy to artifacts directory
    artifact_dir = Path(r"C:\Users\Darsh Veer Singh\.gemini\antigravity\brain\1a151730-b074-43e6-b32c-6383c589cf41")
    if artifact_dir.exists():
        plt.figure(figsize=(9, 6.5))
        plt.plot(snr_range, 10 * np.log10(results['Baseline ALD']), linewidth=2.5, marker='o', color='blue', label='Baseline ALD (Current)')
        plt.plot(snr_range, 10 * np.log10(results['Tweedie DPS']), linewidth=2.5, marker='s', linestyle='--', color='purple', label='Tweedie DPS')
        plt.plot(snr_range, 10 * np.log10(results['Proximal PnP']), linewidth=3.0, marker='^', color='red', label='Proximal PnP')
        plt.plot(snr_range, 10 * np.log10(results['MMSE']), linewidth=2.0, linestyle=':', color='orange', label='Linear MMSE')
        plt.plot(snr_range, 10 * np.log10(results['ML']), linewidth=2.0, linestyle='-.', color='green', label='Linear ML')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.xlabel('SNR [dB]', fontsize=13)
        plt.ylabel('NMSE [dB]', fontsize=13)
        plt.title('RIS Channel Estimation: Posterior Sampling Algorithms Comparison', fontsize=13, fontweight='bold')
        plt.legend(fontsize=11, loc='best')
        plt.tight_layout()
        plt.savefig(artifact_dir / 'sampler_comparison.png', dpi=300)
        plt.close()

    # Save metrics
    torch.save(results, out_dir / 'sampler_comparison.pt')
    print(f"Saved metrics data to: {out_dir / 'sampler_comparison.pt'}")

if __name__ == '__main__':
    main()
