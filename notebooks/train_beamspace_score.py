import os
import sys
import time
from pathlib import Path
import scipy.io
import numpy as np
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from ncsnv2.models.ncsnv2 import NCSNv2Deepest
from ncsnv2.models.ema import EMAHelper

def anneal_dsm_score_estimation(scorenet, samples, sigmas, labels=None, anneal_power=2.0):
    if labels is None:
        labels = torch.randint(0, len(sigmas), (samples.shape[0],), device=samples.device)
    used_sigmas = sigmas[labels].reshape(samples.shape[0], *([1] * len(samples.shape[1:])))
    noise = torch.randn_like(samples)
    perturbed_samples = samples + noise * used_sigmas
    target = -1 / (used_sigmas ** 2) * (perturbed_samples - samples)
    scores = scorenet(perturbed_samples, labels)
    target = target.reshape(target.shape[0], -1)
    scores = scores.reshape(scores.shape[0], -1)
    loss = 1 / 2.0 * ((scores - target) ** 2).sum(dim=-1) * used_sigmas.squeeze() ** anneal_power
    return loss.mean(dim=0)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=== Training Beamspace Diffusion Prior (Phase 2) ===", flush=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    # 1. Inherit config
    orig_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Total' / 'final_model.pt'
    orig_ckpt = torch.load(orig_ckpt_path, map_location='cpu')
    config = orig_ckpt['config']
    config.device = str(device)
    config.training.batch_size = 256
    config.training.n_epochs = 60
    config.training.anneal_power = 2

    # 2. Fast GPU In-Memory Beamspace Dataset Preparation
    mat_path = PROJECT_ROOT / 'RIS_Channels.mat'
    print(f"Loading RIS_Channels dataset from: {mat_path}", flush=True)
    mat = scipy.io.loadmat(str(mat_path))
    D = np.transpose(mat['D'], (2, 0, 1))
    G = np.transpose(mat['G'], (2, 0, 1))
    H = np.transpose(mat['H'], (2, 0, 1))
    channels = (D + np.matmul(G, H)).astype(np.complex64)

    np.random.seed(1234)
    perm = np.random.permutation(len(channels))
    train_idx = perm[:9000]
    val_idx = perm[9000:]

    train_std = np.std(channels[train_idx])

    # Convert to Hermitian and 2D Spatial DFT (Beamspace)
    H_train_herm = np.conj(np.transpose(channels[train_idx], (0, 2, 1)))  # (9000, 64, 16)
    H_val_herm = np.conj(np.transpose(channels[val_idx], (0, 2, 1)))      # (1000, 64, 16)

    H_train_beam = np.fft.fft2(H_train_herm, norm='ortho') / train_std
    H_val_beam = np.fft.fft2(H_val_herm, norm='ortho') / train_std

    # Stack real and imag as 2 channels: (N, 2, 64, 16)
    train_real = np.stack((np.real(H_train_beam), np.imag(H_train_beam)), axis=1).astype(np.float32)
    val_real = np.stack((np.real(H_val_beam), np.imag(H_val_beam)), axis=1).astype(np.float32)

    # Move entire dataset to GPU VRAM (only ~70 MB)
    gpu_train = torch.tensor(train_real, device=device)
    gpu_val = torch.tensor(val_real, device=device)

    print(f"Dataset successfully loaded directly into GPU VRAM:", flush=True)
    print(f"  Train Tensor: {gpu_train.shape} ({gpu_train.element_size()*gpu_train.nelement()/(1024**2):.1f} MB)", flush=True)
    print(f"  Val Tensor:   {gpu_val.shape} ({gpu_val.element_size()*gpu_val.nelement()/(1024**2):.1f} MB)", flush=True)

    # 3. Geometric Noise Calibration
    sigmas = config.model.sigma_begin * (config.model.sigma_rate ** torch.arange(0, config.model.num_classes, device=device))

    # 4. Model Setup
    diffuser = NCSNv2Deepest(config).to(device)
    optimizer = torch.optim.Adam(
        diffuser.parameters(),
        lr=config.optim.lr,
        betas=(config.optim.beta1, 0.999),
        eps=config.optim.eps,
        weight_decay=config.optim.weight_decay
    )
    
    ema_helper = EMAHelper(mu=config.model.ema_rate)
    ema_helper.register(diffuser)

    out_model_dir = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace'
    out_model_dir.mkdir(parents=True, exist_ok=True)
    out_plot_dir = PROJECT_ROOT / 'notebook_outputs' / 'ncsnv2_ris'
    out_plot_dir.mkdir(parents=True, exist_ok=True)

    # Fixed validation batch
    val_H_sample = gpu_val[:256]

    print(f"\nStarting Beamspace diffusion training ({config.training.n_epochs} epochs)...", flush=True)
    train_losses, val_losses = [], []
    step = 0
    t_start = time.time()
    batch_size = config.training.batch_size
    n_train = gpu_train.shape[0]
    n_batches = n_train // batch_size

    for epoch in range(config.training.n_epochs):
        diffuser.train()
        epoch_loss = 0.0
        
        # Fast GPU permutation
        perm_gpu = torch.randperm(n_train, device=device)
        shuffled_train = gpu_train[perm_gpu]
        
        for b_idx in range(n_batches):
            step += 1
            x = shuffled_train[b_idx * batch_size : (b_idx + 1) * batch_size]
            optimizer.zero_grad()
            loss = anneal_dsm_score_estimation(diffuser, x, sigmas, None, config.training.anneal_power)
            loss.backward()
            optimizer.step()
            ema_helper.update(diffuser)
            epoch_loss += loss.item()

        avg_train = epoch_loss / n_batches
        train_losses.append(avg_train)

        # Quick validation loss
        diffuser.eval()
        with torch.no_grad():
            v_loss = anneal_dsm_score_estimation(diffuser, val_H_sample, sigmas, None, config.training.anneal_power)
        val_losses.append(v_loss.item())

        elapsed = time.time() - t_start
        print(f"Epoch [{epoch+1:02d}/{config.training.n_epochs:02d}] (Step {step:5d}) | Train Loss: {avg_train:8.2f} | Val Loss: {v_loss.item():8.2f} | Elapsed: {elapsed/60:4.1f}m", flush=True)

    # 5. Save Final Trained Model
    final_model = ema_helper.ema_copy(diffuser)
    ckpt = {
        'config': config,
        'model_state': final_model.state_dict(),
        'sigmas': sigmas.cpu(),
        'train_loss': train_losses,
        'val_loss': val_losses,
        'train_std': float(train_std)
    }
    ckpt_path = out_model_dir / 'final_model.pt'
    torch.save(ckpt, ckpt_path)
    print(f"\nSaved Beamspace model to: {ckpt_path}", flush=True)

    # 6. Plot Loss Curve
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label='Train Loss', color='royalblue')
    plt.plot(val_losses, label='Val Loss', color='crimson', linestyle='--')
    plt.grid(True, alpha=0.5)
    plt.xlabel('Epoch')
    plt.ylabel('Annealed DSM Loss')
    plt.title('Beamspace Score Model Training Loss (RIS-Total)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_plot_dir / 'beamspace_training_loss.png', dpi=300)
    plt.close()
    print(f"Saved loss curve to: {out_plot_dir / 'beamspace_training_loss.png'}", flush=True)
    print("Beamspace Training complete!", flush=True)

if __name__ == '__main__':
    main()
