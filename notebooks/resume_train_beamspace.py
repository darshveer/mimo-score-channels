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
    print("=== Resuming Beamspace Diffusion Prior Training (Epoch 60 -> 180) ===", flush=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    # 1. Load Checkpoint
    ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace' / 'final_model.pt'
    print(f"Loading checkpoint from: {ckpt_path}", flush=True)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    config = ckpt['config']
    config.device = str(device)
    config.training.batch_size = 256
    
    start_epoch = 60
    target_epochs = 180
    
    # 2. Fast GPU In-Memory Beamspace Dataset Preparation
    mat_path = PROJECT_ROOT / 'RIS_Channels.mat'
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

    H_train_herm = np.conj(np.transpose(channels[train_idx], (0, 2, 1)))
    H_val_herm = np.conj(np.transpose(channels[val_idx], (0, 2, 1)))

    H_train_beam = np.fft.fft2(H_train_herm, norm='ortho') / train_std
    H_val_beam = np.fft.fft2(H_val_herm, norm='ortho') / train_std

    train_real = np.stack((np.real(H_train_beam), np.imag(H_train_beam)), axis=1).astype(np.float32)
    val_real = np.stack((np.real(H_val_beam), np.imag(H_val_beam)), axis=1).astype(np.float32)

    gpu_train = torch.tensor(train_real, device=device)
    gpu_val = torch.tensor(val_real, device=device)
    val_sample = gpu_val[:256]

    sigmas = config.model.sigma_begin * (config.model.sigma_rate ** torch.arange(0, config.model.num_classes, device=device))

    # 3. Model & Optimizer Setup
    diffuser = NCSNv2Deepest(config).to(device)
    diffuser.load_state_dict(ckpt['model_state'])
    
    optimizer = torch.optim.Adam(
        diffuser.parameters(),
        lr=config.optim.lr * 0.5, # Slightly reduced learning rate for fine-tuning
        betas=(config.optim.beta1, 0.999),
        eps=config.optim.eps,
        weight_decay=config.optim.weight_decay
    )
    if 'optim_state' in ckpt:
        try:
            optimizer.load_state_dict(ckpt['optim_state'])
            # adjust lr
            for param_group in optimizer.param_groups:
                param_group['lr'] = config.optim.lr * 0.5
        except Exception:
            pass

    ema_helper = EMAHelper(mu=config.model.ema_rate)
    ema_helper.register(diffuser)

    out_model_dir = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace'
    out_model_dir.mkdir(parents=True, exist_ok=True)
    out_plot_dir = PROJECT_ROOT / 'notebook_outputs' / 'ncsnv2_ris'

    train_losses = ckpt.get('train_loss', [])
    val_losses = ckpt.get('val_loss', [])

    n_samples = gpu_train.shape[0]
    batch_size = config.training.batch_size
    n_batches = n_samples // batch_size
    total_steps = len(train_losses)

    print(f"Resuming training: Epochs {start_epoch+1} to {target_epochs} ({target_epochs - start_epoch} epochs, {n_batches} batches/epoch)", flush=True)
    t_start = time.time()

    for epoch in range(start_epoch, target_epochs):
        t_ep_start = time.time()
        diffuser.train()
        
        # In-GPU shuffle
        perm_idx = torch.randperm(n_samples, device=device)
        ep_loss = 0.0
        
        for b_idx in range(n_batches):
            total_steps += 1
            batch = gpu_train[perm_idx[b_idx*batch_size : (b_idx+1)*batch_size]]
            
            optimizer.zero_grad()
            loss = anneal_dsm_score_estimation(diffuser, batch, sigmas, anneal_power=config.training.anneal_power)
            loss.backward()
            optimizer.step()
            ema_helper.update(diffuser)
            
            loss_val = loss.item()
            ep_loss += loss_val
            train_losses.append(loss_val)

        avg_train = ep_loss / n_batches
        t_ep = time.time() - t_ep_start

        # Validate every 10 epochs or at end
        if (epoch + 1) % 10 == 0 or epoch == target_epochs - 1:
            val_model = ema_helper.ema_copy(diffuser)
            val_model.eval()
            with torch.no_grad():
                val_loss = anneal_dsm_score_estimation(val_model, val_sample, sigmas, anneal_power=config.training.anneal_power).item()
            val_losses.append(val_loss)
            del val_model
            
            elapsed_total = time.time() - t_start
            print(f"Epoch {epoch+1:03d}/{target_epochs:03d} | Train Loss: {avg_train:7.2f} | Val Loss: {val_loss:7.2f} | Epoch Time: {t_ep:4.1f}s | Total: {elapsed_total/60:4.1f}m", flush=True)

        # Save checkpoint every 20 epochs
        if (epoch + 1) % 20 == 0 or epoch == target_epochs - 1:
            eval_model = ema_helper.ema_copy(diffuser)
            torch.save({
                'model_state': eval_model.state_dict(),
                'optim_state': optimizer.state_dict(),
                'config': config,
                'train_loss': train_losses,
                'val_loss': val_losses,
                'train_std': float(train_std),
                'epoch': epoch + 1
            }, out_model_dir / 'final_model.pt')
            del eval_model
            print(f"  --> Checkpoint saved at epoch {epoch+1} to {out_model_dir / 'final_model.pt'}", flush=True)

    print(f"\nTraining completed in {(time.time()-t_start)/60:.1f} minutes!", flush=True)

if __name__ == '__main__':
    main()
