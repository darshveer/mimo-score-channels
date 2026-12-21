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

def evaluate_full_val_loss(val_model, gpu_val, sigmas, config, batch_size=256):
    val_model.eval()
    total_val_loss = 0.0
    n_val = gpu_val.shape[0]
    n_batches = (n_val + batch_size - 1) // batch_size
    with torch.no_grad():
        for i in range(n_batches):
            batch = gpu_val[i * batch_size : min((i + 1) * batch_size, n_val)]
            torch.manual_seed(4321 + i)
            loss = anneal_dsm_score_estimation(val_model, batch, sigmas, anneal_power=config.training.anneal_power)
            total_val_loss += loss.item() * batch.shape[0]
    return total_val_loss / n_val

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 70, flush=True)
    print("=== Training Beamspace Diffusion Prior (Epoch 180 -> 400 with Early Stopping) ===", flush=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    print("=" * 70, flush=True)

    # 1. Load Checkpoint
    ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace' / 'final_model.pt'
    print(f"Loading checkpoint from: {ckpt_path}", flush=True)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    config = ckpt['config']
    config.device = str(device)
    config.training.batch_size = 256
    
    start_epoch = ckpt.get('epoch', 180)
    target_epochs = 400
    patience = 30  # Stop if no improvement in 30 epochs
    min_delta = 0.5  # Required loss reduction in validation to reset patience
    
    print(f"Start Epoch: {start_epoch} | Target Epochs: {target_epochs}", flush=True)
    print(f"Early Stopping Config: Patience = {patience} epochs, Min Delta = {min_delta:.2f}", flush=True)
    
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

    sigmas = config.model.sigma_begin * (config.model.sigma_rate ** torch.arange(0, config.model.num_classes, device=device))

    # 3. Model & Optimizer Setup
    diffuser = NCSNv2Deepest(config).to(device)
    diffuser.load_state_dict(ckpt['model_state'])
    
    # Fine-tuning learning rate (0.5x base lr)
    current_lr = config.optim.lr * 0.5
    optimizer = torch.optim.Adam(
        diffuser.parameters(),
        lr=current_lr,
        betas=(config.optim.beta1, 0.999),
        eps=config.optim.eps,
        weight_decay=config.optim.weight_decay
    )
    if 'optim_state' in ckpt:
        try:
            optimizer.load_state_dict(ckpt['optim_state'])
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
        except Exception:
            pass

    ema_helper = EMAHelper(mu=config.model.ema_rate)
    ema_helper.register(diffuser)

    out_model_dir = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace'
    out_model_dir.mkdir(parents=True, exist_ok=True)

    train_losses = ckpt.get('train_loss', [])
    val_losses = ckpt.get('val_loss', [])
    
    # Initialize best validation loss
    best_val_loss = min(val_losses) if val_losses else 214.82
    best_epoch = start_epoch
    epochs_no_improve = 0
    print(f"Initial Best Val Loss baseline: {best_val_loss:.2f} (from Epoch {start_epoch})", flush=True)

    n_samples = gpu_train.shape[0]
    batch_size = config.training.batch_size
    n_batches = n_samples // batch_size
    total_steps = len(train_losses)

    print(f"\nBeginning training loop: {start_epoch + 1} -> {target_epochs} ({target_epochs - start_epoch} epochs max)", flush=True)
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

        # Validate every 10 epochs or at final epoch
        if (epoch + 1) % 10 == 0 or epoch == target_epochs - 1:
            val_model = ema_helper.ema_copy(diffuser)
            val_loss = evaluate_full_val_loss(val_model, gpu_val, sigmas, config, batch_size=256)
            val_losses.append(val_loss)
            del val_model
            
            elapsed_total = time.time() - t_start
            
            # Check for improvement
            if val_loss < (best_val_loss - min_delta):
                best_val_loss = val_loss
                best_epoch = epoch + 1
                epochs_no_improve = 0
                status_str = f"--> NEW BEST! ({best_val_loss:.2f})"
                
                # Save best model checkpoint
                eval_model = ema_helper.ema_copy(diffuser)
                torch.save({
                    'model_state': eval_model.state_dict(),
                    'optim_state': optimizer.state_dict(),
                    'config': config,
                    'train_loss': train_losses,
                    'val_loss': val_losses,
                    'train_std': float(train_std),
                    'epoch': epoch + 1,
                    'best_val_loss': best_val_loss
                }, out_model_dir / 'final_model.pt')
                del eval_model
            else:
                epochs_no_improve += 10
                status_str = f"[No improve: {epochs_no_improve}/{patience} ep]"

            print(f"Epoch {epoch+1:03d}/{target_epochs:03d} | Train: {avg_train:7.2f} | Val: {val_loss:7.2f} | {status_str} | Time: {t_ep:4.1f}s | Total: {elapsed_total/60:4.1f}m", flush=True)

            # Early Stopping Check
            if epochs_no_improve >= patience:
                print("\n" + "=" * 70, flush=True)
                print(f"!!! EARLY STOPPING TRIGGERED at Epoch {epoch+1} !!!", flush=True)
                print(f"No validation loss improvement (> {min_delta:.2f}) for {epochs_no_improve} epochs.", flush=True)
                print(f"Best model was saved at Epoch {best_epoch} with Val Loss = {best_val_loss:.2f}.", flush=True)
                print("=" * 70, flush=True)
                break

    print(f"\nTraining session ended in {(time.time()-t_start)/60:.1f} minutes!", flush=True)
    print(f"Final best model preserved at: {out_model_dir / 'final_model.pt'}", flush=True)

if __name__ == '__main__':
    main()
