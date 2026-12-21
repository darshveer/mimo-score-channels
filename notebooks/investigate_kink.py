import os
import sys
import time
from pathlib import Path
import scipy.io
import numpy as np
import torch

PROJECT_ROOT = Path(r"c:\Users\Darsh Veer Singh\OneDrive - iiit-b\Sem 7\COM801 - Reading Elective\mimo-score-channels")
sys.path.append(str(PROJECT_ROOT))
from ncsnv2.models.ncsnv2 import NCSNv2Deepest

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load data
mat = scipy.io.loadmat(str(PROJECT_ROOT / 'RIS_Channels.mat'))
D = np.transpose(mat['D'], (2, 0, 1))
G = np.transpose(mat['G'], (2, 0, 1))
H = np.transpose(mat['H'], (2, 0, 1))
channels = (D + np.matmul(G, H)).astype(np.complex64)

np.random.seed(1234)
perm = np.random.permutation(len(channels))
train_std = np.std(channels[perm[:9000]])
eval_channel = channels[perm[9000:9001]] / train_std
H_clean = np.conj(np.transpose(eval_channel[0], (1, 0)))

Nt, Nr, num_pilots = 64, 16, 38
np.random.seed(4321)
P = (1/np.sqrt(2)) * (
    (2 * np.random.binomial(1, 0.5, size=(1, Nt, num_pilots)) - 1) +
    1j * (2 * np.random.binomial(1, 0.5, size=(1, Nt, num_pilots)) - 1)
).astype(np.complex64)
P_mat = P[0]

# Load models
spatial_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Total' / 'final_model.pt'
s_ckpt = torch.load(spatial_ckpt_path, map_location=device)
spatial_model = NCSNv2Deepest(s_ckpt['config']).to(device)
spatial_model.load_state_dict(s_ckpt['model_state'])
spatial_model.eval()

beam_ckpt_path = PROJECT_ROOT / 'models' / 'score' / 'RIS-Beamspace' / 'final_model.pt'
b_ckpt = torch.load(beam_ckpt_path, map_location=device)
beam_model = NCSNv2Deepest(b_ckpt['config']).to(device)
beam_model.load_state_dict(b_ckpt['model_state'])
beam_model.eval()

sigmas = beam_model.sigmas
sigma_end = b_ckpt['config'].model.sigma_end

snr_list = [-10.0, -5.0, 0.0, 5.0, 10.0]
B = len(snr_list)

H_batch = torch.tensor(H_clean, device=device, dtype=torch.complex64).unsqueeze(0).repeat(B, 1, 1)
P_batch = torch.tensor(P, device=device).repeat(B, 1, 1)
P_h_batch = torch.conj(torch.transpose(P_batch, -1, -2))

noise_var_list = []
Y_list = []
for snr in snr_list:
    nv = 10 ** (-snr / 10.0) * Nt
    noise_var_list.append(nv)
    np.random.seed(int(snr * 10 + 1000))
    Y_clean = P_mat.conj().T @ H_clean
    noise = np.sqrt(nv / 2.0) * (np.random.randn(*Y_clean.shape) + 1j * np.random.randn(*Y_clean.shape))
    Y_list.append(Y_clean + noise)

Y_batch = torch.tensor(np.stack(Y_list, axis=0), device=device, dtype=torch.complex64)
noise_vars = torch.tensor(noise_var_list, device=device, dtype=torch.float32).view(B, 1, 1)

# Function to run sampling with parameters
def test_sampler(meas_scale='standard', lambda_shrink=1.0, w_scheme='beam_only'):
    num_sigmas = len(sigmas)
    torch.manual_seed(100)
    cur_beam = (torch.randn_like(H_batch) + 1j * torch.randn_like(H_batch)) / np.sqrt(2)
    alpha_step = 3e-11
    beta_noise = 0.01
    steps_each = 3
    
    # Wiener factors for each SNR
    # snr_linear = 10 ** (snr / 10)
    snr_t = torch.tensor(snr_list, device=device, dtype=torch.float32).view(B, 1, 1)
    snr_lin = 10 ** (snr_t / 10.0)
    wiener_weight = snr_lin / (1.0 + snr_lin) # e.g. 0.09 at -10dB, 0.24 at -5dB, 0.5 at 0dB, 0.76 at 5dB, 0.91 at 10dB
    
    for s_idx in range(num_sigmas):
        sig = sigmas[s_idx].item()
        lab = torch.full((B,), s_idx, device=device, dtype=torch.long)
        a = alpha_step * (sig / sigma_end) ** 2
        
        # Determine w_beam per SNR point in batch
        if w_scheme == 'beam_only':
            w_beam = torch.ones((B, 1, 1), device=device)
        elif w_scheme == 'fixed_0.5':
            w_beam = torch.full((B, 1, 1), 0.5, device=device)
        elif w_scheme == 'snr_adaptive':
            # At SNR <= 0 dB: pure beamspace (w=1.0). At SNR >= 5 dB: fused (w=0.5)
            w_list = [1.0 if s <= 0.0 else 0.5 for s in snr_list]
            w_beam = torch.tensor(w_list, device=device, dtype=torch.float32).view(B, 1, 1)
        elif w_scheme == 'smooth_adaptive':
            # Smooth transition between 1.0 at low SNR to 0.5 at high SNR
            w_list = [1.0 / (1.0 + np.exp(s / 3.0)) * 0.5 + 0.5 for s in snr_list]
            w_beam = torch.tensor(w_list, device=device, dtype=torch.float32).view(B, 1, 1)
            
        for _ in range(steps_each):
            # Beamscore
            cr_beam = torch.view_as_real(cur_beam).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                sr_beam = beam_model(cr_beam, lab)
            sc_beam = torch.view_as_complex(sr_beam.permute(0, 2, 3, 1).contiguous())
            
            # Spatial score if any w_beam < 1.0
            if torch.any(w_beam < 1.0):
                cur_sp = torch.fft.ifft2(cur_beam, norm='ortho')
                cr_sp = torch.view_as_real(cur_sp).permute(0, 3, 1, 2).contiguous()
                with torch.no_grad():
                    sr_sp = spatial_model(cr_sp, lab)
                sc_sp = torch.view_as_complex(sr_sp.permute(0, 2, 3, 1).contiguous())
                sc_sp_beam = torch.fft.fft2(sc_sp, norm='ortho')
            else:
                sc_sp_beam = torch.zeros_like(cur_beam)
                
            sc_fused = w_beam * sc_beam + (1.0 - w_beam) * sc_sp_beam
            
            # Measurement gradient
            cur_sp = torch.fft.ifft2(cur_beam, norm='ortho')
            meas_res = torch.matmul(P_h_batch, cur_sp) - Y_batch
            sp_grad = torch.matmul(P_batch, meas_res)
            beam_grad = torch.fft.fft2(sp_grad, norm='ortho')
            
            if meas_scale == 'standard':
                meas_term = beam_grad / (noise_vars / 2.0 + sig**2)
            elif meas_scale == 'wiener':
                # Wiener damped measurement gradient
                meas_term = (beam_grad / (noise_vars / 2.0 + sig**2)) * wiener_weight
            elif meas_scale == 'no_half':
                # standard without dividing noise_var by 2
                meas_term = beam_grad / (noise_vars + sig**2)
                
            grad_noise = np.sqrt(2 * a * beta_noise) * (
                (torch.randn_like(cur_beam) + 1j * torch.randn_like(cur_beam)) / np.sqrt(2)
            )
            cur_beam = cur_beam + a * (sc_fused - meas_term) + grad_noise
            
            if lambda_shrink > 0.0:
                thresh_val = lambda_shrink * a * w_beam
                mag = torch.abs(cur_beam)
                scale = torch.clamp(mag - thresh_val, min=0.0) / (mag + 1e-12)
                cur_beam = cur_beam * scale
                
    final_sp = torch.fft.ifft2(cur_beam, norm='ortho')
    denom = torch.sum(torch.abs(H_batch)**2, dim=(-2, -1)).cpu().numpy()
    err = torch.sum(torch.abs(final_sp - H_batch)**2, dim=(-2, -1)).cpu().numpy()
    return 10 * np.log10(err / denom)

print("Testing configurations on GPU across [-10, -5, 0, 5, 10] dB...")

# Config 1: Baseline Pure Beamspace (standard)
nmse_1 = test_sampler(meas_scale='standard', lambda_shrink=1.0, w_scheme='beam_only')
print(f"1. Pure Beam (Baseline):          {np.round(nmse_1, 2)} dB")

# Config 2: Pure Beamspace with no shrinkage (lambda=0.0)
nmse_2 = test_sampler(meas_scale='standard', lambda_shrink=0.0, w_scheme='beam_only')
print(f"2. Pure Beam (No Shrinkage):      {np.round(nmse_2, 2)} dB")

# Config 3: Pure Beamspace with Wiener damping
nmse_3 = test_sampler(meas_scale='wiener', lambda_shrink=1.0, w_scheme='beam_only')
print(f"3. Pure Beam (Wiener Damped):     {np.round(nmse_3, 2)} dB")

# Config 4: Pure Beamspace with denominator (noise_var + sig^2)
nmse_4 = test_sampler(meas_scale='no_half', lambda_shrink=1.0, w_scheme='beam_only')
print(f"4. Pure Beam (noise_var + sig^2): {np.round(nmse_4, 2)} dB")

# Config 5: Dual-Domain with SNR-Adaptive Fusion (w=1.0 @ <=0dB, w=0.5 @ >=5dB)
nmse_5 = test_sampler(meas_scale='standard', lambda_shrink=1.0, w_scheme='snr_adaptive')
print(f"5. Fused (SNR-Adaptive w):        {np.round(nmse_5, 2)} dB")

# Config 6: Fused with Wiener Damping + SNR-Adaptive w
nmse_6 = test_sampler(meas_scale='wiener', lambda_shrink=1.0, w_scheme='snr_adaptive')
print(f"6. Fused (Wiener + Adaptive w):   {np.round(nmse_6, 2)} dB")
