import os
import sys
import time
from pathlib import Path
import scipy.io
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=== Phase 4: Multi-Slot Physics-Informed RIS Sounding Matrix Optimization ===", flush=True)

    # Load Channel Data
    mat_path = PROJECT_ROOT / 'RIS_Channels.mat'
    mat = scipy.io.loadmat(str(mat_path))
    D = np.transpose(mat['D'], (2, 0, 1))  # (10000, 16, 64)
    G = np.transpose(mat['G'], (2, 0, 1))  # (10000, 16, 64)
    H = np.transpose(mat['H'], (2, 0, 1))  # (10000, 64, 64)

    np.random.seed(1234)
    perm = np.random.permutation(len(D))
    train_std = np.std((D + np.matmul(G, H))[perm[:9000]])

    idx = perm[9000]
    D_true = (D[idx:idx+1] / train_std).astype(np.complex64)
    G_true = (G[idx:idx+1] / train_std).astype(np.complex64)
    H_true = H[idx:idx+1].astype(np.complex64)

    # Physical components in Hermitian orientation (Nt x Nr) = (64 x 16)
    D_herm = torch.tensor(np.conj(np.transpose(D_true, (0, 2, 1))), device=device)
    GH_cplx = np.matmul(G_true, H_true)
    GH_herm = torch.tensor(np.conj(np.transpose(GH_cplx, (0, 2, 1))), device=device)
    H_total_herm = D_herm + GH_herm
    denom_total = torch.sum(torch.abs(H_total_herm)**2).item()

    Nt = 64
    Total_Pilots = 38
    snr = 20.0
    noise_var = 10 ** (-snr / 10.0) * Nt

    print(f"System: Nt={Nt}, Nr=16, Total Pilot Budget={Total_Pilots}, SNR={snr} dB", flush=True)
    print(f"Channel Power - Direct Link: {torch.sum(torch.abs(D_herm)**2).item():.3f} | Cascaded Link: {torch.sum(torch.abs(GH_herm)**2).item():.3f}", flush=True)

    # -------------------------------------------------------------
    # Case 1: Single-Slot Sounding (T=1, Static Phi=I, M=38 pilots)
    # -------------------------------------------------------------
    np.random.seed(4321)
    P_1 = (1/np.sqrt(2)) * (
        (2 * np.random.binomial(1, 0.5, size=(1, Nt, Total_Pilots)) - 1) +
        1j * (2 * np.random.binomial(1, 0.5, size=(1, Nt, Total_Pilots)) - 1)
    ).astype(np.complex64)
    P_1_gpu = torch.tensor(P_1, device=device)
    P_1_h = torch.conj(torch.transpose(P_1_gpu, -1, -2))

    Y_1_clean = torch.matmul(P_1_h, H_total_herm)
    torch.manual_seed(42)
    Y_1 = Y_1_clean + np.sqrt(noise_var / 2.0) * (torch.randn_like(Y_1_clean) + 1j * torch.randn_like(Y_1_clean))

    # Classical Linear MMSE for T=1
    P_np = P_1_h.cpu().numpy()[0]
    Y_np = Y_1.cpu().numpy()[0]
    A_mmse1 = P_np.conj().T @ P_np + noise_var * np.eye(Nt)
    H_est_1 = np.linalg.solve(A_mmse1, P_np.conj().T @ Y_np)
    nmse_T1_mmse = 10 * np.log10(np.sum(np.abs(H_est_1 - H_total_herm.cpu().numpy()[0])**2) / denom_total)
    print(f"\n[Configuration 1: T=1 Static RIS Sounding (38 pilots)]")
    print(f"  Linear MMSE NMSE: {nmse_T1_mmse:6.2f} dB", flush=True)

    # -----------------------------------------------------------------------
    # Case 2: Multi-Slot Orthogonal Sounding (T=2, Phi_1 = +I, Phi_2 = -I, M=19 each)
    # -----------------------------------------------------------------------
    M_slot2 = Total_Pilots // 2  # 19 pilots per slot
    np.random.seed(4321)
    P_slot = (1/np.sqrt(2)) * (
        (2 * np.random.binomial(1, 0.5, size=(1, Nt, M_slot2)) - 1) +
        1j * (2 * np.random.binomial(1, 0.5, size=(1, Nt, M_slot2)) - 1)
    ).astype(np.complex64)
    P_slot_gpu = torch.tensor(P_slot, device=device)
    P_slot_h = torch.conj(torch.transpose(P_slot_gpu, -1, -2))

    # Measurement Slot 1: Phi_1 = +I  =>  H_1 = D + G H
    Y_s1_clean = torch.matmul(P_slot_h, D_herm + GH_herm)
    torch.manual_seed(101)
    Y_s1 = Y_s1_clean + np.sqrt(noise_var / 2.0) * (torch.randn_like(Y_s1_clean) + 1j * torch.randn_like(Y_s1_clean))

    # Measurement Slot 2: Phi_2 = -I (pi phase shift) => H_2 = D - G H
    Y_s2_clean = torch.matmul(P_slot_h, D_herm - GH_herm)
    torch.manual_seed(102)
    Y_s2 = Y_s2_clean + np.sqrt(noise_var / 2.0) * (torch.randn_like(Y_s2_clean) + 1j * torch.randn_like(Y_s2_clean))

    # Decouple Direct Link D and Cascaded Link G H
    # (Y_s1 + Y_s2)/2 = P^H D + Noise/sqrt(2)
    # (Y_s1 - Y_s2)/2 = P^H (G H) + Noise/sqrt(2)
    Y_D = (Y_s1 + Y_s2) / 2.0
    Y_GH = (Y_s1 - Y_s2) / 2.0

    # Effective noise variance is HALVED: (noise_var / 2) -> +3 dB SNR gain!
    noise_var_decoupled = noise_var / 2.0

    Ps_np = P_slot_h.cpu().numpy()[0]
    A_mmse2 = Ps_np.conj().T @ Ps_np + noise_var_decoupled * np.eye(Nt)
    D_est = np.linalg.solve(A_mmse2, Ps_np.conj().T @ Y_D.cpu().numpy()[0])
    GH_est = np.linalg.solve(A_mmse2, Ps_np.conj().T @ Y_GH.cpu().numpy()[0])
    H_est_2 = D_est + GH_est
    nmse_T2_mmse = 10 * np.log10(np.sum(np.abs(H_est_2 - H_total_herm.cpu().numpy()[0])**2) / denom_total)
    
    nmse_D = 10 * np.log10(np.sum(np.abs(D_est - D_herm.cpu().numpy()[0])**2) / torch.sum(torch.abs(D_herm)**2).item())
    nmse_GH = 10 * np.log10(np.sum(np.abs(GH_est - GH_herm.cpu().numpy()[0])**2) / torch.sum(torch.abs(GH_herm)**2).item())

    print(f"\n[Configuration 2: T=2 Orthogonal Sounding (19 pilots/slot, Hadamard Phase)]")
    print(f"  Decoupled Direct Link (D) NMSE:    {nmse_D:6.2f} dB", flush=True)
    print(f"  Decoupled Cascaded Link (GH) NMSE: {nmse_GH:6.2f} dB", flush=True)
    print(f"  Total Reconstructed Channel NMSE:  {nmse_T2_mmse:6.2f} dB (Gain vs T=1 MMSE: {nmse_T1_mmse - nmse_T2_mmse:+.2f} dB)", flush=True)

    # -----------------------------------------------------------------------
    # Case 3: Beamspace 2D-DFT Sparse Decoupled Estimation
    # -----------------------------------------------------------------------
    # In beamspace, D and GH have distinct spatial signatures!
    D_est_tensor = torch.tensor(D_est[None, ...], device=device, dtype=torch.complex64)
    GH_est_tensor = torch.tensor(GH_est[None, ...], device=device, dtype=torch.complex64)
    
    # Apply Beamspace Subspace Thresholding independently to D and GH
    D_beam = torch.fft.fft2(D_est_tensor, norm='ortho')
    GH_beam = torch.fft.fft2(GH_est_tensor, norm='ortho')
    
    # Threshold noise on each decoupled component
    D_beam_thresh = D_beam.clone()
    D_beam_thresh[torch.abs(D_beam_thresh) < 0.20] = 0.0
    D_sparse = torch.fft.ifft2(D_beam_thresh, norm='ortho')
    
    GH_beam_thresh = GH_beam.clone()
    GH_beam_thresh[torch.abs(GH_beam_thresh) < 0.20] = 0.0
    GH_sparse = torch.fft.ifft2(GH_beam_thresh, norm='ortho')
    
    H_sparse_total = D_sparse + GH_sparse
    nmse_sparse_T2 = 10 * np.log10(torch.sum(torch.abs(H_sparse_total - H_total_herm)**2).item() / denom_total)
    print(f"\n[Configuration 3: T=2 Orthogonal Sounding + Decoupled Beamspace Sparsity]")
    print(f"  Total Reconstructed Channel NMSE:  {nmse_sparse_T2:6.2f} dB (Gain vs T=1 MMSE: {nmse_T1_mmse - nmse_sparse_T2:+.2f} dB)", flush=True)

if __name__ == '__main__':
    main()
