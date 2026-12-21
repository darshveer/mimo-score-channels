#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch, hdf5storage
from torch.utils.data import Dataset
import numpy as np

class Channels(Dataset):
    """MIMO Channels"""

    def __init__(self, seed, config, norm=None):
        # Get spacings
        target_spacings = config.data.spacing_list
        target_channel  = config.data.channel
        # Output channels
        self.channels  = []
        self.spacings  = np.copy(target_spacings)
        self.filenames = []
        
        # For each spacing
        for spacing in target_spacings:
            # Get local filename
            filename = './data/%s_Nt64_Nr16_ULA%.2f_seed%d.mat' % (
                target_channel, spacing, seed)
            # Log
            self.filenames.append(filename)
        
            # Preload file and serialize
            contents = hdf5storage.loadmat(filename)
            channels = np.asarray(contents['output_h'], dtype=np.complex64)
        
            # Use only first subcarrier of each symbol
            self.channels.append(channels[:, 0])
                
        # Convert to array
        self.channels = np.asarray(self.channels)
        self.channels = np.reshape(self.channels,
               (-1, self.channels.shape[-2], self.channels.shape[-1]))
            
        # Normalize
        if type(norm) == list:
            self.mean = norm[0]
            self.std  = norm[1]
        elif norm == 'entrywise':
            self.mean = np.mean(self.channels, axis=0)
            self.std  = np.std(self.channels, axis=0)
        elif norm == 'global':
            self.mean = 0.
            self.std  = np.std(self.channels)
            
        # Generate random QPSK pilots
        self.pilots = 1/np.sqrt(2) * (2 * np.random.binomial(1, 0.5, size=(
            self.channels.shape[0], config.data.image_size[1], config.data.num_pilots)) - 1 + \
                1j * (2 * np.random.binomial(1, 0.5, size=(
            self.channels.shape[0], config.data.image_size[1], config.data.num_pilots)) - 1))
            
        # Complex noise power
        self.noise_power = 1/np.sqrt(2) * config.data.noise_std
            
    def __len__(self):
        return len(self.channels)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        # Normalize
        H_cplx = self.channels[idx]
        H_cplx_norm = (H_cplx - self.mean) / self.std
        
        # Convert to reals
        H_real_norm = \
            np.stack((np.real(H_cplx_norm), np.imag(H_cplx_norm)), axis=0)
        
        # Get complex pilots and create noisy Y
        P = self.pilots[idx]
        Y = np.matmul(H_cplx, P)
        N = self.noise_power * (np.random.normal(size=Y.shape) + \
                                1j * np.random.normal(size=Y.shape))
        Y = Y + N
        
        # Compute largest eigenvalue of normal operator
        eigvals = np.real(
            np.linalg.eigvals(np.matmul(
                P, np.conj(P.T))))
        
        # Also get Hermitian H, real-viewed
        H_herm      = np.conj(np.transpose(H_cplx))
        H_herm_norm = np.conj(np.transpose(H_cplx_norm))
        H_real_herm_norm = \
            np.stack((np.real(H_herm_norm), np.imag(H_herm_norm)), axis=0)

        # And more Hermitians
        P_herm = np.conj(np.transpose(P))
        Y_herm = np.conj(np.transpose(Y))

        sample = {'H': H_real_norm.astype(np.float32),
                  'H_herm': H_real_herm_norm.astype(np.float32),
                  'H_herm_cplx': H_herm.astype(np.complex64),
                  'P': self.pilots[idx].astype(np.complex64),
                  'P_herm': P_herm.astype(np.complex64),
                  'Y': Y.astype(np.complex64),
                  'Y_herm': Y_herm.astype(np.complex64),
                  'eig1': eigvals[0].astype(np.float32),
                  'sigma_n': self.noise_power.astype(np.float32),
                  'idx': int(idx)}
        return sample


class RISChannels(Dataset):
    """
    Dataset loader for SimRIS physical channel matrices:
      D: Direct channel (Nr x Nt x Nsym) = (16 x 64 x 10000)
      G: RIS-to-Rx channel (Nr x N x Nsym) = (16 x 64 x 10000)
      H: Tx-to-RIS channel (N x Nt x Nsym) = (64 x 64 x 10000)
    
    Supports 'total' (D + G@Phi@H), 'cascaded' (G@Phi@H), and 'direct' (D) modes.
    Supports 'spatial' and 'beamspace' (unitary 2D spatial DFT) domains.
    """
    _CACHE = {}

    def __init__(self, mat_path, split='train', train_ratio=0.90, channel_mode='total', 
                 domain='spatial', seed=1234, norm='global', num_pilots=38, noise_std=0.0, phi=None):
        super().__init__()
        self.domain = domain
        mat_key = str(mat_path)
        if mat_key in RISChannels._CACHE:
            D, G, H = RISChannels._CACHE[mat_key]
        else:
            try:
                import scipy.io
                data = scipy.io.loadmat(mat_key)
            except Exception:
                import h5py
                data = {}
                with h5py.File(mat_key, 'r') as f:
                    for k in ['D', 'G', 'H']:
                        data[k] = np.array(f[k])
            
            # In MATLAB export: D is (16, 64, 10000), G is (16, 64, 10000), H is (64, 64, 10000)
            # Transpose to (Nsym, Nr, Nt) for batch operations
            D = np.transpose(data['D'], (2, 0, 1))  # (10000, 16, 64)
            G = np.transpose(data['G'], (2, 0, 1))  # (10000, 16, 64)
            H = np.transpose(data['H'], (2, 0, 1))  # (10000, 64, 64)
            RISChannels._CACHE[mat_key] = (D, G, H)
        
        # RIS phase shift configuration Phi (N x N)
        N_ris = G.shape[-1]  # 64
        if phi is None:
            cascaded = np.matmul(G, H)
        elif phi == 'random':
            np.random.seed(seed)
            theta = np.random.uniform(0, 2 * np.pi, size=N_ris)
            Phi = np.diag(np.exp(1j * theta)).astype(np.complex64)
            cascaded = np.matmul(G @ Phi, H)
        elif isinstance(phi, np.ndarray):
            cascaded = np.matmul(G @ phi, H)
        else:
            cascaded = np.matmul(G, H)

        if channel_mode == 'total':
            channels = D + cascaded
        elif channel_mode == 'cascaded':
            channels = cascaded
        elif channel_mode == 'direct':
            channels = D
        else:
            raise ValueError(f"Unknown channel_mode '{channel_mode}'. Must be 'total', 'cascaded', or 'direct'.")
        
        channels = channels.astype(np.complex64)
        n_total = len(channels)
        n_train = int(n_total * train_ratio)
        
        np.random.seed(seed)
        indices = np.random.permutation(n_total)
        train_idx = indices[:n_train]
        test_idx = indices[n_train:]
        
        if split == 'train':
            self.channels = channels[train_idx]
        elif split in ['val', 'test']:
            self.channels = channels[test_idx]
        else:
            self.channels = channels
            
        # Normalization
        if isinstance(norm, (list, tuple)):
            self.mean = norm[0]
            self.std = norm[1]
        elif norm == 'global':
            self.mean = 0.0
            self.std = float(np.std(self.channels))
        elif norm == 'entrywise':
            self.mean = np.mean(self.channels, axis=0)
            self.std = np.std(self.channels, axis=0)
        else:
            self.mean = 0.0
            self.std = 1.0
            
        Nt = self.channels.shape[-1]  # 64
        self.num_pilots = num_pilots
        np.random.seed(seed + (0 if split == 'train' else 999))
        self.pilots = (1 / np.sqrt(2)) * (
            (2 * np.random.binomial(1, 0.5, size=(len(self.channels), Nt, num_pilots)) - 1) +
            1j * (2 * np.random.binomial(1, 0.5, size=(len(self.channels), Nt, num_pilots)) - 1)
        ).astype(np.complex64)
        self.noise_power = (1 / np.sqrt(2)) * noise_std

    def __len__(self):
        return len(self.channels)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        H_cplx = self.channels[idx]

        P = self.pilots[idx]
        Y = np.matmul(H_cplx, P)
        N = self.noise_power * (np.random.normal(size=Y.shape) + 1j * np.random.normal(size=Y.shape))
        Y = Y + N

        H_herm = np.conj(np.transpose(H_cplx))
        P_herm = np.conj(np.transpose(P))
        Y_herm = np.conj(np.transpose(Y))

        if self.domain == 'beamspace':
            # Unitary 2D spatial discrete Fourier transform
            H_herm_proc = np.fft.fft2(H_herm, norm='ortho')
            H_proc = np.fft.fft2(H_cplx, norm='ortho')
        else:
            H_herm_proc = H_herm
            H_proc = H_cplx

        H_proc_norm = (H_proc - self.mean) / (self.std + 1e-12)
        H_herm_proc_norm = (H_herm_proc - self.mean) / (self.std + 1e-12)

        H_real_norm = np.stack((np.real(H_proc_norm), np.imag(H_proc_norm)), axis=0)
        H_real_herm_norm = np.stack((np.real(H_herm_proc_norm), np.imag(H_herm_proc_norm)), axis=0)

        return {
            'H': H_real_norm.astype(np.float32),
            'H_herm': H_real_herm_norm.astype(np.float32),
            'H_herm_cplx': H_herm.astype(np.complex64),
            'P': P.astype(np.complex64),
            'P_herm': P_herm.astype(np.complex64),
            'Y': Y.astype(np.complex64),
            'Y_herm': Y_herm.astype(np.complex64),
            'idx': int(idx)
        }