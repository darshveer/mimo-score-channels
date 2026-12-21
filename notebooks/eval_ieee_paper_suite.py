import os
import sys
import time
import json
import math
from pathlib import Path
import scipy.io
import scipy.linalg
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
from ncsnv2.models.ncsnv2 import NCSNv2Deepest

OUT_DIR = PROJECT_ROOT / "dual_domain_evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "ieee_paper_suite_results.json"

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GaussianFourierProjection(nn.Module):
    def __init__(self, embed_dim=256, scale=16.0):
        super().__init__()
        self.register_buffer("W", torch.randn(embed_dim // 2) * scale)

    def forward(self, sigma):
        x = torch.log(sigma)[:, None] * self.W[None, :] * 2 * math.pi
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)


class ResidualBlockContinuous(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim, resample=None, dilation=1, num_groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=min(num_groups, in_ch), num_channels=in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(num_groups=min(num_groups, out_ch), num_channels=out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=dilation, dilation=dilation)
        self.cond_proj = nn.Linear(cond_dim, 2 * out_ch)
        self.act = nn.SiLU()
        if resample == "down" and dilation > 1:
            self.skip = nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation)
            self._pool = None
        elif resample == "down":
            self.skip = nn.Conv2d(in_ch, out_ch, 1)
            self._pool = nn.AvgPool2d(2)
        else:
            self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
            self._pool = None

    def forward(self, x, temb):
        h = self.conv1(self.act(self.norm1(x)))
        scale, shift = self.cond_proj(self.act(temb)).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.act(h))
        if self._pool is not None:
            h = self._pool(h)
            shortcut = self._pool(self.skip(x))
        else:
            shortcut = self.skip(x)
        return h + shortcut


class _CondRCU(nn.Module):
    def __init__(self, features, cond_dim, num_groups=8):
        super().__init__()
        self.norm = nn.GroupNorm(min(num_groups, features), features)
        self.conv = nn.Conv2d(features, features, 3, padding=1)
        self.cond = nn.Linear(cond_dim, 2 * features)
        self.act = nn.SiLU()

    def forward(self, x, temb):
        scale, shift = self.cond(self.act(temb)).chunk(2, dim=1)
        h = self.norm(x) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        return x + self.conv(self.act(h))


class _RefineBlock(nn.Module):
    def __init__(self, in_channels_list, out_ch, cond_dim, start=False, end=False, num_groups=8):
        super().__init__()
        self.adapt = nn.ModuleList([nn.Conv2d(ic, out_ch, 1) for ic in in_channels_list])
        self.rcu1 = _CondRCU(out_ch, cond_dim, num_groups)
        self.rcu2 = _CondRCU(out_ch, cond_dim, num_groups)

    def forward(self, xs, target_size, temb):
        h = 0
        for x, ad in zip(xs, self.adapt):
            y = ad(x)
            if y.shape[2:] != torch.Size(target_size):
                y = F.interpolate(y, size=target_size, mode="bilinear", align_corners=False)
            h = h + y
        return self.rcu2(self.rcu1(h, temb), temb)


class NCSNppLite(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        in_ch = getattr(config.data, "channels", 2)
        ngf = getattr(config.model, "ngf", 32)
        f_dim = getattr(config.model, "fourier_dim", 256)
        num_groups = getattr(config.model, "num_groups", 8)
        self.fourier = GaussianFourierProjection(embed_dim=f_dim)
        self.embed_mlp = nn.Sequential(nn.Linear(f_dim, f_dim * 2), nn.SiLU(), nn.Linear(f_dim * 2, f_dim * 2))
        cond_dim = f_dim * 2
        self.begin_conv = nn.Conv2d(in_ch, ngf, 3, padding=1)

        def res(ic, oc, resample=None, dilation=1):
            return ResidualBlockContinuous(ic, oc, cond_dim, resample=resample, dilation=dilation, num_groups=num_groups)

        self.enc1 = nn.ModuleList([res(ngf, ngf), res(ngf, ngf)])
        self.enc2 = nn.ModuleList([res(ngf, 2 * ngf, "down"), res(2 * ngf, 2 * ngf)])
        self.enc3 = nn.ModuleList([res(2 * ngf, 2 * ngf, "down"), res(2 * ngf, 2 * ngf)])
        self.enc31 = nn.ModuleList([res(2 * ngf, 2 * ngf, "down"), res(2 * ngf, 2 * ngf)])
        self.enc4 = nn.ModuleList([res(2 * ngf, 4 * ngf, "down", 2), res(4 * ngf, 4 * ngf, dilation=2)])
        self.enc5 = nn.ModuleList([res(4 * ngf, 4 * ngf, "down", 4), res(4 * ngf, 4 * ngf, dilation=4)])
        self.dec5 = _RefineBlock([4 * ngf], 4 * ngf, cond_dim, start=True)
        self.dec4 = _RefineBlock([4 * ngf, 4 * ngf], 2 * ngf, cond_dim)
        self.dec31 = _RefineBlock([2 * ngf, 2 * ngf], 2 * ngf, cond_dim)
        self.dec3 = _RefineBlock([2 * ngf, 2 * ngf], 2 * ngf, cond_dim)
        self.dec2 = _RefineBlock([2 * ngf, 2 * ngf], ngf, cond_dim)
        self.dec1 = _RefineBlock([ngf, ngf], ngf, cond_dim, end=True)
        self.out_norm = nn.GroupNorm(min(num_groups, ngf), ngf)
        self.out_act = nn.SiLU()
        self.end_conv = nn.Conv2d(ngf, in_ch, 3, padding=1)

    def _run_block(self, block, x, temb):
        for layer in block:
            x = layer(x, temb)
        return x

    def forward(self, x, sigma):
        temb = self.embed_mlp(self.fourier(sigma))
        h = self.begin_conv(x)
        e1 = self._run_block(self.enc1, h, temb)
        e2 = self._run_block(self.enc2, e1, temb)
        e3 = self._run_block(self.enc3, e2, temb)
        e31 = self._run_block(self.enc31, e3, temb)
        e4 = self._run_block(self.enc4, e31, temb)
        e5 = self._run_block(self.enc5, e4, temb)
        r5 = self.dec5([e5], e5.shape[2:], temb)
        r4 = self.dec4([e4, r5], e4.shape[2:], temb)
        r31 = self.dec31([e31, r4], e31.shape[2:], temb)
        r3 = self.dec3([e3, r31], e3.shape[2:], temb)
        r2 = self.dec2([e2, r3], e2.shape[2:], temb)
        out = self.dec1([e1, r2], e1.shape[2:], temb)
        out = self.end_conv(self.out_act(self.out_norm(out)))
        return out / sigma.view(x.shape[0], *([1] * (x.dim() - 1)))


def run_omp(A, Y, F_Nr, max_iter=6):
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    H_b_est = np.zeros((N, L), dtype=np.complex64)
    for k in range(L):
        y_k = Y_b[:, k]
        res = y_k.copy()
        supp = []
        h_sub = np.zeros(0, dtype=np.complex64)
        for _ in range(max_iter):
            proj = np.abs(A.conj().T @ res)
            best_idx = int(np.argmax(proj))
            if best_idx in supp:
                break
            supp.append(best_idx)
            A_sub = A[:, supp]
            h_sub, *_ = np.linalg.lstsq(A_sub, y_k, rcond=None)
            res = y_k - A_sub @ h_sub
        if len(supp) > 0:
            H_b_est[supp, k] = h_sub
    return np.fft.ifft2(H_b_est, norm="ortho")


def run_somp(A, Y, F_Nr, max_iter=6):
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    H_b_est = np.zeros((N, L), dtype=np.complex64)
    res = Y_b.copy()
    supp = []
    H_sub = np.zeros((0, L), dtype=np.complex64)
    for _ in range(max_iter):
        proj = np.sum(np.abs(A.conj().T @ res) ** 2, axis=1)
        best_idx = int(np.argmax(proj))
        if best_idx in supp:
            break
        supp.append(best_idx)
        A_sub = A[:, supp]
        H_sub, *_ = np.linalg.lstsq(A_sub, Y_b, rcond=None)
        res = Y_b - A_sub @ H_sub
    if len(supp) > 0:
        H_b_est[supp, :] = H_sub
    return np.fft.ifft2(H_b_est, norm="ortho")


def run_msbl(A, Y, F_Nr, noise_var, estimate_sigma=False, max_iter=150, tol=1e-5):
    Y_b = Y @ F_Nr
    M, N = A.shape
    L = Y.shape[1]
    gamma = np.ones(N, dtype=np.float64)
    sigma2 = float(noise_var) if not estimate_sigma else float(max(np.var(Y_b) * 0.1, 1e-6))
    it_used = 0
    mu = np.zeros((N, L), dtype=np.complex128)
    for it in range(max_iter):
        it_used = it + 1
        gamma_old = gamma.copy()
        AG = A * gamma[None, :]
        Phi_y = AG @ A.conj().T + sigma2 * np.eye(M)
        try:
            Phi_inv = np.linalg.pinv(Phi_y)
        except Exception:
            break
        mu = (A.conj().T @ Phi_inv @ Y_b) * gamma[:, None]
        AH_Phi_A = np.sum(A.conj() * (Phi_inv @ A), axis=0).real
        diag_Sigma = np.maximum(gamma - (gamma ** 2) * AH_Phi_A, 0.0)
        gamma = np.mean(np.abs(mu) ** 2, axis=1) + diag_Sigma
        gamma = np.maximum(gamma, 1e-12)
        if estimate_sigma:
            res = Y_b - A @ mu
            tr_term = np.maximum(M - sigma2 * np.trace(Phi_inv).real, 0.0)
            sigma2 = (np.sum(np.abs(res) ** 2) + L * sigma2 * tr_term) / (M * L)
            sigma2 = float(np.maximum(sigma2, 1e-8))
        if np.max(np.abs(gamma - gamma_old)) / (np.max(gamma_old) + 1e-12) < tol:
            break
    return np.fft.ifft2(mu, norm="ortho"), it_used


def save_results(results):
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)


def nmse_stats(H_est, H_true):
    if torch.is_tensor(H_est):
        num = torch.sum(torch.abs(H_est - H_true) ** 2, dim=(-2, -1)).cpu().numpy()
        den = torch.sum(torch.abs(H_true) ** 2, dim=(-2, -1)).cpu().numpy()
    else:
        num = np.sum(np.abs(H_est - H_true) ** 2, axis=(-2, -1))
        den = np.sum(np.abs(H_true) ** 2, axis=(-2, -1))
    lin = num / (den + 1e-12)
    db_per_ch = 10.0 * np.log10(lin + 1e-12)
    return {
        "agg_db": float(10.0 * np.log10(np.mean(lin))),
        "mean_db": float(np.mean(db_per_ch)),
        "std_db": float(np.std(db_per_ch)),
        "median_db": float(np.median(db_per_ch)),
    }


def run_diffusion_batched(
    beam_model,
    spatial_model,
    P_all,
    Y_all,
    noise_vars,
    w_beam_all,
    mode="beamspace",
    lambda_shrink_all=1.0,
    alpha_step=3e-11,
    beta_noise=0.01,
    steps_each=3,
    start_idx=0,
    init_x=None,
    ode_stride=4,
    max_batch=450,
    seed=100,
):
    N = P_all.shape[0]
    sigmas_list = beam_model.sigmas.detach().cpu().tolist()
    sigma_end = sigmas_list[-1]
    num_sigmas = len(sigmas_list)

    est_chunks = []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_total_0 = time.perf_counter()

    with torch.inference_mode():
        for b0 in range(0, N, max_batch):
            b1 = min(b0 + max_batch, N)
            B = b1 - b0
            P_b = P_all[b0:b1]
            P_h_b = torch.conj(torch.transpose(P_b, -1, -2))
            Y_b = Y_all[b0:b1]
            nv_b = noise_vars[b0:b1].view(B, 1, 1)
            wb_b = w_beam_all[b0:b1].view(B, 1, 1)
            if torch.is_tensor(lambda_shrink_all):
                lam_b = lambda_shrink_all[b0:b1].view(B, 1, 1)
            else:
                lam_b = float(lambda_shrink_all)

            torch.manual_seed(seed + b0)
            if init_x is not None:
                cur = init_x[b0:b1].clone()
            else:
                cur = (torch.randn(B, P_b.shape[1], Y_b.shape[2], device=device) +
                       1j * torch.randn(B, P_b.shape[1], Y_b.shape[2], device=device)) / math.sqrt(2.0)

            labels_all = torch.arange(num_sigmas, device=device, dtype=torch.long).unsqueeze(1).expand(num_sigmas, B)
            inv_sqrt2 = 1.0 / math.sqrt(2.0)

            if mode == "pnp":
                ptp = torch.matmul(P_b, P_h_b)
                eye_nt = torch.eye(P_b.shape[1], device=device, dtype=torch.complex64).unsqueeze(0)

            if mode == "ode":
                sub_indices = list(range(0, num_sigmas, ode_stride))
                if sub_indices[-1] != num_sigmas - 1:
                    sub_indices.append(num_sigmas - 1)
                for idx in range(len(sub_indices) - 1):
                    s_c = sub_indices[idx]
                    s_n = sub_indices[idx + 1]
                    sig_c = sigmas_list[s_c]
                    sig_n = sigmas_list[s_n]
                    lab = labels_all[s_c]
                    cr = torch.view_as_real(cur).permute(0, 3, 1, 2).contiguous()
                    sr = beam_model(cr, lab)
                    sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
                    cur_sp = torch.fft.ifft2(cur, norm="ortho")
                    sp_grad = torch.matmul(P_b, torch.matmul(P_h_b, cur_sp) - Y_b)
                    beam_grad = torch.fft.fft2(sp_grad, norm="ortho")
                    total_score = sc - beam_grad / (nv_b + sig_c * sig_c)
                    cur = cur + 0.5 * (sig_c * sig_c - sig_n * sig_n) * total_score
                est_chunks.append(torch.fft.ifft2(cur, norm="ortho"))
                continue

            has_spatial_fusion = (mode == "fused") and bool(torch.any(wb_b < 1.0).item())
            for s_idx in range(start_idx, num_sigmas):
                sig = sigmas_list[s_idx]
                sig2 = sig * sig
                lab = labels_all[s_idx]
                a = alpha_step * (sig / sigma_end) ** 2
                noise_scale = math.sqrt(2.0 * a * beta_noise) * inv_sqrt2

                for _ in range(steps_each):
                    if mode == "spatial":
                        cr = torch.view_as_real(cur).permute(0, 3, 1, 2).contiguous()
                        sr = spatial_model(cr, lab)
                        sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
                        mg = torch.matmul(P_b, torch.matmul(P_h_b, cur) - Y_b)
                        gn = noise_scale * (torch.randn_like(cur) + 1j * torch.randn_like(cur))
                        cur = cur + a * (sc - mg / (nv_b + sig2)) + gn

                    elif mode == "dps":
                        cr = torch.view_as_real(cur).permute(0, 3, 1, 2).contiguous()
                        sr = spatial_model(cr, lab)
                        sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
                        x0_hat = cur + sig2 * sc
                        mg = torch.matmul(P_b, torch.matmul(P_h_b, x0_hat) - Y_b)
                        gn = noise_scale * (torch.randn_like(cur) + 1j * torch.randn_like(cur))
                        cur = cur + a * (sc - mg / (nv_b + sig2)) + gn

                    elif mode == "pnp":
                        cr = torch.view_as_real(cur).permute(0, 3, 1, 2).contiguous()
                        sr = spatial_model(cr, lab)
                        sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
                        gn = noise_scale * (torch.randn_like(cur) + 1j * torch.randn_like(cur))
                        prop = cur + a * sc + gn
                        lam_pnp = nv_b / (sig2 + 1e-7)
                        cur = torch.linalg.solve(ptp + lam_pnp * eye_nt, torch.matmul(P_b, Y_b) + lam_pnp * prop)

                    else:
                        cr_b = torch.view_as_real(cur).permute(0, 3, 1, 2).contiguous()
                        sr_b = beam_model(cr_b, lab)
                        sc_b = torch.view_as_complex(sr_b.permute(0, 2, 3, 1).contiguous())

                        cur_sp = torch.fft.ifft2(cur, norm="ortho")
                        if has_spatial_fusion:
                            cr_s = torch.view_as_real(cur_sp).permute(0, 3, 1, 2).contiguous()
                            sr_s = spatial_model(cr_s, lab)
                            sc_s = torch.view_as_complex(sr_s.permute(0, 2, 3, 1).contiguous())
                            sc_tot = wb_b * sc_b + (1.0 - wb_b) * torch.fft.fft2(sc_s, norm="ortho")
                        else:
                            sc_tot = sc_b

                        sp_grad = torch.matmul(P_b, torch.matmul(P_h_b, cur_sp) - Y_b)
                        beam_grad = torch.fft.fft2(sp_grad, norm="ortho")
                        denom = (nv_b * 0.5 + sig2) if mode == "old_kink_beam" else (nv_b + sig2)
                        gn = noise_scale * (torch.randn_like(cur) + 1j * torch.randn_like(cur))
                        cur = cur + a * (sc_tot - beam_grad / denom) + gn

                        thresh_val = lam_b * a * wb_b
                        mag = torch.abs(cur)
                        cur = cur * (torch.clamp(mag - thresh_val, min=0.0) / (mag + 1e-12))

            if mode in ("spatial", "dps", "pnp"):
                est_chunks.append(cur)
            else:
                est_chunks.append(torch.fft.ifft2(cur, norm="ortho"))

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_total_0
    vram_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"    [GPU {mode}] B={N} finished in {elapsed:.1f}s ({elapsed/N:.2f}s/ch) | Peak VRAM={vram_gb:.2f} GB", flush=True)
    return torch.cat(est_chunks, dim=0), elapsed, vram_gb


def main():
    N_test = 10
    print(f"=== Max-VRAM Mega-Batched IEEE Verification Suite (N={N_test}, 8GB VRAM) ===", flush=True)
    results = {"meta": {"gpu": torch.cuda.get_device_name(0), "n_test": N_test, "n_ood": N_test, "nt": 64, "nr": 16, "m_pilots": 38}}

    s_ckpt = torch.load(PROJECT_ROOT / "models" / "score" / "RIS-Total" / "final_model.pt", map_location=device)
    spatial_model = NCSNv2Deepest(s_ckpt["config"]).to(device).eval()
    spatial_model.load_state_dict(s_ckpt["model_state"])

    b_ckpt = torch.load(PROJECT_ROOT / "models" / "score" / "RIS-Beamspace" / "final_model.pt", map_location=device)
    beam_model = NCSNv2Deepest(b_ckpt["config"]).to(device).eval()
    beam_model.load_state_dict(b_ckpt["model_state"])

    sde_ckpt = torch.load(PROJECT_ROOT / "models" / "score_sde" / "CDL-C" / "final_model.pt", map_location=device)
    sde_model = NCSNppLite(sde_ckpt["config"]).to(device).eval()
    sde_model.load_state_dict(sde_ckpt["model_state"])

    # -----------------------------------------------------------------------
    # PART 1: Dataset Physics & Checkpoint Logs
    # -----------------------------------------------------------------------
    print("\n[Part 1] Dataset physics, energy compaction, and training logs...", flush=True)
    mat_in = scipy.io.loadmat(str(PROJECT_ROOT / "RIS_Channels.mat"))
    D_in = np.transpose(mat_in["D"], (2, 0, 1))
    G_in = np.transpose(mat_in["G"], (2, 0, 1))
    H_in = np.transpose(mat_in["H"], (2, 0, 1))
    ch_in = (D_in + np.matmul(G_in, H_in)).astype(np.complex64)

    np.random.seed(1234)
    perm_in = np.random.permutation(len(ch_in))
    train_std = float(np.std(ch_in[perm_in[:9000]]))

    R_HH = np.zeros((64, 64), dtype=np.complex64)
    for ch in ch_in[perm_in[:2000]]:
        hm = np.conj(ch.T) / train_std
        R_HH += (hm @ hm.conj().T) / 2000.0

    ch_in_herm = np.conj(np.transpose(ch_in, (0, 2, 1)))
    beam_in = np.fft.fft2(ch_in_herm, norm="ortho")
    pwr_in = np.sort(np.abs(beam_in).reshape(len(ch_in), -1) ** 2, axis=1)[:, ::-1]
    cum_in = np.mean(np.cumsum(pwr_in, axis=1) / np.sum(pwr_in, axis=1, keepdims=True), axis=0)

    GH_in = np.matmul(G_in, H_in)
    p_D = float(np.mean(np.abs(D_in) ** 2))
    p_G = float(np.mean(np.abs(G_in) ** 2))
    p_H = float(np.mean(np.abs(H_in) ** 2))
    p_GH = float(np.mean(np.abs(GH_in) ** 2))

    mat_ood = scipy.io.loadmat(str(PROJECT_ROOT / "RIS_Channels_OOD_UMi.mat"))
    D_ood = np.transpose(mat_ood["D"], (2, 0, 1))
    G_ood = np.transpose(mat_ood["G"], (2, 0, 1))
    H_ood = np.transpose(mat_ood["H"], (2, 0, 1))
    ch_ood = (D_ood + np.matmul(G_ood, H_ood)).astype(np.complex64)
    ood_std = float(np.std(ch_ood))

    ch_ood_herm = np.conj(np.transpose(ch_ood, (0, 2, 1)))
    beam_ood = np.fft.fft2(ch_ood_herm, norm="ortho")
    pwr_ood = np.sort(np.abs(beam_ood).reshape(len(ch_ood), -1) ** 2, axis=1)[:, ::-1]
    cum_ood = np.mean(np.cumsum(pwr_ood, axis=1) / np.sum(pwr_ood, axis=1, keepdims=True), axis=0)

    sp_pwr_in = np.sort(np.abs(ch_in_herm).reshape(len(ch_in), -1) ** 2, axis=1)[:, ::-1]
    sp_cum_in = np.mean(np.cumsum(sp_pwr_in, axis=1) / np.sum(sp_pwr_in, axis=1, keepdims=True), axis=0)

    b_tl = np.array(b_ckpt["train_loss"])
    b_ep_train = [float(np.mean(b_tl[i * 35:(i + 1) * 35])) for i in range(len(b_tl) // 35)]
    s_tl = np.array(s_ckpt["train_loss"])
    s_ep_train = [float(np.mean(s_tl[i * 35:(i + 1) * 35])) for i in range(len(s_tl) // 35)]

    results["part1_physics"] = {
        "indoor_n_ris": int(G_in.shape[-1]),
        "ood_n_ris": int(G_ood.shape[-1]),
        "indoor_std": train_std,
        "ood_std": ood_std,
        "link_powers": {"D": p_D, "G": p_G, "H": p_H, "GH": p_GH, "D_over_GH_db": float(10 * np.log10(p_D / p_GH))},
        "compaction_k": [1, 5, 10, 22, 32, 64, 128, 256, 512, 1024],
        "beam_indoor_cum": [float(cum_in[k - 1]) for k in [1, 5, 10, 22, 32, 64, 128, 256, 512, 1024]],
        "beam_ood_cum": [float(cum_ood[k - 1]) for k in [1, 5, 10, 22, 32, 64, 128, 256, 512, 1024]],
        "spatial_indoor_cum": [float(sp_cum_in[k - 1]) for k in [1, 5, 10, 22, 32, 64, 128, 256, 512, 1024]],
        "beam_cum_curve_200": [float(cum_in[k]) for k in range(200)],
        "ood_cum_curve_200": [float(cum_ood[k]) for k in range(200)],
        "spatial_cum_curve_200": [float(sp_cum_in[k]) for k in range(200)],
        "params": {
            "ncsnv2": sum(v.numel() for v in beam_model.state_dict().values()),
            "ncsnpp_lite": sum(v.numel() for v in sde_model.state_dict().values()),
        },
        "beam_train_epoch_loss": b_ep_train,
        "beam_val_loss": [float(x) for x in b_ckpt["val_loss"]],
        "spatial_train_epoch_loss": s_ep_train,
    }
    save_results(results)

    Nt, Nr, M = 64, 16, 38
    H_test_np = np.conj(np.transpose(ch_in[perm_in[9000:9000 + N_test]], (0, 2, 1))) / train_std
    H_ood_np = np.conj(np.transpose(ch_ood[:N_test], (0, 2, 1))) / ood_std

    np.random.seed(4321)
    P_all_np = (1.0 / np.sqrt(2.0)) * (
        (2 * np.random.binomial(1, 0.5, size=(N_test, Nt, M)) - 1) +
        1j * (2 * np.random.binomial(1, 0.5, size=(N_test, Nt, M)) - 1)
    ).astype(np.complex64)

    F_Nt = scipy.linalg.dft(Nt) / np.sqrt(Nt)
    F_Nr = scipy.linalg.dft(Nr) / np.sqrt(Nr)

    # -----------------------------------------------------------------------
    # Build ALL datasets for Parts 3, 4, 5 upfront (Classical + CS run in <5s!)
    # -----------------------------------------------------------------------
    snr_list = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    p_snrs = [-10.0, 0.0, 10.0, 20.0, 30.0]
    j_angles = [0.0, 4.0, 8.0, 12.0, 16.0, 20.0]
    nv15 = 10 ** (-15.0 / 10.0) * Nt

    print("\n[Part 3 & 4 & 5 Prep] Running Classical + CS baselines (LS, LMMSE, OMP, SOMP, MMV-SBL)...", flush=True)
    # Indoor Clean
    P_in_s, Y_in_s, H_in_s, nv_in_s, snr_in_s = [], [], [], [], []
    classical = {k: [] for k in ["ls", "lmmse", "omp", "somp", "sbl_oracle", "sbl_fair_em"]}
    for s_idx, snr in enumerate(snr_list):
        nv = 10 ** (-snr / 10.0) * Nt
        ls_e, mm_e, omp_e, somp_e, so_e, sf_e = [], [], [], [], [], []
        for i in range(N_test):
            Pi = P_all_np[i]; Pi_h = Pi.conj().T; Ai = Pi_h @ F_Nt.conj().T; Hi = H_test_np[i]
            np.random.seed(int(10000 + s_idx * 100 + i))
            Yi = Pi_h @ Hi + np.sqrt(nv / 2.0) * (np.random.randn(M, Nr) + 1j * np.random.randn(M, Nr))
            P_in_s.append(Pi); Y_in_s.append(Yi); H_in_s.append(Hi); nv_in_s.append(nv); snr_in_s.append(snr)
            ls_e.append(Pi @ Yi)
            mm_e.append((R_HH @ Pi @ np.linalg.inv(Pi_h @ R_HH @ Pi + nv * np.eye(M))) @ Yi)
            omp_e.append(run_omp(Ai, Yi, F_Nr, 6))
            somp_e.append(run_somp(Ai, Yi, F_Nr, 6))
            so_e.append(run_msbl(Ai, Yi, F_Nr, nv, False)[0])
            sf_e.append(run_msbl(Ai, Yi, F_Nr, nv, True)[0])
        for key, arr in [("ls", ls_e), ("lmmse", mm_e), ("omp", omp_e), ("somp", somp_e), ("sbl_oracle", so_e), ("sbl_fair_em", sf_e)]:
            classical[key].append(nmse_stats(np.stack(arr, 0), H_test_np))

    # OOD UMi
    Po_s, Yo_s, Ho_s, nvo_s = [], [], [], []
    ood_class = {k: [] for k in ["ls", "lmmse", "sbl_fair_em"]}
    for s_idx, snr in enumerate(snr_list):
        nv = 10 ** (-snr / 10.0) * Nt
        ls_e, mm_e, sf_e = [], [], []
        for i in range(N_test):
            Pi = P_all_np[i]; Pi_h = Pi.conj().T; Ai = Pi_h @ F_Nt.conj().T; Hi = H_ood_np[i]
            np.random.seed(int(20000 + s_idx * 100 + i))
            Yi = Pi_h @ Hi + np.sqrt(nv / 2.0) * (np.random.randn(M, Nr) + 1j * np.random.randn(M, Nr))
            Po_s.append(Pi); Yo_s.append(Yi); Ho_s.append(Hi); nvo_s.append(nv)
            ls_e.append(Pi @ Yi)
            mm_e.append((R_HH @ Pi @ np.linalg.inv(Pi_h @ R_HH @ Pi + nv * np.eye(M))) @ Yi)
            sf_e.append(run_msbl(Ai, Yi, F_Nr, nv, True)[0])
        for key, arr in [("ls", ls_e), ("lmmse", mm_e), ("sbl_fair_em", sf_e)]:
            ood_class[key].append(nmse_stats(np.stack(arr, 0), H_ood_np))

    # Perturbations
    def apply_jitter(H_arr, deg):
        if deg <= 0:
            return H_arr.copy()
        rad = np.deg2rad(deg)
        out = np.empty_like(H_arr)
        for i in range(len(H_arr)):
            np.random.seed(5000 + int(deg * 10) + i)
            tx_p = np.random.normal(0, rad, size=(Nt,))
            rx_p = np.random.normal(0, rad, size=(Nr,))
            out[i] = (np.exp(1j * tx_p)[:, None]) * H_arr[i] * (np.exp(-1j * rx_p)[None, :])
        return out

    def apply_diffuse(H_arr, rho):
        out = np.empty_like(H_arr)
        for i in range(len(H_arr)):
            np.random.seed(7000 + i)
            hd = (np.random.randn(Nt, Nr) + 1j * np.random.randn(Nt, Nr)) / np.sqrt(2.0)
            hd = hd * np.sqrt(np.mean(np.abs(H_arr[i]) ** 2))
            out[i] = np.sqrt(1.0 - rho) * H_arr[i] + np.sqrt(rho) * hd
        return out

    def build_cases(H_arr, snrs_p, seed_base):
        Ps, Ys, Hs, nvs, sbl_st = [], [], [], [], []
        for si, snr in enumerate(snrs_p):
            nv = 10 ** (-snr / 10.0) * Nt
            sf_e = []
            for i in range(N_test):
                Pi = P_all_np[i]; Pi_h = Pi.conj().T; Ai = Pi_h @ F_Nt.conj().T; Hi = H_arr[i]
                np.random.seed(seed_base + si * 100 + i)
                Yi = Pi_h @ Hi + np.sqrt(nv / 2.0) * (np.random.randn(M, Nr) + 1j * np.random.randn(M, Nr))
                Ps.append(Pi); Ys.append(Yi); Hs.append(Hi); nvs.append(nv)
                sf_e.append(run_msbl(Ai, Yi, F_Nr, nv, True)[0])
            sbl_st.append(nmse_stats(np.stack(sf_e, 0), H_arr))
        return Ps, Ys, Hs, nvs, sbl_st

    P1, Y1, H1, nv1, sbl1 = build_cases(apply_jitter(H_test_np, 10.0), p_snrs, 30000)
    P3, Y3, H3, nv3, sbl3 = build_cases(apply_diffuse(H_test_np, 0.05), p_snrs, 40000)
    P2, Y2, H2, nv2, sbl2 = [], [], [], [], []
    for ji, deg in enumerate(j_angles):
        Hj = apply_jitter(H_test_np, deg)
        sf_e = []
        for i in range(N_test):
            Pi = P_all_np[i]; Pi_h = Pi.conj().T; Ai = Pi_h @ F_Nt.conj().T
            np.random.seed(50000 + ji * 100 + i)
            Yi = Pi_h @ Hj[i] + np.sqrt(nv15 / 2.0) * (np.random.randn(M, Nr) + 1j * np.random.randn(M, Nr))
            P2.append(Pi); Y2.append(Yi); H2.append(Hj[i]); nv2.append(nv15)
            sf_e.append(run_msbl(Ai, Yi, F_Nr, nv15, True)[0])
        sbl2.append(nmse_stats(np.stack(sf_e, 0), Hj))
    print("  Classical & CS baselines finished!", flush=True)

    # -----------------------------------------------------------------------
    # MEGA-BATCH 1: Pure Beamspace across Part 3 (90) + Part 4 (90) + Part 5 (160) = 340 trajectories!
    # -----------------------------------------------------------------------
    print("\n[Mega-Batch 1] Pure Beamspace NCSNv2 across Indoor(90) + OOD(90) + Perturb(160) = 340 traj...", flush=True)
    P_mega_bm = torch.tensor(np.stack(P_in_s + Po_s + P1 + P2 + P3, 0), device=device, dtype=torch.complex64)
    Y_mega_bm = torch.tensor(np.stack(Y_in_s + Yo_s + Y1 + Y2 + Y3, 0), device=device, dtype=torch.complex64)
    H_mega_bm = torch.tensor(np.stack(H_in_s + Ho_s + H1 + H2 + H3, 0), device=device, dtype=torch.complex64)
    nv_mega_bm = torch.tensor(nv_in_s + nvo_s + nv1 + nv2 + nv3, device=device, dtype=torch.float32)

    est_mega_bm, dt_mega_bm, vram_bm = run_diffusion_batched(
        beam_model, spatial_model, P_mega_bm, Y_mega_bm, nv_mega_bm, torch.ones_like(nv_mega_bm), mode="beamspace", max_batch=340
    )

    # Slice out Pure Beamspace results immediately
    off = 0
    bm_in_st = [nmse_stats(est_mega_bm[off + si*N_test:off + (si+1)*N_test], H_mega_bm[off + si*N_test:off + (si+1)*N_test]) for si in range(9)]
    off += 90
    bm_ood_st = [nmse_stats(est_mega_bm[off + si*N_test:off + (si+1)*N_test], H_mega_bm[off + si*N_test:off + (si+1)*N_test]) for si in range(9)]
    off += 90
    bm_p1_st = [nmse_stats(est_mega_bm[off + si*N_test:off + (si+1)*N_test], H_mega_bm[off + si*N_test:off + (si+1)*N_test]) for si in range(5)]
    off += 50
    bm_p2_st = [nmse_stats(est_mega_bm[off + ji*N_test:off + (ji+1)*N_test], H_mega_bm[off + ji*N_test:off + (ji+1)*N_test]) for ji in range(6)]
    off += 60
    bm_p3_st = [nmse_stats(est_mega_bm[off + si*N_test:off + (si+1)*N_test], H_mega_bm[off + si*N_test:off + (si+1)*N_test]) for si in range(5)]

    # -----------------------------------------------------------------------
    # MEGA-BATCH 2: Spatial NCSNv2 across Part 3 (90) + Part 4 (90) = 180 trajectories!
    # -----------------------------------------------------------------------
    print("\n[Mega-Batch 2] Spatial NCSNv2 across Indoor(90) + OOD(90) = 180 traj...", flush=True)
    P_mega_sp = P_mega_bm[:180]; Y_mega_sp = Y_mega_bm[:180]; H_mega_sp = H_mega_bm[:180]; nv_mega_sp = nv_mega_bm[:180]
    est_mega_sp, dt_mega_sp, vram_sp = run_diffusion_batched(
        beam_model, spatial_model, P_mega_sp, Y_mega_sp, nv_mega_sp, torch.ones_like(nv_mega_sp), mode="spatial", max_batch=180
    )
    sp_in_st = [nmse_stats(est_mega_sp[si*N_test:(si+1)*N_test], H_mega_sp[si*N_test:(si+1)*N_test]) for si in range(9)]
    sp_ood_st = [nmse_stats(est_mega_sp[90 + si*N_test:90 + (si+1)*N_test], H_mega_sp[90 + si*N_test:90 + (si+1)*N_test]) for si in range(9)]

    # -----------------------------------------------------------------------
    # MEGA-BATCH 3: Dual-Domain Fused (w=0.5 where SNR>=5dB) across Part 3(60) + Exp1(30) + Exp2(60) + Exp3(30) = 180 traj!
    # -----------------------------------------------------------------------
    print("\n[Mega-Batch 3] Dual-Domain Fused across Indoor(60) + Perturb(120) = 180 traj...", flush=True)
    # Indices in mega_bm:
    # Indoor SNR>=5: [30:90] (60)
    # Exp1 SNR>=5: [180+20 : 180+50] (30)
    # Exp2 all: [230 : 290] (60)
    # Exp3 SNR>=5: [290+20 : 290+50] (30)
    idx_fu = np.concatenate([np.arange(30, 90), np.arange(200, 230), np.arange(230, 290), np.arange(310, 340)])
    est_mega_fu_hi, dt_mega_fu, vram_fu = run_diffusion_batched(
        beam_model, spatial_model, P_mega_bm[idx_fu], Y_mega_bm[idx_fu], nv_mega_bm[idx_fu],
        torch.full((len(idx_fu),), 0.5, device=device), mode="fused", max_batch=180
    )
    # Combine with Pure Beamspace for SNR<=0 (identical by adaptive w=1.0)
    fu_in_st = bm_in_st[:3] + [nmse_stats(est_mega_fu_hi[i*N_test:(i+1)*N_test], H_mega_bm[30 + i*N_test:30 + (i+1)*N_test]) for i in range(6)]
    fu_p1_st = bm_p1_st[:2] + [nmse_stats(est_mega_fu_hi[60 + i*N_test:60 + (i+1)*N_test], H_mega_bm[200 + i*N_test:200 + (i+1)*N_test]) for i in range(3)]
    fu_p2_st = [nmse_stats(est_mega_fu_hi[90 + ji*N_test:90 + (ji+1)*N_test], H_mega_bm[230 + ji*N_test:230 + (ji+1)*N_test]) for ji in range(6)]
    fu_p3_st = bm_p3_st[:2] + [nmse_stats(est_mega_fu_hi[150 + i*N_test:150 + (i+1)*N_test], H_mega_bm[310 + i*N_test:310 + (i+1)*N_test]) for i in range(3)]

    # -----------------------------------------------------------------------
    # Old-Kink Beamspace on Indoor [-10, -5, 0, 5, 10, 15, 20, 25, 30] (90 traj)
    # -----------------------------------------------------------------------
    print("\n[Mega-Batch 4] Old-Kink Beamspace (Indoor 90 traj) for exact -5 dB kink comparison...", flush=True)
    est_old, dt_old, _ = run_diffusion_batched(
        beam_model, spatial_model, P_mega_bm[:90], Y_mega_bm[:90], nv_mega_bm[:90], torch.ones(90, device=device), mode="old_kink_beam", max_batch=90
    )
    old_in_st = [nmse_stats(est_old[si*N_test:(si+1)*N_test], H_mega_bm[si*N_test:(si+1)*N_test]) for si in range(9)]

    results["part3_indoor_clean"] = {
        "snr": snr_list, **classical,
        "spatial": sp_in_st, "beamspace": bm_in_st, "old_kink_beam": old_in_st, "dual_fused": fu_in_st,
    }
    results["part4_ood_umi"] = {"snr": snr_list, **ood_class, "spatial": sp_ood_st, "beamspace": bm_ood_st}
    results["part5_perturbations"] = {
        "exp1_jitter_10deg": {"snrs": p_snrs, "sbl_fair_em": sbl1, "beamspace": bm_p1_st, "dual_fused": fu_p1_st},
        "exp2_angle_sweep_15db": {"angles": j_angles, "sbl_fair_em": sbl2, "beamspace": bm_p2_st, "dual_fused": fu_p2_st},
        "exp3_diffuse_5pct": {"snrs": p_snrs, "sbl_fair_em": sbl3, "beamspace": bm_p3_st, "dual_fused": fu_p3_st},
    }
    save_results(results)

    print("\n  [Indoor Clean Summary Agg NMSE (dB)]", flush=True)
    for i, s in enumerate(snr_list):
        print(f"  SNR {s:5.1f} | OldKink {old_in_st[i]['agg_db']:6.2f} | Spat {sp_in_st[i]['agg_db']:6.2f} | Beam {bm_in_st[i]['agg_db']:6.2f} | Fused {fu_in_st[i]['agg_db']:6.2f} | SBL-EM {classical['sbl_fair_em'][i]['agg_db']:6.2f}", flush=True)

    # -----------------------------------------------------------------------
    # PART 6: Ablations & Hadamard RIS Sounding @ 20 dB (N=10)
    # -----------------------------------------------------------------------
    print(f"\n[Part 6] Sampler, Shrinkage & Hadamard Ablations (N={N_test} @ 20 dB)...", flush=True)
    s_idx_20 = snr_list.index(20.0)
    sl20 = slice(s_idx_20 * N_test, (s_idx_20 + 1) * N_test)
    P20, Y20, H20, nv20_t = P_mega_bm[sl20], Y_mega_bm[sl20], H_mega_bm[sl20], nv_mega_bm[sl20]
    wb20 = torch.ones_like(nv20_t)
    nv20 = 10 ** (-20.0 / 10.0) * Nt

    est_dps, _, _ = run_diffusion_batched(beam_model, spatial_model, P20, Y20, nv20_t, wb20, mode="dps", max_batch=N_test)
    est_pnp, _, _ = run_diffusion_batched(beam_model, spatial_model, P20, Y20, nv20_t, wb20, mode="pnp", max_batch=N_test)
    est_ode4, dt_ode4_N, _ = run_diffusion_batched(beam_model, spatial_model, P20, Y20, nv20_t, wb20, mode="ode", ode_stride=4, max_batch=N_test)
    est_ode8, dt_ode8_N, _ = run_diffusion_batched(beam_model, spatial_model, P20, Y20, nv20_t, wb20, mode="ode", ode_stride=8, max_batch=N_test)

    sigmas_cpu = beam_model.sigmas.cpu()
    ws_idx = int(torch.argmin(torch.abs(sigmas_cpu - 3.0)).item())
    ws_sig = float(sigmas_cpu[ws_idx].item())
    H_mmse_20 = [(R_HH @ P_all_np[i] @ np.linalg.inv(P_all_np[i].conj().T @ R_HH @ P_all_np[i] + nv20 * np.eye(M))) @ Y20[i].cpu().numpy() for i in range(N_test)]
    H_mmse_beam = torch.fft.fft2(torch.tensor(np.stack(H_mmse_20, 0), device=device, dtype=torch.complex64), norm="ortho")
    torch.manual_seed(100)
    ws_init = H_mmse_beam + ws_sig * (torch.randn_like(H_mmse_beam) + 1j * torch.randn_like(H_mmse_beam)) / math.sqrt(2.0)
    est_ws, _, _ = run_diffusion_batched(beam_model, spatial_model, P20, Y20, nv20_t, wb20, mode="beamspace", start_idx=ws_idx, init_x=ws_init, max_batch=N_test)

    P_lam = torch.cat([P20, P20], dim=0); Y_lam = torch.cat([Y20, Y20], dim=0); nv_lam = torch.cat([nv20_t, nv20_t], dim=0)
    lam_vec = torch.cat([torch.zeros(N_test, device=device), torch.full((N_test,), 0.5, device=device)], dim=0)
    est_lam, _, _ = run_diffusion_batched(beam_model, spatial_model, P_lam, Y_lam, nv_lam, torch.ones_like(nv_lam), mode="beamspace", lambda_shrink_all=lam_vec, max_batch=2 * N_test)

    D10 = np.conj(np.transpose(D_in[perm_in[9000:9000 + N_test]], (0, 2, 1))) / train_std
    GH10 = np.conj(np.transpose(GH_in[perm_in[9000:9000 + N_test]], (0, 2, 1))) / train_std
    H10_tot = D10 + GH10
    np.random.seed(4321)
    P_slot = (1.0 / np.sqrt(2.0)) * (
        (2 * np.random.binomial(1, 0.5, size=(N_test, Nt, M // 2)) - 1) +
        1j * (2 * np.random.binomial(1, 0.5, size=(N_test, Nt, M // 2)) - 1)
    ).astype(np.complex64)
    t1_mmse, t2_mmse_tot, t2_d_list, t2_gh_list, YD_list, YGH_list = [], [], [], [], [], []
    for i in range(N_test):
        Pi = P_all_np[i]; Pi_h = Pi.conj().T
        np.random.seed(60000 + i)
        Y1_h = Pi_h @ H10_tot[i] + np.sqrt(nv20 / 2.0) * (np.random.randn(M, Nr) + 1j * np.random.randn(M, Nr))
        t1_mmse.append((R_HH @ Pi @ np.linalg.inv(Pi_h @ R_HH @ Pi + nv20 * np.eye(M))) @ Y1_h)

        Ps_i = P_slot[i]; Ps_h = Ps_i.conj().T
        np.random.seed(61000 + i)
        Ys1 = Ps_h @ (D10[i] + GH10[i]) + np.sqrt(nv20 / 2.0) * (np.random.randn(M // 2, Nr) + 1j * np.random.randn(M // 2, Nr))
        np.random.seed(62000 + i)
        Ys2 = Ps_h @ (D10[i] - GH10[i]) + np.sqrt(nv20 / 2.0) * (np.random.randn(M // 2, Nr) + 1j * np.random.randn(M // 2, Nr))
        YD = 0.5 * (Ys1 + Ys2); YGH = 0.5 * (Ys1 - Ys2)
        YD_list.append(YD); YGH_list.append(YGH)
        W2 = R_HH @ Ps_i @ np.linalg.inv(Ps_h @ R_HH @ Ps_i + (nv20 / 2.0) * np.eye(M // 2))
        De = W2 @ YD; GHe = W2 @ YGH
        t2_d_list.append(De); t2_gh_list.append(GHe); t2_mmse_tot.append(De + GHe)

    Ps_t = torch.tensor(np.concatenate([P_slot, P_slot], axis=0), device=device, dtype=torch.complex64)
    Y_had = torch.tensor(np.concatenate([np.stack(YD_list, 0), np.stack(YGH_list, 0)], axis=0), device=device, dtype=torch.complex64)
    nv_had = torch.full((2 * N_test,), nv20 / 2.0, device=device, dtype=torch.float32)
    est_had, _, _ = run_diffusion_batched(beam_model, spatial_model, Ps_t, Y_had, nv_had, torch.ones_like(nv_had), mode="beamspace", max_batch=2 * N_test)
    D_diff, GH_diff = est_had[:N_test].cpu().numpy(), est_had[N_test:].cpu().numpy()

    results["part6_ablations_20db"] = {
        "spatial_ald": sp_in_st[s_idx_20],
        "tweedie_dps": nmse_stats(est_dps, H20),
        "proximal_pnp": nmse_stats(est_pnp, H20),
        "beam_lambda0": nmse_stats(est_lam[:N_test], H20),
        "beam_lambda05": nmse_stats(est_lam[N_test:], H20),
        "beam_lambda10": bm_in_st[s_idx_20],
        "beam_ode_stride4": nmse_stats(est_ode4, H20),
        "beam_ode_stride8": nmse_stats(est_ode8, H20),
        "warm_start_sigma3": nmse_stats(est_ws, H20),
        "hadamard_t1_lmmse": nmse_stats(np.stack(t1_mmse, 0), H10_tot),
        "hadamard_t2_lmmse": nmse_stats(np.stack(t2_mmse_tot, 0), H10_tot),
        "hadamard_t2_d_lmmse": nmse_stats(np.stack(t2_d_list, 0), D10),
        "hadamard_t2_gh_lmmse": nmse_stats(np.stack(t2_gh_list, 0), GH10),
        "hadamard_t2_beamspace_tot": nmse_stats(D_diff + GH_diff, H10_tot),
        "hadamard_t2_beamspace_d": nmse_stats(D_diff, D10),
    }
    save_results(results)

    # -----------------------------------------------------------------------
    # PART 2: Unified Latency Table (Single-Channel B=1 + Mega-Batch Amortized)
    # -----------------------------------------------------------------------
    print("\n[Part 2] Unified Latency Microbenchmark (CPU + GPU B=1 & Max-Batch Amortized)...", flush=True)
    latency = {}
    P0 = P_all_np[0]; P0_h = P0.conj().T; A0 = P0_h @ F_Nt.conj().T; H0 = H_test_np[0]
    np.random.seed(1200)
    Y0 = P0_h @ H0 + np.sqrt(nv20 / 2.0) * (np.random.randn(M, Nr) + 1j * np.random.randn(M, Nr))

    def time_cpu(fn, reps=25):
        fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            out = fn()
            ts.append(time.perf_counter() - t0)
        return float(np.mean(ts) * 1000.0), out

    latency["LS (ML)"] = {"single_ms": time_cpu(lambda: P0 @ Y0, reps=100)[0]}
    latency["Linear MMSE"] = {"single_ms": time_cpu(lambda: R_HH @ P0 @ np.linalg.inv(P0_h @ R_HH @ P0 + nv20 * np.eye(M)) @ Y0, reps=100)[0]}
    latency["OMP (K=6)"] = {"single_ms": time_cpu(lambda: run_omp(A0, Y0, F_Nr, 6), reps=25)[0]}
    latency["SOMP (K=6)"] = {"single_ms": time_cpu(lambda: run_somp(A0, Y0, F_Nr, 6), reps=25)[0]}
    ms_or, (_, it_or) = time_cpu(lambda: run_msbl(A0, Y0, F_Nr, nv20, False), reps=15)
    ms_em, (_, it_em) = time_cpu(lambda: run_msbl(A0, Y0, F_Nr, nv20, True), reps=15)
    latency["MMV-SBL Oracle"] = {"single_ms": ms_or, "iters": it_or}
    latency["MMV-SBL Fair-EM"] = {"single_ms": ms_em, "iters": it_em}

    P_g1 = P20[:1]; Y_g1 = Y20[:1]; nv_g1 = nv20_t[:1]
    _, t1_sp, _ = run_diffusion_batched(beam_model, spatial_model, P_g1, Y_g1, nv_g1, torch.ones(1, device=device), mode="spatial", max_batch=1)
    _, t1_bm, _ = run_diffusion_batched(beam_model, spatial_model, P_g1, Y_g1, nv_g1, torch.ones(1, device=device), mode="beamspace", max_batch=1)
    _, t1_fu, _ = run_diffusion_batched(beam_model, spatial_model, P_g1, Y_g1, nv_g1, torch.full((1,), 0.5, device=device), mode="fused", max_batch=1)
    _, t1_o4, _ = run_diffusion_batched(beam_model, spatial_model, P_g1, Y_g1, nv_g1, torch.ones(1, device=device), mode="ode", ode_stride=4, max_batch=1)
    _, t1_o8, _ = run_diffusion_batched(beam_model, spatial_model, P_g1, Y_g1, nv_g1, torch.ones(1, device=device), mode="ode", ode_stride=8, max_batch=1)

    def time_sde(B):
        sig_b = torch.ones(B, device=device)
        P_t = P_g1.repeat(B, 1, 1); P_h_t = torch.conj(torch.transpose(P_t, -1, -2)); Y_t = Y_g1.repeat(B, 1, 1)
        cur = (torch.randn(B, 64, 16, device=device) + 1j * torch.randn(B, 64, 16, device=device)) / math.sqrt(2.0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(2311):
                for _ in range(3):
                    xr = torch.view_as_real(cur).permute(0, 3, 1, 2).contiguous()
                    sr = sde_model(xr, sig_b)
                    sc = torch.view_as_complex(sr.permute(0, 2, 3, 1).contiguous())
                    mg = torch.matmul(P_t, torch.matmul(P_h_t, cur) - Y_t)
                    cur = cur + 1e-4 * (sc - mg)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    t1_sde = time_sde(1)
    t180_sde = time_sde(180)

    latency["Spatial NCSNv2 ALD"] = {"single_s": t1_sp, "mega_batch": 180, "mega_s": dt_mega_sp, "amortized_s": dt_mega_sp / 180.0, "vram_gb": vram_sp}
    latency["Pure Beamspace NCSNv2"] = {"single_s": t1_bm, "mega_batch": 340, "mega_s": dt_mega_bm, "amortized_s": dt_mega_bm / 340.0, "vram_gb": vram_bm}
    latency["Dual-Domain Fused (w=0.5)"] = {"single_s": t1_fu, "mega_batch": 180, "mega_s": dt_mega_fu, "amortized_s": dt_mega_fu / 180.0, "vram_gb": vram_fu}
    latency["Beamspace ODE (Stride-4, 578 NFE)"] = {"single_s": t1_o4, "mega_batch": N_test, "mega_s": dt_ode4_N, "amortized_s": dt_ode4_N / N_test}
    latency["Beamspace ODE (Stride-8, 289 NFE)"] = {"single_s": t1_o8, "mega_batch": N_test, "mega_s": dt_ode8_N, "amortized_s": dt_ode8_N / N_test}
    latency["NCSN++ VE-SDE (6933 NFE)"] = {"single_s": t1_sde, "mega_batch": 180, "mega_s": t180_sde, "amortized_s": t180_sde / 180.0}

    results["part2_latency"] = latency
    save_results(results)
    print("\n=== ALL PARTS & MAX-VRAM LATENCY PROFILING COMPLETED! ===", flush=True)


if __name__ == "__main__":
    main()
