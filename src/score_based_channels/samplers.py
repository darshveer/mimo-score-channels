import torch
import numpy as np


def annealed_langevin_sampler(
    score_model,
    y,
    p,
    sigmas,
    sigma_end,
    noise_var,
    steps_each=3,
    alpha_step=3e-11,
    beta_noise=0.01,
    init_x=None,
    device='cuda'
):
    """
    Standard Annealed Langevin Dynamics (ALD) from Song & Ermon (NeurIPS 2020).
    Applies measurement gradient directly to noisy state H_t.
    """
    p_h = torch.conj(torch.transpose(p, -1, -2))
    batch_size, nt, nr = p.shape[0], p.shape[1], y.shape[2]
    
    if init_x is None:
        current = torch.randn((batch_size, nt, nr), device=device, dtype=torch.complex64)
    else:
        current = init_x.clone()
        
    num_classes = len(sigmas)
    try:
        steps_each = int(steps_each)
    except Exception:
        steps_each = 3
        
    for step_idx in range(num_classes):
        current_sigma = sigmas[step_idx].item() if torch.is_tensor(sigmas[step_idx]) else sigmas[step_idx]
        labels = (torch.ones(batch_size, device=device) * step_idx).long()
        a_step = alpha_step * (current_sigma / sigma_end) ** 2
        denom = noise_var / 2.0 + current_sigma ** 2
        
        for _ in range(steps_each):
            current_real = torch.view_as_real(current).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                score_real = score_model(current_real, labels)
            score = torch.view_as_complex(score_real.permute(0, 2, 3, 1).contiguous())
            
            meas_grad = torch.matmul(p, torch.matmul(p_h, current) - y)
            grad_noise = np.sqrt(2 * a_step * beta_noise) * torch.randn_like(current)
            current = current + a_step * (score - meas_grad / denom) + grad_noise
            
    return current


def tweedie_dps_sampler(
    score_model,
    y,
    p,
    sigmas,
    sigma_end,
    noise_var,
    steps_each=3,
    alpha_step=3e-11,
    beta_noise=0.01,
    init_x=None,
    device='cuda'
):
    """
    Diffusion Posterior Sampling (DPS) using Tweedie's formula (Chung et al., ICLR 2023).
    Evaluates measurement error gradient w.r.t the denoised expectation \hat{H}_0(H_t),
    drastically suppressing noise folding into the unobserved subspace.
    """
    p_h = torch.conj(torch.transpose(p, -1, -2))
    batch_size, nt, nr = p.shape[0], p.shape[1], y.shape[2]
    
    if init_x is None:
        current = torch.randn((batch_size, nt, nr), device=device, dtype=torch.complex64)
    else:
        current = init_x.clone()
        
    num_classes = len(sigmas)
    try:
        steps_each = int(steps_each)
    except Exception:
        steps_each = 3
        
    for step_idx in range(num_classes):
        current_sigma = sigmas[step_idx].item() if torch.is_tensor(sigmas[step_idx]) else sigmas[step_idx]
        labels = (torch.ones(batch_size, device=device) * step_idx).long()
        a_step = alpha_step * (current_sigma / sigma_end) ** 2
        scale = 1.0 / (noise_var / 2.0 + current_sigma ** 2)
        
        for _ in range(steps_each):
            current_real = torch.view_as_real(current).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                score_real = score_model(current_real, labels)
            score = torch.view_as_complex(score_real.permute(0, 2, 3, 1).contiguous())
            
            # Tweedie's estimate of the clean channel state
            x0_hat = current + (current_sigma ** 2) * score
            
            # Measurement residual evaluated at clean estimate
            meas_res = torch.matmul(p_h, x0_hat) - y
            dps_grad = torch.matmul(p, meas_res)
            
            grad_noise = np.sqrt(2 * a_step * beta_noise) * torch.randn_like(current)
            current = current + a_step * (score - scale * dps_grad) + grad_noise
            
    return current


def proximal_pnp_sampler(
    score_model,
    y,
    p,
    sigmas,
    sigma_end,
    noise_var,
    steps_each=3,
    alpha_step=3e-11,
    beta_noise=0.01,
    init_x=None,
    device='cuda'
):
    """
    Plug-and-Play Proximal Manifold Projection Sampler.
    Alternates Langevin prior exploration with an analytical closed-form 
    regularized least-squares projection onto the measurement subspace:
      H_{t+1} = argmin_H ||Y - P^H H||^2 + lambda ||H - (H_t + alpha score)||^2
    """
    p_h = torch.conj(torch.transpose(p, -1, -2))
    batch_size, nt, nr = p.shape[0], p.shape[1], y.shape[2]
    
    if init_x is None:
        current = torch.randn((batch_size, nt, nr), device=device, dtype=torch.complex64)
    else:
        current = init_x.clone()
        
    num_classes = len(sigmas)
    try:
        steps_each = int(steps_each)
    except Exception:
        steps_each = 3
    ptp = torch.matmul(p, p_h) # (batch, nt, nt)
    eye_nt = torch.eye(nt, device=device, dtype=torch.complex64).unsqueeze(0)
    
    for step_idx in range(num_classes):
        current_sigma = sigmas[step_idx].item() if torch.is_tensor(sigmas[step_idx]) else sigmas[step_idx]
        labels = (torch.ones(batch_size, device=device) * step_idx).long()
        a_step = alpha_step * (current_sigma / sigma_end) ** 2
        lam = float(noise_var / 2.0 / (current_sigma ** 2 + 1e-7))
        
        for _ in range(steps_each):
            current_real = torch.view_as_real(current).permute(0, 3, 1, 2).contiguous()
            with torch.no_grad():
                score_real = score_model(current_real, labels)
            score = torch.view_as_complex(score_real.permute(0, 2, 3, 1).contiguous())
            
            # Prior Langevin drift
            grad_noise = np.sqrt(2 * a_step * beta_noise) * torch.randn_like(current)
            prior_proposal = current + a_step * score + grad_noise
            
            # Analytical proximal measurement projection
            A = ptp + lam * eye_nt
            B = torch.matmul(p, y) + lam * prior_proposal
            current = torch.linalg.solve(A, B)
            
    return current
