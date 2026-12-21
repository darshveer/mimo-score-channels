import sys
import json
from pathlib import Path
import h5py
import numpy as np
import scipy.io
import scipy.linalg
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / "notebooks"))

from eval_ieee_paper_suite import (
    NCSNv2Deepest,
    device,
    nmse_stats,
    run_omp,
    run_somp,
    run_msbl,
    run_diffusion_batched,
)

SWEEP_MAT = PROJECT_ROOT / "RIS_Channels_NRIS_Sweep.mat"
OUT_JSON = PROJECT_ROOT / "dual_domain_evaluation" / "nris_sweep_results.json"


def _read_cmat(f, key):
    ds = f[key][:]
    if np.issubdtype(ds.dtype, np.void):
        arr = ds["real"] + 1j * ds["imag"]
    else:
        arr = ds
    # h5py stores MATLAB (A, B, Nsym) transposed as (Nsym, B, A) -> transpose back to (Nsym, A, B)
    return np.transpose(arr, (0, 2, 1)).astype(np.complex64)


def compute_compaction_22(H_bs_first):
    beam = np.fft.fft2(H_bs_first, norm="ortho")
    pwr = np.sort(np.abs(beam).reshape(len(H_bs_first), -1) ** 2, axis=1)[:, ::-1]
    cum = np.mean(np.cumsum(pwr, axis=1) / (np.sum(pwr, axis=1, keepdims=True) + 1e-12), axis=0)
    return float(cum[21] * 100.0)


def eval_regime(name, datasets_by_n, N_list, N_eval, P_all_np, F_Nt, F_Nr, R_HH, snr_db, beam_model, spatial_model):
    Nt, Nr, M = 64, 16, 38
    nv = 10.0 ** (-snr_db / 10.0) * Nt

    P_list, Y_list, H_list, nv_list = [], [], [], []
    per_n_classical = {k: [] for k in ["ls", "lmmse", "omp", "somp", "sbl_fair_em", "compaction_k22"]}

    for n_ris in N_list:
        H_true = datasets_by_n[n_ris][:N_eval]
        per_n_classical["compaction_k22"].append(compute_compaction_22(H_true))
        ls_e, mm_e, omp_e, somp_e, sf_e = [], [], [], [], []
        for i in range(N_eval):
            Pi = P_all_np[i]
            Pi_h = Pi.conj().T
            Ai = Pi_h @ F_Nt.conj().T
            Hi = H_true[i]
            np.random.seed(int(91000 + n_ris * 37 + i))
            Yi = Pi_h @ Hi + np.sqrt(nv / 2.0) * (np.random.randn(M, Nr) + 1j * np.random.randn(M, Nr))
            P_list.append(Pi)
            Y_list.append(Yi)
            H_list.append(Hi)
            nv_list.append(nv)

            ls_e.append(np.linalg.lstsq(Pi_h, Yi, rcond=None)[0])
            mm_e.append((R_HH @ Pi @ np.linalg.inv(Pi_h @ R_HH @ Pi + nv * np.eye(M))) @ Yi)
            omp_e.append(run_omp(Ai, Yi, F_Nr, 6))
            somp_e.append(run_somp(Ai, Yi, F_Nr, 6))
            sf_e.append(run_msbl(Ai, Yi, F_Nr, nv, True)[0])

        for key, arr in [("ls", ls_e), ("lmmse", mm_e), ("omp", omp_e), ("somp", somp_e), ("sbl_fair_em", sf_e)]:
            per_n_classical[key].append(nmse_stats(np.stack(arr, 0), H_true))

    P_t = torch.from_numpy(np.stack(P_list, 0).astype(np.complex64)).to(device=device, dtype=torch.complex64)
    Y_t = torch.from_numpy(np.stack(Y_list, 0).astype(np.complex64)).to(device=device, dtype=torch.complex64)
    H_t = torch.from_numpy(np.stack(H_list, 0).astype(np.complex64)).to(device=device, dtype=torch.complex64)
    nv_t = torch.tensor(nv_list, device=device, dtype=torch.float32)

    print(f"\n  [{name}] Classical (SNR={snr_db:.0f} dB, N_eval={N_eval}):", flush=True)
    for idx, n_ris in enumerate(N_list):
        print(
            f"    N={n_ris:3d} (k22={per_n_classical['compaction_k22'][idx]:5.1f}%) | "
            f"LS {per_n_classical['ls'][idx]['agg_db']:6.2f} | MMSE {per_n_classical['lmmse'][idx]['agg_db']:6.2f} | "
            f"OMP {per_n_classical['omp'][idx]['agg_db']:6.2f} | SOMP {per_n_classical['somp'][idx]['agg_db']:6.2f} | "
            f"SBL {per_n_classical['sbl_fair_em'][idx]['agg_db']:6.2f}",
            flush=True,
        )

    B_tot = len(P_list)
    print(f"  [{name}] Running Spatial & Pure Beamspace (B={B_tot})...", flush=True)
    est_sp, _, _ = run_diffusion_batched(
        beam_model, spatial_model, P_t, Y_t, nv_t,
        torch.zeros(B_tot, device=device), mode="spatial", max_batch=180, seed=700,
    )
    est_bm, _, _ = run_diffusion_batched(
        beam_model, spatial_model, P_t, Y_t, nv_t,
        torch.ones(B_tot, device=device), mode="beamspace", lambda_shrink_all=1.0, max_batch=340, seed=800,
    )
    # Also test Dual-Fused (w=0.5 at 20 dB) for completeness
    est_fu, _, _ = run_diffusion_batched(
        beam_model, spatial_model, P_t, Y_t, nv_t,
        torch.full((B_tot,), 0.5, device=device), mode="dual", lambda_shrink_all=1.0, max_batch=180, seed=900,
    )

    out = {"N_list": N_list, **per_n_classical, "spatial": [], "beamspace": [], "dual_fused": []}
    for n_idx in range(len(N_list)):
        s, e = n_idx * N_eval, (n_idx + 1) * N_eval
        out["spatial"].append(nmse_stats(est_sp[s:e], H_t[s:e]))
        out["beamspace"].append(nmse_stats(est_bm[s:e], H_t[s:e]))
        out["dual_fused"].append(nmse_stats(est_fu[s:e], H_t[s:e]))

    print(f"\n  === {name} Summary (SNR={snr_db:.0f} dB, N_eval={N_eval}) ===", flush=True)
    for idx, n_ris in enumerate(N_list):
        print(
            f"    N_RIS={n_ris:3d} (k22={out['compaction_k22'][idx]:5.1f}%) | "
            f"LS {out['ls'][idx]['agg_db']:6.2f} | MMSE {out['lmmse'][idx]['agg_db']:6.2f} | "
            f"OMP {out['omp'][idx]['agg_db']:6.2f} | SBL {out['sbl_fair_em'][idx]['agg_db']:6.2f} | "
            f"Spat {out['spatial'][idx]['agg_db']:6.2f} | Beam {out['beamspace'][idx]['agg_db']:6.2f} | "
            f"Fused {out['dual_fused'][idx]['agg_db']:6.2f}",
            flush=True,
        )
    return out


def main():
    snr_db = 20.0
    N_eval = 15

    # Build indoor empirical R_HH on training split
    mat_in = scipy.io.loadmat(str(PROJECT_ROOT / "RIS_Channels.mat"))
    D_tr = np.transpose(mat_in["D"], (2, 0, 1))
    G_tr = np.transpose(mat_in["G"], (2, 0, 1))
    H_tr = np.transpose(mat_in["H"], (2, 0, 1))
    ch_tr = (D_tr + np.matmul(G_tr, H_tr)).astype(np.complex64)
    np.random.seed(1234)
    perm_in = np.random.permutation(len(ch_tr))
    train_std = float(np.std(ch_tr[perm_in[:9000]]))
    R_HH = np.zeros((64, 64), dtype=np.complex64)
    for ch in ch_tr[perm_in[:2000]]:
        hm = np.conj(ch.T) / train_std
        R_HH += (hm @ hm.conj().T) / 2000.0

    # Load Score models
    s_ckpt = torch.load(PROJECT_ROOT / "models" / "score" / "RIS-Total" / "final_model.pt", map_location=device)
    spatial_model = NCSNv2Deepest(s_ckpt["config"]).to(device).eval()
    spatial_model.load_state_dict(s_ckpt["model_state"])

    b_ckpt = torch.load(PROJECT_ROOT / "models" / "score" / "RIS-Beamspace" / "final_model.pt", map_location=device)
    beam_model = NCSNv2Deepest(b_ckpt["config"]).to(device).eval()
    beam_model.load_state_dict(b_ckpt["model_state"])

    Nt, Nr, M = 64, 16, 38
    np.random.seed(4321)
    P_all_np = (1.0 / np.sqrt(2.0)) * (
        (2 * np.random.binomial(1, 0.5, size=(N_eval, Nt, M)) - 1) +
        1j * (2 * np.random.binomial(1, 0.5, size=(N_eval, Nt, M)) - 1)
    ).astype(np.complex64)
    F_Nt = scipy.linalg.dft(Nt) / np.sqrt(Nt)
    F_Nr = scipy.linalg.dft(Nr) / np.sqrt(Nr)

    with h5py.File(SWEEP_MAT, "r") as f:
        N_list = [int(x) for x in f["N_list"][:].flatten()]
        inh_comp, inh_casc = {}, {}
        for n_ris in N_list:
            D = _read_cmat(f, f"InH_D_{n_ris}")
            G = _read_cmat(f, f"InH_G_{n_ris}")
            H = _read_cmat(f, f"InH_H_{n_ris}")
            gh = np.matmul(G, H)
            tot = D + gh
            # Per-channel RMS normalization fixes exact SNR at 20 dB across all N_RIS
            tot_h = np.conj(np.transpose(tot, (0, 2, 1)))
            tot_h /= (np.sqrt(np.mean(np.abs(tot_h) ** 2, axis=(1, 2), keepdims=True)) + 1e-18)
            gh_h = np.conj(np.transpose(gh, (0, 2, 1)))
            gh_h /= (np.sqrt(np.mean(np.abs(gh_h) ** 2, axis=(1, 2), keepdims=True)) + 1e-18)
            inh_comp[n_ris] = tot_h
            inh_casc[n_ris] = gh_h

    res = {
        "meta": {"snr_db": snr_db, "n_eval": N_eval, "N_list": N_list, "nt": Nt, "nr": Nr, "m_pilots": M},
        "inh_composite": eval_regime("Indoor Composite (D + G*Phi*H)", inh_comp, N_list, N_eval, P_all_np, F_Nt, F_Nr, R_HH, snr_db, beam_model, spatial_model),
        "inh_cascaded": eval_regime("Indoor Cascaded-Only (Blocked Direct D=0)", inh_casc, N_list, N_eval, P_all_np, F_Nt, F_Nr, R_HH, snr_db, beam_model, spatial_model),
    }

    with open(OUT_JSON, "w") as out_f:
        json.dump(res, out_f, indent=2)
    print(f"\nSaved N_RIS sweep results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
