import sys, time, json, math
from pathlib import Path
import scipy.io, scipy.linalg
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
from ncsnv2.models.ncsnv2 import NCSNv2Deepest
from notebooks.eval_ieee_paper_suite import run_msbl, nmse_stats, run_diffusion_batched

RES_PATH = PROJECT_ROOT / "dual_domain_evaluation" / "ieee_paper_suite_results.json"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    with open(RES_PATH, "r") as f:
        res = json.load(f)

    N_test = res["meta"]["n_test"]
    Nt, Nr, M = 64, 16, 38
    snr_list = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]

    # Load Indoor for R_HH and exact LS fix
    mat_in = scipy.io.loadmat(str(PROJECT_ROOT / "RIS_Channels.mat"))
    D_in = np.transpose(mat_in["D"], (2, 0, 1))
    G_in = np.transpose(mat_in["G"], (2, 0, 1))
    H_in = np.transpose(mat_in["H"], (2, 0, 1))
    ch_in = (D_in + np.matmul(G_in, H_in)).astype(np.complex64)
    np.random.seed(1234)
    perm_in = np.random.permutation(len(ch_in))
    train_std = float(np.std(ch_in[perm_in[:9000]]))
    H_test_np = np.conj(np.transpose(ch_in[perm_in[9000:9000 + N_test]], (0, 2, 1))) / train_std

    R_HH = np.zeros((64, 64), dtype=np.complex64)
    for ch in ch_in[perm_in[:2000]]:
        hm = np.conj(ch.T) / train_std
        R_HH += (hm @ hm.conj().T) / 2000.0

    np.random.seed(4321)
    P_all_np = (1.0 / np.sqrt(2.0)) * (
        (2 * np.random.binomial(1, 0.5, size=(N_test, Nt, M)) - 1) +
        1j * (2 * np.random.binomial(1, 0.5, size=(N_test, Nt, M)) - 1)
    ).astype(np.complex64)

    # 1. Fix Indoor LS (ML) via exact pseudo-inverse lstsq(P^H, Y)
    ls_indoor = []
    for s_idx, snr in enumerate(snr_list):
        nv = 10 ** (-snr / 10.0) * Nt
        ls_e = []
        for i in range(N_test):
            Pi = P_all_np[i]; Pi_h = Pi.conj().T; Hi = H_test_np[i]
            np.random.seed(int(10000 + s_idx * 100 + i))
            Yi = Pi_h @ Hi + np.sqrt(nv / 2.0) * (np.random.randn(M, Nr) + 1j * np.random.randn(M, Nr))
            ls_e.append(np.linalg.lstsq(Pi_h, Yi, rcond=None)[0])
        ls_indoor.append(nmse_stats(np.stack(ls_e, 0), H_test_np))
    res["part3_indoor_clean"]["ls"] = ls_indoor

    # Measure exact LS lstsq single-channel CPU latency
    P0_h = P_all_np[0].conj().T
    Y0 = P0_h @ H_test_np[0]
    ts = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = np.linalg.lstsq(P0_h, Y0, rcond=None)[0]
        ts.append(time.perf_counter() - t0)
    res["part2_latency"]["LS (ML)"] = {"single_ms": float(np.mean(ts) * 1000.0)}
    print("Fixed Indoor LS (ML):", [round(x["agg_db"], 2) for x in ls_indoor], f"| latency={res['part2_latency']['LS (ML)']['single_ms']:.3f} ms", flush=True)

    # 2. Re-run OOD UMi with shuffled sample + proper per-channel SNR calibration (each OOD channel unit-normalized or batch-std normalized with calibrated nv)
    mat_ood = scipy.io.loadmat(str(PROJECT_ROOT / "RIS_Channels_OOD_UMi.mat"))
    D_ood = np.transpose(mat_ood["D"], (2, 0, 1))
    G_ood = np.transpose(mat_ood["G"], (2, 0, 1))
    H_ood = np.transpose(mat_ood["H"], (2, 0, 1))
    ch_ood = (D_ood + np.matmul(G_ood, H_ood)).astype(np.complex64)
    np.random.seed(1234)
    perm_ood = np.random.permutation(len(ch_ood))
    # Normalize each OOD realization to unit RMS (equivalent to receiver AGC) so SNR is exact for every outdoor path-loss drop
    H_ood_sel = np.conj(np.transpose(ch_ood[perm_ood[:N_test]], (0, 2, 1)))
    ch_stds = np.sqrt(np.mean(np.abs(H_ood_sel) ** 2, axis=(1, 2), keepdims=True))
    H_ood_np = (H_ood_sel / (ch_stds + 1e-12)).astype(np.complex64)

    F_Nt = scipy.linalg.dft(Nt) / np.sqrt(Nt)
    F_Nr = scipy.linalg.dft(Nr) / np.sqrt(Nr)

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
            ls_e.append(np.linalg.lstsq(Pi_h, Yi, rcond=None)[0])
            mm_e.append((R_HH @ Pi @ np.linalg.inv(Pi_h @ R_HH @ Pi + nv * np.eye(M))) @ Yi)
            sf_e.append(run_msbl(Ai, Yi, F_Nr, nv, True)[0])
        for key, arr in [("ls", ls_e), ("lmmse", mm_e), ("sbl_fair_em", sf_e)]:
            ood_class[key].append(nmse_stats(np.stack(arr, 0), H_ood_np))

    s_ckpt = torch.load(PROJECT_ROOT / "models" / "score" / "RIS-Total" / "final_model.pt", map_location=device)
    spatial_model = NCSNv2Deepest(s_ckpt["config"]).to(device).eval()
    spatial_model.load_state_dict(s_ckpt["model_state"])
    b_ckpt = torch.load(PROJECT_ROOT / "models" / "score" / "RIS-Beamspace" / "final_model.pt", map_location=device)
    beam_model = NCSNv2Deepest(b_ckpt["config"]).to(device).eval()
    beam_model.load_state_dict(b_ckpt["model_state"])

    Po_t = torch.tensor(np.stack(Po_s, 0), device=device, dtype=torch.complex64)
    Yo_t = torch.tensor(np.stack(Yo_s, 0), device=device, dtype=torch.complex64)
    Ho_t = torch.tensor(np.stack(Ho_s, 0), device=device, dtype=torch.complex64)
    nvo_t = torch.tensor(nvo_s, device=device, dtype=torch.float32)

    est_ood_sp, _, _ = run_diffusion_batched(beam_model, spatial_model, Po_t, Yo_t, nvo_t, torch.ones_like(nvo_t), mode="spatial", max_batch=90)
    est_ood_bm, _, _ = run_diffusion_batched(beam_model, spatial_model, Po_t, Yo_t, nvo_t, torch.ones_like(nvo_t), mode="beamspace", max_batch=90)

    ood_diff = {"spatial": [], "beamspace": []}
    for s_idx in range(len(snr_list)):
        sl = slice(s_idx * N_test, (s_idx + 1) * N_test)
        ood_diff["spatial"].append(nmse_stats(est_ood_sp[sl], Ho_t[sl]))
        ood_diff["beamspace"].append(nmse_stats(est_ood_bm[sl], Ho_t[sl]))

    res["part4_ood_umi"] = {"snr": snr_list, **ood_class, **ood_diff}
    with open(RES_PATH, "w") as f:
        json.dump(res, f, indent=2)

    print("\n=== FIXED OOD UMi SUMMARY ===")
    for i, s in enumerate(snr_list):
        print(f"OOD SNR {s:5.1f} | LS {ood_class['ls'][i]['agg_db']:6.2f} | MMSE {ood_class['lmmse'][i]['agg_db']:6.2f} | SBL {ood_class['sbl_fair_em'][i]['agg_db']:6.2f} | Spat {ood_diff['spatial'][i]['agg_db']:6.2f} | Beam {ood_diff['beamspace'][i]['agg_db']:6.2f}")

if __name__ == "__main__":
    main()
