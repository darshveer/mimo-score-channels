import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RES_PATH = PROJECT_ROOT / "dual_domain_evaluation" / "ieee_paper_suite_results.json"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_ieee_style():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.45,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
    })


def make_fig2_sparsity_and_training(res):
    p1 = res["part1_physics"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), dpi=400)

    k = np.arange(1, len(p1["beam_cum_curve_200"]) + 1)
    ax1.plot(k, np.array(p1["beam_cum_curve_200"]) * 100.0, color="#1D4ED8", label="2D-DFT Beamspace (Indoor)")
    ax1.plot(k, np.array(p1["ood_cum_curve_200"]) * 100.0, color="#059669", linestyle="--", label="2D-DFT Beamspace (OOD UMi)")
    ax1.plot(k, np.array(p1["spatial_cum_curve_200"]) * 100.0, color="#DC2626", linestyle=":", label="Spatial Antenna Domain (Indoor)")
    ax1.axvline(22, color="#475569", linestyle="-.", linewidth=0.9)
    ax1.scatter([22], [p1["beam_cum_curve_200"][21] * 100.0], color="#1D4ED8", s=24, zorder=5)
    ax1.annotate(
        f"Top-22 (2.15%):\n{p1['beam_cum_curve_200'][21]*100:.1f}% energy",
        xy=(22, p1["beam_cum_curve_200"][21] * 100.0),
        xytext=(55, 58),
        arrowprops=dict(arrowstyle="->", color="#1E293B", lw=0.9),
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.2", fc="#EFF6FF", ec="#93C5FD", lw=0.8),
    )
    ax1.set_xlabel("Sorted Coefficient Index $k$ (out of 1,024)")
    ax1.set_ylabel("Cumulative Energy (%)")
    ax1.set_title("(a) Unitary 2D-DFT Energy Compaction")
    ax1.set_xlim(1, 200)
    ax1.set_ylim(0, 102)
    ax1.grid(True, linestyle="--")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    import torch
    b_ck = torch.load(PROJECT_ROOT / "models" / "score" / "RIS-Beamspace" / "final_model.pt", map_location="cpu")
    tl_raw = np.array(b_ck["train_loss"])
    b_tr = np.concatenate([tl_raw[:60], [np.mean(tl_raw[60 + i*35 : 60 + (i+1)*35]) for i in range(340)]])
    vl_raw = np.array(b_ck["val_loss"])
    v_x = np.concatenate([np.arange(1, 61), np.arange(70, 401, 10)])
    s_tr = np.array(p1["spatial_train_epoch_loss"])
    ep_b = np.arange(1, len(b_tr) + 1)
    ep_s = np.arange(1, len(s_tr) + 1)
    ax2.plot(ep_s, s_tr, color="#DC2626", linestyle="--", label=f"Spatial NCSNv2 (Final: {s_tr[-1]:.1f})")
    ax2.plot(ep_b, b_tr, color="#1D4ED8", label=f"Beamspace NCSNv2 (Final: {b_tr[-1]:.1f})")
    ax2.plot(v_x, vl_raw, color="#0F766E", linestyle=":", linewidth=1.3, label=f"Beamspace Val (Best: {min(vl_raw):.1f})")

    ax2.set_xlabel("Training Epoch")
    ax2.set_ylabel("Annealed DSM Loss")
    ax2.set_title("(b) 400-Epoch Score Matching Convergence")
    ax2.set_xlim(1, 400)
    ax2.set_ylim(145, 650)
    ax2.grid(True, linestyle="--")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    plt.tight_layout(pad=0.55)
    out = OUT_DIR / "fig2_sparsity_training.png"
    plt.savefig(out, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def make_fig3_full_snr(res):
    p3 = res["part3_indoor_clean"]
    snr = np.array(p3["snr"])
    agg = lambda k: np.array([x["agg_db"] for x in p3[k]])
    n_test = res["meta"]["n_test"]

    fig, ax = plt.subplots(figsize=(3.55, 2.95), dpi=400)
    ax.plot(snr, agg("ls"), "k:", marker="x", linewidth=1.1, label="Least Squares (ML)")
    ax.plot(snr, agg("lmmse"), color="#64748B", linestyle="--", marker="s", markersize=3.5, linewidth=1.2, label="Linear MMSE")
    ax.plot(snr, agg("omp"), color="#F59E0B", linestyle="-.", marker="v", markersize=3.8, linewidth=1.2, label="OMP (K=6)")
    ax.plot(snr, agg("somp"), color="#8B5CF6", linestyle="--", marker="d", markersize=3.8, linewidth=1.3, label="SOMP (K=6)")
    ax.plot(snr, agg("sbl_fair_em"), color="#DC2626", linestyle="-", marker="P", markersize=4.2, linewidth=1.5, label="MMV-SBL Fair (EM)")
    ax.plot(snr, agg("sbl_oracle"), color="#EA580C", linestyle="-.", marker="p", markersize=4.0, linewidth=1.3, label=r"MMV-SBL Oracle ($\sigma_n^2$)")
    ax.plot(snr, agg("old_kink_beam"), color="#92400E", linestyle=":", marker="X", markersize=4.0, linewidth=1.3, alpha=0.85, label="Beamspace (Old -5 dB Cusp)")
    ax.plot(snr, agg("spatial"), color="#16A34A", linestyle="-", marker="^", markersize=4.0, linewidth=1.4, label="Spatial NCSNv2 (Cusp-Free)")
    ax.plot(snr, agg("beamspace"), color="#1D4ED8", linestyle="-", marker="o", markersize=4.3, linewidth=1.9, label="Pure Beamspace (Ours)")
    ax.plot(snr, agg("dual_fused"), color="#0F766E", linestyle="--", marker="*", markersize=5.0, linewidth=1.6, label="Dual-Domain Fused (Ours)")

    ax.annotate(
        "Cusp eliminated\n($\\sigma_n^2+\\sigma_t^2$)",
        xy=(-5.0, agg("beamspace")[1]),
        xytext=(-8.5, -13.5),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.9),
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.18", fc="#EFF6FF", ec="#1D4ED8", lw=0.7),
    )
    ax.set_xlabel("Transmit SNR (dB)")
    ax.set_ylabel("Channel NMSE (dB)")
    ax.set_title(f"Indoor RIS-MIMO NMSE vs. SNR ($N_{{\\mathrm{{test}}}}={n_test}$, $\\alpha=0.59$)")
    ax.set_xlim(-10.5, 30.5)
    ax.set_ylim(-19.5, 25.0)
    ax.grid(True, linestyle="--")
    ax.legend(loc="upper right", ncol=2, fontsize=5.8, frameon=True, framealpha=0.95, columnspacing=0.6, handlelength=1.5)
    plt.tight_layout(pad=0.35)
    out = OUT_DIR / "fig3_full_snr_benchmark.png"
    plt.savefig(out, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def make_fig4_latency_tradeoff(res):
    lat = res["part2_latency"]
    p3 = res["part3_indoor_clean"]
    s20 = p3["snr"].index(20.0)

    pts = [
        ("LS (ML)", lat["LS (ML)"]["single_ms"], lat["LS (ML)"]["single_ms"], p3["ls"][s20]["agg_db"], "#475569", "x", (1.3, 0.2)),
        ("LMMSE", lat["Linear MMSE"]["single_ms"], lat["Linear MMSE"]["single_ms"], p3["lmmse"][s20]["agg_db"], "#64748B", "s", (1.3, 0.2)),
        ("OMP (K=6)", lat["OMP (K=6)"]["single_ms"], lat["OMP (K=6)"]["single_ms"], p3["omp"][s20]["agg_db"], "#F59E0B", "v", (1.35, 0.6)),
        ("SOMP (K=6)", lat["SOMP (K=6)"]["single_ms"], lat["SOMP (K=6)"]["single_ms"], p3["somp"][s20]["agg_db"], "#8B5CF6", "d", (1.35, -0.8)),
        ("MMV-SBL Fair", lat["MMV-SBL Fair-EM"]["single_ms"], lat["MMV-SBL Fair-EM"]["single_ms"], p3["sbl_fair_em"][s20]["agg_db"], "#DC2626", "P", (0.14, 0.58)),
        ("Spatial NCSNv2", lat["Spatial NCSNv2 ALD"]["single_s"] * 1000.0, lat["Spatial NCSNv2 ALD"]["amortized_s"] * 1000.0, p3["spatial"][s20]["agg_db"], "#16A34A", "^", (0.11, 0.85)),
        ("Pure Beamspace", lat["Pure Beamspace NCSNv2"]["single_s"] * 1000.0, lat["Pure Beamspace NCSNv2"]["amortized_s"] * 1000.0, p3["beamspace"][s20]["agg_db"], "#1D4ED8", "o", (0.045, -1.35)),
        ("Dual-Fused", lat["Dual-Domain Fused (w=0.5)"]["single_s"] * 1000.0, lat["Dual-Domain Fused (w=0.5)"]["amortized_s"] * 1000.0, p3["dual_fused"][s20]["agg_db"], "#0F766E", "*", (0.15, -1.75)),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.70), dpi=400)

    for name, s_ms, b_ms, nmse, col, mk, (dx, dy) in pts:
        ax1.scatter(s_ms, nmse, color=col, marker=mk, s=42, zorder=4)
        if b_ms != s_ms:
            ax1.scatter(b_ms, nmse, color=col, marker=mk, s=42, facecolors="none", linewidths=1.3, zorder=4)
            ax1.plot([b_ms, s_ms], [nmse, nmse], color=col, linestyle=":", linewidth=0.9, alpha=0.65)
        ax1.text(s_ms * dx, nmse + dy, name, fontsize=6.5, color=col, fontweight="bold" if "Beam" in name or "Fused" in name or "SBL" in name else "normal")

    ax1.scatter([], [], color="#1E293B", marker="o", s=28, label="Single-Channel ($B=1$)")
    ax1.scatter([], [], color="#1E293B", marker="o", s=28, facecolors="none", label="Max-Batch ($B=180\\text{--}340$)")
    ax1.set_xscale("log")
    ax1.set_xlim(0.15, 1.8e6)
    ax1.set_ylim(-15.8, -0.5)
    ax1.set_xlabel("Inference Latency per Channel (ms, log scale)")
    ax1.set_ylabel("NMSE @ 20 dB SNR (dB)")
    ax1.set_title("(a) Accuracy vs. Latency Pareto Frontier")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=6.6, frameon=True, framealpha=0.94)

    labels = ["ODE-8\n(289)", "ODE-4\n(578)", "VE-SDE\n(6,933)", "Spatial\n(6,933)", "Beam\n(6,933)", "Fused\n(13,866)"]
    amort_s = [
        lat["Beamspace ODE (Stride-8, 289 NFE)"]["amortized_s"],
        lat["Beamspace ODE (Stride-4, 578 NFE)"]["amortized_s"],
        lat["NCSN++ VE-SDE (6933 NFE)"]["amortized_s"],
        lat["Spatial NCSNv2 ALD"]["amortized_s"],
        lat["Pure Beamspace NCSNv2"]["amortized_s"],
        lat["Dual-Domain Fused (w=0.5)"]["amortized_s"],
    ]
    colors = ["#06B6D4", "#0891B2", "#9333EA", "#16A34A", "#1D4ED8", "#0F766E"]
    bars = ax2.bar(np.arange(len(labels)), amort_s, color=colors, width=0.56, alpha=0.90)
    for bar, val in zip(bars, amort_s):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.08, f"{val:.2f}s", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax2.set_xticks(np.arange(len(labels)))
    ax2.set_xticklabels(labels, fontsize=6.7)
    ax2.set_ylabel("Amortized GPU Latency / Ch (s)")
    ax2.set_title("(b) Batched GPU Cost (NFE in Parentheses)")
    ax2.set_ylim(0, max(amort_s) * 1.18)
    ax2.grid(True, axis="y", linestyle="--")

    plt.tight_layout(pad=0.55)
    out = OUT_DIR / "fig4_latency_tradeoff.png"
    plt.savefig(out, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def make_fig5_perturbations(res):
    p5 = res["part5_perturbations"]
    e1 = p5["exp1_jitter_10deg"]
    e2 = p5["exp2_angle_sweep_15db"]
    e3 = p5["exp3_diffuse_5pct"]
    agg = lambda d, k: np.array([x["agg_db"] for x in d[k]])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.35), dpi=400)

    ax1.plot(e1["snrs"], agg(e1, "sbl_fair_em"), color="#DC2626", linestyle="--", marker="P", label="MMV-SBL Fair")
    ax1.plot(e1["snrs"], agg(e1, "beamspace"), color="#1D4ED8", marker="o", label="Pure Beamspace")
    ax1.plot(e1["snrs"], agg(e1, "dual_fused"), color="#0F766E", linestyle="-.", marker="^", label="Dual-Fused")
    ax1.set_xlabel("SNR (dB)")
    ax1.set_ylabel("NMSE (dB)")
    ax1.set_title("(a) $10^\\circ$ Phase Jitter vs. SNR")
    ax1.grid(True, linestyle="--")
    ax1.legend(loc="lower left", fontsize=6.5, frameon=True)

    ax2.plot(e2["angles"], agg(e2, "sbl_fair_em"), color="#DC2626", linestyle="--", marker="P", label="MMV-SBL Fair")
    ax2.plot(e2["angles"], agg(e2, "beamspace"), color="#1D4ED8", marker="o", label="Pure Beamspace")
    ax2.plot(e2["angles"], agg(e2, "dual_fused"), color="#0F766E", linestyle="-.", marker="^", label="Dual-Fused")
    ax2.set_xlabel("Phase Jitter Std Dev (deg)")
    ax2.set_ylabel("NMSE @ 15 dB (dB)")
    ax2.set_title("(b) Jitter Sweep @ 15 dB SNR")
    ax2.grid(True, linestyle="--")
    ax2.legend(loc="upper left", fontsize=6.5, frameon=True)

    ax3.plot(e3["snrs"], agg(e3, "sbl_fair_em"), color="#DC2626", linestyle="--", marker="P", label="MMV-SBL Fair")
    ax3.plot(e3["snrs"], agg(e3, "beamspace"), color="#1D4ED8", marker="o", label="Pure Beamspace")
    ax3.plot(e3["snrs"], agg(e3, "dual_fused"), color="#0F766E", linestyle="-.", marker="^", label="Dual-Fused")
    ax3.set_xlabel("SNR (dB)")
    ax3.set_ylabel("NMSE (dB)")
    ax3.set_title("(c) 5% Diffuse Scattering vs. SNR")
    ax3.grid(True, linestyle="--")
    ax3.legend(loc="lower left", fontsize=6.5, frameon=True)

    plt.tight_layout(pad=0.45)
    out = OUT_DIR / "fig5_perturbations.png"
    plt.savefig(out, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def make_fig6_ood_umi(res):
    p4 = res["part4_ood_umi"]
    snr = np.array(p4["snr"])
    agg = lambda k: np.array([x["agg_db"] for x in p4[k]])
    n_ood = res["meta"]["n_ood"]

    fig, ax = plt.subplots(figsize=(3.55, 2.55), dpi=400)
    ax.plot(snr, agg("ls"), "k:", marker="x", linewidth=1.1, label="Least Squares (ML)")
    ax.plot(snr, agg("lmmse"), color="#64748B", linestyle="--", marker="s", markersize=3.5, linewidth=1.2, label="Linear MMSE (Indoor $R_{HH}$)")
    ax.plot(snr, agg("sbl_fair_em"), color="#DC2626", linestyle="-.", marker="P", markersize=4.0, linewidth=1.4, label="MMV-SBL Fair (EM)")
    ax.plot(snr, agg("spatial"), color="#16A34A", linestyle="-", marker="^", markersize=4.0, linewidth=1.5, label="Spatial NCSNv2 (Zero-Shot)")
    ax.plot(snr, agg("beamspace"), color="#1D4ED8", linestyle="-", marker="o", markersize=4.3, linewidth=1.9, label="Pure Beamspace (Zero-Shot)")

    ax.set_xlabel("Transmit SNR (dB)")
    ax.set_ylabel("Channel NMSE (dB)")
    ax.set_title(f"Zero-Shot OOD Outdoor UMi ($N_{{\\mathrm{{OOD}}}}={n_ood}$, $N_{{\\mathrm{{RIS}}}}=256$)")
    ax.set_xlim(-10.5, 30.5)
    ax.grid(True, linestyle="--")
    ax.legend(loc="upper right", fontsize=6.3, frameon=True, framealpha=0.94)
    plt.tight_layout(pad=0.35)
    out = OUT_DIR / "fig6_ood_umi.png"
    plt.savefig(out, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def make_fig7_nris_sweep():
    nris_path = PROJECT_ROOT / "dual_domain_evaluation" / "nris_sweep_results.json"
    if not nris_path.exists():
        print("Skipping fig7_nris_sweep (JSON not found).")
        return
    with open(nris_path, "r") as f:
        nres = json.load(f)

    N_vals = np.array(nres["meta"]["N_list"])
    snr_db = nres["meta"]["snr_db"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), dpi=400, sharey=True)
    panels = [
        (ax1, nres["inh_composite"], r"(a) Composite Link $H = D + G\Phi H_{\mathrm{ris}}$"),
        (ax2, nres["inh_cascaded"], r"(b) Blocked-Direct Cascaded $H = G\Phi H_{\mathrm{ris}}$"),
    ]
    agg = lambda d, k: np.array([x["agg_db"] for x in d[k]])

    for ax, d, title in panels:
        ax.plot(N_vals, agg(d, "ls"), "k:", marker="x", linewidth=1.1, label="LS (ML)")
        ax.plot(N_vals, agg(d, "lmmse"), color="#64748B", linestyle="--", marker="s", markersize=3.5, linewidth=1.2, label="Linear MMSE")
        ax.plot(N_vals, agg(d, "omp"), color="#F59E0B", linestyle="-.", marker="v", markersize=3.8, linewidth=1.2, label="OMP (K=6)")
        ax.plot(N_vals, agg(d, "sbl_fair_em"), color="#DC2626", linestyle="-", marker="P", markersize=4.1, linewidth=1.4, label="MMV-SBL Fair (EM)")
        ax.plot(N_vals, agg(d, "spatial"), color="#16A34A", linestyle="-", marker="^", markersize=4.0, linewidth=1.4, label="Spatial NCSNv2 (Cusp-Free)")
        ax.plot(N_vals, agg(d, "beamspace"), color="#1D4ED8", linestyle="-", marker="o", markersize=4.3, linewidth=1.8, label="Pure Beamspace (Ours)")
        ax.plot(N_vals, agg(d, "dual_fused"), color="#0F766E", linestyle="--", marker="*", markersize=4.8, linewidth=1.5, label="Dual-Domain Fused (Ours)")
        ax.set_xscale("log")
        ax.set_xticks(N_vals)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel(r"Number of RIS Elements $N_{\mathrm{RIS}}$")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)

    ax1.set_ylabel(f"Channel NMSE @ {snr_db:.0f} dB SNR (dB)")
    ax1.set_ylim(-28.5, -1.5)
    ax2.annotate(
        "Rich NLoS draws\n($k_{22}=90$–$94\\%$)",
        xy=(36, agg(nres["inh_cascaded"], "beamspace")[1]),
        xytext=(58, -7.8),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.85),
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#94A3B8", lw=0.7),
    )
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, fontsize=6.6, frameon=True, columnspacing=0.9)
    plt.tight_layout(rect=[0, 0, 1, 0.92], pad=0.45)
    out = OUT_DIR / "fig7_nris_sweep.png"
    plt.savefig(out, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def main():
    set_ieee_style()
    with open(RES_PATH, "r") as f:
        res = json.load(f)
    make_fig2_sparsity_and_training(res)
    make_fig3_full_snr(res)
    make_fig4_latency_tradeoff(res)
    make_fig5_perturbations(res)
    make_fig6_ood_umi(res)
    make_fig7_nris_sweep()
    print("All IEEE figures generated successfully!")


if __name__ == "__main__":
    main()
