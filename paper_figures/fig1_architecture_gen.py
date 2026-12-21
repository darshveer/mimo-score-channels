import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(
    ax,
    x,
    y,
    w,
    h,
    title,
    subtitle="",
    fc="#FFFFFF",
    ec="#1E3A8A",
    lw=1.3,
    title_color="#0F172A",
    sub_color="#334155",
    title_size=9.0,
    sub_size=7.4,
):
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.69,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            family="serif",
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=sub_color,
            family="serif",
            linespacing=1.18,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            family="serif",
            zorder=4,
        )


def draw_arrow(ax, x1, y1, x2, y2, color="#1E293B", lw=1.35, ls="-"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.25",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=4,
    )


def draw_polyline_arrow(ax, pts, color="#1E293B", lw=1.35, ls="-"):
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=3)
    draw_arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ls=ls)


def main():
    plt.rcParams["font.family"] = "serif"

    fig, ax = plt.subplots(figsize=(10.2, 2.78), dpi=400)
    ax.set_xlim(0.0, 10.2)
    ax.set_ylim(0.0, 2.78)
    ax.axis("off")

    # Zone A: Inputs & Beamspace Transform (Left)
    z1 = patches.FancyBboxPatch(
        (0.08, 0.12),
        2.12,
        2.52,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="#EFF6FF",
        edgecolor="#93C5FD",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(z1)
    ax.text(1.14, 2.47, "A. Signal & Beamspace", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1D4ED8", family="serif")

    # Zone B: Cusp-Free ISTA-Langevin Loop (Center)
    z2 = patches.FancyBboxPatch(
        (2.42, 0.12),
        5.72,
        2.52,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="#F0FDF4",
        edgecolor="#86EFAC",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(z2)
    ax.text(5.28, 2.47, "B. Cusp-Free Beamspace ISTA-Langevin Loop", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#15803D", family="serif")

    # Zone C: Output CSI (Right)
    z3 = patches.FancyBboxPatch(
        (8.36, 0.12),
        1.76,
        2.52,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="#FEFCE8",
        edgecolor="#FDE047",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(z3)
    ax.text(9.24, 2.47, "C. CSI Output", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#A16207", family="serif")

    # --- Zone A Blocks ---
    draw_box(
        ax,
        0.22,
        1.26,
        1.84,
        0.78,
        "2D-DFT Beamspace",
        "Cold noise initialization\n86.7% energy in 22 bins",
        fc="#DBEAFE",
        ec="#1D4ED8",
    )
    draw_box(
        ax,
        0.22,
        0.26,
        1.84,
        0.78,
        "Compressed Pilot Rx",
        "64x16 RIS-MIMO link\n38/64 pilots (416 blind)",
        fc="#FFFFFF",
        ec="#2563EB",
    )

    # --- Zone B Blocks ---
    draw_box(
        ax,
        2.58,
        1.26,
        1.76,
        0.78,
        "Beamspace Score Prior",
        "NCSNv2 RefineNet (5.89M)\nLearned angular clusters",
        fc="#FFFFFF",
        ec="#15803D",
    )
    draw_box(
        ax,
        2.58,
        0.26,
        1.76,
        0.78,
        "Pilot Consistency",
        "Matched adjoint gradient\nCusp-free variance scaling",
        fc="#DCFCE7",
        ec="#15803D",
    )
    draw_box(
        ax,
        4.66,
        0.76,
        1.56,
        0.78,
        "Langevin Update",
        "Combines prior, pilot fit\n& annealed noise",
        fc="#FFFFFF",
        ec="#0F766E",
    )
    draw_box(
        ax,
        6.46,
        0.76,
        1.52,
        0.78,
        "ISTA Shrinkage",
        "Soft-thresholding removes\nempty-bin noise",
        fc="#FEF3C7",
        ec="#D97706",
    )

    # --- Zone C Blocks ---
    draw_box(
        ax,
        8.50,
        1.26,
        1.48,
        0.78,
        "Inverse 2D-DFT",
        "Transforms estimate\nback to spatial MIMO",
        fc="#FFFFFF",
        ec="#CA8A04",
    )
    draw_box(
        ax,
        8.50,
        0.26,
        1.48,
        0.78,
        "Recovered CSI",
        "Monotonic NMSE\n1.96x faster runtime",
        fc="#FEF08A",
        ec="#A16207",
    )

    # --- Arrows ---
    # Zone A -> Zone B
    draw_arrow(ax, 2.06, 1.65, 2.58, 1.65, color="#1D4ED8")
    draw_arrow(ax, 2.06, 0.65, 2.58, 0.65, color="#2563EB")

    # Prior & Pilot Consistency -> Langevin Update (clean orthogonal bus)
    draw_polyline_arrow(ax, [(4.34, 1.65), (4.50, 1.65), (4.50, 1.28), (4.66, 1.28)], color="#15803D")
    draw_polyline_arrow(ax, [(4.34, 0.65), (4.50, 0.65), (4.50, 1.02), (4.66, 1.02)], color="#15803D")

    # Langevin Update -> ISTA Shrinkage
    draw_arrow(ax, 6.22, 1.15, 6.46, 1.15, color="#0F766E")

    # Feedback rail from ISTA Shrinkage back to Score Prior & Pilot Consistency
    draw_polyline_arrow(ax, [(7.22, 1.54), (7.22, 2.22), (3.46, 2.22), (3.46, 2.04)], color="#D97706")
    draw_polyline_arrow(ax, [(3.46, 2.22), (2.48, 2.22), (2.48, 0.85), (2.58, 0.85)], color="#D97706")
    ax.text(
        5.34,
        2.22,
        "Iterative update across 2,311 noise scales",
        ha="center",
        va="center",
        fontsize=7.3,
        color="#B45309",
        family="serif",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFBEB", ec="#FDE68A", lw=0.7),
        zorder=5,
    )

    # Zone B -> Zone C
    draw_polyline_arrow(ax, [(7.98, 1.15), (8.24, 1.15), (8.24, 1.65), (8.50, 1.65)], color="#A16207")
    draw_arrow(ax, 9.24, 1.26, 9.24, 1.04, color="#A16207")

    plt.tight_layout(pad=0.10)
    out_png = OUT_DIR / "fig1_architecture.png"
    plt.savefig(out_png, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
